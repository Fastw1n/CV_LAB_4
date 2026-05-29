from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from torch.utils.data import DataLoader
from torchvision.models import Inception_V3_Weights, inception_v3
from torchvision.models.feature_extraction import create_feature_extractor
from tqdm import tqdm

from .data import CelebAFaces
from .models import build_models
from .utils import ensure_dir, load_torch_checkpoint, resolve_device, save_json, save_samples, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute FID and Inception Score for a checkpoint.")
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--prepared-dir", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-real", type=int, default=5000)
    parser.add_argument("--num-fake", type=int, default=5000)
    parser.add_argument("--splits", type=int, default=10)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def inception_preprocess(images: torch.Tensor) -> torch.Tensor:
    images = (images + 1.0) / 2.0
    images = F.interpolate(images, size=(299, 299), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
    return (images - mean) / std


def build_inception(device: torch.device) -> torch.nn.Module:
    weights = Inception_V3_Weights.DEFAULT
    model = inception_v3(weights=weights, aux_logits=True, transform_input=False)
    model.eval().to(device)
    return create_feature_extractor(model, return_nodes={"avgpool": "features", "fc": "logits"}).eval()


@torch.no_grad()
def extract_real_features(
    extractor: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    limit: int,
) -> np.ndarray:
    chunks = []
    seen = 0
    for batch in tqdm(loader, desc="Real features"):
        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        images = images.to(device, non_blocking=True)
        output = extractor(inception_preprocess(images))
        features = output["features"].flatten(1).cpu().numpy()
        chunks.append(features)
        seen += features.shape[0]
        if seen >= limit:
            break
    return np.concatenate(chunks, axis=0)[:limit]


@torch.no_grad()
def extract_fake_features_and_logits(
    generator: torch.nn.Module,
    extractor: torch.nn.Module,
    latent_dim: int,
    conditional: bool,
    device: torch.device,
    batch_size: int,
    limit: int,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    feature_chunks = []
    prob_chunks = []
    preview = None
    generated = 0
    while generated < limit:
        current = min(batch_size, limit - generated)
        noise = torch.randn(current, latent_dim, device=device)
        condition = None
        if conditional:
            condition = torch.arange(generated, generated + current, device=device).remainder(2).float().view(-1, 1)
        images = generator(noise, condition)
        if preview is None:
            preview = images[:64].detach().cpu()
        output = extractor(inception_preprocess(images))
        feature_chunks.append(output["features"].flatten(1).cpu().numpy())
        prob_chunks.append(torch.softmax(output["logits"], dim=1).cpu().numpy())
        generated += current
    return np.concatenate(feature_chunks, axis=0), np.concatenate(prob_chunks, axis=0), preview


def calculate_fid(real_features: np.ndarray, fake_features: np.ndarray) -> float:
    mu_real = np.mean(real_features, axis=0)
    mu_fake = np.mean(fake_features, axis=0)
    sigma_real = np.cov(real_features, rowvar=False)
    sigma_fake = np.cov(fake_features, rowvar=False)
    diff = mu_real - mu_fake
    covmean, _ = linalg.sqrtm(sigma_real @ sigma_fake, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = diff @ diff + np.trace(sigma_real + sigma_fake - 2.0 * covmean)
    return float(fid)


def calculate_inception_score(probabilities: np.ndarray, splits: int) -> tuple[float, float]:
    split_scores = []
    for split in np.array_split(probabilities, splits):
        py = np.mean(split, axis=0, keepdims=True)
        kl = split * (np.log(split + 1e-16) - np.log(py + 1e-16))
        split_scores.append(float(np.exp(np.mean(np.sum(kl, axis=1)))))
    return float(np.mean(split_scores)), float(np.std(split_scores))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_torch_checkpoint(checkpoint_path, map_location=device)
    config = checkpoint["model_config"]
    mode = config["mode"]
    conditional = mode == "conditional"

    generator, _, _ = build_models(
        mode=mode,
        latent_dim=int(config["latent_dim"]),
        feature_maps=int(config["feature_maps"]),
        image_channels=int(config.get("image_channels", 3)),
    )
    generator.load_state_dict(checkpoint["generator"])
    generator.eval().to(device)

    dataset = CelebAFaces(
        data_root=args.data_root,
        prepared_dir=args.prepared_dir,
        split="test",
        image_size=64,
        conditional=False,
        max_images=args.num_real,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    extractor = build_inception(device)
    real_features = extract_real_features(extractor, loader, device, args.num_real)
    fake_features, fake_probs, preview = extract_fake_features_and_logits(
        generator=generator,
        extractor=extractor,
        latent_dim=int(config["latent_dim"]),
        conditional=conditional,
        device=device,
        batch_size=args.batch_size,
        limit=args.num_fake,
    )
    fid = calculate_fid(real_features, fake_features)
    is_mean, is_std = calculate_inception_score(fake_probs, splits=min(args.splits, len(fake_probs)))

    default_out = checkpoint_path.parent.parent if checkpoint_path.parent.name == "checkpoints" else checkpoint_path.parent
    out_dir = Path(args.out) if args.out else default_out
    ensure_dir(out_dir)
    metrics = {
        "checkpoint": str(checkpoint_path),
        "mode": mode,
        "num_real": int(real_features.shape[0]),
        "num_fake": int(fake_features.shape[0]),
        "fid": fid,
        "inception_score_mean": is_mean,
        "inception_score_std": is_std,
    }
    save_json(metrics, out_dir / "metrics.json")
    if preview is not None:
        save_samples(preview, out_dir / "samples" / "evaluation_preview.jpg", nrow=8)
    print(metrics)


if __name__ == "__main__":
    main()
