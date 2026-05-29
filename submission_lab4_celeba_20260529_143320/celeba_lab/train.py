from __future__ import annotations

import argparse
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch import autograd, nn
from torch.optim import Adam
from tqdm import tqdm

from .data import CelebAFaces, make_loader
from .models import build_models, load_matching_state_dict, weights_init
from .utils import (
    append_csv,
    count_parameters,
    ensure_dir,
    load_torch_checkpoint,
    resolve_device,
    save_json,
    save_samples,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train WGAN-GP on CelebA.")
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--prepared-dir", default=None)
    parser.add_argument("--mode", choices=["unconditional", "conditional"], required=True)
    parser.add_argument("--attr-name", default="Male")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--feature-maps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-train-seconds", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--beta1", type=float, default=0.0)
    parser.add_argument("--beta2", type=float, default=0.9)
    parser.add_argument("--critic-steps", type=int, default=5)
    parser.add_argument("--lambda-gp", type=float, default=10.0)
    parser.add_argument("--sample-every", type=int, default=500)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Use CUDA mixed precision.")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--init-from-unconditional", default=None)
    return parser.parse_args()


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def gradient_penalty(
    critic: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
    condition: torch.Tensor | None,
    lambda_gp: float,
) -> torch.Tensor:
    batch_size = real.size(0)
    epsilon = torch.rand(batch_size, 1, 1, 1, device=real.device)
    interpolated = epsilon * real + (1.0 - epsilon) * fake
    interpolated.requires_grad_(True)
    scores = critic(interpolated, condition)
    gradients = autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(batch_size, -1)
    penalty = ((gradients.norm(2, dim=1) - 1.0) ** 2).mean()
    return lambda_gp * penalty


def fixed_conditions(count: int, conditional: bool, device: torch.device) -> torch.Tensor | None:
    if not conditional:
        return None
    labels = torch.zeros(count, 1, device=device)
    labels[count // 2 :] = 1.0
    return labels


def save_checkpoint(
    path: Path,
    generator: nn.Module,
    critic: nn.Module,
    g_optimizer: Adam,
    d_optimizer: Adam,
    model_config: dict[str, Any],
    args: argparse.Namespace,
    epoch: int,
    step: int,
    generator_step: int,
) -> None:
    ensure_dir(path.parent)
    torch.save(
        {
            "generator": generator.state_dict(),
            "critic": critic.state_dict(),
            "g_optimizer": g_optimizer.state_dict(),
            "d_optimizer": d_optimizer.state_dict(),
            "model_config": model_config,
            "args": vars(args),
            "epoch": epoch,
            "step": step,
            "generator_step": generator_step,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    amp_enabled = args.amp and device.type == "cuda"
    conditional = args.mode == "conditional"

    out_dir = Path(args.out_dir or f"outputs/{args.mode}")
    sample_dir = ensure_dir(out_dir / "samples")
    checkpoint_dir = ensure_dir(out_dir / "checkpoints")
    log_path = out_dir / "logs" / f"train_{args.mode}.csv"

    dataset = CelebAFaces(
        data_root=args.data_root,
        prepared_dir=args.prepared_dir,
        split="train",
        attr_name=args.attr_name,
        image_size=args.image_size,
        conditional=conditional,
        max_images=args.max_images,
    )
    loader = make_loader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    generator, critic, model_config = build_models(
        mode=args.mode,
        latent_dim=args.latent_dim,
        feature_maps=args.feature_maps,
    )
    generator.apply(weights_init)
    critic.apply(weights_init)
    generator.to(device)
    critic.to(device)

    g_optimizer = Adam(generator.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    d_optimizer = Adam(critic.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    start_epoch = 0
    global_step = 0
    generator_step = 0

    if args.resume:
        checkpoint = load_torch_checkpoint(args.resume, map_location=device)
        generator.load_state_dict(checkpoint["generator"])
        critic.load_state_dict(checkpoint["critic"])
        g_optimizer.load_state_dict(checkpoint["g_optimizer"])
        d_optimizer.load_state_dict(checkpoint["d_optimizer"])
        start_epoch = int(checkpoint.get("epoch", 0))
        global_step = int(checkpoint.get("step", 0))
        generator_step = int(checkpoint.get("generator_step", 0))

    if conditional and args.init_from_unconditional and not args.resume:
        checkpoint = load_torch_checkpoint(args.init_from_unconditional, map_location=device)
        g_loaded = load_matching_state_dict(generator, checkpoint["generator"])
        d_loaded = load_matching_state_dict(critic, checkpoint["critic"])
        print(f"Initialized conditional generator from {len(g_loaded)} matching tensors.")
        print(f"Initialized conditional critic from {len(d_loaded)} matching tensors.")

    save_json(
        {
            "args": vars(args),
            "dataset_size": len(dataset),
            "device": str(device),
            "generator_parameters": count_parameters(generator),
            "critic_parameters": count_parameters(critic),
            "model_config": model_config,
        },
        out_dir / "run_config.json",
    )

    fixed_noise = torch.randn(64, args.latent_dim, device=device)
    fixed_cond = fixed_conditions(64, conditional, device)
    start_time = time.time()
    fieldnames = [
        "epoch",
        "step",
        "generator_step",
        "critic_loss",
        "generator_loss",
        "wasserstein",
        "gradient_penalty",
        "seconds",
    ]

    print(f"Training {args.mode} on {device}. dataset={len(dataset)}, amp={amp_enabled}")
    stop_requested = False
    for epoch in range(start_epoch, args.epochs):
        progress = tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}")
        for batch in progress:
            if conditional:
                real, condition = batch
                condition = condition.to(device, non_blocking=True)
            else:
                real = batch
                condition = None
            real = real.to(device, non_blocking=True)
            batch_size = real.size(0)

            d_optimizer.zero_grad(set_to_none=True)
            noise = torch.randn(batch_size, args.latent_dim, device=device)
            with autocast_context(device, amp_enabled):
                fake = generator(noise, condition).detach()
                real_score = critic(real, condition)
                fake_score = critic(fake, condition)
                wasserstein = real_score.mean() - fake_score.mean()
                base_d_loss = fake_score.mean() - real_score.mean()
            gp = gradient_penalty(critic, real.float(), fake.float(), condition, args.lambda_gp)
            d_loss = base_d_loss.float() + gp
            scaler.scale(d_loss).backward()
            scaler.step(d_optimizer)
            scaler.update()

            g_loss_value = float("nan")
            if global_step % args.critic_steps == 0:
                g_optimizer.zero_grad(set_to_none=True)
                noise = torch.randn(batch_size, args.latent_dim, device=device)
                with autocast_context(device, amp_enabled):
                    generated = generator(noise, condition)
                    g_loss = -critic(generated, condition).mean()
                scaler.scale(g_loss).backward()
                scaler.step(g_optimizer)
                scaler.update()
                g_loss_value = float(g_loss.detach().cpu())
                generator_step += 1

            global_step += 1
            elapsed = time.time() - start_time
            row = {
                "epoch": epoch + 1,
                "step": global_step,
                "generator_step": generator_step,
                "critic_loss": float(d_loss.detach().cpu()),
                "generator_loss": g_loss_value,
                "wasserstein": float(wasserstein.detach().cpu()),
                "gradient_penalty": float(gp.detach().cpu()),
                "seconds": round(elapsed, 2),
            }
            append_csv(log_path, row, fieldnames)
            progress.set_postfix(
                d=f"{row['critic_loss']:.3f}",
                g=f"{row['generator_loss']:.3f}",
                w=f"{row['wasserstein']:.3f}",
            )

            if global_step % args.sample_every == 0:
                generator.eval()
                with torch.no_grad():
                    samples = generator(fixed_noise, fixed_cond)
                save_samples(samples, sample_dir / f"step_{global_step:07d}.jpg", nrow=8)
                generator.train()

            if global_step % args.checkpoint_every == 0:
                save_checkpoint(
                    checkpoint_dir / f"step_{global_step:07d}.pt",
                    generator,
                    critic,
                    g_optimizer,
                    d_optimizer,
                    model_config,
                    args,
                    epoch + 1,
                    global_step,
                    generator_step,
                )
                save_checkpoint(
                    checkpoint_dir / "last.pt",
                    generator,
                    critic,
                    g_optimizer,
                    d_optimizer,
                    model_config,
                    args,
                    epoch + 1,
                    global_step,
                    generator_step,
                )

            if args.max_steps is not None and global_step >= args.max_steps:
                stop_requested = True
            if args.max_train_seconds is not None and elapsed >= args.max_train_seconds:
                stop_requested = True
            if stop_requested:
                break

        if stop_requested:
            break

    generator.eval()
    with torch.no_grad():
        samples = generator(fixed_noise, fixed_cond)
    save_samples(samples, sample_dir / f"final_step_{global_step:07d}.jpg", nrow=8)
    save_checkpoint(
        checkpoint_dir / "last.pt",
        generator,
        critic,
        g_optimizer,
        d_optimizer,
        model_config,
        args,
        epoch + 1,
        global_step,
        generator_step,
    )
    save_checkpoint(
        checkpoint_dir / "final.pt",
        generator,
        critic,
        g_optimizer,
        d_optimizer,
        model_config,
        args,
        epoch + 1,
        global_step,
        generator_step,
    )
    print(f"Finished. steps={global_step}, generator_steps={generator_step}, out_dir={out_dir}")


if __name__ == "__main__":
    main()
