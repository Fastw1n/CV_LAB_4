from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


SPLIT_TO_CODE = {"train": "0", "valid": "1", "val": "1", "test": "2", "all": None}


class SquareFaceCrop:
    """Center square crop for CelebA aligned images."""

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        side = min(width, height)
        left = max(0, (width - side) // 2)
        top = max(0, (height - side) // 2)
        return image.crop((left, top, left + side, top + side))


def find_aligned_image_dir(data_root: str | Path) -> Path:
    root = Path(data_root)
    candidates = [
        root / "img_align_celeba" / "img_align_celeba",
        root / "img_align_celeba",
        root,
    ]
    for candidate in candidates:
        if candidate.exists() and any(candidate.glob("*.jpg")):
            return candidate
    raise FileNotFoundError("Could not find CelebA images under data_root.")


def read_binary_attribute(attr_csv: str | Path, attr_name: str) -> tuple[list[str], dict[str, int]]:
    names: list[str] = []
    values: dict[str, int] = {}
    with Path(attr_csv).open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if attr_name not in (reader.fieldnames or []):
            raise ValueError(f"Attribute {attr_name!r} not found in {attr_csv}.")
        for row in reader:
            name = row["image_id"]
            names.append(name)
            values[name] = 1 if int(row[attr_name]) == 1 else 0
    return names, values


def read_partitions(split_csv: str | Path) -> dict[str, str]:
    with Path(split_csv).open("r", newline="", encoding="utf-8") as f:
        return {row["image_id"]: row["partition"] for row in csv.DictReader(f)}


def build_transform(image_size: int, prepared: bool) -> Callable[[Image.Image], torch.Tensor]:
    steps: list[Callable] = []
    if not prepared:
        steps.append(SquareFaceCrop())
    steps.extend(
        [
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    return transforms.Compose(steps)


class CelebAFaces(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        prepared_dir: str | Path | None = None,
        split: str = "train",
        attr_name: str = "Male",
        image_size: int = 64,
        conditional: bool = False,
        max_images: int | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.conditional = conditional
        self.attr_name = attr_name

        self.image_dir = Path(prepared_dir) if prepared_dir else find_aligned_image_dir(self.data_root)
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory does not exist: {self.image_dir}")

        attr_csv = self.data_root / "list_attr_celeba.csv"
        split_csv = self.data_root / "list_eval_partition.csv"
        names, self.attributes = read_binary_attribute(attr_csv, attr_name)
        partitions = read_partitions(split_csv) if split != "all" else {}
        split_code = SPLIT_TO_CODE[split]

        available: set[str] | None = None
        if prepared_dir is not None:
            available = {p.name for p in self.image_dir.glob("*.jpg")}

        filtered: list[str] = []
        for name in names:
            if split_code is not None and partitions.get(name) != split_code:
                continue
            if available is not None and name not in available:
                continue
            filtered.append(name)
            if max_images is not None and len(filtered) >= max_images:
                break

        if not filtered:
            raise RuntimeError("No images found for the requested dataset configuration.")

        self.names = filtered
        self.transform = build_transform(image_size=image_size, prepared=prepared_dir is not None)

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int):
        name = self.names[index]
        image = Image.open(self.image_dir / name).convert("RGB")
        tensor = self.transform(image)
        if not self.conditional:
            return tensor
        label = torch.tensor([float(self.attributes[name])], dtype=torch.float32)
        return tensor, label


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    drop_last: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
    )
