from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from .data import find_aligned_image_dir
from .utils import ensure_dir


def read_landmarks(path: Path) -> dict[str, dict[str, int]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = {}
        for row in csv.DictReader(f):
            name = row["image_id"]
            rows[name] = {key: int(value) for key, value in row.items() if key != "image_id"}
        return rows


def clamp_square(left: int, top: int, side: int, width: int, height: int) -> tuple[int, int, int, int]:
    side = min(side, width, height)
    left = max(0, min(left, width - side))
    top = max(0, min(top, height - side))
    return left, top, left + side, top + side


def landmark_crop_box(image: Image.Image, points: dict[str, int] | None) -> tuple[int, int, int, int]:
    width, height = image.size
    if not points:
        side = min(width, height)
        return clamp_square((width - side) // 2, (height - side) // 2, side, width, height)

    eye_x = (points["lefteye_x"] + points["righteye_x"]) / 2.0
    eye_y = (points["lefteye_y"] + points["righteye_y"]) / 2.0
    mouth_y = (points["leftmouth_y"] + points["rightmouth_y"]) / 2.0
    eye_dist = abs(points["righteye_x"] - points["lefteye_x"])
    mouth_eye_dist = abs(mouth_y - eye_y)
    side = int(max(eye_dist * 4.3, mouth_eye_dist * 3.4, min(width, height) * 0.9))
    left = int(round(eye_x - side * 0.5))
    top = int(round(eye_y - side * 0.5))
    return clamp_square(left, top, side, width, height)


def haar_crop_box(image: Image.Image) -> tuple[int, int, int, int] | None:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None

    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
    side = int(max(w, h) * 1.35)
    left = int(x + w / 2 - side / 2)
    top = int(y + h / 2 - side / 2)
    return clamp_square(left, top, side, image.size[0], image.size[1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare cropped CelebA faces.")
    parser.add_argument("--data-root", default=".", help="Directory with CelebA CSV files and images.")
    parser.add_argument("--output-dir", default="data/celeba_faces_64", help="Where cropped images are written.")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--method", choices=["landmark", "haar"], default="landmark")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    image_dir = find_aligned_image_dir(data_root)
    output_dir = ensure_dir(args.output_dir)
    landmarks = read_landmarks(data_root / "list_landmarks_align_celeba.csv")
    names = list(landmarks)
    if args.max_images is not None:
        names = names[: args.max_images]

    resample = Image.Resampling.LANCZOS
    manifest_path = output_dir / "manifest.csv"
    processed = 0
    skipped = 0

    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=["image_id", "crop_method"])
        writer.writeheader()
        for name in tqdm(names, desc="Preparing faces"):
            dst = output_dir / name
            if dst.exists() and not args.overwrite:
                skipped += 1
                writer.writerow({"image_id": name, "crop_method": "existing"})
                continue

            src = image_dir / name
            if not src.exists():
                continue

            image = Image.open(src).convert("RGB")
            box = haar_crop_box(image) if args.method == "haar" else None
            crop_method = "haar"
            if box is None:
                box = landmark_crop_box(image, landmarks.get(name))
                crop_method = "landmark"

            face = image.crop(box).resize((args.image_size, args.image_size), resample=resample)
            face.save(dst, quality=95, optimize=True)
            writer.writerow({"image_id": name, "crop_method": crop_method})
            processed += 1

    print(f"Done. processed={processed}, skipped={skipped}, output_dir={output_dir}")


if __name__ == "__main__":
    main()
