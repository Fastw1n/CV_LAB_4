from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot WGAN-GP training logs.")
    parser.add_argument("--log", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def read_log(path: str | Path) -> defaultdict[str, list[float]]:
    values: defaultdict[str, list[float]] = defaultdict(list)
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for key, value in row.items():
                try:
                    values[key].append(float(value))
                except ValueError:
                    values[key].append(float("nan"))
    return values


def plot_with_matplotlib(values: defaultdict[str, list[float]], out: Path) -> None:
    import matplotlib.pyplot as plt

    steps = values["step"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    axes[0].plot(steps, values["critic_loss"], label="critic loss")
    axes[0].plot(steps, values["generator_loss"], label="generator loss", alpha=0.8)
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(steps, values["wasserstein"], label="Wasserstein estimate", color="tab:green")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(steps, values["gradient_penalty"], label="gradient penalty", color="tab:red")
    axes[2].set_xlabel("critic step")
    axes[2].legend()
    axes[2].grid(True, alpha=0.25)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)


def finite_pairs(xs: list[float], ys: list[float]) -> list[tuple[float, float]]:
    return [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]


def nice_range(series: list[list[float]]) -> tuple[float, float]:
    values = [value for item in series for value in item if math.isfinite(value)]
    if not values:
        return 0.0, 1.0
    lo = min(values)
    hi = max(values)
    if lo == hi:
        return lo - 1.0, hi + 1.0
    pad = (hi - lo) * 0.08
    return lo - pad, hi + pad


def plot_with_pillow(values: defaultdict[str, list[float]], out: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1600, 1700
    margin_left, margin_right = 130, 50
    margin_top, panel_gap = 115, 85
    panel_h = 430
    plot_w = width - margin_left - margin_right
    bg = (255, 255, 255)
    axis = (35, 35, 35)
    grid = (225, 225, 225)
    colors = [(42, 111, 151), (217, 95, 2), (31, 140, 78), (185, 43, 39)]

    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
        title_font = ImageFont.truetype("arial.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
        title_font = font

    steps = values["step"]
    finite_steps = [step for step in steps if math.isfinite(step)]
    x_min = min(finite_steps) if finite_steps else 0.0
    x_max = max(finite_steps) if finite_steps else 1.0
    if x_min == x_max:
        x_max = x_min + 1.0
    panels = [
        ("Losses", [("critic loss", values["critic_loss"]), ("generator loss", values["generator_loss"])]),
        ("Wasserstein estimate", [("wasserstein", values["wasserstein"])]),
        ("Gradient penalty", [("gradient penalty", values["gradient_penalty"])]),
    ]

    draw.text((margin_left, 26), "WGAN-GP training curves", fill=axis, font=title_font)
    for panel_idx, (title, series) in enumerate(panels):
        top = margin_top + panel_idx * (panel_h + panel_gap)
        bottom = top + panel_h
        left = margin_left
        right = margin_left + plot_w
        y_min, y_max = nice_range([item[1] for item in series])

        draw.rectangle((left, top, right, bottom), outline=axis, width=2)
        draw.text((left, top - 40), title, fill=axis, font=title_font)

        for i in range(6):
            y = top + i * panel_h / 5
            x = left + i * plot_w / 5
            draw.line((left, y, right, y), fill=grid, width=1)
            draw.line((x, top, x, bottom), fill=grid, width=1)

            y_value = y_max - i * (y_max - y_min) / 5
            x_value = x_min + i * (x_max - x_min) / 5
            draw.text((12, y - 12), f"{y_value:.2f}", fill=axis, font=font)
            draw.text((x - 34, bottom + 10), f"{x_value:.0f}", fill=axis, font=font)

        def to_xy(point: tuple[float, float]) -> tuple[int, int]:
            x, y = point
            px = left + (x - x_min) / (x_max - x_min) * plot_w
            py = bottom - (y - y_min) / (y_max - y_min) * panel_h
            return int(px), int(py)

        for series_idx, (label, ys) in enumerate(series):
            points = finite_pairs(steps, ys)
            if len(points) < 2:
                continue
            xy = [to_xy(point) for point in points]
            draw.line(xy, fill=colors[series_idx], width=3)
            legend_x = left + 20 + series_idx * 330
            legend_y = top + 18
            draw.line((legend_x, legend_y + 13, legend_x + 50, legend_y + 13), fill=colors[series_idx], width=5)
            draw.text((legend_x + 65, legend_y), label, fill=axis, font=font)

    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)


def main() -> None:
    args = parse_args()
    values = read_log(args.log)
    out = Path(args.out)
    try:
        plot_with_matplotlib(values, out)
    except ImportError:
        plot_with_pillow(values, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
