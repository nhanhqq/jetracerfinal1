#!/usr/bin/env python3
"""Add low-contrast, blurred obstacle examples to the real-track train split."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent


def add_obstacle(image: np.ndarray, labels: np.ndarray,
                 rng: np.random.Generator,
                 size_mode: str = "mixed") -> tuple[np.ndarray, np.ndarray] | None:
    h, w = labels.shape
    yy = np.arange(h)[:, None]
    road_candidates = np.argwhere((labels == 1) & (yy > int(0.54 * h)) &
                                  (yy < int(0.90 * h)))
    if road_candidates.shape[0] < 100:
        return None
    if size_mode not in ("mixed", "small"):
        raise ValueError("size_mode must be 'mixed' or 'small'")
    for _ in range(80):
        cy, cx = road_candidates[int(rng.integers(0, len(road_candidates)))]
        if size_mode == "small":
            rx, ry = int(rng.integers(4, 13)), int(rng.integers(4, 12))
        else:
            rx, ry = int(rng.integers(6, 22)), int(rng.integers(6, 21))
        shape = int(rng.integers(0, 4))
        silhouette = np.zeros((h, w), np.uint8)
        if shape == 0:
            cv2.ellipse(silhouette, (int(cx), int(cy)), (rx, ry),
                        float(rng.uniform(-60, 60)), 0, 360, 255, -1)
        elif shape == 1:
            angle = np.deg2rad(float(rng.uniform(-55, 55)))
            corners = np.array([[-rx, -ry], [rx, -ry], [rx, ry], [-rx, ry]],
                               dtype=np.float32)
            rot = np.array([[np.cos(angle), -np.sin(angle)],
                            [np.sin(angle), np.cos(angle)]], dtype=np.float32)
            pts = np.round(corners @ rot.T + [cx, cy]).astype(np.int32)
            cv2.fillConvexPoly(silhouette, pts, 255)
        else:
            n = int(rng.integers(5, 11))
            angles = np.sort(rng.uniform(0, 2 * np.pi, n))
            radii = rng.uniform(0.58, 1.25, n)
            pts = np.stack([cx + np.cos(angles) * rx * radii,
                            cy + np.sin(angles) * ry * radii], axis=1)
            cv2.fillPoly(silhouette, [np.round(pts).astype(np.int32)], 255)
        area = int(np.count_nonzero(silhouette))
        minimum_area = 35 if size_mode == "small" else 55
        area_limit = 300 if size_mode == "small" else 1250
        if area < minimum_area or area > area_limit:
            continue
        if np.count_nonzero((silhouette > 0) & (labels == 1)) < area * 0.96:
            continue

        # A faint displaced shadow and alpha-composited muted object broaden
        # the training appearance beyond solid, high-contrast cubes.
        shadow = np.zeros_like(silhouette)
        dx, dy = int(rng.integers(2, 8)), int(rng.integers(1, 6))
        shadow_pts = np.argwhere(silhouette > 0)
        shifted = shadow_pts + np.array([dy, dx])
        shifted = shifted[(shifted[:, 0] < h) & (shifted[:, 1] < w)]
        shadow[shifted[:, 0], shifted[:, 1]] = 255
        composite = image.astype(np.float32).copy()
        composite[shadow > 0] *= float(rng.uniform(0.72, 0.90))

        local = image[int(cy), int(cx)].astype(np.int16)
        # Mostly low-contrast neutral/brown/blue/green objects, with occasional
        # darker or lighter instances. This prevents color-only shortcuts.
        delta = rng.integers(-44, 45, size=3)
        if rng.random() < 0.35:
            delta[:] = int(rng.integers(-36, 37))
        color = np.clip(local + delta, 8, 225).astype(np.uint8)
        fill = np.empty_like(image); fill[:] = color
        alpha = float(rng.uniform(0.28, 0.78))
        edge = cv2.GaussianBlur(silhouette, (5, 5), 0).astype(np.float32) / 255.0
        blend = (edge * alpha)[:, :, None]
        composite = composite * (1.0 - blend) + fill.astype(np.float32) * blend
        texture = rng.normal(0, float(rng.uniform(2, 9)), size=image.shape)
        composite += texture * (silhouette[:, :, None] > 0)
        out_image = np.clip(composite, 0, 255).astype(np.uint8)
        if rng.random() < 0.70:
            out_image = cv2.GaussianBlur(out_image, (3, 3), float(rng.uniform(0.15, 0.7)))
        out_labels = labels.copy()
        out_labels[silhouette > 0] = 4
        return out_image, out_labels
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "real_track_dataset")
    parser.add_argument("--count", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=261121)
    parser.add_argument("--size-mode", choices=("mixed", "small"), default="mixed",
                        help="small concentrates obstacle masks below 300 pixels")
    args = parser.parse_args()
    image_dir = args.data / "images" / "train"
    mask_dir = args.data / "masks" / "train"
    sources = sorted(image_dir.glob("train_*.jpg"))
    if not sources:
        raise RuntimeError(f"No real video training frames in {image_dir}")
    rng = np.random.default_rng(args.seed)
    preview_dir = args.data / "previews" / "small_obstacle_examples"
    if args.size_mode == "small":
        preview_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    attempts = 0
    while written < args.count and attempts < args.count * 5:
        attempts += 1
        src = sources[int(rng.integers(0, len(sources)))]
        image = cv2.imread(str(src))
        labels = cv2.imread(str(mask_dir / (src.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        generated = add_obstacle(image, labels, rng, args.size_mode)
        if generated is None:
            continue
        prefix = "smallobs" if args.size_mode == "small" else "hardobs"
        stem = f"{prefix}_{written:06d}"
        image_path, mask_path = image_dir / f"{stem}.jpg", mask_dir / f"{stem}.png"
        if image_path.exists() or mask_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing sample {stem}")
        out_image, out_labels = generated
        if not cv2.imwrite(str(image_path), out_image,
                           [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Could not write {image_path}")
        if not cv2.imwrite(str(mask_path), out_labels):
            raise OSError(f"Could not write {mask_path}")
        if args.size_mode == "small" and written < 36:
            tint = out_image.copy()
            tint[out_labels == 4] = (255, 0, 255)
            preview = cv2.addWeighted(out_image, 0.55, tint, 0.45, 0)
            cv2.putText(preview, stem, (4, 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(preview_dir / (stem + ".jpg")), preview)
        written += 1
        if written % 200 == 0:
            print(f"generated {written}/{args.count}", flush=True)
    if written != args.count:
        raise RuntimeError(f"Only generated {written}/{args.count} samples")
    print(f"Added {written} {args.size_mode}-size obstacle samples to {image_dir}")


if __name__ == "__main__":
    main()
