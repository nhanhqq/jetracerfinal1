#!/usr/bin/env python3
"""Composite real segmented obstacle cutouts onto the new black-road track.

Only the existing semantic_dataset train split is used as a cutout source;
validation objects remain held out. Source masks supply exact obstacle shapes,
while randomized scale, orientation, color, opacity, and soft shadows vary the
appearance on the real-track training backgrounds.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent


def load_cutouts(source: Path, min_area: int) -> list[tuple[np.ndarray, np.ndarray]]:
    cutouts = []
    for image_path in sorted((source / "images" / "train").glob("*.jpg")):
        mask_path = source / "masks" / "train" / (image_path.stem + ".png")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        labels = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or labels is None:
            continue
        binary = (labels == 4).astype(np.uint8)
        count, components, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        for component in range(1, count):
            if stats[component, cv2.CC_STAT_AREA] < min_area:
                continue
            x, y, w, h, _area = stats[component]
            pad = 2
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(image.shape[1], x + w + pad), min(image.shape[0], y + h + pad)
            crop = image[y1:y2, x1:x2].copy()
            alpha = (components[y1:y2, x1:x2] == component).astype(np.uint8) * 255
            if crop.size and np.count_nonzero(alpha) >= min_area:
                cutouts.append((crop, alpha))
    if not cutouts:
        raise RuntimeError("No class-4 training cutouts found in " + str(source))
    return cutouts


def transform_cutout(image: np.ndarray, alpha: np.ndarray,
                     rng: np.random.Generator,
                     max_side: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = alpha.shape
    longest = max(h, w)
    desired = int(rng.integers(10, max_side + 1))
    scale = desired / float(max(1, longest))
    nw, nh = max(4, int(round(w * scale))), max(4, int(round(h * scale)))
    image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_NEAREST)
    angle = float(rng.uniform(-50, 50))
    matrix = cv2.getRotationMatrix2D((nw / 2.0, nh / 2.0), angle, 1.0)
    diagonal = int(np.ceil(np.hypot(nw, nh)))
    matrix[0, 2] += diagonal / 2.0 - nw / 2.0
    matrix[1, 2] += diagonal / 2.0 - nh / 2.0
    size = (diagonal, diagonal)
    image = cv2.warpAffine(image, matrix, size, flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    alpha = cv2.warpAffine(alpha, matrix, size, flags=cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if rng.random() < 0.5:
        image, alpha = cv2.flip(image, 1), cv2.flip(alpha, 1)

    # Lighting/opacity augments preserve real cube texture while including
    # subdued objects that approach the value of the black road.
    contrast = float(rng.uniform(0.62, 1.20))
    brightness = float(rng.uniform(-28, 20))
    image = np.clip(image.astype(np.float32) * contrast + brightness, 0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[:, :, None]
        saturation = float(rng.uniform(0.15, 0.65))
        image = np.clip(gray * (1.0 - saturation) + image * saturation,
                        0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        image = cv2.GaussianBlur(image, (3, 3), float(rng.uniform(0.2, 0.8)))
    return image, alpha


def place_cutout(base: np.ndarray, labels: np.ndarray,
                 cutouts: list[tuple[np.ndarray, np.ndarray]],
                 rng: np.random.Generator,
                 max_side: int) -> tuple[np.ndarray, np.ndarray] | None:
    h, w = labels.shape
    road_candidates = np.argwhere((labels == 1) &
                                  (np.indices(labels.shape)[0] > int(0.54 * h)) &
                                  (np.indices(labels.shape)[0] < int(0.90 * h)))
    if len(road_candidates) < 100:
        return None
    for _ in range(60):
        src_image, src_alpha = cutouts[int(rng.integers(0, len(cutouts)))]
        obj, alpha = transform_cutout(src_image, src_alpha, rng, max_side)
        oh, ow = alpha.shape
        if oh >= h or ow >= w or not np.any(alpha):
            continue
        cy, cx = road_candidates[int(rng.integers(0, len(road_candidates)))]
        y1, x1 = int(cy - oh // 2), int(cx - ow // 2)
        y1, x1 = max(0, min(h - oh, y1)), max(0, min(w - ow, x1))
        y2, x2 = y1 + oh, x1 + ow
        object_pixels = alpha > 0
        area = int(np.count_nonzero(object_pixels))
        target_region = labels[y1:y2, x1:x2]
        if area < 40 or np.count_nonzero(object_pixels & (target_region == 1)) < area * 0.96:
            continue

        out = base.copy()
        out_mask = labels.copy()
        roi = out[y1:y2, x1:x2].astype(np.float32)
        # A cast shadow offsets with the transformed silhouette and is blurred
        # separately; shadow pixels stay road in the semantic mask.
        shadow = cv2.warpAffine(alpha,
                                np.float32([[1, 0, 2], [0, 1, 2]]),
                                (ow, oh), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        shadow = cv2.GaussianBlur(shadow, (9, 9), 0).astype(np.float32) / 255.0
        shadow_strength = float(rng.uniform(0.10, 0.28))
        roi *= (1.0 - shadow[:, :, None] * shadow_strength)

        alpha_soft = cv2.GaussianBlur(alpha, (3, 3), 0.5).astype(np.float32) / 255.0
        opacity = float(rng.uniform(0.68, 1.0))
        blend = (alpha_soft * opacity)[:, :, None]
        roi = roi * (1.0 - blend) + obj.astype(np.float32) * blend
        out[y1:y2, x1:x2] = np.clip(roi, 0, 255).astype(np.uint8)
        out_mask[y1:y2, x1:x2][object_pixels] = 4
        return out, out_mask
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "real_track_dataset")
    parser.add_argument("--source", type=Path, default=ROOT / "semantic_dataset")
    parser.add_argument("--count", type=int, default=1200)
    parser.add_argument("--offset", type=int, default=0,
                        help="starting ID for adding a second non-overwriting batch")
    parser.add_argument("--min-source-area", type=int, default=60)
    parser.add_argument("--max-side", type=int, default=34)
    parser.add_argument("--seed", type=int, default=261122)
    args = parser.parse_args()
    image_dir = args.data / "images" / "train"
    mask_dir = args.data / "masks" / "train"
    sources = sorted(image_dir.glob("train_[0-9][0-9][0-9][0-9][0-9][0-9].jpg"))
    if not sources:
        raise RuntimeError("No real track train frames found in " + str(image_dir))
    cutouts = load_cutouts(args.source, args.min_source_area)
    rng = np.random.default_rng(args.seed)
    written = 0
    attempts = 0
    preview_dir = args.data / "previews" / "real_cutout_examples"
    preview_dir.mkdir(parents=True, exist_ok=True)
    while written < args.count and attempts < args.count * 8:
        attempts += 1
        source = sources[int(rng.integers(0, len(sources)))]
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        labels = cv2.imread(str(mask_dir / (source.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        generated = place_cutout(image, labels, cutouts, rng, args.max_side)
        if generated is None:
            continue
        sample_id = args.offset + written
        stem = "realcut_%06d" % sample_id
        image_path = image_dir / (stem + ".jpg")
        mask_path = mask_dir / (stem + ".png")
        if image_path.exists() or mask_path.exists():
            raise FileExistsError("Refusing to overwrite " + stem)
        out_image, out_mask = generated
        if not cv2.imwrite(str(image_path), out_image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError("Could not save " + str(image_path))
        if not cv2.imwrite(str(mask_path), out_mask):
            raise OSError("Could not save " + str(mask_path))
        if written < 36:
            overlay = out_image.copy()
            overlay[out_mask == 4] = (255, 0, 255)
            preview = cv2.addWeighted(out_image, 0.55, overlay, 0.45, 0)
            cv2.putText(preview, stem, (4, 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(preview_dir / (stem + ".jpg")), preview)
        written += 1
        if written % 200 == 0:
            print("generated %d/%d from %d real cutouts" %
                  (written, args.count, len(cutouts)), flush=True)
    if written != args.count:
        raise RuntimeError("Only generated %d/%d samples" % (written, args.count))
    print("Added %d real-obstacle composites; source cutouts=%d" %
          (written, len(cutouts)))


if __name__ == "__main__":
    main()
