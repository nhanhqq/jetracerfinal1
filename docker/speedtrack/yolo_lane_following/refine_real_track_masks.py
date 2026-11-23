#!/usr/bin/env python3
"""Refine video pseudo-masks with local color evidence near semantic boundaries.

This deliberately conservative pass never invents a track region from color
alone: it only relabels existing road pixels close to model-supported red or
white regions. The source dataset is read-only and all refined masks are saved
to a separate dataset tree.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
from pathlib import Path

import cv2
import numpy as np


FRAME_RE = re.compile(r"^(train|val)_(\d{6})\.png$")


def refine_mask(image: np.ndarray, labels: np.ndarray, red_radius: int,
                white_radius: int, red_hue_min: int, red_sat_min: int,
                white_sat_max: int, white_value_min: int) -> tuple[np.ndarray, int, int]:
    """Relabel likely red/white road spill while retaining conservative priors."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    road = labels == 1
    red = labels == 3
    divider = labels == 2
    refined = labels.copy()

    def support(mask: np.ndarray, radius: int) -> np.ndarray:
        if radius <= 0 or not np.any(mask):
            return mask
        size = 2 * radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        return cv2.dilate(mask.astype(np.uint8), kernel) > 0

    red_near = support(red, red_radius)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    # Red pigment appears magenta under the overhead LEDs, so include the
    # upper hue tail as well as ordinary low-hue reds. Model class 3 provides
    # the spatial anchor; color alone cannot turn background into forbidden.
    red_color = (((hue <= 10) | (hue >= red_hue_min)) &
                 (saturation >= red_sat_min) & (value >= 28))
    add_red = road & red_near & red_color
    refined[add_red] = 3

    # Keep white corrections local to the already detected divider. This
    # captures its softened/reflective edge without mistaking pale background
    # or floor pixels elsewhere for the no-cross line.
    white_near = support(divider, white_radius)
    white_color = ((saturation <= white_sat_max) & (value >= white_value_min))
    add_white = (refined == 1) & white_near & white_color
    refined[add_white] = 2
    return refined, int(np.count_nonzero(add_red)), int(np.count_nonzero(add_white))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--red-radius", type=int, default=18)
    parser.add_argument("--white-radius", type=int, default=9)
    parser.add_argument("--red-hue-min", type=int, default=158)
    parser.add_argument("--red-sat-min", type=int, default=72)
    parser.add_argument("--white-sat-max", type=int, default=55)
    parser.add_argument("--white-value-min", type=int, default=150)
    args = parser.parse_args()
    source = args.data.resolve()
    output = args.output.resolve()
    if source == output or source in output.parents:
        raise SystemExit("output must be separate from the source dataset")
    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        for kind in ("images", "masks"):
            (output / kind / split).mkdir(parents=True, exist_ok=True)

    rows = []
    total_red = total_white = frame_count = 0
    for split in ("train", "val"):
        source_images = source / "images" / split
        source_masks = source / "masks" / split
        target_images = output / "images" / split
        target_masks = output / "masks" / split
        for image_path in sorted(source_images.iterdir()):
            if not image_path.is_file():
                continue
            image_target = target_images / image_path.name
            if not image_target.exists():
                os.link(image_path, image_target)
        for mask_path in sorted(source_masks.iterdir()):
            if not mask_path.is_file():
                continue
            match = FRAME_RE.match(mask_path.name)
            mask_target = target_masks / mask_path.name
            if not match:
                if not mask_target.exists():
                    os.link(mask_path, mask_target)
                continue
            image_path = source_images / (mask_path.stem + ".jpg")
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            labels = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if image is None or labels is None:
                raise RuntimeError("missing image or mask for %s" % mask_path)
            labels, red_count, white_count = refine_mask(
                image, labels, args.red_radius, args.white_radius,
                args.red_hue_min, args.red_sat_min,
                args.white_sat_max, args.white_value_min)
            if not cv2.imwrite(str(mask_target), labels):
                raise RuntimeError("could not write %s" % mask_target)
            frame_count += 1
            total_red += red_count
            total_white += white_count
            rows.append({"split": split, "frame": match.group(2),
                         "road_to_forbidden": red_count,
                         "road_to_divider": white_count})
    if not (source / "data.yaml").exists():
        raise SystemExit("missing data.yaml: %s" % (source / "data.yaml"))
    names = "  0: background\n  1: road\n  2: divider\n  3: forbidden\n  4: obstacle\n"
    (output / "data.yaml").write_text(
        "path: %s\ntrain: images/train\nval: images/val\nmasks_dir: masks\nnames:\n" % output + names,
        encoding="utf-8")
    with (output / "color_refinement.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["split", "frame", "road_to_forbidden",
                                "road_to_divider"])
        writer.writeheader()
        writer.writerows(rows)
    print("frames=%d road_to_forbidden=%d road_to_divider=%d output=%s" %
          (frame_count, total_red, total_white, output))


if __name__ == "__main__":
    main()
