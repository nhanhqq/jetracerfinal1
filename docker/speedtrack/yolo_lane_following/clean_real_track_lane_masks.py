#!/usr/bin/env python3
"""Create an isolated geometry-cleaned copy of frame-level track pseudo-labels.

Only road components connected to the bottom-center camera ROI are retained.
Divider labels are kept near that drivable component, and forbidden pixels use
the broader road neighborhood already used by the dataset bootstrapper. This
does not create ground truth; the source dataset is never modified.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
FRAME_RE = re.compile(r"^(train|val)_(\d{6})\.png$")


def clean_lane_mask(labels: np.ndarray, divider_radius: float = 8.0,
                    forbidden_radius: float = 20.0
                    ) -> tuple[np.ndarray, dict[str, int]]:
    """Remove disconnected road ghosts and distant boundary-class spill."""
    if labels.ndim != 2:
        raise ValueError("semantic labels must be a 2-D array")
    if np.any(labels > 4):
        raise ValueError("semantic labels must use class IDs 0 through 4")
    height, width = labels.shape
    source_road = labels == 1
    component_count, components, stats, _ = cv2.connectedComponentsWithStats(
        source_road.astype(np.uint8), 8)

    x0, x1 = int(0.10 * width), max(int(0.90 * width), int(0.10 * width) + 1)
    bottom = components[max(0, height - 3):, x0:x1]
    keep_ids = {int(item) for item in np.unique(bottom) if item > 0}
    fallback = 0
    if not keep_ids and component_count > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep_ids = {int(np.argmax(areas)) + 1}
        fallback = 1

    kept_road = np.isin(components, list(keep_ids)) if keep_ids else np.zeros_like(
        source_road)
    cleaned = labels.copy()
    road_removed = int(np.count_nonzero(source_road & ~kept_road))
    cleaned[source_road] = 0
    cleaned[kept_road] = 1

    if np.any(kept_road):
        distance = cv2.distanceTransform(
            (~kept_road).astype(np.uint8), cv2.DIST_L2, 3)
        divider_far = (cleaned == 2) & (distance > float(divider_radius))
        forbidden_far = (cleaned == 3) & (distance > float(forbidden_radius))
        divider_removed = int(np.count_nonzero(divider_far))
        forbidden_removed = int(np.count_nonzero(forbidden_far))
        cleaned[divider_far | forbidden_far] = 0
    else:
        divider_removed = 0
        forbidden_removed = 0

    return cleaned, {
        "road_pixels_removed": road_removed,
        "divider_pixels_removed": divider_removed,
        "forbidden_pixels_removed": forbidden_removed,
        "road_anchor_fallback": fallback,
        "road_pixels_kept": int(np.count_nonzero(kept_road)),
    }


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError("output file already exists: " + str(target))
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def build_dataset(source: Path, output: Path, divider_radius: float,
                  forbidden_radius: float) -> tuple[int, list[dict[str, object]]]:
    source = source.resolve()
    output = output.resolve()
    if source == output or source in output.parents:
        raise ValueError("output must be separate from and outside the source dataset")
    if output.exists():
        raise FileExistsError("refusing to overwrite existing output: " + str(output))

    rows: list[dict[str, object]] = []
    frame_count = 0
    for split in ("train", "val"):
        image_dir = source / "images" / split
        mask_dir = source / "masks" / split
        for image in sorted(image_dir.glob("*")):
            if image.is_file():
                link_or_copy(image, output / "images" / split / image.name)
        for mask_path in sorted(mask_dir.glob("*.png")):
            target = output / "masks" / split / mask_path.name
            match = FRAME_RE.match(mask_path.name)
            if not match:
                link_or_copy(mask_path, target)
                continue
            labels = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if labels is None:
                raise RuntimeError("cannot read mask: " + str(mask_path))
            cleaned, metrics = clean_lane_mask(
                labels, divider_radius=divider_radius,
                forbidden_radius=forbidden_radius)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(target), cleaned):
                raise OSError("cannot write mask: " + str(target))
            rows.append({"split": split, "frame": int(match.group(2)), **metrics})
            frame_count += 1

    source_yaml = source / "data.yaml"
    if not source_yaml.exists():
        raise FileNotFoundError("missing data.yaml: " + str(source_yaml))
    shutil.copy2(source_yaml, output / "data.yaml")
    text = (output / "data.yaml").read_text(encoding="utf-8")
    text = re.sub(r"(?m)^path:.*$", "path: %s" % output, text, count=1)
    (output / "data.yaml").write_text(text, encoding="utf-8")
    audit = output / "audit" / "geometry_cleaning.csv"
    audit.parent.mkdir(parents=True, exist_ok=True)
    fields = ["split", "frame", "road_pixels_removed", "divider_pixels_removed",
              "forbidden_pixels_removed", "road_anchor_fallback", "road_pixels_kept"]
    with audit.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return frame_count, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "real_track_dataset_corrected")
    parser.add_argument("--output", type=Path, required=True,
                        help="new output directory; must not already exist")
    parser.add_argument("--divider-radius", type=float, default=8.0)
    parser.add_argument("--forbidden-radius", type=float, default=20.0)
    args = parser.parse_args()
    count, rows = build_dataset(args.data, args.output,
                                args.divider_radius, args.forbidden_radius)
    totals = {key: sum(int(row[key]) for row in rows) for key in (
        "road_pixels_removed", "divider_pixels_removed",
        "forbidden_pixels_removed", "road_pixels_kept")}
    fallbacks = sum(int(row["road_anchor_fallback"]) for row in rows)
    print("frames=%d road_anchor_fallback=%d totals=%s output=%s" %
          (count, fallbacks, totals, args.output.resolve()))


if __name__ == "__main__":
    main()
