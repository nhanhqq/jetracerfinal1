#!/usr/bin/env python3
"""Prepare the reviewed six-class Roboflow/Kaggle set for YOLO26n training."""
from collections import Counter
import argparse
import json
import os
from pathlib import Path
import re
import shutil

import yaml


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "kaggle_vietnam_signs" / "train"
NAMES = ["green-light", "left-turn-sign", "prohibition-sign", "red-light",
         "right-turn-sign", "straight-ahead-sign"]
SOURCE_URL = "https://www.kaggle.com/datasets/daf2pro/jetracer-smartcity"
LICENSE_URL = "https://universe.roboflow.com/daf2-zsuej/vietnam-traffic-signs-and-signal"


def timestamp(path: Path):
    match = re.match(r"img_(\d+)_", path.stem)
    return int(match.group(1)) if match else None


def make_groups(paths, max_gap_ms):
    ordered = sorted(paths, key=lambda p: (timestamp(p) is None, timestamp(p) or 0, p.name))
    groups, current, previous = [], [], None
    for path in ordered:
        stamp = timestamp(path)
        if current and (stamp is None or previous is None or stamp - previous > max_gap_ms):
            groups.append(current)
            current = []
        current.append(path)
        previous = stamp
    if current:
        groups.append(current)
    return groups


def parse_label(path: Path, clip_tolerance: float):
    rows, clipped = [], 0
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_no}: expected class_id cx cy width height")
        class_id = int(fields[0])
        cx, cy, width, height = map(float, fields[1:])
        if class_id not in range(len(NAMES)):
            raise ValueError(f"{path}:{line_no}: class id {class_id} is not in the six-class map")
        if not all(0 <= value <= 1 for value in (cx, cy, width, height)) or width <= 0 or height <= 0:
            raise ValueError(f"{path}:{line_no}: invalid normalized box values")
        x1, x2 = cx - width / 2, cx + width / 2
        y1, y2 = cy - height / 2, cy + height / 2
        overflow = max(0.0, -x1, x2 - 1.0, -y1, y2 - 1.0)
        if overflow > clip_tolerance:
            raise ValueError(f"{path}:{line_no}: box extends {overflow:.8f} outside the image")
        if overflow:
            x1, x2 = max(0.0, x1), min(1.0, x2)
            y1, y2 = max(0.0, y1), min(1.0, y2)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            width, height = x2 - x1, y2 - y1
            clipped += 1
        rows.append(f"{class_id} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}")
    return rows, clipped


def prepare(source: Path, output: Path, val_fraction: float = 0.20,
            max_gap_ms: int = 3000, clip_tolerance: float = 0.00002,
            force: bool = False):
    if output.exists():
        if not force:
            raise FileExistsError(f"Output already exists: {output}; pass --force to rebuild it")
        shutil.rmtree(output)
    image_dir, label_dir = source / "images", source / "labels"
    images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise FileNotFoundError(f"No source images under {image_dir}")
    labels = {p.stem: p for p in label_dir.glob("*.txt")}
    missing = [p.name for p in images if p.stem not in labels]
    orphaned = sorted(set(labels) - {p.stem for p in images})
    if missing or orphaned:
        raise ValueError(f"Source image/label mismatch: missing={len(missing)}, orphaned={len(orphaned)}")

    groups = make_groups(images, max_gap_ms)
    if len(groups) < 2:
        raise ValueError("Need at least two capture groups to make train/validation")
    # Spread validation groups over the full capture timeline while keeping every
    # contiguous sequence wholly in one split.
    group_stride = max(2, round(1.0 / val_fraction))
    selected = {i for i in range(len(groups)) if i % group_stride == group_stride - 1}
    if not selected:
        selected = {len(groups) - 1}
    split_for = {path: ("val" if group_id in selected else "train")
                 for group_id, group in enumerate(groups) for path in group}
    if not any(split == "train" for split in split_for.values()) or not any(split == "val" for split in split_for.values()):
        raise ValueError("Temporal split did not produce both train and validation images")

    instances = {"train": Counter(), "val": Counter()}
    image_counts = Counter()
    empty_counts = Counter()
    clipped_boxes = 0
    try:
        for image in images:
            split = split_for[image]
            dst_image = output / split / "images" / image.name
            dst_label = output / split / "labels" / f"{image.stem}.txt"
            dst_image.parent.mkdir(parents=True, exist_ok=True)
            dst_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, dst_image)
            rows, clipped = parse_label(labels[image.stem], clip_tolerance)
            clipped_boxes += clipped
            dst_label.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
            image_counts[split] += 1
            empty_counts[split] += not rows
            instances[split].update(int(row.split()[0]) for row in rows)

        config = {"path": os.path.relpath(output.resolve(), Path.cwd()), "train": "train/images", "val": "val/images",
                  "names": {i: name for i, name in enumerate(NAMES)}}
        (output / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
        summary = {
            "source": SOURCE_URL,
            "license": "CC BY 4.0",
            "license_source": LICENSE_URL,
            "images": len(images), "capture_groups": len(groups),
            "group_gap_ms": max_gap_ms, "validation_target_fraction": val_fraction,
            "actual_validation_fraction": image_counts["val"] / len(images),
            "images_per_split": dict(image_counts), "empty_images_per_split": dict(empty_counts),
            "instances_per_split": {split: {NAMES[i]: count for i, count in sorted(counter.items())}
                                    for split, counter in instances.items()},
            "edge_boxes_clipped_for_rounding": clipped_boxes,
            "classes": NAMES,
        }
        (output / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        (output / "ATTRIBUTION.txt").write_text(
            "Dataset: Vietnam Traffic Signs and Signal (daf2-zsuej)\n"
            "Source mirror: https://www.kaggle.com/datasets/daf2pro/jetracer-smartcity\n"
            "Original project: https://universe.roboflow.com/daf2-zsuej/vietnam-traffic-signs-and-signal\n"
            "License stated by the source archive: CC BY 4.0\n",
            encoding="utf-8")
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "see_signs")
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--group-gap-ms", type=int, default=3000,
                        help="maximum inter-frame gap that keeps captures in one sequence group")
    parser.add_argument("--force", action="store_true", help="replace the existing prepared dataset")
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between 0 and 1")
    summary = prepare(args.source.resolve(), args.output.resolve(), args.validation_fraction,
                      args.group_gap_ms, force=args.force)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
