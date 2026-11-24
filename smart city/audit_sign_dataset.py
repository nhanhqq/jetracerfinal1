#!/usr/bin/env python3
"""Validate reviewed YOLO detection labels for the tabletop sign dataset."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
import yaml


EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BOUND_EPSILON = 1e-6  # accounts for six-decimal YOLO label quantization at image edges


def class_names(value):
    names = value.get("names", {})
    if isinstance(names, list):
        return {i: str(name) for i, name in enumerate(names)}
    return {int(key): str(name) for key, name in names.items()}


def resolve_split(dataset: Path, root: Path, configured: str) -> Path:
    path = Path(configured)
    return path if path.is_absolute() else root / path


def timestamp(path: Path):
    match = re.match(r"img_(\d+)_?", path.stem)
    return int(match.group(1)) if match else None


def sequence_groups(paths):
    ordered = sorted(paths, key=lambda p: (timestamp(p) is None, timestamp(p) or 0, p.name))
    groups, current, previous = [], [], None
    for path in ordered:
        stamp = timestamp(path)
        if current and (stamp is None or previous is None or stamp - previous > 3000):
            groups.append(current)
            current = []
        current.append(path)
        previous = stamp
    if current:
        groups.append(current)
    return groups


def audit(dataset: Path, review_dir: Path | None = None):
    config_path = dataset / "data.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing dataset config: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    names = class_names(config)
    if not names:
        raise ValueError("data.yaml must define at least one class in names")
    root_value = Path(config.get("path", dataset))
    root = root_value if root_value.is_absolute() else (config_path.parent / root_value).resolve()

    report = {"dataset": str(dataset), "classes": names, "splits": {}, "errors": [],
              "sequence_group_leakage": []}
    split_images = {}
    digest_split = {}
    for split in ("train", "val"):
        if split not in config:
            report["errors"].append(f"data.yaml is missing {split!r}")
            continue
        image_dir = resolve_split(dataset, root, config[split])
        # Standard YOLO layout maps <split>/images to <split>/labels.
        label_dir = image_dir.parent / "labels"
        images = {p.stem: p for p in image_dir.rglob("*")
                  if p.is_file() and p.suffix.lower() in EXTENSIONS} if image_dir.exists() else {}
        labels = {p.stem: p for p in label_dir.rglob("*.txt")} if label_dir.exists() else {}
        result = {"image_dir": str(image_dir), "label_dir": str(label_dir),
                  "images": len(images), "label_files": len(labels),
                  "instances": Counter(), "empty_images": 0, "errors": [],
                  "reviewed_images": 0,
                  "missing_labels": sorted(set(images) - set(labels)),
                  "orphan_labels": sorted(set(labels) - set(images))}
        split_review = review_dir / split if review_dir else None
        if split_review:
            split_review.mkdir(parents=True, exist_ok=True)
        gallery_rows = []
        contact_thumbnails = []
        if not images:
            result["errors"].append(f"{split}: no images found in {image_dir}")
        result["errors"].extend(f"{split}: missing label for {name}" for name in result["missing_labels"])
        result["errors"].extend(f"{split}: label has no image {name}" for name in result["orphan_labels"])

        for stem, image_path in sorted(images.items()):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                result["errors"].append(f"{split}: unreadable image {image_path}")
                continue
            overlay = image.copy() if split_review else None
            object_names = []
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest in digest_split and digest_split[digest] != split:
                report["errors"].append(
                    f"identical image content appears in both splits: {digest_split[digest]} and {split} ({image_path.name})")
            digest_split[digest] = split
            if stem not in labels:
                continue
            rows = [line.split() for line in labels[stem].read_text(encoding="utf-8").splitlines()
                    if line.strip()]
            if not rows:
                result["empty_images"] += 1
            for line_no, fields in enumerate(rows, 1):
                location = f"{labels[stem]}:{line_no}"
                if len(fields) != 5:
                    result["errors"].append(f"{location}: expected class_id cx cy width height")
                    continue
                try:
                    class_id = int(fields[0])
                    cx, cy, width, height = map(float, fields[1:])
                except ValueError:
                    result["errors"].append(f"{location}: non-numeric YOLO box")
                    continue
                coords = (cx, cy, width, height)
                if class_id not in names:
                    result["errors"].append(f"{location}: unknown class id {class_id}")
                    continue
                if (not all(math.isfinite(v) for v in coords) or
                        not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1) or
                        cx - width / 2 < -BOUND_EPSILON or cx + width / 2 > 1 + BOUND_EPSILON or
                        cy - height / 2 < -BOUND_EPSILON or cy + height / 2 > 1 + BOUND_EPSILON):
                    result["errors"].append(f"{location}: bbox is non-finite, zero-sized, or outside image bounds")
                    continue
                result["instances"][names[class_id]] += 1
                object_names.append(names[class_id])
                if overlay is not None:
                    h, w = image.shape[:2]
                    x1 = int(round((cx - width / 2) * w))
                    y1 = int(round((cy - height / 2) * h))
                    x2 = int(round((cx + width / 2) * w))
                    y2 = int(round((cy + height / 2) * h))
                    color = ((40, 220, 40), (255, 170, 20), (30, 80, 255),
                             (255, 40, 220), (20, 220, 255), (220, 80, 30))[class_id % 6]
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(overlay, names[class_id], (x1, max(14, y1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
            if split_review:
                rendered = cv2.addWeighted(image, .72, overlay, .28, 0)
                target = split_review / image_path.name
                if not cv2.imwrite(str(target), rendered,
                                   [cv2.IMWRITE_JPEG_QUALITY, 88]):
                    result["errors"].append(f"{split}: failed to render review image {target}")
                result["reviewed_images"] += 1
                gallery_rows.append(
                    f"<tr><td>{image_path.name}</td><td>{', '.join(object_names) or 'background'}</td>"
                    f"<td><a href='{target.name}'><img loading='lazy' src='{target.name}'></a></td></tr>")
                thumb = cv2.resize(rendered, (320, 180), interpolation=cv2.INTER_AREA)
                cv2.putText(thumb, image_path.name[:42], (4, 174),
                            cv2.FONT_HERSHEY_SIMPLEX, .30, (255, 255, 255), 1, cv2.LINE_AA)
                contact_thumbnails.append(thumb)

        result["instances"] = dict(result["instances"])
        if split_review:
            (split_review / "index.html").write_text(
                "<!doctype html><meta charset='utf-8'><title>SEE label review</title>"
                "<style>body{font:14px sans-serif}table{border-collapse:collapse}"
                "td,th{padding:7px;border:1px solid #bbb}img{max-width:480px}</style>"
                f"<h1>{split}: {result['reviewed_images']} label overlays</h1><table>"
                "<tr><th>Image</th><th>Classes</th><th>Overlay</th></tr>"
                + "".join(gallery_rows) + "</table>\n", encoding="utf-8")
            sheets = split_review / "contact_sheets"
            sheets.mkdir(exist_ok=True)
            for index in range(0, len(contact_thumbnails), 16):
                batch = contact_thumbnails[index:index + 16]
                canvas = np.full((4 * 180, 4 * 320, 3), 245, dtype=np.uint8)
                for offset, thumb in enumerate(batch):
                    row, col = divmod(offset, 4)
                    canvas[row*180:(row+1)*180, col*320:(col+1)*320] = thumb
                cv2.imwrite(str(sheets / f"{split}_{index // 16 + 1:03}.jpg"), canvas)
        split_images[split] = list(images.values())
        report["errors"].extend(result["errors"])
        report["splits"][split] = result

    if "train" in split_images and "val" in split_images:
        assignments = {p: split for split, paths in split_images.items() for p in paths}
        for index, group in enumerate(sequence_groups(list(assignments))):
            partitions = sorted({assignments[p] for p in group})
            if len(partitions) > 1:
                names_in_group = [p.name for p in group]
                report["sequence_group_leakage"].append({"group": index, "splits": partitions,
                                                         "images": names_in_group})
        for leak in report["sequence_group_leakage"]:
            report["errors"].append(
                f"nearby capture sequence {leak['group']} is split across: {', '.join(leak['splits'])}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parent / "data" / "see_signs")
    parser.add_argument("--review-dir", type=Path,
                        help="render one annotated image per sample into a browsable gallery")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    try:
        review_dir = args.review_dir.resolve() if args.review_dir else None
        report = audit(dataset, review_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    report_path = dataset / "audit_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {"report": str(report_path), "splits": report["splits"],
               "sequence_group_leakage": len(report["sequence_group_leakage"]),
               "errors": len(report["errors"])}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
