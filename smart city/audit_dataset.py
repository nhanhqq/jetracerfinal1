#!/usr/bin/env python3
"""Audit YOLO polygon labels and optionally render every image for review."""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml


EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLORS = [(80, 210, 80), (255, 160, 20), (20, 80, 255), (255, 40, 220)]


def read_names(dataset: Path):
    config = dataset / "data.yaml"
    if not config.is_file():
        return {}
    value = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    names = value.get("names", {})
    if isinstance(names, list):
        return {i: name for i, name in enumerate(names)}
    return {int(k): v for k, v in names.items()}


def audit_split(dataset: Path, split: str, names: dict, review: Path | None):
    image_dir, label_dir = dataset / "images" / split, dataset / "labels" / split
    images = {p.stem: p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS} if image_dir.exists() else {}
    labels = {p.stem: p for p in label_dir.rglob("*.txt")} if label_dir.exists() else {}
    result = {"images": len(images), "label_files": len(labels), "instances": Counter(),
              "errors": [], "missing_labels": sorted(set(images) - set(labels)),
              "orphan_labels": sorted(set(labels) - set(images)), "reviewed_images": 0}
    if review:
        review.mkdir(parents=True, exist_ok=True)
    html_rows = []
    for stem, image_path in sorted(images.items()):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            result["errors"].append(f"{image_path}: unreadable image")
            continue
        overlay = image.copy()
        label_path = labels.get(stem)
        objects = []
        if label_path:
            for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                fields = line.split()
                if not fields:
                    continue
                try:
                    cls = int(fields[0]); coords = np.asarray([float(x) for x in fields[1:]], dtype=np.float64)
                except ValueError:
                    result["errors"].append(f"{label_path}:{line_no}: non-numeric label")
                    continue
                if cls < 0 or (names and cls not in names):
                    result["errors"].append(f"{label_path}:{line_no}: unknown class {cls}")
                    continue
                if len(coords) < 6 or len(coords) % 2:
                    result["errors"].append(f"{label_path}:{line_no}: polygon needs >=3 coordinate pairs")
                    continue
                if not np.isfinite(coords).all() or np.any(coords < 0) or np.any(coords > 1):
                    result["errors"].append(f"{label_path}:{line_no}: coordinate outside [0,1]")
                    continue
                points = np.round(coords.reshape(-1, 2) * [image.shape[1], image.shape[0]]).astype(np.int32)
                if abs(cv2.contourArea(points)) < 2:
                    result["errors"].append(f"{label_path}:{line_no}: zero-area polygon")
                    continue
                color = COLORS[cls % len(COLORS)]
                cv2.fillPoly(overlay, [points], color)
                cv2.polylines(overlay, [points], True, (255, 255, 255), 1)
                class_name = str(names.get(cls, cls))
                cv2.putText(overlay, class_name, tuple(points[0]), cv2.FONT_HERSHEY_SIMPLEX,
                            .38, (255, 255, 255), 1, cv2.LINE_AA)
                result["instances"][class_name] += 1
                objects.append(class_name)
        result["reviewed_images"] += 1
        if review:
            rendered = cv2.addWeighted(image, .55, overlay, .45, 0)
            target = review / f"{stem}.jpg"
            cv2.imwrite(str(rendered_path := target), rendered, [cv2.IMWRITE_JPEG_QUALITY, 90])
            html_rows.append(f'<tr><td>{stem}</td><td>{", ".join(objects) or "background"}</td><td><img loading="lazy" src="{rendered_path.name}"></td></tr>')
    if review:
        (review / "index.html").write_text(
            "<!doctype html><meta charset='utf-8'><title>Dataset review</title>"
            "<style>body{font:14px sans-serif}table{border-collapse:collapse}td{padding:8px;border:1px solid #ccc}img{max-width:480px}</style>"
            f"<h1>{split}: {result['reviewed_images']} images</h1><table><tr><th>file</th><th>labels</th><th>overlay</th></tr>"
            + "".join(html_rows) + "</table>\n", encoding="utf-8")
    result["instances"] = dict(result["instances"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--review-dir", type=Path,
                        help="write one polygon-overlay image per input image")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    names = read_names(dataset)
    report = {"dataset": str(dataset), "classes": names, "splits": {}, "errors": []}
    for split in ("train", "val", "test"):
        if not (dataset / "images" / split).exists() and not (dataset / "labels" / split).exists():
            continue
        review = args.review_dir.resolve() / split if args.review_dir else None
        report["splits"][split] = audit_split(dataset, split, names, review)
        current = report["splits"][split]
        report["errors"].extend(current["errors"])
        report["errors"].extend(f"{split}: missing label for {name}" for name in current["missing_labels"])
        report["errors"].extend(f"{split}: label has no image {name}" for name in current["orphan_labels"])
    if "train" in report["splits"] and "val" in report["splits"]:
        train = set((dataset / "images" / "train").glob("*"))
        val = set((dataset / "images" / "val").glob("*"))
        overlap = sorted(p.name for p in train & val)
        report["split_filename_overlap"] = overlap
        if overlap:
            report["errors"].append("train/val filename overlap: " + ", ".join(overlap))
    out = args.review_dir.resolve() / "audit_report.json" if args.review_dir else dataset / "audit_report.json"
    if args.review_dir:
        args.review_dir.resolve().mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"report": str(out), "splits": report["splits"],
                      "errors": len(report["errors"])}, indent=2, ensure_ascii=False))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
