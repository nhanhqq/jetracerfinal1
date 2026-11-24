#!/usr/bin/env python3
"""Audit the paired image/dense-mask lane dataset without changing its source."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "jetracer_official" / "yolo_lane_following" / "semantic_dataset"
NAMES = {0: "background", 1: "road", 2: "divider", 3: "forbidden", 4: "obstacle"}
COLORS = np.array([[0, 0, 0], [40, 190, 40], [255, 150, 20],
                   [220, 40, 220], [30, 30, 255]], dtype=np.uint8)


def audit(source: Path, review_dir: Path | None = None) -> dict:
    report = {"source": str(source), "class_names": NAMES, "splits": {}, "errors": []}
    for split in ("train", "val"):
        images = {p.stem: p for p in (source / "images" / split).glob("*")
                  if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
        masks = {p.stem: p for p in (source / "masks" / split).glob("*.png") if p.is_file()}
        missing = sorted(images.keys() - masks.keys())
        orphan = sorted(masks.keys() - images.keys())
        current = {"images": len(images), "masks": len(masks), "paired": 0,
                   "missing_masks": missing, "orphan_masks": orphan,
                   "mask_pixels_by_class": Counter(), "invalid_masks": [],
                   "dimension_mismatch": [], "reviewed_images": 0}
        if not images:
            report["errors"].append(f"{split}: no images found")
        report["errors"].extend(f"{split}: missing mask for {name}" for name in missing)
        report["errors"].extend(f"{split}: mask has no image {name}" for name in orphan)
        output = review_dir / split if review_dir else None
        if output:
            output.mkdir(parents=True, exist_ok=True)
            sheet_dir = output / "contact_sheets"
            sheet_dir.mkdir(exist_ok=True)
        rows = []
        thumbs = []
        for stem, image_path in sorted(images.items()):
            if stem not in masks:
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(masks[stem]), cv2.IMREAD_UNCHANGED)
            if image is None or mask is None:
                current["invalid_masks"].append(stem + ": unreadable image/mask")
                continue
            current["paired"] += 1
            if mask.ndim != 2:
                current["invalid_masks"].append(stem + ": expected single-channel class-id PNG")
                continue
            if mask.shape != image.shape[:2]:
                current["dimension_mismatch"].append(stem)
                report["errors"].append(f"{split}: image/mask dimensions differ for {stem}")
                continue
            ids, counts = np.unique(mask, return_counts=True)
            unknown = [int(v) for v in ids if int(v) not in NAMES]
            if unknown:
                current["invalid_masks"].append(f"{stem}: unknown class ids {unknown}")
                report["errors"].append(f"{split}: unknown mask class ids {unknown} in {stem}")
                continue
            for class_id, count in zip(ids, counts):
                current["mask_pixels_by_class"][NAMES[int(class_id)]] += int(count)
            if output:
                color = COLORS[mask]
                overlay = cv2.addWeighted(image, .58, color, .42, 0)
                target = output / f"{stem}.jpg"
                cv2.imwrite(str(target), overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])
                thumb = cv2.resize(overlay, (240, 180))
                cv2.putText(thumb, stem[:34], (4, 174), cv2.FONT_HERSHEY_SIMPLEX,
                            .32, (255, 255, 255), 1, cv2.LINE_AA)
                thumbs.append(thumb)
                rows.append(f"<tr><td>{stem}</td><td><a href='{target.name}'><img loading='lazy' src='{target.name}'></a></td></tr>")
                current["reviewed_images"] += 1
        current["mask_pixels_by_class"] = dict(current["mask_pixels_by_class"])
        current["invalid_masks_count"] = len(current["invalid_masks"])
        if output:
            (output / "index.html").write_text(
                "<!doctype html><meta charset='utf-8'><title>Lane mask review</title>"
                "<style>body{font:14px sans-serif}table{border-collapse:collapse}"
                "td,th{padding:6px;border:1px solid #bbb}img{width:480px}</style>"
                f"<h1>{split}: {current['reviewed_images']} image/mask overlays</h1>"
                "<p>Overlay colors: green road, orange divider, magenta forbidden, red obstacle.</p>"
                "<table><tr><th>Image</th><th>Mask overlay</th></tr>" + "".join(rows) + "</table>\n",
                encoding="utf-8")
            for index in range(0, len(thumbs), 16):
                batch = thumbs[index:index + 16]
                canvas = np.full((4 * 180, 4 * 240, 3), 245, dtype=np.uint8)
                for offset, thumb in enumerate(batch):
                    y, x = divmod(offset, 4)
                    canvas[y * 180:(y + 1) * 180, x * 240:(x + 1) * 240] = thumb
                cv2.imwrite(str(sheet_dir / f"{split}_{index // 16 + 1:03}.jpg"), canvas)
        report["splits"][split] = current
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--review-dir", type=Path, help="render every paired mask and contact sheets")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = audit(args.source.resolve(), args.review_dir.resolve() if args.review_dir else None)
    report_path = args.report or (args.review_dir / "audit_report.json" if args.review_dir else Path("lane_mask_audit.json"))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "errors": len(result["errors"]),
                      "splits": {split: {key: value for key, value in data.items()
                                         if key not in {"mask_pixels_by_class", "missing_masks", "orphan_masks", "invalid_masks", "dimension_mismatch"}}
                                 for split, data in result["splits"].items()}}, indent=2))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
