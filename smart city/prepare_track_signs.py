#!/usr/bin/env python3
"""Create reviewable pseudo-boxes for the colored signs in the raw track frames.

These are annotation proposals based on color/shape, not verified ground truth.
Inspect every image in review_dir before using the exported YOLO split to train.
"""
import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parent
NAMES = ["direction_sign", "prohibition_sign"]


def propose(image):
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    roi_bottom = int(h * .68)
    red = (cv2.inRange(hsv, np.array([0, 65, 45]), np.array([14, 255, 255])) |
           cv2.inRange(hsv, np.array([165, 65, 45]), np.array([180, 255, 255])))
    blue = cv2.inRange(hsv, np.array([88, 55, 40]), np.array([138, 255, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    boxes = []
    for cls, mask in ((0, blue), (1, red)):
        mask[roi_bottom:] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        countours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in countours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if area < 45 or perimeter <= 0:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            ratio = bw / max(1, bh)
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            fill = area / max(1.0, np.pi * radius * radius)
            if not (7 <= radius <= .16 * h and .52 <= ratio <= 1.75
                    and circularity >= .12 and fill >= .10
                    and cy < roi_bottom):
                continue
            pad = max(2, int(radius * .18))
            x1 = max(0, int(cx - radius - pad)); y1 = max(0, int(cy - radius - pad))
            x2 = min(w, int(cx + radius + pad)); y2 = min(h, int(cy + radius + pad))
            if (x2 - x1) >= 14 and (y2 - y1) >= 14:
                boxes.append((cls, x1, y1, x2, y2, min(1.0, circularity * 1.3)))
    boxes.sort(key=lambda b: b[5], reverse=True)
    kept = []
    for box in boxes:
        _, x1, y1, x2, y2, _score = box
        duplicate = False
        for prior in kept:
            _, a1, b1, a2, b2, _ = prior
            inter = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
            union = (x2-x1)*(y2-y1) + (a2-a1)*(b2-b1) - inter
            if union and inter / union > .45:
                duplicate = True; break
        if not duplicate:
            kept.append(box)
    return kept


def sequence_split(paths):
    groups, current = [], []
    last = None
    for path in paths:
        try: stamp = int(path.stem.split("_")[-1])
        except ValueError: stamp = 0
        if last is not None and stamp - last > 3000 and current:
            groups.append(current); current = []
        current.append(path); last = stamp
    if current: groups.append(current)
    val_group_ids = {i for i in range(len(groups)) if i % 5 == 4}
    if len(groups) > 1 and not val_group_ids: val_group_ids = {len(groups)-1}
    assignments = {}
    for i, group in enumerate(groups):
        split = "val" if i in val_group_ids else "train"
        for path in group: assignments[path] = split
    return assignments, len(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "data" / "raw_captures")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "see_signs")
    parser.add_argument("--review-dir", type=Path, default=ROOT / "review" / "sign_proposals")
    parser.add_argument("--export-yolo", action="store_true",
                        help="write proposed boxes as YOLO labels after manual review")
    args = parser.parse_args()
    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise SystemExit(f"No images found under {args.images}")
    assignments, group_count = sequence_split(paths)
    summary = {"images": len(paths), "sequence_groups": group_count,
               "classes": NAMES, "instances": {"train": [0, 0], "val": [0, 0]},
               "empty_images": {"train": 0, "val": 0}, "samples": []}
    for source in paths:
        split = assignments[source]
        image = cv2.imread(str(source))
        if image is None:
            raise RuntimeError(f"Unreadable image: {source}")
        boxes = propose(image)
        h, w = image.shape[:2]
        rows, overlay = [], image.copy()
        for cls, x1, y1, x2, y2, score in boxes:
            cx, cy = ((x1+x2)/2)/w, ((y1+y2)/2)/h
            bw, bh = (x2-x1)/w, (y2-y1)/h
            rows.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            summary["instances"][split][cls] += 1
            color = (255, 140, 0) if cls == 0 else (20, 20, 255)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            cv2.putText(overlay, f"{NAMES[cls]} {score:.2f}", (x1, max(14, y1-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
        if args.export_yolo:
            image_out = args.output / split / "images" / source.name
            label_out = args.output / split / "labels" / (source.stem + ".txt")
            image_out.parent.mkdir(parents=True, exist_ok=True); label_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, image_out)
            label_out.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        if not rows: summary["empty_images"][split] += 1
        review_out = args.review_dir / split / (source.stem + ".jpg")
        review_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(review_out), overlay, [cv2.IMWRITE_JPEG_QUALITY, 92])
        summary["samples"].append({"image": source.name, "split": split,
                                   "boxes": len(rows), "classes": [NAMES[b[0]] for b in boxes]})
    if args.export_yolo:
        data = {"path": str(args.output.resolve()), "train": "train/images", "val": "val/images",
                "names": {i: n for i, n in enumerate(NAMES)}}
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    (args.review_dir / "proposal_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.export_yolo:
        (args.output / "proposal_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
