#!/usr/bin/env python3
"""Audit every real-track frame's pseudo-mask geometry and create a review queue.

The video-derived masks are not ground truth. This pass checks consistency of
the drivable corridor and emits compact contact sheets for frames that deserve
human correction before the masks are treated as labels.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from .geometry import estimate_lane


ROOT = Path(__file__).resolve().parent
CLASS_COLOURS = {
    1: (40, 190, 40),
    2: (255, 220, 0),
    3: (0, 0, 255),
    4: (255, 0, 255),
}
TEMPORAL_CLASSES = {1: "road", 2: "divider", 3: "forbidden"}


def color_prior_iou(image: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Measure weak image-color support for the white divider and red shoulder.

    These thresholds are a review cue, not ground truth: reflections and the
    reddish/purple room lighting can create both false matches and misses.
    Restricting the cue to a 15 px band around the pseudo-road avoids counting
    most unrelated walls and lights in the background.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    road = (labels == 1).astype(np.uint8)
    near_road = cv2.dilate(road, np.ones((31, 31), dtype=np.uint8)) > 0
    red_hue = (hue >= 155) | (hue <= 10)
    cues = {
        "forbidden_color_iou": red_hue & (saturation >= 100) &
                               (road == 0) & near_road,
        "divider_color_iou": (saturation <= 90) & (value >= 160) & near_road,
    }
    targets = {"forbidden_color_iou": labels == 3,
               "divider_color_iou": labels == 2}
    scores = {}
    for name, cue in cues.items():
        target = targets[name]
        union = int(np.count_nonzero(cue | target))
        scores[name] = (float(np.count_nonzero(cue & target)) / union
                        if union else 1.0)
    return scores


def flow_label_agreement(previous_gray: np.ndarray, gray: np.ndarray,
                         previous_labels: np.ndarray,
                         labels: np.ndarray) -> dict[str, float]:
    """Warp the previous semantic mask into this frame and score agreement.

    This is a consistency signal, not ground truth: occlusion and rapid camera
    motion can lower the score even when both masks are individually valid.
    """
    height, width = gray.shape
    backward = cv2.calcOpticalFlowFarneback(
        gray, previous_gray, None, 0.5, 3, 15, 3, 5, 1.1, 0)
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32),
                                 np.arange(height, dtype=np.float32))
    map_x = grid_x + backward[:, :, 0]
    map_y = grid_y + backward[:, :, 1]
    valid = ((map_x >= 0) & (map_x < width - 1) &
             (map_y >= 0) & (map_y < height - 1))
    warped = cv2.remap(previous_labels, map_x, map_y, cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    valid_count = int(np.count_nonzero(valid))
    scores = {"flow_agreement": (float(np.mean(warped[valid] == labels[valid]))
                                 if valid_count else 0.0)}
    for class_id, name in TEMPORAL_CLASSES.items():
        current = (labels == class_id) & valid
        prior = (warped == class_id) & valid
        union = int(np.count_nonzero(current | prior))
        scores[name + "_temporal_iou"] = (
            float(np.count_nonzero(current & prior)) / union if union else 1.0)
    return scores


def overlay(image: np.ndarray, labels: np.ndarray, text: str) -> np.ndarray:
    tint = image.copy()
    for class_id, colour in CLASS_COLOURS.items():
        tint[labels == class_id] = colour
    result = cv2.addWeighted(image, 0.56, tint, 0.44, 0)
    cv2.putText(result, text[:48], (4, 14), cv2.FONT_HERSHEY_SIMPLEX,
                0.34, (255, 255, 255), 1, cv2.LINE_AA)
    return result


def inspect_split(data: Path, split: str, out_dir: Path, jump_px: float,
                  road_ratio_jump: float, sheet_cols: int, sheet_rows: int,
                  flow_agreement_min: float,
                  class_temporal_iou_min: float,
                  color_prior_iou_min: float | None = None) -> list[dict]:
    image_dir = data / "images" / split
    mask_dir = data / "masks" / split
    paths = sorted(image_dir.glob(split + "_[0-9][0-9][0-9][0-9][0-9][0-9].jpg"))
    rows: list[dict] = []
    previous_gray = None
    previous_labels = None
    previous_frame = None
    for image_path in paths:
        frame = int(image_path.stem.rsplit("_", 1)[1])
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        labels = cv2.imread(str(mask_dir / (image_path.stem + ".png")),
                            cv2.IMREAD_GRAYSCALE)
        if image is None or labels is None:
            raise RuntimeError("Missing frame or mask for %s" % image_path)
        divider = (labels == 2).astype(np.uint8) * 255
        road = (labels == 1).astype(np.uint8) * 255
        lane = estimate_lane(divider, road, 0.62, 0.93, 0.45, 35,
                             target_mode="road")
        # Use the same nearer target switch as runtime for sharp corners.
        if lane.valid and abs(lane.heading_error) >= 0.18:
            lane = estimate_lane(divider, road, 0.74, 0.93, 0.45, 35,
                                 target_mode="road")
        ratios = [float(np.mean(labels == class_id)) for class_id in range(5)]
        color_scores = color_prior_iou(image, labels)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        flow_scores = {"flow_agreement": "", **{
            name + "_temporal_iou": "" for name in TEMPORAL_CLASSES.values()}}
        if previous_frame == frame - 1:
            flow_scores = flow_label_agreement(previous_gray, gray,
                                               previous_labels, labels)
        rows.append({
            "split": split,
            "frame": frame,
            "image": str(image_path.relative_to(data)),
            "lane_valid": int(lane.valid),
            "lane_confidence": lane.confidence,
            "lane_source": lane.source,
            "target_x": lane.target_x,
            "near_x": lane.near_x,
            "heading_error": lane.heading_error,
            "curvature": lane.curvature,
            "background_ratio": ratios[0],
            "road_ratio": ratios[1],
            "divider_ratio": ratios[2],
            "forbidden_ratio": ratios[3],
            "obstacle_ratio": ratios[4],
            **color_scores,
            **flow_scores,
            "flags": "",
        })
        previous_gray = gray
        previous_labels = labels
        previous_frame = frame

    previous = None
    for row in rows:
        flags = []
        if not row["lane_valid"]:
            flags.append("lane_invalid")
        if row["lane_confidence"] < 0.35:
            flags.append("low_lane_confidence")
        if previous is not None:
            delta = abs(row["target_x"] - previous["target_x"])
            if delta > jump_px:
                flags.append("target_jump_%.1fpx" % delta)
            ratio_delta = abs(row["road_ratio"] - previous["road_ratio"])
            if ratio_delta > road_ratio_jump:
                flags.append("road_ratio_jump_%.3f" % ratio_delta)
            if (row["flow_agreement"] != "" and
                    row["flow_agreement"] < flow_agreement_min):
                flags.append("flow_agreement_low_%.2f" % row["flow_agreement"])
            for class_name in TEMPORAL_CLASSES.values():
                score = row[class_name + "_temporal_iou"]
                if score != "" and score < class_temporal_iou_min:
                    flags.append("%s_temporal_iou_low_%.2f" % (class_name, score))
        if color_prior_iou_min is not None:
            for class_name in ("forbidden", "divider"):
                score = row[class_name + "_color_iou"]
                if score < color_prior_iou_min:
                    flags.append("%s_color_iou_low_%.2f" % (class_name, score))
        if row["obstacle_ratio"] > 0.001:
            flags.append("unexpected_obstacle_label")
        row["flags"] = ";".join(flags)
        previous = row

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / (split + "_frame_quality.csv")
    fieldnames = list(rows[0]) if rows else ["split", "frame", "image", "flags"]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    flagged = [row for row in rows if row["flags"]]
    queue_path = out_dir / (split + "_review_queue.csv")
    with queue_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flagged)

    if flagged:
        tile_w, tile_h = 224, 224
        per_sheet = sheet_cols * sheet_rows
        for sheet_index, offset in enumerate(range(0, len(flagged), per_sheet)):
            batch = flagged[offset:offset + per_sheet]
            sheet = np.zeros((sheet_rows * tile_h, sheet_cols * tile_w, 3),
                             dtype=np.uint8)
            for index, row in enumerate(batch):
                image = cv2.imread(str(data / row["image"]), cv2.IMREAD_COLOR)
                labels = cv2.imread(str(mask_dir / ("%s_%06d.png" % (split, row["frame"]))),
                                        cv2.IMREAD_GRAYSCALE)
                tile = overlay(image, labels,
                               "f=%d x=%.0f %s" %
                               (row["frame"], row["target_x"], row["flags"]))
                y = (index // sheet_cols) * tile_h
                x = (index % sheet_cols) * tile_w
                sheet[y:y + tile_h, x:x + tile_w] = tile
            cv2.imwrite(str(out_dir / ("%s_review_%03d.jpg" % (split, sheet_index))), sheet)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "real_track_dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "real_track_dataset" / "audit")
    parser.add_argument("--splits", nargs="+", choices=("train", "val"),
                        default=("train", "val"))
    parser.add_argument("--jump-px", type=float, default=18.0)
    parser.add_argument("--road-ratio-jump", type=float, default=0.08)
    parser.add_argument("--flow-agreement-min", type=float, default=0.55,
                        help="flag frame pairs with lower all-class flow-warp agreement")
    parser.add_argument("--class-temporal-iou-min", type=float, default=0.45,
                        help="flag road/divider/forbidden mask IoU below this flow-warp score")
    parser.add_argument("--color-prior-iou-min", type=float, default=None,
                        help="optionally flag low red/white image-color agreement; this is only a weak review cue")
    parser.add_argument("--sheet-cols", type=int, default=4)
    parser.add_argument("--sheet-rows", type=int, default=3)
    args = parser.parse_args()
    for split in args.splits:
        rows = inspect_split(args.data, split, args.output, args.jump_px,
                             args.road_ratio_jump, args.sheet_cols, args.sheet_rows,
                             args.flow_agreement_min,
                             args.class_temporal_iou_min,
                             args.color_prior_iou_min)
        flagged = sum(bool(row["flags"]) for row in rows)
        print("%s: audited %d frames; review %d (%.1f%%)" %
              (split, len(rows), flagged, 100.0 * flagged / max(1, len(rows))))
        print("  report:", args.output / (split + "_frame_quality.csv"))
        print("  queue: ", args.output / (split + "_review_queue.csv"))


if __name__ == "__main__":
    main()
