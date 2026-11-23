#!/usr/bin/env python3
"""Audit every real-track validation frame's planned vehicle corridor.

The corridor is evaluated against both the model's own semantic masks and the
dataset masks. Dataset masks are old-model pseudo-labels until manually
verified, so the two measurements are intentionally kept separate.
"""
from __future__ import annotations

import argparse
import copy
import csv
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import load_config, resolve_path
from .evaluate_real_track_obstacle_sequences import corridor_pixels
from .semantic_perception import YoloSemanticPerception, fallback_lane_is_usable


ROOT = Path(__file__).resolve().parent


def support_stats(labels: np.ndarray, corridor: list[tuple[int, int, int]]) -> dict[str, float | int]:
    ys = np.concatenate([np.full(x2 - x1, y, dtype=np.int32)
                         for y, x1, x2 in corridor if x2 > x1])
    xs = np.concatenate([np.arange(x1, x2, dtype=np.int32)
                         for _y, x1, x2 in corridor if x2 > x1])
    if not len(xs):
        return {"pixels": 0, "road_support": 0.0, "divider_fraction": 0.0,
                "forbidden_fraction": 0.0, "boundary_fraction": 0.0,
                "boundary_hit": 0}
    values = labels[ys, xs]
    divider = int(np.count_nonzero(values == 2))
    forbidden = int(np.count_nonzero(values == 3))
    return {
        "pixels": int(len(values)),
        "road_support": float(np.mean(values == 1)),
        "divider_fraction": divider / float(len(values)),
        "forbidden_fraction": forbidden / float(len(values)),
        "boundary_fraction": (divider + forbidden) / float(len(values)),
        "boundary_hit": int(divider + forbidden > 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config_real_track.yaml")
    parser.add_argument("--data", type=Path, default=ROOT / "real_track_dataset_corrected")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--device", default="1")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="override primary model input size for speed/quality sweeps")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.imgsz is not None and int(args.imgsz) % 32:
        parser.error("--imgsz must be a multiple of 32 for the YOLO model stride")

    cfg = load_config(args.config)
    cfg["models"]["device"] = args.device
    if args.imgsz is not None:
        cfg["models"]["imgsz"] = max(32, int(args.imgsz))
    if args.device.isdigit():
        if "k80" in torch.cuda.get_device_name(int(args.device)).lower():
            torch.backends.cudnn.enabled = False
        torch.cuda.set_device(int(args.device))

    primary = YoloSemanticPerception(cfg)
    primary.warmup()
    fallback = None
    fallback_path = cfg["models"].get("fallback_semantic")
    if fallback_path:
        fallback_cfg = copy.deepcopy(cfg)
        fallback_cfg["models"]["semantic"] = str(resolve_path(cfg, fallback_path))
        fallback_cfg["models"]["swap_track_color_classes"] = bool(
            cfg["models"].get("fallback_swap_track_color_classes", False))
        fallback = YoloSemanticPerception(fallback_cfg)
        fallback.warmup()

    image_dir = args.data / "images" / args.split
    mask_dir = args.data / "masks" / args.split
    paths = sorted(image_dir.glob(args.split + "_[0-9][0-9][0-9][0-9][0-9][0-9].jpg"))
    if not paths:
        raise FileNotFoundError("No source-video frames in " + str(image_dir))

    quality_path = args.data / "audit" / (args.split + "_frame_quality.csv")
    headings: dict[int, float] = {}
    if quality_path.exists():
        with quality_path.open(newline="", encoding="utf-8") as stream:
            headings = {int(row["frame"]): float(row["heading_error"])
                        for row in csv.DictReader(stream)}

    tracking = cfg["tracking"]
    rows: list[dict[str, object]] = []
    confusion = np.zeros((5, 5), dtype=np.int64)
    loop_fps: list[float] = []
    last = time.perf_counter()
    started = last
    for image_path in paths:
        frame = int(image_path.stem.rsplit("_", 1)[1])
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        pseudo_path = mask_dir / (image_path.stem + ".png")
        pseudo = cv2.imread(str(pseudo_path), cv2.IMREAD_GRAYSCALE)
        if image is None or pseudo is None:
            raise RuntimeError("Missing source image or mask for frame %d" % frame)

        result = primary.infer(image)
        fallback_used = False
        if (fallback is not None and not result.lane.valid and
                result.lane.source == "blocked"):
            fallback_result = fallback.infer(image)
            if fallback_lane_is_usable(
                    result.lane, fallback_result.lane,
                    float(cfg["models"].get("fallback_min_lane_confidence", 0.35)),
                    result.obstacle_risk, bool(result.obstacle_boxes),
                    float(cfg["models"].get("fallback_max_primary_obstacle_risk", 0.05)),
                    primary_obstacle_boxes=result.obstacle_boxes,
                    frame_shape=image.shape[:2],
                    fallback_obstacle_risk=fallback_result.obstacle_risk):
                result = fallback_result
                fallback_used = True

        now = time.perf_counter()
        loop_fps.append(1.0 / max(now - last, 1e-6))
        last = now
        lane = result.lane
        row: dict[str, object] = {
            "split": args.split,
            "frame": frame,
            "corner_pseudo": int(abs(headings.get(frame, lane.heading_error)) >=
                                  float(tracking.get("corner_heading_threshold", 0.18))),
            "lane_valid": int(lane.valid),
            "lane_source": lane.source,
            "fallback": int(fallback_used),
            "obstacle_boxes": len(result.obstacle_boxes),
            "confidence": float(lane.confidence),
            "heading_error": float(lane.heading_error),
            "lookahead_ratio": float(result.lookahead_ratio or
                                     tracking["lookahead_ratio"]),
            "target_x": float(lane.target_x),
            "near_x": float(lane.near_x),
            "pseudo_mask_type": "old_model_pseudo_label",
        }
        if lane.valid:
            lookahead = float(result.lookahead_ratio or tracking["lookahead_ratio"])
            corridor = corridor_pixels(
                lane, image.shape[0], image.shape[1], lookahead,
                float(tracking["bottom_ratio"]),
                int(tracking.get("far_vehicle_half_width", 5)),
                int(tracking["vehicle_half_width"]), 0)
            model_labels = np.zeros(image.shape[:2], dtype=np.uint8)
            for class_id, name in ((1, "road"), (2, "divider"),
                                   (3, "forbidden"), (4, "obstacle")):
                mask = result.masks.get(name)
                if mask is not None:
                    model_labels[mask > 0] = class_id
            if model_labels.shape != pseudo.shape:
                model_labels = cv2.resize(
                    model_labels, (pseudo.shape[1], pseudo.shape[0]),
                    interpolation=cv2.INTER_NEAREST)
            confusion += np.bincount(
                pseudo.astype(np.int64).ravel() * 5 + model_labels.ravel(),
                minlength=25).reshape(5, 5)
            for prefix, labels in (("pseudo", pseudo), ("model", model_labels)):
                stats = support_stats(labels, corridor)
                for key, value in stats.items():
                    row[prefix + "_" + key] = value
        else:
            for prefix in ("pseudo", "model"):
                for key, value in (("pixels", 0), ("road_support", 0.0),
                                   ("divider_fraction", 0.0),
                                   ("forbidden_fraction", 0.0),
                                   ("boundary_fraction", 0.0),
                                   ("boundary_hit", 0)):
                    row[prefix + "_" + key] = value
        rows.append(row)

    output = args.output or args.data / "audit" / (
        "lane_corridor_%s_224_model_vs_pseudo.csv" % args.split)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("frames=%d median_loop_fps=%.1f wall_s=%.1f" % (
        len(rows), statistics.median(loop_fps[1:] or loop_fps),
        time.perf_counter() - started))
    for name, subset in (("all", rows),
                         ("corner", [row for row in rows if row["corner_pseudo"]]),
                         ("straight", [row for row in rows if not row["corner_pseudo"]])):
        valid = [row for row in subset if row["lane_valid"]]
        count = max(1, len(valid))
        print("%s n=%d invalid=%d fallback=%d pseudo_boundary=%d "
              "model_boundary=%d pseudo_support_lt_0.8=%d model_support_lt_0.8=%d" % (
                  name, len(subset), len(subset) - len(valid),
                  sum(int(row["fallback"]) for row in subset),
                  sum(int(row["pseudo_boundary_hit"]) for row in valid),
                  sum(int(row["model_boundary_hit"]) for row in valid),
                  sum(float(row["pseudo_road_support"]) < 0.8 for row in valid),
                  sum(float(row["model_road_support"]) < 0.8 for row in valid)))
    class_names = ("background", "road", "divider", "forbidden", "obstacle")
    ious = []
    for class_id, class_name in enumerate(class_names):
        intersection = int(confusion[class_id, class_id])
        union = int(confusion[class_id].sum() + confusion[:, class_id].sum() - intersection)
        iou = intersection / float(max(1, union))
        ious.append(iou)
        print("pseudo_label_iou_%s=%.4f" % (class_name, iou))
    print("pseudo_label_miou=%.4f" % statistics.mean(ious))
    print("saved", output)


if __name__ == "__main__":
    main()
