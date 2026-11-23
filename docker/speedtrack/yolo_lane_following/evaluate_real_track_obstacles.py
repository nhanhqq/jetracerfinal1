#!/usr/bin/env python3
"""Evaluate obstacle perception and safe-path planning on held-out track frames.

Evaluation objects use a generator independent from the training augmentation:
ellipses, rotated boxes, and irregular silhouettes with muted color, blur, and
texture. This is a software stress test, not a substitute for real obstacles.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .geometry import estimate_lane, filter_small_components, plan_semantic_lane
from .refine_real_track_masks import refine_mask
from .semantic_perception import (obstacle_refinement_needed,
                                  swap_track_color_classes)


ROOT = Path(__file__).resolve().parent


def make_eval_obstacle(image: np.ndarray, labels: np.ndarray,
                       rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray] | None:
    """Composite one low-contrast obstacle wholly on the pseudo-labeled road."""
    height, width = labels.shape
    road_pixels = np.argwhere((labels == 1) &
                              (np.indices(labels.shape)[0] > int(0.54 * height)) &
                              (np.indices(labels.shape)[0] < int(0.90 * height)))
    if len(road_pixels) < 100:
        return None

    for _ in range(80):
        cy, cx = road_pixels[int(rng.integers(0, len(road_pixels)))]
        rx, ry = int(rng.integers(5, 17)), int(rng.integers(5, 16))
        shape = int(rng.integers(0, 3))
        object_mask = np.zeros((height, width), np.uint8)
        if shape == 0:
            angle = float(rng.uniform(-45, 45))
            cv2.ellipse(object_mask, (int(cx), int(cy)), (rx, ry), angle,
                        0, 360, 255, -1)
        elif shape == 1:
            corners = np.array([[-rx, -ry], [rx, -ry], [rx, ry], [-rx, ry]],
                               dtype=np.float32)
            angle = np.deg2rad(float(rng.uniform(-45, 45)))
            rotation = np.array([[np.cos(angle), -np.sin(angle)],
                                 [np.sin(angle), np.cos(angle)]], dtype=np.float32)
            points = np.round(corners @ rotation.T + [cx, cy]).astype(np.int32)
            cv2.fillConvexPoly(object_mask, points, 255)
        else:
            count = int(rng.integers(5, 10))
            angles = np.sort(rng.uniform(0, 2 * np.pi, count))
            radii = rng.uniform(0.65, 1.20, count)
            points = np.stack([cx + np.cos(angles) * rx * radii,
                               cy + np.sin(angles) * ry * radii], axis=1)
            cv2.fillPoly(object_mask, [np.round(points).astype(np.int32)], 255)

        area = int(np.count_nonzero(object_mask))
        if area < 45 or area > 900:
            continue
        if np.count_nonzero((object_mask > 0) & (labels == 1)) < area * 0.96:
            continue

        # Muted gray, brown, blue, and green objects; blending makes some
        # instances deliberately close in intensity to their local road.
        local = image[int(cy), int(cx)].astype(np.int16)
        palette_delta = rng.integers(-42, 43, size=3)
        color = np.clip(local + palette_delta, 15, 220).astype(np.uint8)
        alpha = float(rng.uniform(0.30, 0.72))
        edge_alpha = cv2.GaussianBlur(object_mask, (5, 5), 0).astype(np.float32) / 255.0
        blend = (edge_alpha * alpha)[:, :, None]
        fill = np.empty_like(image)
        fill[:] = color
        texture = rng.normal(0, 5.0, size=image.shape).astype(np.float32)
        composite = np.clip(image.astype(np.float32) * (1 - blend) +
                            fill.astype(np.float32) * blend +
                            texture * (object_mask[:, :, None] > 0), 0, 255).astype(np.uint8)
        composite = cv2.GaussianBlur(composite, (3, 3), 0.35)
        out_labels = labels.copy()
        out_labels[object_mask > 0] = 4
        return composite, object_mask > 0
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "real_track_dataset")
    parser.add_argument("--model", type=Path,
                        default=ROOT / "artifacts" / "track_real_video_k80_best.pt")
    parser.add_argument("--obstacle-model", type=Path, default=None,
                        help="optional separate semantic model for obstacle-only refinement")
    parser.add_argument("--device", default="1", help="CUDA 1 selects this host's K80")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=224,
                        help="default inference size for lane and obstacle masks")
    parser.add_argument("--lane-imgsz", type=int, default=None,
                        help="optional separate size for road/divider/forbidden masks")
    parser.add_argument("--obstacle-imgsz", type=int, default=None,
                        help="optional separate size for obstacle masks (adds a model pass)")
    parser.add_argument("--obstacle-refine-trigger-area", type=int, default=0,
                        help="with a separate obstacle size, run that pass only if the base mask has a component of this area in the lower central image; 0 always runs it")
    parser.add_argument("--obstacle-min-area", type=int, default=0,
                        help="remove smaller predicted components before safety planning")
    parser.add_argument("--obstacle-margin", type=int, default=4)
    parser.add_argument("--swap-track-color-classes", action="store_true",
                        help="remap legacy red/white ids to this track's meanings")
    parser.add_argument("--refine-track-boundaries", action="store_true",
                        help="use local image color to refine YOLO red/white boundaries")
    parser.add_argument("--refine-red-boundary-only", action="store_true",
                        help="refine only red forbidden pixels, leaving white predictions unchanged")
    parser.add_argument("--track-red-refine-radius", type=int, default=None)
    parser.add_argument("--track-white-refine-radius", type=int, default=None)
    parser.add_argument("--seed", type=int, default=261120)
    parser.add_argument("--case-dir", type=Path, default=None,
                        help="save overlays for path hits, road-support violations, and misses")
    parser.add_argument("--save-composites-to", type=Path, default=None,
                        help="save held-out obstacle images and binary masks separately from train")
    args = parser.parse_args()

    if args.device.isdigit():
        torch.backends.cudnn.enabled = False
        torch.cuda.set_device(int(args.device))
    model = YOLO(str(args.model), task="semantic")
    obstacle_model = (YOLO(str(args.obstacle_model), task="semantic")
                      if args.obstacle_model is not None else model)
    lane_imgsz = args.lane_imgsz or args.imgsz
    obstacle_imgsz = args.obstacle_imgsz or args.imgsz
    rng = np.random.default_rng(args.seed)
    count = len(list((args.data / "images" / "val").glob("val_*.jpg")))
    stride = max(1, count // max(1, args.samples))
    indices = list(range(0, count, stride))[:args.samples]
    report = []
    inference_seconds = 0.0

    if args.case_dir is not None:
        args.case_dir.mkdir(parents=True, exist_ok=True)
    composite_root = args.save_composites_to
    if composite_root is not None:
        (composite_root / "images").mkdir(parents=True, exist_ok=True)
        (composite_root / "obstacle_masks").mkdir(parents=True, exist_ok=True)
    for start in range(0, len(indices), 8):
        images, metadata = [], []
        for frame_id in indices[start:start + 8]:
            image = cv2.imread(str(args.data / "images" / "val" /
                                   f"val_{frame_id:06d}.jpg"))
            labels = cv2.imread(str(args.data / "masks" / "val" /
                                    f"val_{frame_id:06d}.png"), cv2.IMREAD_GRAYSCALE)
            generated = make_eval_obstacle(image, labels, rng)
            if generated is not None:
                images.append(generated[0])
                metadata.append((frame_id, labels, generated[1], generated[0]))
        if not images:
            continue

        if args.device.isdigit() and torch.cuda.is_available():
            torch.cuda.synchronize(int(args.device))
        inference_start = time.perf_counter()
        lane_predictions = model.predict(images, imgsz=lane_imgsz, device=args.device,
                                         batch=len(images), verbose=False)
        obstacle_predictions = lane_predictions
        if obstacle_imgsz != lane_imgsz or obstacle_model is not model:
            selected = []
            for position, lane_result in enumerate(lane_predictions):
                base_mask = lane_result.semantic_mask.data.detach().cpu().numpy()
                if obstacle_refinement_needed(
                        base_mask,
                        max(0, int(args.obstacle_refine_trigger_area))):
                    selected.append(position)
            if selected:
                refined = obstacle_model.predict(
                    [images[position] for position in selected],
                    imgsz=obstacle_imgsz, device=args.device,
                    batch=len(selected), verbose=False)
                obstacle_predictions = list(lane_predictions)
                for position, refined_result in zip(selected, refined):
                    obstacle_predictions[position] = refined_result
        if args.device.isdigit() and torch.cuda.is_available():
            torch.cuda.synchronize(int(args.device))
        inference_seconds += time.perf_counter() - inference_start
        for (frame_id, labels, true_obstacle, eval_image), lane_result, obstacle_result in zip(
                metadata, lane_predictions, obstacle_predictions):
            pred = lane_result.semantic_mask.data.detach().cpu().numpy().astype(np.uint8)
            if pred.shape != labels.shape:
                pred = cv2.resize(pred, (labels.shape[1], labels.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
            if args.swap_track_color_classes:
                pred = swap_track_color_classes(pred)
            if (args.refine_track_boundaries or args.refine_red_boundary_only or
                    args.track_red_refine_radius is not None or
                    args.track_white_refine_radius is not None):
                red_radius = (args.track_red_refine_radius
                              if args.track_red_refine_radius is not None else 18)
                white_radius = (args.track_white_refine_radius
                                if args.track_white_refine_radius is not None else
                                (0 if args.refine_red_boundary_only else 9))
                pred, _, _ = refine_mask(
                    eval_image, pred, max(0, red_radius), max(0, white_radius),
                    158, 72, 55, 150)
            obstacle_pred = obstacle_result.semantic_mask.data.detach().cpu().numpy().astype(np.uint8)
            if obstacle_pred.shape != labels.shape:
                obstacle_pred = cv2.resize(obstacle_pred, (labels.shape[1], labels.shape[0]),
                                           interpolation=cv2.INTER_NEAREST)
            pred[obstacle_pred == 4] = 4
            raw_pred_obstacle = (pred == 4).astype(np.uint8) * 255
            pred_obstacle = (filter_small_components(
                raw_pred_obstacle, args.obstacle_min_area) > 0)
            intersection = int(np.count_nonzero(pred_obstacle & true_obstacle))
            union = int(np.count_nonzero(pred_obstacle | true_obstacle))
            ys, xs = np.nonzero(true_obstacle)
            object_area = int(len(xs))
            object_w = int(xs.max() - xs.min() + 1) if object_area else 0
            object_h = int(ys.max() - ys.min() + 1) if object_area else 0
            expanded = cv2.dilate(true_obstacle.astype(np.uint8),
                                  np.ones((15, 15), np.uint8)) > 0
            ring = expanded & ~true_obstacle
            if object_area and np.any(ring):
                contrast = float(np.abs(
                    eval_image[true_obstacle].astype(np.float32).mean(axis=0) -
                    eval_image[ring].astype(np.float32).mean(axis=0)).mean())
            else:
                contrast = 0.0

            road = (pred == 1).astype(np.uint8) * 255
            divider = (pred == 2).astype(np.uint8) * 255
            forbidden = (pred == 3).astype(np.uint8) * 255
            obstacle = pred_obstacle.astype(np.uint8) * 255
            lane = estimate_lane(divider, road, 0.62, 0.93, 0.45, 35,
                                 target_mode="road")
            lookahead = (0.74 if lane.valid and abs(lane.heading_error) >= 0.18
                         else 0.62)
            if lane.valid:
                lane = estimate_lane(divider, road, lookahead, 0.93, 0.45, 35,
                                     target_mode="road")
            planned = plan_semantic_lane(
                divider, road, forbidden, obstacle, lookahead, 0.93, 0.45,
                35, 13, lane, True, 5, args.obstacle_margin)

            hit, pseudo_road_violation = False, False
            if planned.valid:
                y_far, y_near = round(224 * lookahead), round(224 * 0.93)
                span = max(1, y_near - y_far)
                for y in range(y_far, y_near + 1):
                    if planned.coefficients is not None:
                        center = int(round(np.polyval(planned.coefficients, y)))
                    else:
                        ratio = (y - y_far) / float(span)
                        center = int(round(planned.target_x +
                                           ratio * (planned.near_x - planned.target_x)))
                    half_width = round(5 + 8 * (y - y_far) / float(span))
                    x1, x2 = max(0, center - half_width), min(224, center + half_width + 1)
                    pseudo_road_violation |= (
                        np.count_nonzero(labels[y, x1:x2] == 1) < (x2 - x1) * 0.80)
                    hit |= bool(np.any(true_obstacle[y, x1:x2]))
            row = {
                "frame": frame_id,
                "obstacle_iou": intersection / max(1, union),
                "obstacle_area": object_area,
                "obstacle_bbox_w": object_w,
                "obstacle_bbox_h": object_h,
                "obstacle_local_contrast": contrast,
                "predicted_obstacle_area": int(np.count_nonzero(pred_obstacle)),
                "detected": bool(np.any(pred_obstacle)),
                "path_valid": planned.valid,
                "path_source": planned.source,
                "path_hits_obstacle": hit,
                "pseudo_road_support_violation": pseudo_road_violation,
            }
            if composite_root is not None:
                composite_image = composite_root / "images" / ("frame_%06d.jpg" % frame_id)
                obstacle_mask = composite_root / "obstacle_masks" / ("frame_%06d.png" % frame_id)
                if not cv2.imwrite(str(composite_image), eval_image,
                                   [cv2.IMWRITE_JPEG_QUALITY, 98]):
                    raise OSError("Could not save held-out image: %s" % composite_image)
                if not cv2.imwrite(str(obstacle_mask),
                                   true_obstacle.astype(np.uint8) * 255):
                    raise OSError("Could not save held-out obstacle mask: %s" % obstacle_mask)
                row["eval_image"] = str(composite_image)
                row["obstacle_mask"] = str(obstacle_mask)
            report.append(row)
            if (args.case_dir is not None and
                    (hit or pseudo_road_violation or row["obstacle_iou"] < 0.1)):
                tint = eval_image.copy()
                palette = {1: (40, 190, 40), 2: (255, 220, 0), 3: (0, 0, 255),
                           4: (0, 140, 255)}
                for class_id, colour in palette.items():
                    tint[pred == class_id] = colour
                annotated = cv2.addWeighted(eval_image, 0.58, tint, 0.42, 0)
                true_contours, _ = cv2.findContours(
                    true_obstacle.astype(np.uint8), cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(annotated, true_contours, -1, (255, 0, 255), 1)
                if planned.valid:
                    points = []
                    for y in range(round(224 * lookahead), round(224 * 0.93) + 1, 3):
                        if planned.coefficients is not None:
                            x = int(round(np.polyval(planned.coefficients, y)))
                        else:
                            ratio = (y - round(224 * lookahead)) / max(
                                1, round(224 * 0.93) - round(224 * lookahead))
                            x = int(round(planned.target_x +
                                          ratio * (planned.near_x - planned.target_x)))
                        points.append([x, y])
                    if len(points) >= 2:
                        cv2.polylines(annotated, [np.asarray(points, np.int32)],
                                      False, (255, 255, 0), 2)
                label = "f=%d IoU=%.2f hit=%d road=%d src=%s" % (
                    frame_id, row["obstacle_iou"], int(hit),
                    int(pseudo_road_violation), planned.source)
                cv2.putText(annotated, label, (3, 13), cv2.FONT_HERSHEY_SIMPLEX,
                            0.32, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imwrite(str(args.case_dir / ("frame_%06d.jpg" % frame_id)), annotated)

    if not report:
        raise RuntimeError("No evaluable frames found")
    ious = np.asarray([row["obstacle_iou"] for row in report])
    valid = [row for row in report if row["path_valid"]]
    print("samples=%d obstacle_IoU_mean=%.4f IoU_ge_0.1=%.4f IoU_ge_0.3=%.4f "
          "detected=%d valid_paths=%d blocked=%d avoid=%d path_obstacle_hits=%d "
          "pseudo_road_support_violations=%d" % (
              len(report), float(ious.mean()), float(np.mean(ious >= 0.1)),
              float(np.mean(ious >= 0.3)),
              sum(row["detected"] for row in report), len(valid),
              len(report) - len(valid),
              sum(row["path_source"] == "avoid" for row in report),
              sum(row["path_hits_obstacle"] for row in valid),
              sum(row["pseudo_road_support_violation"] for row in valid)))
    print("lane_imgsz=%d obstacle_imgsz=%d model_predict_fps=%.2f "
          "(batch inference, model load excluded)" % (
              lane_imgsz, obstacle_imgsz, len(report) / max(inference_seconds, 1e-9)))
    misses = [row["frame"] for row in report if row["obstacle_iou"] < 0.1]
    print("frames_with_IoU_below_0.1:", misses)
    if args.case_dir is not None:
        report_path = args.case_dir / "report.csv"
        with report_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report[0]))
            writer.writeheader()
            writer.writerows(report)
        print("case overlays and report saved to:", args.case_dir)
    if composite_root is not None:
        manifest_path = composite_root / "manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report[0]))
            writer.writeheader()
            writer.writerows(report)
        print("held-out obstacle images, masks, and manifest saved to:", composite_root)


if __name__ == "__main__":
    main()
