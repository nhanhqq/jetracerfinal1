#!/usr/bin/env python3
"""Replay temporally coherent, low-contrast obstacles on held-out track clips.

Each sequence keeps one silhouette/appearance while it grows and approaches
the camera over adjacent real validation frames. This specifically audits the
runtime's multi-frame obstacle confirmation and lane-preserving detour logic;
it is still a synthetic stress test, not real-obstacle validation.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from .config import load_config, resolve_path
from .control import AdaptiveController, high_speed_control_config
from .geometry import estimate_lane
from .semantic_perception import (ConsecutiveRiskGate,
                                  YoloSemanticPerception,
                                  fallback_lane_is_usable)


ROOT = Path(__file__).resolve().parent


def make_shape_mask(shape: tuple[int, int], center: tuple[int, int],
                    rx: int, ry: int, kind: int,
                    angle: float, polygon_radii: np.ndarray) -> np.ndarray:
    height, width = shape
    cx, cy = center
    mask = np.zeros((height, width), dtype=np.uint8)
    if kind == 0:
        cv2.ellipse(mask, (cx, cy), (rx, ry), angle, 0, 360, 255, -1)
    elif kind == 1:
        points = np.array([[-rx, -ry], [rx, -ry], [rx, ry], [-rx, ry]],
                          dtype=np.float32)
        theta = np.deg2rad(angle)
        rotation = np.array([[np.cos(theta), -np.sin(theta)],
                             [np.sin(theta), np.cos(theta)]], dtype=np.float32)
        points = np.round(points @ rotation.T + [cx, cy]).astype(np.int32)
        cv2.fillConvexPoly(mask, points, 255)
    elif kind == 2:
        count = len(polygon_radii)
        theta = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False) + np.deg2rad(angle)
        points = np.stack([cx + np.cos(theta) * rx * polygon_radii,
                           cy + np.sin(theta) * ry * polygon_radii], axis=1)
        cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 255)
    else:
        # A soft-edged irregular object with a slight concavity/notch.
        count = len(polygon_radii)
        theta = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False) + np.deg2rad(angle)
        radii = polygon_radii.copy()
        radii[::4] *= 0.55
        points = np.stack([cx + np.cos(theta) * rx * radii,
                           cy + np.sin(theta) * ry * radii], axis=1)
        cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 255)
    return mask


def lane_x_at_y(labels: np.ndarray, y: int) -> float | None:
    divider = (labels == 2).astype(np.uint8) * 255
    road = (labels == 1).astype(np.uint8) * 255
    lane = estimate_lane(divider, road, 0.62, 0.93, 0.45, 35,
                         target_mode="road")
    if not lane.valid:
        return None
    if lane.coefficients is not None:
        return float(np.clip(np.polyval(lane.coefficients, y), 0, labels.shape[1] - 1))
    y_far, y_near = int(0.62 * labels.shape[0]), int(0.93 * labels.shape[0])
    t = np.clip((y - y_far) / float(max(1, y_near - y_far)), 0, 1)
    return float(np.clip(lane.target_x + t * (lane.near_x - lane.target_x),
                         0, labels.shape[1] - 1))


def composite_obstacle(image: np.ndarray, labels: np.ndarray, phase: float,
                       kind: int, angle: float, polygon_radii: np.ndarray,
                       color_delta: np.ndarray, opacity: float,
                       texture_seed: int, lateral_offset: float) -> tuple[
                           np.ndarray, np.ndarray, dict] | None:
    height, width = labels.shape
    y = int(round(height * (0.61 + 0.23 * phase)))
    lane_x = lane_x_at_y(labels, y)
    if lane_x is None:
        return None
    rx = max(3, int(round(4 + 10 * phase)))
    ry = max(3, int(round(3 + 8 * phase)))
    road = labels == 1
    candidates = [lateral_offset, 0.0, lateral_offset * 0.5,
                  -lateral_offset * 0.5, 6.0, -6.0, 12.0, -12.0]
    object_mask = None
    center = None
    for offset in candidates:
        cx = int(round(lane_x + offset))
        candidate = make_shape_mask((height, width), (cx, y), rx, ry,
                                    kind, angle, polygon_radii)
        area = int(np.count_nonzero(candidate))
        if area >= 20 and np.count_nonzero((candidate > 0) & road) >= area * 0.96:
            object_mask, center = candidate, (cx, y)
            break
    if object_mask is None or center is None:
        return None

    rng = np.random.default_rng(texture_seed)
    local = image[center[1], center[0]].astype(np.float32)
    color = np.clip(local + color_delta, 5, 225)
    texture = rng.normal(0.0, 7.0, (18, 18, 3)).astype(np.float32)
    texture = cv2.resize(texture, (width, height), interpolation=cv2.INTER_CUBIC)
    fill = np.clip(color[None, None, :] + texture, 0, 255)

    # Soft cast shadow remains road in the exact semantic target.
    shadow = np.zeros_like(object_mask)
    shadow_component = np.argwhere(object_mask > 0)
    dx, dy = 3, 2
    sx = shadow_component[:, 1] + dx
    sy = shadow_component[:, 0] + dy
    valid = (sx < width) & (sy < height)
    shadow[sy[valid], sx[valid]] = 255
    shadow = cv2.GaussianBlur(shadow, (9, 9), 0).astype(np.float32) / 255.0

    soft = cv2.GaussianBlur(object_mask, (3, 3), 0.55).astype(np.float32) / 255.0
    composite = image.astype(np.float32) * (1.0 - 0.18 * shadow[:, :, None])
    alpha = (soft * opacity)[:, :, None]
    composite = composite * (1.0 - alpha) + fill * alpha
    composite[object_mask > 0] += rng.normal(
        0.0, 3.0, size=(int(np.count_nonzero(object_mask)), 3))
    out = np.clip(composite, 0, 255).astype(np.uint8)
    if phase < 0.85:
        out = cv2.GaussianBlur(out, (3, 3), 0.25)
    gt = object_mask > 0
    out_labels = labels.copy()
    out_labels[gt] = 4
    metadata = {"center_x": center[0], "center_y": center[1],
                "rx": rx, "ry": ry, "kind": kind,
                "local_contrast": float(np.abs(color - local).mean()),
                "opacity": opacity}
    return out, gt, metadata


def corridor_pixels(lane, height: int, width: int,
                    lookahead: float, bottom: float,
                    far_half: int, near_half: int,
                    margin: int) -> list[tuple[int, int, int]]:
    y_far = int(np.clip(round(height * lookahead), 0, height - 1))
    y_near = int(np.clip(round(height * bottom), 0, height - 1))
    span = max(1, y_near - y_far)
    result = []
    for y in range(y_far, y_near + 1):
        t = (y - y_far) / float(span)
        if lane.coefficients is not None:
            center = int(round(np.polyval(lane.coefficients, y)))
        else:
            center = int(round(lane.target_x + t * (lane.near_x - lane.target_x)))
        half = int(round(far_half + t * (near_half - far_half))) + margin
        x1, x2 = max(0, center - half), min(width, center + half + 1)
        result.append((y, x1, x2))
    return result


def path_metrics(lane, true_obstacle: np.ndarray, labels: np.ndarray,
                 tracking: dict) -> tuple[bool, bool, float]:
    if not lane.valid:
        return False, False, 0.0
    height, width = true_obstacle.shape
    lookahead = float(tracking["lookahead_ratio"])
    if (abs(lane.heading_error) >=
            float(tracking.get("corner_heading_threshold", 1.0))):
        lookahead = max(lookahead,
                        float(tracking.get("corner_lookahead_ratio", lookahead)))
    rows = corridor_pixels(
        lane, height, width, lookahead,
        float(tracking["bottom_ratio"]),
        int(tracking.get("far_vehicle_half_width", 5)),
        int(tracking["vehicle_half_width"]), 0)
    obstacle_hit = any(np.any(true_obstacle[y, x1:x2]) for y, x1, x2 in rows)
    boundary_hit = any(np.any((labels[y, x1:x2] == 2) | (labels[y, x1:x2] == 3))
                       for y, x1, x2 in rows)
    road_support = [np.mean(labels[y, x1:x2] == 1) if x2 > x1 else 0.0
                    for y, x1, x2 in rows]
    return obstacle_hit, boundary_hit, float(np.mean(road_support))


def reset_perception(perception: YoloSemanticPerception) -> None:
    perception.last_target_x = None
    perception.last_target_time = None
    perception.target_velocity = 0.0
    perception.obstacle_gate = ConsecutiveRiskGate(perception.obstacle_confirm_frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config_real_track.yaml")
    parser.add_argument("--data", type=Path, default=ROOT / "real_track_dataset_corrected")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "real_track_dataset_corrected" / "audit" /
                        "obstacle_sequences")
    parser.add_argument("--device", default="1")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--obstacle-model", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--obstacle-imgsz", type=int, default=None)
    parser.add_argument("--obstacle-refine-trigger-area", type=int, default=None)
    parser.add_argument("--obstacle-min-area", type=int, default=None)
    parser.add_argument("--obstacle-confirm-frames", type=int, default=None)
    parser.add_argument("--obstacle-margin", type=int, default=None)
    parser.add_argument("--vehicle-half-width", type=int, default=None,
                        help="override near-field vehicle half-width in pixels")
    parser.add_argument("--far-vehicle-half-width", type=int, default=None,
                        help="override far-field vehicle half-width in pixels")
    parser.add_argument("--export-train", action="store_true",
                        help="save generated images/masks into the train split; only valid with --split train")
    parser.add_argument("--sequences", type=int, default=60)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--seed", type=int, default=261122)
    parser.add_argument("--fast-throttle", action="store_true",
                        help="test no automatic throttle reduction; blocked/lost paths still stop")
    args = parser.parse_args()
    if args.sequences < 1 or args.length < 2:
        raise SystemExit("--sequences must be positive and --length must be at least 2")
    if args.export_train and args.split != "train":
        raise SystemExit("--export-train requires --split train to prevent validation leakage")

    cfg = load_config(args.config)
    cfg["models"]["device"] = args.device
    if args.model is not None:
        cfg["models"]["semantic"] = str(args.model.resolve())
    if args.obstacle_model is not None:
        cfg["models"]["obstacle_semantic"] = str(args.obstacle_model.resolve())
    if args.imgsz is not None:
        cfg["models"]["imgsz"] = int(args.imgsz)
    if args.obstacle_imgsz is not None:
        cfg["models"]["obstacle_imgsz"] = int(args.obstacle_imgsz)
    if args.obstacle_refine_trigger_area is not None:
        cfg["models"]["obstacle_refine_trigger_area"] = max(
            0, int(args.obstacle_refine_trigger_area))
    if args.obstacle_min_area is not None:
        cfg["tracking"]["obstacle_min_area"] = max(0, int(args.obstacle_min_area))
    if args.obstacle_confirm_frames is not None:
        cfg["tracking"]["obstacle_confirm_frames"] = max(
            1, int(args.obstacle_confirm_frames))
    if args.obstacle_margin is not None:
        cfg["tracking"]["obstacle_margin"] = max(0, int(args.obstacle_margin))
    if args.vehicle_half_width is not None:
        cfg["tracking"]["vehicle_half_width"] = max(1, int(args.vehicle_half_width))
    if args.far_vehicle_half_width is not None:
        cfg["tracking"]["far_vehicle_half_width"] = max(
            1, int(args.far_vehicle_half_width))
    if str(args.device).isdigit():
        torch.backends.cudnn.enabled = False
        torch.cuda.set_device(int(args.device))
    primary = YoloSemanticPerception(cfg)
    fallback = None
    fallback_model = cfg["models"].get("fallback_semantic")
    if fallback_model:
        fallback_cfg = {**cfg, "models": dict(cfg["models"]),
                        "tracking": dict(cfg["tracking"])}
        fallback_cfg["models"]["semantic"] = str(resolve_path(cfg, fallback_model))
        fallback_cfg["models"]["swap_track_color_classes"] = bool(
            cfg["models"].get("fallback_swap_track_color_classes", False))
        fallback = YoloSemanticPerception(fallback_cfg)
    primary.warmup()
    if fallback:
        fallback.warmup()

    controller_cfg = dict(cfg["control"],
                          max_lost_frames=cfg["tracking"]["max_lost_frames"],
                          lane_only=cfg["models"].get("lane_only", True))
    if args.fast_throttle:
        controller_cfg = high_speed_control_config(
            controller_cfg, min(1.0, float(controller_cfg.get("throttle_max", 1.0))))
        controller_cfg["max_lost_frames"] = cfg["tracking"]["max_lost_frames"]
        controller_cfg["lane_only"] = cfg["models"].get("lane_only", True)
    image_paths = sorted((args.data / "images" / args.split).glob(args.split + "_*.jpg"))
    mask_dir = args.data / "masks" / args.split
    if len(image_paths) < args.length:
        raise RuntimeError("Validation clip is shorter than requested obstacle sequence")

    rng = np.random.default_rng(args.seed)
    writer = None
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "report.csv"
    manifest_path = args.output / "manifest.csv"
    fields = ("sequence", "frame", "source_frame", "shape", "phase",
              "object_area", "local_contrast", "detected", "obstacle_iou",
              "path_source", "path_hit", "boundary_hit", "road_support",
              "state", "throttle", "fallback_used")
    reports, manifest = [], []
    inference_seconds = 0.0
    valid_starts = np.linspace(0, len(image_paths) - args.length,
                               num=args.sequences, dtype=int)
    total_frames = 0

    for sequence, start in enumerate(valid_starts):
        kind = int(rng.integers(0, 4))
        angle = float(rng.uniform(-55, 55))
        polygon_radii = rng.uniform(0.55, 1.20, 9).astype(np.float32)
        delta = rng.integers(-28, 29, size=3).astype(np.float32)
        if np.max(np.abs(delta)) < 8:
            delta[0] = 13.0
        opacity = float(rng.uniform(0.32, 0.68))
        texture_seed = int(rng.integers(0, 2**31 - 1))
        lateral_offset = float(rng.uniform(-7, 7))
        reset_perception(primary)
        if fallback:
            reset_perception(fallback)
        controller = AdaptiveController(dict(controller_cfg))

        for local_frame in range(args.length):
            phase = local_frame / float(max(1, args.length - 1))
            source_frame = int(start) + local_frame
            image_path = image_paths[source_frame]
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            labels = cv2.imread(str(mask_dir / (image_path.stem + ".png")),
                                cv2.IMREAD_GRAYSCALE)
            generated = composite_obstacle(
                image, labels, phase, kind, angle, polygon_radii, delta,
                opacity, texture_seed, lateral_offset)
            if generated is None:
                continue
            composite, true_obstacle, metadata = generated
            if args.export_train:
                sample_id = sequence * args.length + local_frame
                stem = "seqobs_%06d" % sample_id
                image_out = args.data / "images" / "train" / (stem + ".jpg")
                mask_out = args.data / "masks" / "train" / (stem + ".png")
                if image_out.exists() or mask_out.exists():
                    raise FileExistsError("Refusing to overwrite " + stem)
                train_labels = labels.copy()
                train_labels[true_obstacle] = 4
                if not cv2.imwrite(str(image_out), composite,
                                   [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError("Could not save " + str(image_out))
                if not cv2.imwrite(str(mask_out), train_labels):
                    raise OSError("Could not save " + str(mask_out))
            started = time.perf_counter()
            result = primary.infer(composite)
            fallback_used = False
            if (fallback is not None and not result.lane.valid and
                    result.lane.source == "blocked"):
                alternate = fallback.infer(composite)
                if fallback_lane_is_usable(
                        result.lane, alternate.lane,
                        float(cfg["models"].get("fallback_min_lane_confidence", 0.35)),
                        result.obstacle_risk, bool(result.obstacle_boxes),
                        float(cfg["models"].get("fallback_max_primary_obstacle_risk", 0.05)),
                        primary_obstacle_boxes=result.obstacle_boxes,
                        frame_shape=composite.shape[:2],
                        fallback_obstacle_risk=alternate.obstacle_risk):
                    result = alternate
                    fallback_used = True
            elapsed = time.perf_counter() - started
            inference_seconds += elapsed
            command = controller.update(
                result.lane, result.obstacle_risk, composite.shape[1], 1.0 / 60.0,
                result.forbidden_left, result.forbidden_right,
                result.escape_steering, result.forbidden_front)

            pred = result.masks["obstacle"] > 0
            intersection = int(np.count_nonzero(pred & true_obstacle))
            union = int(np.count_nonzero(pred | true_obstacle))
            hit, boundary_hit, road_support = path_metrics(
                result.lane, true_obstacle, labels, cfg["tracking"])
            report = {
                "sequence": sequence, "frame": local_frame,
                "source_frame": source_frame, "shape": kind,
                "phase": round(phase, 4), "object_area": int(true_obstacle.sum()),
                "local_contrast": round(metadata["local_contrast"], 3),
                "detected": int(np.any(pred)),
                "obstacle_iou": intersection / max(1, union),
                "path_source": result.lane.source,
                "path_hit": int(hit), "boundary_hit": int(boundary_hit),
                "road_support": round(road_support, 4), "state": command.state,
                "throttle": round(float(command.throttle), 4),
                "fallback_used": int(fallback_used),
            }
            reports.append(report)
            manifest.append({**report, **metadata, "opacity": opacity,
                             "color_delta_b": float(delta[0]),
                             "color_delta_g": float(delta[1]),
                             "color_delta_r": float(delta[2])})
            total_frames += 1

            annotated = result.annotated.copy()
            contour, _ = cv2.findContours(true_obstacle.astype(np.uint8),
                                          cv2.RETR_EXTERNAL,
                                          cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(annotated, contour, -1, (255, 0, 255), 1)
            cv2.putText(annotated,
                        "seq=%d f=%d IoU=%.2f hit=%d road=%d %s" % (
                            sequence, local_frame, report["obstacle_iou"],
                            hit, boundary_hit, command.state),
                        (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.31,
                        (255, 255, 255), 1, cv2.LINE_AA)
            if writer is None:
                video_path = args.output / "overlay.mp4"
                writer = cv2.VideoWriter(
                    str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0,
                    (annotated.shape[1], annotated.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError("Could not create " + str(video_path))
            writer.write(annotated)

            if (hit or boundary_hit or not result.lane.valid or
                    report["obstacle_iou"] < 0.1):
                cv2.imwrite(str(args.output / ("seq_%03d_frame_%02d.jpg" %
                                               (sequence, local_frame))), annotated)

    if writer is not None:
        writer.release()
    if reports:
        for path, rows, keys in ((report_path, reports, fields),
                                 (manifest_path, manifest, list(manifest[0]))):
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer_csv = csv.DictWriter(stream, fieldnames=keys)
                writer_csv.writeheader()
                writer_csv.writerows(rows)
    if not reports:
        raise RuntimeError("No obstacle sequence frames could be generated")

    states = {}
    for row in reports:
        states[row["state"]] = states.get(row["state"], 0) + 1
    ious = [row["obstacle_iou"] for row in reports]
    path_rows = [row for row in reports if row["path_source"] != "blocked"]
    print("sequences=%d frames=%d mean_IoU=%.4f detected=%d/%d mean_throttle=%.3f "
          "path_hits=%d boundary_hits=%d road_support_below_0.8=%d "
          "blocked=%d states=%s FPS=%.2f" % (
              args.sequences, len(reports), float(np.mean(ious)),
              sum(row["detected"] for row in reports), len(reports),
              float(np.mean([row["throttle"] for row in reports])),
              sum(row["path_hit"] for row in path_rows),
              sum(row["boundary_hit"] for row in path_rows),
              sum(row["road_support"] < 0.80 for row in path_rows),
              len(reports) - len(path_rows), states,
              len(reports) / max(inference_seconds, 1e-9)))
    print("saved", report_path, manifest_path, args.output / "overlay.mp4")


if __name__ == "__main__":
    main()
