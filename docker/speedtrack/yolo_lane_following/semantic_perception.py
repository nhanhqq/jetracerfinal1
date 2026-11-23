from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import resolve_path
from .geometry import (LaneEstimate, estimate_lane, filter_small_components,
                       obstacle_risk, plan_semantic_lane, translate_lane_path)
from .refine_real_track_masks import refine_mask


def swap_track_color_classes(labels: np.ndarray) -> np.ndarray:
    """Swap official red/white class ids for the red/white physical track.

    The legacy checkpoint assigns red paint to id 2 and the white boundary to
    id 3. Runtime geometry treats both as hard boundaries, but exposing the
    track's names consistently is important for audits and overlays.
    """
    swapped = labels.copy()
    first = labels == 2
    second = labels == 3
    swapped[first] = 3
    swapped[second] = 2
    return swapped


def fallback_lane_is_usable(primary: LaneEstimate, fallback: LaneEstimate,
                            min_confidence: float = 0.35,
                            primary_obstacle_risk: float = 0.0,
                            primary_obstacle_detected: bool = False,
                            max_primary_obstacle_risk: float = 0.05,
                            primary_obstacle_boxes: Optional[List[List[float]]] = None,
                            frame_shape: Optional[Tuple[int, int]] = None,
                            fallback_obstacle_risk: float = 0.0) -> bool:
    """Accept a secondary lane only when the primary hard-blocks and the
    fallback supplies a confident, geometrically valid alternative. When
    obstacle boxes are available, safety is evaluated against the fallback
    corridor; an off-path box should not disable a genuinely clear detour.
    """
    if primary_obstacle_boxes is None or frame_shape is None:
        obstacle_safe = (not primary_obstacle_detected and
                         primary_obstacle_risk <= float(max_primary_obstacle_risk))
    else:
        height, width = frame_shape
        projected_risk = obstacle_risk(
            primary_obstacle_boxes, width, height, fallback.near_x)
        obstacle_safe = (projected_risk <= float(max_primary_obstacle_risk) and
                         not obstacle_boxes_intersect_lane(
                             primary_obstacle_boxes, fallback, width, height) and
                         fallback_obstacle_risk <= float(max_primary_obstacle_risk))
    return (not primary.valid and primary.source == "blocked" and
            fallback.valid and fallback.source != "blocked" and
            fallback.confidence >= float(min_confidence) and
            obstacle_safe)


@dataclass
class SemanticPerceptionResult:
    lane: LaneEstimate
    obstacle_risk: float
    obstacle_boxes: List[List[float]]
    masks: Dict[str, np.ndarray]
    annotated: np.ndarray
    forbidden_left: float = 0.0
    forbidden_right: float = 0.0
    escape_steering: float = 0.0
    forbidden_front: float = 0.0
    lookahead_ratio: Optional[float] = None


class ConsecutiveRiskGate:
    """Require a persistent on-path obstacle before changing the corridor."""

    def __init__(self, required_frames: int):
        self.required_frames = max(1, int(required_frames))
        self.count = 0

    def update(self, active: bool) -> bool:
        self.count = self.count + 1 if active else 0
        return self.count >= self.required_frames


def smoothed_path_has_clearance(lane: LaneEstimate,
                                masks: Dict[str, np.ndarray],
                                tracking: dict,
                                lookahead_ratio: float) -> bool:
    """Fast full-envelope check; no expensive replan if the shift is safe."""
    if not lane.valid:
        return False
    road = (masks["road"] > 0).astype(np.uint8)
    divider = (masks["divider"] > 0).astype(np.uint8)
    forbidden = masks["forbidden"] > 0
    obstacle = (masks["obstacle"] > 0).astype(np.uint8)
    margin = max(0, int(tracking.get("obstacle_margin", 0)))
    if margin:
        size = margin * 2 + 1
        obstacle = cv2.dilate(
            obstacle, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    hard = forbidden | (obstacle > 0)
    divider_is_boundary = bool(tracking.get("divider_is_boundary", False))
    if divider_is_boundary:
        hard |= divider > 0
    else:
        road |= divider
    drivable = cv2.morphologyEx(road, cv2.MORPH_CLOSE,
                                np.ones((5, 5), dtype=np.uint8))

    height, width = road.shape
    y_far = int(np.clip(round(height * lookahead_ratio), 0, height - 1))
    y_near = int(np.clip(round(height * float(tracking["bottom_ratio"])),
                         0, height - 1))
    span = max(1, y_near - y_far)
    far_half = max(1, int(tracking.get("far_vehicle_half_width", 5)))
    near_half = max(1, int(tracking["vehicle_half_width"]))
    for y in range(y_far, y_near + 1):
        t = (y - y_far) / float(span)
        if lane.coefficients is not None:
            center = int(round(float(np.polyval(lane.coefficients, y))))
        else:
            center = int(round(lane.target_x + t * (lane.near_x - lane.target_x)))
        half = int(round(far_half + (near_half - far_half) * t))
        x1, x2 = center - half, center + half + 1
        if x1 < 0 or x2 > width or np.any(drivable[y, x1:x2] == 0) or np.any(hard[y, x1:x2]):
            return False
    return True


def revalidate_smoothed_path(lane: LaneEstimate,
                             masks: Dict[str, np.ndarray],
                             tracking: dict,
                             lookahead_ratio: float) -> LaneEstimate:
    """Recheck a temporally translated path against the current frame masks.

    The planner validates the raw semantic target. Alpha-beta smoothing can
    translate that safe curve into a white/red boundary or an obstacle, so a
    nonzero temporal shift must pass the same full-corridor clearance check
    before reaching the controller.
    """
    if not lane.valid:
        return lane
    if smoothed_path_has_clearance(lane, masks, tracking, lookahead_ratio):
        return lane
    return plan_semantic_lane(
        masks["divider"], masks["road"], masks["forbidden"], masks["obstacle"],
        lookahead_ratio, tracking["bottom_ratio"], tracking["roi_top_ratio"],
        tracking["min_mask_pixels"], tracking["vehicle_half_width"], lane,
        bool(tracking.get("divider_is_boundary", False)),
        int(tracking.get("far_vehicle_half_width", 5)),
        int(tracking.get("obstacle_margin", 0)))


def obstacle_boxes_intersect_lane(boxes: List[List[float]], lane: LaneEstimate,
                                  width: int, height: int,
                                  lookahead_ratio: float = 0.62,
                                  bottom_ratio: float = 0.93,
                                  far_half_width: int = 5,
                                  near_half_width: int = 13,
                                  margin: int = 8) -> bool:
    """Check primary obstacle boxes against the candidate fallback corridor."""
    if not lane.valid:
        return True
    y_far = int(np.clip(round(height * lookahead_ratio), 0, height - 1))
    y_near = int(np.clip(round(height * bottom_ratio), 0, height - 1))
    span = max(1, y_near - y_far)
    for x1, box_y1, x2, box_y2 in boxes:
        first_y = max(y_far, int(np.floor(box_y1)))
        last_y = min(y_near, int(np.ceil(box_y2)))
        for y in range(first_y, last_y + 1):
            t = (y - y_far) / float(span)
            if lane.coefficients is not None:
                center = float(np.polyval(lane.coefficients, y))
            else:
                center = lane.target_x + t * (lane.near_x - lane.target_x)
            half_width = (far_half_width +
                          t * (near_half_width - far_half_width) + margin)
            if x1 <= center + half_width and x2 >= center - half_width:
                return True
    return False


def filter_unconfirmed_obstacles(mask: np.ndarray, path_x: float,
                                 risk_threshold: float, confirmed: bool,
                                 immediate_risk: float = 0.90,
                                 immediate_bottom_ratio: float = 0.88) -> np.ndarray:
    """Debounce transient on-path speckles, but retain off-path/urgent objects."""
    binary = (mask > 0).astype(np.uint8)
    if confirmed or not np.any(binary):
        return binary * 255
    height, width = binary.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    kept = np.zeros_like(binary)
    for label in range(1, count):
        x, y, box_width, box_height, _area = stats[label]
        box = [float(x), float(y), float(x + box_width), float(y + box_height)]
        risk = obstacle_risk([box], width, height, path_x)
        urgent = (risk >= immediate_risk or
                  (y + box_height) / float(max(1, height)) >= immediate_bottom_ratio)
        if risk < risk_threshold or urgent:
            kept[labels == label] = 1
    return kept * 255


def obstacle_refinement_needed(mask: np.ndarray, min_component_area: int,
                               bottom_ratio: float = 0.54,
                               side_margin_ratio: float = 0.08) -> bool:
    """Decide whether a higher-resolution obstacle-only pass is worthwhile.

    The inexpensive base-resolution mask triggers refinement only for a
    sufficiently large component in the lower, central driving image. A zero
    threshold keeps the legacy unconditional second-pass behavior.
    """
    if min_component_area <= 0:
        return True
    binary = (mask > 0).astype(np.uint8)
    if not np.any(binary):
        return False
    height, width = binary.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    min_x = int(width * max(0.0, side_margin_ratio))
    max_x = int(width * (1.0 - max(0.0, side_margin_ratio)))
    min_y = int(height * max(0.0, bottom_ratio))
    for x, y, box_width, box_height, area in stats[1:count]:
        if (area >= int(min_component_area) and y + box_height >= min_y and
                x + box_width > min_x and x < max_x):
            return True
    return False


def estimate_black_corridor(road_mask, white_mask, red_mask, lookahead_ratio,
                            bottom_ratio, roi_top_ratio, min_pixels, half_width):
    """Fit paired CV boundaries around the segmented black road."""
    kernel = np.ones((3, 5), dtype=np.uint8)
    black = cv2.morphologyEx((road_mask > 0).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    safe = (black > 0) & (white_mask == 0) & (red_mask == 0)
    h, w = safe.shape
    top, near = int(h * roi_top_ratio), min(h - 1, int(h * bottom_ratio))
    target = min(h - 1, int(h * lookahead_ratio))
    rows, lefts, rights = [], [], []
    last_centre, last_width = w / 2.0, 0.0
    for y in range(near, top - 1, -1):
        xs = np.flatnonzero(safe[y])
        if xs.size < max(min_pixels, 2 * half_width + 1):
            continue
        groups = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
        groups = [g for g in groups if g.size >= 2 * half_width + 1]
        if not groups:
            continue
        def score(g):
            left, right = float(g[0]), float(g[-1])
            centre, width = (left + right) / 2.0, right - left
            return abs(centre - last_centre) + (0.25 * abs(width-last_width) if last_width else 0)
        group = min(groups, key=score)
        left, right = float(group[0]), float(group[-1])
        centre = (left + right) / 2.0
        rows.append(float(y)); lefts.append(left); rights.append(right)
        last_centre, last_width = centre, right-left
    if len(rows) < 8:
        return LaneEstimate(False, w/2, w/2, 0.0, 1.0, 0.0, "lost")
    yy = np.asarray(rows, dtype=np.float32)
    def fit(values):
        values = np.asarray(values, dtype=np.float32)
        keep = np.ones(len(values), dtype=bool)
        for _ in range(3):
            if keep.sum() < 8: return None
            coeff = np.polyfit(yy[keep], values[keep], 2)
            residual = np.abs(np.polyval(coeff, yy)-values)
            keep = residual <= max(3.0, float(np.median(residual[keep]))*2.5)
        return np.polyfit(yy[keep], values[keep], 2) if keep.sum() >= 8 else None
    left_coeff, right_coeff = fit(lefts), fit(rights)
    if left_coeff is None or right_coeff is None:
        return LaneEstimate(False, w/2, w/2, 0.0, 1.0, 0.0, "lost")
    centre_coeff = (left_coeff + right_coeff) * 0.5
    for y in range(target, near+1):
        left, right = int(np.floor(np.polyval(left_coeff,y))), int(np.ceil(np.polyval(right_coeff,y)))
        centre = float(np.polyval(centre_coeff,y))
        x1, x2 = int(np.floor(centre-half_width)), int(np.ceil(centre+half_width))
        if left >= right or right-left < 2*half_width or x1 < left or x2 > right:
            return LaneEstimate(False,w/2,w/2,0.0,1.0,0.0,"lost")
        if x1 < 0 or x2 >= w or not np.all(safe[y,x1:x2+1]):
            return LaneEstimate(False,w/2,w/2,0.0,1.0,0.0,"lost")
    tx, nx = float(np.polyval(centre_coeff,target)), float(np.polyval(centre_coeff,near))
    heading = float(np.clip((tx-nx)/max(1,near-target),-1,1))
    curvature = float(np.clip(abs(2*centre_coeff[0])*h,0,1))
    confidence = float(np.clip(.75*len(rows)/max(1,near-top+1)+.25*min(1,len(rows)/40),0,1))
    lane = LaneEstimate(True,tx,nx,heading,curvature,confidence,"black_road_pair",
                        tuple(float(v) for v in centre_coeff))
    lane.boundary_coefficients=(tuple(float(v) for v in left_coeff),tuple(float(v) for v in right_coeff))
    return lane


class YoloSemanticPerception:
    """Dense YOLO26 adapter for lane following.

    Dense semantic masks provide the drivable corridor, hard boundaries, and
    obstacle instances. Obstacle pixels are converted to boxes only for risk
    estimation; path planning still uses their full-resolution mask.
    """

    def __init__(self, cfg: dict):
        model_cfg = cfg["models"]
        model_path = resolve_path(cfg, model_cfg["semantic"])
        if not model_path.exists():
            raise FileNotFoundError(f"Missing semantic model: {model_path}. Run train_semantic.py first.")

        device = str(model_cfg["device"])
        if device.isdigit():
            import torch
            gpu_index = int(device)
            if (torch.cuda.is_available() and gpu_index < torch.cuda.device_count() and
                    "k80" in torch.cuda.get_device_name(gpu_index).lower()):
                # This host's Torch 1.12/cu113 cuDNN selector fails for YOLO26
                # on sm_37; native CUDA convolutions work and use the K80.
                torch.backends.cudnn.enabled = False

        from ultralytics import YOLO

        self.model = YOLO(str(model_path), task="semantic")
        self.cfg = cfg
        self.imgsz = int(model_cfg["imgsz"])
        self.obstacle_imgsz = int(model_cfg.get("obstacle_imgsz", self.imgsz))
        obstacle_model_value = model_cfg.get("obstacle_semantic")
        obstacle_model_path = (resolve_path(cfg, obstacle_model_value)
                                if obstacle_model_value else model_path)
        self.obstacle_model = (self.model if obstacle_model_path == model_path else
                               YOLO(str(obstacle_model_path), task="semantic"))
        self.obstacle_refine_trigger_area = int(
            model_cfg.get("obstacle_refine_trigger_area", 0))
        if (self.obstacle_model is self.model and
                self.obstacle_imgsz != self.imgsz and
                model_path.suffix.lower() in (".engine", ".onnx")):
            raise ValueError("Separate obstacle resolution requires a .pt model; "
                             "or configure a separate obstacle model exported for that size")
        self.device = model_cfg["device"]
        self.class_ids = {str(name).lower(): int(class_id)
                          for name, class_id in cfg["semantic_classes"].items()}
        self.obstacle_min_area = int(cfg["tracking"].get("obstacle_min_area", 0))
        self.obstacle_confirm_frames = max(
            1, int(cfg["tracking"].get("obstacle_confirm_frames", 1)))
        self.obstacle_gate = ConsecutiveRiskGate(self.obstacle_confirm_frames)
        self.last_target_x = None
        self.last_target_time = None
        self.target_velocity = 0.0

    def warmup(self) -> None:
        """Initialize the lazy backend before camera callbacks or motor gating."""
        height = int(self.cfg["camera"]["height"])
        width = int(self.cfg["camera"]["width"])
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        self._predict(self.model, blank, self.imgsz)
        if self.obstacle_model is self.model:
            if self.obstacle_imgsz != self.imgsz:
                self._predict(self.model, blank, self.obstacle_imgsz)
        else:
            self._predict(self.obstacle_model, blank, self.obstacle_imgsz)

    def _predict(self, model, frame: np.ndarray, imgsz: int):
        """Run one semantic inference with the configured instance threshold."""
        return model.predict(frame, imgsz=imgsz, device=self.device,
                             verbose=False)[0]

    def _masks(self, result, shape: Tuple[int, int],
               frame: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        height, width = shape
        labels = result.semantic_mask.data.detach().cpu().numpy().astype(np.uint8)
        if labels.shape != (height, width):
            labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
        if bool(self.cfg["models"].get("swap_track_color_classes", False)):
            labels = swap_track_color_classes(labels)
        if (frame is not None and
                bool(self.cfg["models"].get("refine_track_boundaries", False))):
            models = self.cfg["models"]
            labels, _, _ = refine_mask(
                frame, labels,
                int(models.get("track_red_refine_radius", 18)),
                int(models.get("track_white_refine_radius", 9)),
                158, 72, 55, 150)
        return {name: ((labels == class_id).astype(np.uint8) * 255)
                for name, class_id in self.class_ids.items()}

    @staticmethod
    def _boxes(mask: np.ndarray) -> List[List[float]]:
        count, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
        boxes = []
        for x, y, width, height, area in stats[1:count]:
            if area >= 20:
                boxes.append([float(x), float(y), float(x + width), float(y + height)])
        return boxes

    def infer(self, frame: np.ndarray, annotate: bool = True) -> SemanticPerceptionResult:
        result = self._predict(self.model, frame, self.imgsz)
        masks = self._masks(result, frame.shape[:2], frame)
        if ((self.obstacle_imgsz != self.imgsz or
             self.obstacle_model is not self.model) and
                obstacle_refinement_needed(
                    masks["obstacle"], self.obstacle_refine_trigger_area)):
            obstacle_result = self._predict(
                self.obstacle_model, frame, self.obstacle_imgsz)
            masks["obstacle"] = self._masks(
                obstacle_result, frame.shape[:2], frame)["obstacle"]
        if self.obstacle_min_area > 1:
            masks["obstacle"] = filter_small_components(
                masks["obstacle"], self.obstacle_min_area)
        t = self.cfg["tracking"]
        target_mode = str(t.get("target_mode", "divider")).lower()
        lookahead_ratio = float(t["lookahead_ratio"])
        divider_lane = estimate_lane(masks["divider"], masks["road"],
                                     lookahead_ratio, t["bottom_ratio"],
                                     t["roi_top_ratio"], t["min_mask_pixels"], target_mode)
        corner_heading_threshold = float(t.get("corner_heading_threshold", 1.0))
        corner_lookahead = float(t.get("corner_lookahead_ratio", lookahead_ratio))
        if (divider_lane.valid and target_mode == "road" and
                abs(divider_lane.heading_error) >= corner_heading_threshold and
                corner_lookahead > lookahead_ratio):
            # Use a nearer, still road-supported target in tight bends where
            # the far perspective narrows the visible corridor. Straights keep
            # the longer lookahead for smoother, faster steering.
            lookahead_ratio = corner_lookahead
            divider_lane = estimate_lane(
                masks["divider"], masks["road"], lookahead_ratio,
                t["bottom_ratio"], t["roi_top_ratio"],
                t["min_mask_pixels"], target_mode)
        if self.obstacle_confirm_frames > 1:
            raw_boxes = self._boxes(masks["obstacle"])
            raw_risk = obstacle_risk(raw_boxes, frame.shape[1], frame.shape[0],
                                     divider_lane.near_x)
            confirmed = self.obstacle_gate.update(
                raw_risk >= float(t.get("obstacle_confirm_risk", 0.58)))
            masks["obstacle"] = filter_unconfirmed_obstacles(
                masks["obstacle"], divider_lane.near_x,
                float(t.get("obstacle_confirm_risk", 0.58)), confirmed,
                float(t.get("obstacle_immediate_risk", 0.90)),
                float(t.get("obstacle_immediate_bottom_ratio", 0.88)))
        if bool(self.cfg["models"].get("lane_only", False)):
            # Track the black road only. White divider and red shoulder define
            # the forbidden boundary around the drivable black corridor.
            lane = estimate_black_corridor(
                masks["road"], masks["divider"], masks["forbidden"],
                lookahead_ratio, t["bottom_ratio"], t["roi_top_ratio"],
                int(t["min_mask_pixels"]), int(t.get("vehicle_half_width", 13)))
        else:
            obstacle_mask = masks.get("obstacle", np.zeros_like(masks["road"]))
            lane = plan_semantic_lane(
                masks["divider"], masks["road"], masks["forbidden"], obstacle_mask,
                lookahead_ratio, t["bottom_ratio"], t["roi_top_ratio"],
                t["min_mask_pixels"], t["vehicle_half_width"], divider_lane,
                bool(t.get("divider_is_boundary", False)),
                int(t.get("far_vehicle_half_width", 5)),
                int(t.get("obstacle_margin", 0)))
        smoothed_path = False
        if lane.valid and lane.source in ("divider", "road_center"):
            now = time.monotonic()
            measurement = float(lane.target_x)
            if self.last_target_x is not None and self.last_target_time is not None:
                dt = float(np.clip(now - self.last_target_time, 1e-3, 0.20))
                predicted = self.last_target_x + self.target_velocity * dt
                # This is a gate, not a substitute for proper dashed-line
                # extraction.  It rejects isolated semantic spikes before the
                # alpha-beta update can turn them into steering motion.
                jump = float(t.get("max_target_jump", 22.0))
                measurement = float(np.clip(measurement, predicted - jump, predicted + jump))
                innovation = measurement - predicted
                alpha = float(np.clip(t.get("path_alpha", 0.60), 0.0, 1.0))
                beta = float(np.clip(t.get("path_beta", 0.10), 0.0, 1.0))
                filtered = predicted + alpha * innovation
                self.target_velocity += beta * innovation / dt
                lead = float(np.clip(t.get("path_prediction_time", 0.0), 0.0, 0.15))
                target = filtered + self.target_velocity * lead
                delta = float(np.clip(target, 0, frame.shape[1] - 1)) - lane.target_x
                # Keep the fitted path used by obstacle/fallback corridor checks
                # aligned with the smoothed target used by the controller.
                lane = translate_lane_path(lane, delta)
                lane.target_x = float(np.clip(lane.target_x, 0, frame.shape[1] - 1))
                lane.near_x = float(np.clip(lane.near_x, 0, frame.shape[1] - 1))
                smoothed_path = abs(delta) > 0.1
            self.last_target_x = lane.target_x
            self.last_target_time = now
        elif not lane.valid:
            self.last_target_x = None
            self.last_target_time = None
            self.target_velocity = 0.0
        obstacle_mask = masks.get("obstacle", np.zeros_like(masks["road"]))
        if smoothed_path and not bool(self.cfg["models"].get("lane_only", False)):
            masks_for_safety = dict(masks)
            masks_for_safety["obstacle"] = obstacle_mask
            checked_lane = revalidate_smoothed_path(
                lane, masks_for_safety, t, lookahead_ratio)
            if (not checked_lane.valid or checked_lane.source != lane.source or
                    abs(checked_lane.target_x - lane.target_x) > 0.5):
                # Do not let stale velocity pull the next frame back through
                # the boundary that the safety recheck just avoided.
                self.target_velocity = 0.0
                if checked_lane.valid:
                    self.last_target_x = checked_lane.target_x
                    self.last_target_time = time.monotonic()
                else:
                    self.last_target_x = None
                    self.last_target_time = None
            lane = checked_lane
        boxes = [] if self.cfg["models"].get("skip_obstacle_metrics", False) else self._boxes(obstacle_mask)
        risk = obstacle_risk(boxes, frame.shape[1], frame.shape[0], lane.near_x)
        boundary = ((masks["forbidden"] > 0) | (masks["divider"] > 0)).astype(np.uint8)
        roi = boundary[int(frame.shape[0] * t["roi_top_ratio"]):]
        mid = roi.shape[1] // 2
        forbidden_left = float(np.count_nonzero(roi[:, :mid])) / max(1, roi[:, :mid].size)
        forbidden_right = float(np.count_nonzero(roi[:, mid:])) / max(1, roi[:, mid:].size)
        front_y1 = int(frame.shape[0] * float(t.get("front_roi_top_ratio", 0.62)))
        front_x1 = int(frame.shape[1] * float(t.get("front_roi_left_ratio", 0.30)))
        front_x2 = int(frame.shape[1] * float(t.get("front_roi_right_ratio", 0.70)))
        front = boundary[front_y1:, front_x1:front_x2]
        forbidden_front = float(np.count_nonzero(front)) / max(1, front.size)
        safe = ((masks["road"] > 0) & (boundary == 0) & (obstacle_mask == 0))
        low = safe[int(frame.shape[0] * lookahead_ratio):]
        left_clear = int(np.count_nonzero(low[:, :mid]))
        right_clear = int(np.count_nonzero(low[:, mid:]))
        min_hint = max(1, int(low[:, :mid].size * float(t.get("road_hint_min_ratio", 0.005))))
        if max(left_clear, right_clear) < min_hint:
            escape_steering = 0.0
        else:
            escape_steering = 1.0 if right_clear > left_clear else (-1.0 if left_clear > right_clear else 0.0)
        annotated = frame
        if annotate:
            overlay = frame.copy()
            colours = {"road": (70, 160, 70), "divider": (0, 110, 255),
                       "forbidden": (255, 80, 220)}
            for name, colour in colours.items():
                overlay[masks[name] > 0] = colour
            annotated = cv2.addWeighted(frame, 0.60, overlay, 0.40, 0)
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            colour = (0, 255, 0) if lane.valid else (0, 0, 255)
            cv2.line(annotated, (frame.shape[1] // 2, frame.shape[0]),
                     (int(lane.target_x), int(frame.shape[0] * lookahead_ratio)), colour, 2)
            if hasattr(lane, "boundary_coefficients"):
                ys = np.arange(int(frame.shape[0] * lookahead_ratio), frame.shape[0], 3)
                for coeff in lane.boundary_coefficients:
                    pts = np.column_stack((np.polyval(coeff, ys), ys)).astype(np.int32)
                    cv2.polylines(annotated, [pts], False, (255, 255, 0), 1, cv2.LINE_AA)
        return SemanticPerceptionResult(lane, risk, boxes, masks, annotated,
                                        forbidden_left, forbidden_right, escape_steering,
                                        forbidden_front, lookahead_ratio)
