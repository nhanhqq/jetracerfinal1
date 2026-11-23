from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np


@dataclass
class LaneEstimate:
    valid: bool
    target_x: float
    near_x: float
    heading_error: float
    curvature: float
    confidence: float
    source: str
    coefficients: Optional[tuple] = None


def translate_lane_path(lane: LaneEstimate, offset: float) -> LaneEstimate:
    """Translate lane targets and fitted curve by the same horizontal offset."""
    coefficients = lane.coefficients
    if coefficients is not None:
        coefficients = (coefficients[0], coefficients[1],
                        coefficients[2] + float(offset))
    return LaneEstimate(
        lane.valid, lane.target_x + float(offset), lane.near_x + float(offset),
        lane.heading_error, lane.curvature, lane.confidence, lane.source,
        coefficients)


def _fit_x(mask: np.ndarray, top_y: int, min_pixels: int) -> Optional[np.ndarray]:
    roi = mask[top_y:] > 0
    row_counts = np.count_nonzero(roi, axis=1)
    valid_rows = row_counts > 0
    if int(row_counts.sum()) < min_pixels or np.count_nonzero(valid_rows) < 6:
        return None
    # Equalise row influence so a thick blob at the bottom cannot dominate.
    # A vectorised row centroid is equivalent to the median for the thin,
    # connected divider strip and avoids hundreds of tiny NumPy median calls.
    x_coordinates = np.arange(mask.shape[1], dtype=np.float32)
    row_centres = np.sum(roi * x_coordinates, axis=1)[valid_rows] / row_counts[valid_rows]
    sampled_y = np.flatnonzero(valid_rows).astype(np.float32) + float(top_y)
    return np.polyfit(sampled_y, row_centres, 2)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count <= 1:
        return binary
    label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == label).astype(np.uint8)


def _path_component(mask: np.ndarray) -> np.ndarray:
    """Choose the marking approaching camera centre, not simply the largest blob."""
    binary = (mask > 0).astype(np.uint8)
    h, w = binary.shape
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
    if count <= 1:
        return binary
    best_label, best_score = 0, -1e9
    for label in range(1, count):
        x, y, bw, bh, area = stats[label]
        if area < 12 or bh < 5:
            continue
        # Inspect only this component's lower bounding-box slice. Building a
        # full-frame boolean mask per label made cluttered CSI scenes scale as
        # O(number_of_components * image_pixels).
        lower_y = y + int(bh * 0.70)
        crop = labels[lower_y:y + bh, x:x + bw] == label
        crop_x = np.nonzero(crop)[1]
        near_x = (float(np.median(crop_x) + x) if crop_x.size
                  else float(centroids[label, 0]))
        bottom = float((y + bh) / h)
        coverage = float(bh / h)
        centre_penalty = abs(near_x - w / 2.0) / w
        score = 2.0 * bottom + coverage + min(area / 300.0, 1.0) - 2.2 * centre_penalty
        if score > best_score:
            best_label, best_score = label, score
    return (labels == best_label).astype(np.uint8) if best_label else binary


def filter_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Remove isolated semantic speckles while preserving every larger blob."""
    binary = (mask > 0).astype(np.uint8)
    if min_area <= 1 or not np.any(binary):
        return binary * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count <= 1:
        return binary * 255
    keep = np.zeros(count, dtype=np.uint8)
    keep[1:] = (stats[1:, cv2.CC_STAT_AREA] >= int(min_area)).astype(np.uint8)
    return keep[labels] * 255


def _divider_chain(mask: np.ndarray, top_y: int, band_height: int = 8) -> np.ndarray:
    """Join a dashed divider by tracking centroids through horizontal bands.

    A physical dashed line is several disconnected components, so choosing one
    connected component makes the fitted path jump as a dash enters/leaves the
    ROI.  This small image-space tracker starts near the vehicle, then selects
    the spatially continuous candidate in each band.  The returned polyline is
    deliberately only a fitting aid; it never changes the semantic masks used
    for forbidden/obstacle safety decisions.
    """
    binary = (mask > 0).astype(np.uint8)
    h, w = binary.shape
    candidates = []
    for y0 in range(top_y, h, max(2, band_height)):
        y1 = min(h, y0 + max(2, band_height))
        count, _, stats, centres = cv2.connectedComponentsWithStats(binary[y0:y1], 8)
        band = []
        for label in range(1, count):
            x, _y, bw, bh, area = stats[label]
            if area >= 2 and bw <= max(4, int(w * 0.30)):
                band.append(float(centres[label, 0]))
        candidates.append((0.5 * (y0 + y1 - 1), band))

    selected = []
    predicted_x = w / 2.0
    previous_dx = 0.0
    # Work from near to far: the low image bands provide the most reliable
    # vehicle-relative anchor, then continuity bridges missing dash bands.
    for y, band in reversed(candidates):
        if not band:
            continue
        expected = predicted_x + previous_dx
        x = min(band, key=lambda value: abs(value - expected) +
                0.35 * abs((value - predicted_x) - previous_dx))
        if selected and abs(x - expected) > max(26.0, w * 0.22):
            continue
        if selected:
            previous_dx = x - predicted_x
        predicted_x = x
        selected.append((int(round(y)), int(round(x))))

    if len(selected) < 3:
        return binary
    chain = np.zeros_like(binary)
    selected.sort()
    for first, second in zip(selected, selected[1:]):
        cv2.line(chain, (first[1], first[0]), (second[1], second[0]), 1, 3)
    for y, x in selected:
        cv2.circle(chain, (x, y), 2, 1, -1)
    return chain


def estimate_lane(
    divider_mask: np.ndarray,
    road_mask: np.ndarray,
    lookahead_ratio: float = 0.62,
    bottom_ratio: float = 0.93,
    roi_top_ratio: float = 0.45,
    min_pixels: int = 35,
    target_mode: str = "divider",
) -> LaneEstimate:
    """Convert segmentation masks to a preview target in full-image coordinates."""
    if divider_mask.shape != road_mask.shape:
        raise ValueError("divider_mask and road_mask must have identical HxW shape")
    h, w = divider_mask.shape
    top_y = int(h * roi_top_ratio)
    look_y, near_y = int(h * lookahead_ratio), int(h * bottom_ratio)
    source = "divider"
    mask = divider_mask if target_mode == "road" else _divider_chain(divider_mask, top_y)
    # Smart City roads often use orange edges rather than a centre divider.
    # In explicit road mode, do not accidentally fit one of those edges.
    coeff = None if target_mode == "road" else _fit_x(mask, top_y, min_pixels)

    if coeff is None and target_mode != "divider":
        # Fallback to the centre of the drivable component per image row.
        road = _largest_component(road_mask)
        centre = np.zeros_like(road)
        # Select the same median pixel as the scalar implementation,
        # with one cumulative count for all occupied rows.
        roi = road[top_y:] > 0
        counts = np.count_nonzero(roi, axis=1)
        occupied = np.flatnonzero(counts)
        cumulative = np.cumsum(roi[occupied], axis=1, dtype=np.int32)
        mid = counts[occupied, None] // 2
        lower = np.argmax(cumulative > (counts[occupied, None] - 1) // 2, axis=1)
        upper = np.argmax(cumulative > mid, axis=1)
        centre[occupied + top_y, (lower + upper) // 2] = 1
        coeff = _fit_x(centre, top_y, min_pixels)
        mask, source = road, "road_center"

    if coeff is None:
        return LaneEstimate(False, w / 2, w / 2, 0.0, 1.0, 0.0, "lost")

    target_x = float(np.clip(np.polyval(coeff, look_y), 0, w - 1))
    near_x = float(np.clip(np.polyval(coeff, near_y), 0, w - 1))
    heading = float(np.clip((target_x - near_x) / max(1.0, near_y - look_y), -1, 1))
    curvature = float(np.clip(abs(2.0 * coeff[0]) * h, 0, 1))
    roi_pixels = max(1, int(np.count_nonzero(mask[top_y:])))
    vertical_coverage = np.unique(np.nonzero(mask[top_y:])[0]).size / max(1, h - top_y)
    confidence = float(np.clip(0.75 * vertical_coverage + 0.25 * min(1, roi_pixels / 350), 0, 1))
    return LaneEstimate(True, target_x, near_x, heading, curvature, confidence, source,
                        tuple(float(value) for value in coeff))


def obstacle_risk(boxes: Sequence[Sequence[float]], width: int, height: int, path_x: float) -> float:
    """Return 0..1 proximity risk for boxes intersecting the planned path corridor."""
    best = 0.0
    corridor = width * 0.20
    for x1, y1, x2, y2 in boxes:
        centre_x = (x1 + x2) / 2.0
        half_width = max(0.0, (x2 - x1) / 2.0)
        if abs(centre_x - path_x) > corridor + half_width:
            continue
        bottom = np.clip(y2 / max(1.0, height), 0.0, 1.0)
        area = np.clip(((x2 - x1) * (y2 - y1)) / max(1.0, width * height), 0.0, 1.0)
        best = max(best, float(0.8 * bottom + 0.2 * min(1.0, area * 8.0)))
    return best


def _row_candidates(safe: np.ndarray, y: int, half_width: int) -> List[float]:
    """Return centres that have a complete vehicle-width support in one row."""
    row = safe[y] > 0
    candidates = []
    start = None
    for x, value in enumerate(row):
        if value and start is None:
            start = x
        if start is not None and (not value or x == len(row) - 1):
            end = x if value else x - 1
            if end - start + 1 >= half_width * 2 + 1:
                candidates.append((start + end) / 2.0)
            start = None
    return candidates


def _corridor_intersects(mask: np.ndarray, x_near: float, x_far: float,
                         y_far: int, y_near: int, near_half_width: int,
                         far_half_width: int,
                         coefficients: Optional[Sequence[float]] = None) -> bool:
    """Check a path-aligned vehicle corridor rather than a vertical image strip."""
    h, w = mask.shape
    y_far = int(np.clip(y_far, 0, h - 1))
    y_near = int(np.clip(y_near, 0, h - 1))
    if y_near < y_far:
        y_far, y_near = y_near, y_far
        x_near, x_far = x_far, x_near
    span = max(1, y_near - y_far)
    for y in range(y_far, y_near + 1):
        if coefficients is not None:
            centre = int(round(float(np.polyval(coefficients, y))))
        else:
            t = (y - y_far) / float(span)
            centre = int(round(x_far + t * (x_near - x_far)))
        t = (y - y_far) / float(span)
        half_width = int(round(far_half_width +
                               (near_half_width - far_half_width) * t))
        x1, x2 = max(0, centre - half_width), min(w, centre + half_width + 1)
        if x2 > x1 and np.any(mask[y, x1:x2] > 0):
            return True
    return False


def _path_has_clearance(safe: np.ndarray, x_near: float, x_far: float,
                        y_far: int, y_near: int,
                        offset: float = 0.0,
                        coefficients: Optional[Sequence[float]] = None) -> bool:
    """Check a translated vehicle centre against precomputed safe centres."""
    h, w = safe.shape
    y_far = int(np.clip(y_far, 0, h - 1))
    y_near = int(np.clip(y_near, 0, h - 1))
    span = max(1, y_near - y_far)
    for y in range(y_far, y_near + 1):
        if coefficients is not None:
            centre = float(np.polyval(coefficients, y))
        else:
            t = (y - y_far) / float(span)
            centre = x_far + t * (x_near - x_far)
        centre += offset
        x = int(round(centre))
        if x < 0 or x >= w or safe[y, x] == 0:
            return False
    return True


def plan_semantic_lane(
    divider_mask: np.ndarray,
    road_mask: np.ndarray,
    forbidden_mask: np.ndarray,
    obstacle_mask: np.ndarray,
    lookahead_ratio: float = 0.62,
    bottom_ratio: float = 0.93,
    roi_top_ratio: float = 0.45,
    min_pixels: int = 35,
    vehicle_half_width: int = 13,
    divider_lane: Optional[LaneEstimate] = None,
    divider_is_boundary: bool = False,
    far_vehicle_half_width: int = 5,
    obstacle_margin: int = 0,
) -> LaneEstimate:
    """Plan inside semantic road, optionally treating the divider as a boundary.

    The normal target is the orange divider.  When an obstacle blocks its
    corridor, a road-supported side target is selected.  Once clear, the normal
    target is returned automatically on the following frame.  For tracks where
    the divider class represents a white no-cross line, ``divider_is_boundary``
    removes it from drivable pixels and adds it to the hard-block mask.
    """
    lane = divider_lane
    if lane is None:
        lane = estimate_lane(divider_mask, road_mask, lookahead_ratio, bottom_ratio,
                             roi_top_ratio, min_pixels, target_mode="divider")
    if not lane.valid:
        return lane
    h, w = road_mask.shape
    look_y = int(np.clip(round(h * lookahead_ratio), 0, h - 1))
    near_y = int(np.clip(round(h * bottom_ratio), 0, h - 1))
    obstacle_block = (obstacle_mask > 0).astype(np.uint8)
    margin = max(0, int(obstacle_margin))
    if margin:
        size = margin * 2 + 1
        obstacle_block = cv2.dilate(
            obstacle_block,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    hard_block = ((forbidden_mask > 0) | (obstacle_block > 0))
    if divider_is_boundary:
        hard_block |= divider_mask > 0
    # Orange centre markings can be followed on legacy courses.  A white
    # boundary, however, must never be counted as drivable support.
    drivable = ((road_mask > 0) |
                ((divider_mask > 0) if not divider_is_boundary else False)).astype(np.uint8)
    drivable = cv2.morphologyEx(drivable, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # Apparent vehicle width shrinks toward the horizon. A fixed 27-pixel
    # clearance at every row made a real lane look impassably narrow in bends.
    safe = np.zeros_like(drivable)
    span = max(1, near_y - look_y)
    far_half_width = max(1, int(far_vehicle_half_width))
    for y in range(look_y, near_y + 1):
        ratio = (y - look_y) / float(span)
        half_width = int(round(far_half_width +
                               (vehicle_half_width - far_half_width) * ratio))
        kernel = np.ones((1, 2 * half_width + 1), np.uint8)
        road_centres = cv2.erode(drivable[y:y + 1], kernel)
        boundary_centres = cv2.dilate(hard_block[y:y + 1].astype(np.uint8), kernel)
        safe[y] = ((road_centres[0] > 0) & (boundary_centres[0] == 0)).astype(np.uint8)
    desired = lane.target_x
    obstacle_blocks_divider = _corridor_intersects(
        obstacle_block, lane.near_x, desired, look_y, near_y,
        vehicle_half_width, far_half_width,
        lane.coefficients)
    forbidden_blocks_divider = _corridor_intersects(
        forbidden_mask, lane.near_x, desired, look_y, near_y,
        vehicle_half_width, far_half_width,
        lane.coefficients)
    divider_blocks_path = (divider_is_boundary and _corridor_intersects(
        divider_mask, lane.near_x, desired, look_y, near_y,
        vehicle_half_width, far_half_width,
        lane.coefficients))
    direct_clearance = _path_has_clearance(
        safe, lane.near_x, desired, look_y, near_y, 0, lane.coefficients)
    path_blocked = (not direct_clearance or obstacle_blocks_divider or
                    forbidden_blocks_divider or divider_blocks_path)
    if not path_blocked:
        # White boundary and forbidden paint are hard stops, not drivable
        # divider pixels. Legacy centre markings retain prior behaviour.
        return LaneEstimate(True, float(desired), lane.near_x, lane.heading_error,
                            lane.curvature, lane.confidence, lane.source,
                            lane.coefficients)

    # Translate the fitted curve as a whole and validate the full vehicle
    # corridor at every row. This handles sharp turns better than selecting
    # unrelated far/near row centres, while the dilated hard-block mask keeps
    # every candidate inside black road and away from white/red/obstacle pixels.
    selected_offset = None
    for magnitude in range(2, max(4, w // 2), 2):
        for offset in (-float(magnitude), float(magnitude)):
            if _path_has_clearance(safe, lane.near_x, desired, look_y, near_y,
                                   offset, lane.coefficients):
                selected_offset = offset
                break
        if selected_offset is not None:
            break
    if selected_offset is None:
        return LaneEstimate(False, lane.target_x, lane.near_x, 0.0, lane.curvature, 0.0, "blocked")
    target = float(np.clip(desired + selected_offset, 0, w - 1))
    near = float(np.clip(lane.near_x + selected_offset, 0, w - 1))
    coefficients = lane.coefficients
    if coefficients is not None:
        coefficients = (coefficients[0], coefficients[1], coefficients[2] + selected_offset)
    confidence = lane.confidence * 0.78
    return LaneEstimate(True, target, near, lane.heading_error, lane.curvature,
                        float(confidence), "avoid", coefficients)
