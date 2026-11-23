import numpy as np
import cv2

from yolo_lane_following.audit_real_track_frames import (
    color_prior_iou,
    flow_label_agreement,
)
from yolo_lane_following.clean_real_track_lane_masks import clean_lane_mask
from yolo_lane_following.prepare_real_track_dataset import remap_track_semantics
from yolo_lane_following.refine_real_track_masks import refine_mask
from yolo_lane_following.review_real_track_frames import (
    MaskReviewer,
    display_point_to_mask,
    propagate_manual_corrections,
)
from yolo_lane_following.summarize_real_track_obstacle_sequences import summarize
from yolo_lane_following.geometry import LaneEstimate, translate_lane_path
from yolo_lane_following.semantic_perception import (
    fallback_lane_is_usable,
    obstacle_refinement_needed,
    revalidate_smoothed_path,
    smoothed_path_has_clearance,
    swap_track_color_classes,
)


def test_flow_label_agreement_is_perfect_for_identical_frames():
    gray = np.tile(np.arange(32, dtype=np.uint8), (32, 1))
    labels = np.zeros((32, 32), dtype=np.uint8)
    labels[8:28, 7:25] = 1
    labels[8:28, 6] = 2
    labels[8:28, 5] = 3

    scores = flow_label_agreement(gray, gray, labels, labels)

    assert scores["flow_agreement"] > 0.99
    assert scores["road_temporal_iou"] == 1.0
    assert scores["divider_temporal_iou"] == 1.0
    assert scores["forbidden_temporal_iou"] == 1.0


def test_flow_propagation_moves_only_manual_mask_changes_to_next_frame():
    rng = np.random.default_rng(17)
    previous_image = cv2.GaussianBlur(
        rng.integers(0, 256, (128, 128, 3), dtype=np.uint8), (5, 5), 0)
    transform = np.float32([[1, 0, 2], [0, 1, 1]])
    current_image = cv2.warpAffine(previous_image, transform, (128, 128))
    previous_original = np.zeros((128, 128), dtype=np.uint8)
    previous_corrected = previous_original.copy()
    previous_corrected[40:60, 40:60] = 3
    current_labels = np.ones((128, 128), dtype=np.uint8)

    propagated, count = propagate_manual_corrections(
        previous_image, current_image, previous_original,
        previous_corrected, current_labels)

    assert count > 0
    assert np.all(propagated[44:57, 45:57] == 3)
    assert propagated[20, 20] == 1


def test_flow_propagation_is_noop_without_previous_manual_edits():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    previous = np.zeros((32, 32), dtype=np.uint8)
    current = np.ones((32, 32), dtype=np.uint8)

    propagated, count = propagate_manual_corrections(
        image, image, previous, previous.copy(), current)

    assert count == 0
    assert np.array_equal(propagated, current)


def test_native_resolution_review_coordinates_map_to_stored_mask():
    assert display_point_to_mask(20, 30, (672, 888, 3), (224, 224)) == (5, 10)
    assert display_point_to_mask(888, 672, (672, 888, 3), (224, 224)) == (223, 223)


def test_mask_reviewer_can_render_frame_from_aligned_source_video(tmp_path):
    data = tmp_path / "dataset"
    (data / "images" / "train").mkdir(parents=True)
    (data / "masks" / "train").mkdir(parents=True)
    cv2.imwrite(str(data / "images" / "train" / "train_000000.jpg"),
                np.zeros((8, 8, 3), dtype=np.uint8))
    cv2.imwrite(str(data / "masks" / "train" / "train_000000.png"),
                np.ones((8, 8), dtype=np.uint8))
    cv2.imwrite(str(data / "images" / "train" / "train_000001.jpg"),
                np.zeros((8, 8, 3), dtype=np.uint8))
    cv2.imwrite(str(data / "masks" / "train" / "train_000001.png"),
                np.ones((8, 8), dtype=np.uint8))
    cv2.imwrite(str(data / "images" / "train" / "train_000009.jpg"),
                np.zeros((8, 8, 3), dtype=np.uint8))
    cv2.imwrite(str(data / "masks" / "train" / "train_000009.png"),
                np.ones((8, 8), dtype=np.uint8))
    video = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"),
                             10, (32, 24))
    assert writer.isOpened()
    for value in range(10):
        writer.write(np.full((24, 32, 3), value * 10, dtype=np.uint8))
    writer.release()

    reviewer = MaskReviewer(data, "train", [9, 0], 1, source_video=video)
    try:
        reviewer.load()
        assert reviewer.display_image.shape == (24, 32, 3)
        assert 85 <= float(reviewer.display_image.mean()) <= 95
        assert reviewer.render().shape == (78, 64, 3)
        reviewer.index = 1
        reviewer.load()
        assert float(reviewer.display_image.mean()) <= 5
    finally:
        reviewer.capture.release()


def test_color_prior_iou_uses_red_and_white_cues_near_the_road():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    labels = np.zeros((64, 64), dtype=np.uint8)
    labels[20:45, 10:55] = 1
    labels[20:45, 7:10] = 2
    labels[20:45, 55:58] = 3
    image[20:45, 7:10] = (230, 230, 230)
    image[20:45, 55:58] = (30, 30, 180)

    scores = color_prior_iou(image, labels)

    assert scores["divider_color_iou"] == 1.0
    assert scores["forbidden_color_iou"] == 1.0


def test_obstacle_sequence_summary_stratifies_corners_and_blocked_paths():
    rows = [
        {"source_frame": "10", "path_source": "road_center", "state": "avoid",
         "obstacle_iou": "0.5", "detected": "1", "path_hit": "0",
         "boundary_hit": "0", "road_support": "0.9"},
        {"source_frame": "20", "path_source": "blocked", "state": "stop:path_blocked",
         "obstacle_iou": "0.2", "detected": "0", "path_hit": "1",
         "boundary_hit": "0", "road_support": "0.0"},
        {"source_frame": "30", "path_source": "road_center", "state": "follow",
         "obstacle_iou": "0.1", "detected": "0", "path_hit": "1",
         "boundary_hit": "1", "road_support": "0.7"},
    ]

    result = summarize(rows, {10: 0.2, 20: -0.3, 30: 0.0}, 0.18)

    assert [row["group"] for row in result] == ["all", "corner", "straight"]
    assert result[1]["frames"] == 2
    assert result[1]["blocked_count"] == 1
    assert result[1]["path_hit_count"] == 0
    assert result[2]["boundary_hit_count"] == 1


def test_track_semantics_remap_swaps_red_forbidden_and_white_divider_ids():
    source = np.array([[0, 1, 2], [3, 4, 2]], dtype=np.uint8)

    remapped = remap_track_semantics(source)

    assert remapped.tolist() == [[0, 1, 3], [2, 4, 3]]


def test_geometry_cleaner_keeps_bottom_connected_lane_and_nearby_boundaries():
    labels = np.zeros((64, 64), dtype=np.uint8)
    labels[20:64, 26:39] = 1
    labels[3:7, 3:7] = 1  # disconnected road-like wall patch
    labels[30:40, 24] = 2
    labels[1:5, 55:60] = 2  # distant divider-like ceiling patch
    labels[30:40, 40:45] = 3
    labels[0:4, 0:4] = 3  # distant red spill
    labels[45:50, 30:35] = 4

    cleaned, metrics = clean_lane_mask(labels)

    assert np.all(cleaned[20:45, 26:39] == 1)
    assert np.all(cleaned[50:64, 26:39] == 1)
    assert np.all(cleaned[3:7, 3:7] == 0)
    assert np.all(cleaned[30:40, 24] == 2)
    assert np.all(cleaned[1:5, 55:60] == 0)
    assert np.all(cleaned[30:40, 40:45] == 3)
    assert np.all(cleaned[0:4, 0:4] == 0)
    assert np.all(cleaned[45:50, 30:35] == 4)
    assert metrics["road_anchor_fallback"] == 0


def test_runtime_track_color_swap_preserves_other_classes_and_source():
    source = np.array([[0, 1, 2], [3, 4, 2]], dtype=np.uint8)

    swapped = swap_track_color_classes(source)

    assert swapped.tolist() == [[0, 1, 3], [2, 4, 3]]
    assert source.tolist() == [[0, 1, 2], [3, 4, 2]]


def test_color_refinement_is_local_to_existing_boundary_support():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    labels = np.zeros((64, 64), dtype=np.uint8)
    labels[20:45, 10:55] = 1
    labels[20:45, 45:48] = 3
    labels[20:45, 8:10] = 2
    # BGR red lies in the high-hue tail after conversion to OpenCV HSV.
    image[20:45, 40:45] = (30, 30, 180)
    image[20:45, 10:13] = (230, 230, 230)
    image[2:8, 2:8] = (30, 30, 180)

    refined, red_count, white_count = refine_mask(
        image, labels, red_radius=8, white_radius=5,
        red_hue_min=158, red_sat_min=72,
        white_sat_max=55, white_value_min=150)

    assert red_count > 0 and white_count > 0
    assert np.all(refined[25:40, 40:45] == 3)
    assert np.all(refined[25:40, 10:13] == 2)
    assert np.all(refined[2:8, 2:8] == 0)
    assert np.array_equal(labels[25:40, 40:45], np.ones((15, 5), dtype=np.uint8))


def test_fallback_only_replaces_a_blocked_path_with_confident_valid_lane():
    blocked = LaneEstimate(False, 112, 112, 0, 0, 0, "blocked")
    valid = LaneEstimate(True, 82, 91, -0.2, 0.1, 0.6, "road_center")
    lost = LaneEstimate(False, 112, 112, 0, 0, 0, "lost")
    weak = LaneEstimate(True, 82, 91, -0.2, 0.1, 0.2, "road_center")

    assert fallback_lane_is_usable(blocked, valid)
    assert not fallback_lane_is_usable(blocked, valid, primary_obstacle_risk=0.2)
    assert not fallback_lane_is_usable(blocked, valid,
                                       primary_obstacle_detected=True)
    assert not fallback_lane_is_usable(valid, valid)
    assert not fallback_lane_is_usable(lost, valid)
    assert not fallback_lane_is_usable(blocked, weak)


def test_revalidation_moves_a_temporally_smoothed_path_back_inside_white_boundary():
    road = np.zeros((224, 224), dtype=np.uint8)
    road[90:, 42:182] = 255
    divider = np.zeros_like(road)
    divider[90:, 36:42] = 255
    divider[90:, 182:188] = 255
    forbidden = np.zeros_like(road)
    forbidden[90:, :36] = 255
    forbidden[90:, 188:] = 255
    obstacle = np.zeros_like(road)
    masks = {"road": road, "divider": divider,
             "forbidden": forbidden, "obstacle": obstacle}
    tracking = {"bottom_ratio": 0.93, "roi_top_ratio": 0.45,
                "min_mask_pixels": 35, "vehicle_half_width": 10,
                "far_vehicle_half_width": 5, "obstacle_margin": 0,
                "divider_is_boundary": True}
    raw = LaneEstimate(True, 110, 110, 0, 0, 1.0, "road_center",
                       (0.0, 0.0, 110.0))
    shifted = translate_lane_path(raw, 80)

    assert smoothed_path_has_clearance(raw, masks, tracking, 0.62)
    assert not smoothed_path_has_clearance(shifted, masks, tracking, 0.62)
    checked = revalidate_smoothed_path(shifted, masks, tracking, 0.62)

    assert checked.valid
    assert checked.source == "avoid"
    assert checked.target_x < shifted.target_x
    assert smoothed_path_has_clearance(checked, masks, tracking, 0.62)
    look_y, near_y = round(224 * 0.62), round(224 * 0.93)
    span = near_y - look_y
    for y in range(look_y, near_y + 1):
        center = int(round(np.polyval(checked.coefficients, y)))
        t = (y - look_y) / float(span)
        half = round(5 + (10 - 5) * t)
        assert not np.any(divider[y, center - half:center + half + 1])
        assert not np.any(forbidden[y, center - half:center + half + 1])


def test_lane_path_translation_keeps_targets_and_curve_aligned():
    lane = LaneEstimate(True, 80.0, 112.0, 0.2, 0.1, 0.8,
                        "road_center", (0.001, -0.2, 90.0))
    offset = 7.5

    shifted = translate_lane_path(lane, offset)

    assert shifted.target_x == lane.target_x + offset
    assert shifted.near_x == lane.near_x + offset
    assert np.isclose(np.polyval(shifted.coefficients, 120),
                      np.polyval(lane.coefficients, 120) + offset)
    assert np.isclose(np.polyval(lane.coefficients, 120),
                      np.polyval((0.001, -0.2, 90.0), 120))


def test_fallback_allows_an_off_path_obstacle_but_rejects_one_on_detour():
    blocked = LaneEstimate(False, 112, 112, 0, 0, 0, "blocked")
    detour = LaneEstimate(True, 82, 82, -0.2, 0.1, 0.6, "road_center")
    off_path_box = [[170.0, 180.0, 180.0, 200.0]]
    on_path_box = [[76.0, 180.0, 88.0, 200.0]]

    assert fallback_lane_is_usable(
        blocked, detour, primary_obstacle_risk=0.7,
        primary_obstacle_detected=True, primary_obstacle_boxes=off_path_box,
        frame_shape=(224, 224))
    assert not fallback_lane_is_usable(
        blocked, detour, primary_obstacle_risk=0.0,
        primary_obstacle_detected=True, primary_obstacle_boxes=on_path_box,
        frame_shape=(224, 224))
    assert not fallback_lane_is_usable(
        blocked, detour, primary_obstacle_boxes=off_path_box,
        frame_shape=(224, 224), fallback_obstacle_risk=0.2)


def test_high_resolution_obstacle_pass_triggers_only_on_large_lower_scene_blob():
    mask = np.zeros((224, 224), dtype=np.uint8)
    assert not obstacle_refinement_needed(mask, 35)
    mask[130:140, 100:110] = 255
    assert obstacle_refinement_needed(mask, 35)
    mask[:] = 0
    mask[30:40, 100:110] = 255
    assert not obstacle_refinement_needed(mask, 35)
    mask[:] = 0
    mask[130:140, 2:12] = 255
    assert not obstacle_refinement_needed(mask, 35)
    assert obstacle_refinement_needed(mask, 0)


def test_review_header_renders_temporal_scores(tmp_path):
    audit = {0: {
        "flow_agreement": "0.95",
        "road_temporal_iou": "0.96",
        "divider_temporal_iou": "0.87",
        "forbidden_temporal_iou": "0.62",
        "flags": "forbidden_temporal_iou_low_0.62",
    }}
    reviewer = MaskReviewer(tmp_path, "train", [0], 3, audit)
    reviewer.image = np.zeros((224, 224, 3), dtype=np.uint8)
    reviewer.mask = np.zeros((224, 224), dtype=np.uint8)
    reviewer.frame_id = 0

    rendered = reviewer.render()

    assert rendered.shape == (502, 896, 3)
    assert cv2.countNonZero(cv2.cvtColor(rendered[:54], cv2.COLOR_BGR2GRAY)) > 0
