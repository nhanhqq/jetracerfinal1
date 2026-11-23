import unittest

import numpy as np

from yolo_lane_following.control import (AdaptiveController,
                                         high_speed_control_config,
                                         is_motor_command_state)
from yolo_lane_following.geometry import (LaneEstimate, estimate_lane,
                                          filter_small_components, obstacle_risk,
                                          plan_semantic_lane)
from yolo_lane_following.semantic_perception import (ConsecutiveRiskGate,
                                                     filter_unconfirmed_obstacles)


CFG = dict(kp=0.9, ki=0.02, kd=0.05, heading_gain=0.3, max_steering=0.82,
           max_steering_step=0.16, throttle_min=0.09, throttle_cruise=0.18,
           throttle_max=0.24, throttle_step_up=0.008, throttle_step_down=0.035,
           curve_slowdown=0.62, low_confidence_slowdown=0.55,
           emergency_obstacle_ratio=0.78, obstacle_slow_ratio=0.58,
           avoidance_speed_scale=0.45,
           reverse_neutral_time=0.10, reverse_time=0.20,
           max_lost_frames=3)


class GeometryTests(unittest.TestCase):
    def test_obstacle_component_filter_removes_only_smaller_speckles(self):
        mask = np.zeros((32, 32), np.uint8)
        mask[2:4, 2:4] = 255
        mask[10:14, 10:14] = 255
        filtered = filter_small_components(mask, 8)
        self.assertEqual(int(np.count_nonzero(filtered[2:4, 2:4])), 0)
        self.assertEqual(int(np.count_nonzero(filtered[10:14, 10:14])), 16)

    def test_obstacle_risk_requires_three_consecutive_frames(self):
        gate = ConsecutiveRiskGate(3)
        self.assertEqual([gate.update(True), gate.update(True)], [False, False])
        self.assertFalse(gate.update(False))
        self.assertEqual([gate.update(True), gate.update(True), gate.update(True)],
                         [False, False, True])

    def test_obstacle_debounce_keeps_off_path_and_urgent_components(self):
        mask = np.zeros((224, 224), np.uint8)
        mask[150:180, 100:124] = 255  # on-path, not yet urgent
        mask[150:180, 8:28] = 255     # off-path
        first = filter_unconfirmed_obstacles(mask, 112, 0.58, False)
        self.assertEqual(int(np.count_nonzero(first[150:180, 100:124])), 0)
        self.assertGreater(int(np.count_nonzero(first[150:180, 8:28])), 0)
        self.assertEqual(int(np.count_nonzero(
            filter_unconfirmed_obstacles(mask, 112, 0.58, True))),
            int(np.count_nonzero(mask)))

        urgent = np.zeros_like(mask)
        urgent[190:215, 100:124] = 255
        kept = filter_unconfirmed_obstacles(urgent, 112, 0.58, False)
        self.assertGreater(int(np.count_nonzero(kept)), 0)

    def test_vertical_divider_centres_camera(self):
        divider = np.zeros((224, 224), np.uint8); divider[100:, 110:114] = 255
        lane = estimate_lane(divider, np.zeros_like(divider))
        self.assertTrue(lane.valid)
        self.assertAlmostEqual(lane.target_x, 111.5, delta=1.0)

    def test_dashed_divider_is_fit_as_one_continuous_path(self):
        divider = np.zeros((224, 224), np.uint8)
        # One dashed, gently curving marking plus a tempting unrelated blob.
        for y in range(102, 220, 16):
            x = int(112 + (220 - y) * 0.18)
            divider[y:y + 8, x - 2:x + 3] = 255
        divider[155:190, 35:42] = 255
        lane = estimate_lane(divider, np.zeros_like(divider))
        self.assertTrue(lane.valid)
        self.assertGreater(lane.target_x, 120)
        self.assertLess(lane.target_x, 140)

    def test_three_parallel_dividers_selects_the_spatial_middle(self):
        divider = np.zeros((224, 224), np.uint8)
        # The camera-facing orange divider is centred between two tempting
        # parallel edge markings.  Divider mode must not select either edge.
        for x in (38, 112, 186):
            divider[96:224, x - 2:x + 3] = 255
        lane = estimate_lane(divider, np.zeros_like(divider), target_mode="divider")
        self.assertTrue(lane.valid)
        self.assertAlmostEqual(lane.target_x, 112.0, delta=2.0)

    def test_strict_divider_mode_does_not_invent_lane_from_road(self):
        road = np.zeros((224, 224), np.uint8); road[100:, 30:190] = 255
        self.assertFalse(estimate_lane(np.zeros_like(road), road, target_mode="divider").valid)

    def test_only_obstacle_on_path_has_risk(self):
        self.assertGreater(obstacle_risk([[95, 120, 130, 215]], 224, 224, 112), 0.7)
        self.assertEqual(obstacle_risk([[0, 120, 20, 215]], 224, 224, 112), 0.0)

    def test_semantic_planner_avoids_obstacle_without_entering_forbidden(self):
        road = np.zeros((224, 224), np.uint8); road[90:, 24:200] = 255
        divider = np.zeros_like(road); divider[90:, 110:114] = 255
        forbidden = np.zeros_like(road); forbidden[90:, :24] = 255; forbidden[90:, 200:] = 255
        obstacle = np.zeros_like(road); obstacle[120:205, 92:132] = 255
        lane = plan_semantic_lane(divider, road, forbidden, obstacle)
        self.assertTrue(lane.valid)
        self.assertEqual(lane.source, "avoid")
        self.assertTrue(lane.target_x < 88 or lane.target_x > 136)

    def test_obstacle_class_overrides_any_visual_background(self):
        for background in ("road", "divider", "forbidden"):
            road = np.zeros((224, 224), np.uint8); road[90:, 24:200] = 255
            divider = np.zeros_like(road); divider[90:, 110:114] = 255
            forbidden = np.zeros_like(road); forbidden[90:, :24] = 255; forbidden[90:, 200:] = 255
            obstacle = np.zeros_like(road); obstacle[120:205, 96:128] = 255
            # Semantic output is single-class per pixel. Simulate an obstacle
            # replacing whichever background class its colour resembles.
            if background == "road":
                road[obstacle > 0] = 0
            elif background == "divider":
                divider[obstacle > 0] = 0
                divider[90:120, 110:114] = 255
            else:
                forbidden[obstacle > 0] = 0
            lane = plan_semantic_lane(divider, road, forbidden, obstacle)
            self.assertIn(lane.source, ("avoid", "blocked"), background)

    def test_obstacle_touching_path_corridor_triggers_risk(self):
        risk = obstacle_risk([[145, 135, 166, 215]], 224, 224, 112)
        self.assertGreaterEqual(risk, CFG["obstacle_slow_ratio"])

    def test_semantic_planner_stops_when_white_shoulders_leave_no_clearance(self):
        road = np.zeros((224, 224), np.uint8); road[90:, 94:130] = 255
        divider = np.zeros_like(road); divider[90:, 110:114] = 255
        forbidden = np.zeros_like(road); forbidden[90:, :108] = 255; forbidden[90:, 116:] = 255
        lane = plan_semantic_lane(divider, road, forbidden, np.zeros_like(road))
        self.assertFalse(lane.valid)

    def test_real_track_white_divider_is_a_hard_boundary_during_avoidance(self):
        road = np.zeros((224, 224), np.uint8); road[90:, 42:182] = 255
        divider = np.zeros_like(road)
        divider[90:, 36:42] = 255; divider[90:, 182:188] = 255
        forbidden = np.zeros_like(road)
        forbidden[90:, :36] = 255; forbidden[90:, 188:] = 255
        obstacle = np.zeros_like(road); obstacle[125:205, 94:130] = 255
        centre = estimate_lane(divider, road, target_mode="road")
        lane = plan_semantic_lane(divider, road, forbidden, obstacle,
                                  vehicle_half_width=10, divider_lane=centre,
                                  divider_is_boundary=True)
        self.assertTrue(lane.valid)
        self.assertEqual(lane.source, "avoid")
        self.assertTrue(lane.target_x < 86 or lane.target_x > 138)

    def test_real_track_will_not_follow_a_white_line_as_a_drivable_lane(self):
        road = np.zeros((224, 224), np.uint8); road[90:, 48:180] = 255
        divider = np.zeros_like(road); divider[90:, 42:48] = 255
        forbidden = np.zeros_like(road)
        centre = estimate_lane(divider, road, target_mode="road")
        lane = plan_semantic_lane(divider, road, forbidden, np.zeros_like(road),
                                  divider_lane=centre, divider_is_boundary=True)
        self.assertTrue(lane.valid)
        self.assertEqual(lane.source, "road_center")
        self.assertGreater(lane.target_x, 60.0)
        self.assertLess(lane.target_x, 168.0)

    def test_real_track_obstacle_margin_avoids_undersegmented_object_edge(self):
        road = np.zeros((224, 224), np.uint8); road[90:, 42:182] = 255
        divider = np.zeros_like(road)
        divider[90:, 36:42] = 255; divider[90:, 182:188] = 255
        forbidden = np.zeros_like(road)
        forbidden[90:, :36] = 255; forbidden[90:, 188:] = 255
        # Simulate a slightly undersegmented obstacle whose true edge extends
        # a few pixels beyond the semantic prediction.
        predicted = np.zeros_like(road); predicted[130:195, 101:123] = 255
        true_obstacle = np.zeros_like(road); true_obstacle[130:195, 97:127] = 255
        centre = estimate_lane(divider, road, target_mode="road")
        lane = plan_semantic_lane(divider, road, forbidden, predicted,
                                  vehicle_half_width=10, divider_lane=centre,
                                  divider_is_boundary=True, obstacle_margin=4)
        self.assertTrue(lane.valid)
        self.assertEqual(lane.source, "avoid")
        look_y, near_y = round(224 * 0.62), round(224 * 0.93)
        for y in range(look_y, near_y + 1):
            centre_x = int(round(np.polyval(lane.coefficients, y)))
            ratio = (y - look_y) / float(near_y - look_y)
            half_width = round(5 + 5 * ratio)
            self.assertFalse(np.any(true_obstacle[y, centre_x - half_width:
                                                     centre_x + half_width + 1]))


class ControlTests(unittest.TestCase):
    def test_fast_profile_removes_automatic_speed_scaling_but_keeps_blocked_stop(self):
        fast = high_speed_control_config(
            dict(CFG, geometry_avoidance=True, throttle_limit_max=1.0), 1.0)
        self.assertEqual(fast["throttle_max"], 1.0)
        self.assertEqual(fast["curve_slowdown"], 0.0)
        self.assertEqual(fast["low_confidence_slowdown"], 1.0)
        self.assertEqual(fast["avoidance_speed_scale"], 1.0)
        self.assertEqual(fast["corner_throttle"], 1.0)

        controller = AdaptiveController(fast)
        sharp_corner = LaneEstimate(True, 180, 170, 0.8, 0.7, 0.3, "avoid")
        command = controller.update(sharp_corner, 0.9, 224, 0.1)
        self.assertEqual(command.throttle, 1.0)

        blocked = LaneEstimate(False, 112, 112, 0.0, 0.0, 0.0, "blocked")
        stop = controller.update(blocked, 0.0, 224, 0.1)
        self.assertEqual(stop.state, "stop:path_blocked")
        self.assertEqual(stop.throttle, 0.0)

    def test_fast_profile_does_not_mutate_source_config_and_caps_normalized_throttle(self):
        source = dict(CFG, throttle_limit_min=0.08, throttle_limit_max=1.1)
        fast = high_speed_control_config(source, 2.0)
        self.assertEqual(source["throttle_max"], CFG["throttle_max"])
        self.assertEqual(fast["throttle_max"], 1.0)

    def test_fast_profile_holds_speed_through_brief_lane_dropout(self):
        fast = high_speed_control_config(
            dict(CFG, geometry_avoidance=True, throttle_limit_max=1.0), 1.0)
        ctl = AdaptiveController(fast)
        lane = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        for _ in range(12):
            moving = ctl.update(lane, 0, 224, 0.05)
        lost = LaneEstimate(False, 112, 112, 0, 1, 0, "lost")
        dropout = ctl.update(lost, 0, 224, 0.05)
        self.assertEqual(moving.throttle, 1.0)
        self.assertEqual(dropout.state, "slow:lane_dropout")
        self.assertEqual(dropout.throttle, 1.0)

    def test_fast_profile_reverses_briefly_then_resumes_only_after_lane_returns(self):
        fast = high_speed_control_config(
            dict(CFG, geometry_avoidance=True, throttle_limit_max=1.0), 1.0)
        ctl = AdaptiveController(fast)
        lane = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        ctl.update(lane, 0, 224, 0.05)
        lost = LaneEstimate(False, 112, 112, 0, 1, 0, "lost")
        for _ in range(CFG["max_lost_frames"] + 1):
            command = ctl.update(lost, 0, 224, 0.05, escape_steering=1.0)
        self.assertEqual(command.state, "neutral:lane_recovery")
        self.assertEqual(command.throttle, 0.0)

        command = ctl.update(lost, 0, 224, 0.05, escape_steering=1.0)
        self.assertEqual(command.state, "neutral:lane_recovery")
        command = ctl.update(lost, 0, 224, 0.05, escape_steering=1.0)
        self.assertEqual(command.state, "reverse:lane_recovery")
        self.assertEqual(command.throttle, -0.18)
        self.assertLess(command.steering, 0.0)
        self.assertTrue(is_motor_command_state(command.state))

        # Reacquisition interrupts reverse, inserts neutral, then normal
        # closed-loop following resumes; no timed forward blind drive occurs.
        command = ctl.update(lane, 0, 224, 0.05)
        self.assertEqual(command.state, "neutral:lane_recovery")
        self.assertEqual(command.throttle, 0.0)
        command = ctl.update(lane, 0, 224, 0.05)
        self.assertEqual(command.state, "follow")
        self.assertGreater(command.throttle, 0.0)

    def test_fast_profile_stops_if_short_reverse_does_not_reacquire_lane(self):
        fast = high_speed_control_config(
            dict(CFG, geometry_avoidance=True, throttle_limit_max=1.0), 1.0)
        ctl = AdaptiveController(fast)
        lane = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        ctl.update(lane, 0, 224, 0.05)
        lost = LaneEstimate(False, 112, 112, 0, 1, 0, "lost")
        for _ in range(CFG["max_lost_frames"] + 1):
            command = ctl.update(lost, 0, 224, 0.05, escape_steering=-1.0)
        # Finish neutral-before-reverse and the short reverse pulse.
        for _ in range(8):
            command = ctl.update(lost, 0, 224, 0.05, escape_steering=-1.0)
        self.assertEqual(command.state, "stop:lane_lost")
        self.assertEqual(command.throttle, 0.0)
        command = ctl.update(lost, 0, 224, 0.05, escape_steering=-1.0)
        self.assertEqual(command.state, "stop:lane_lost")

    def test_fast_profile_never_reverses_a_geometry_blocked_path(self):
        fast = high_speed_control_config(
            dict(CFG, geometry_avoidance=True, throttle_limit_max=1.0), 1.0)
        ctl = AdaptiveController(fast)
        lane = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        ctl.update(lane, 0, 224, 0.05)
        blocked = LaneEstimate(False, 112, 112, 0, 1, 0, "blocked")
        command = ctl.update(blocked, 0, 224, 0.05, escape_steering=1.0)
        self.assertEqual(command.state, "stop:path_blocked")
        self.assertEqual(command.throttle, 0.0)

    def test_motor_gate_allows_recovery_but_rejects_obstacle_reverse(self):
        for state in ("follow", "avoid:obstacle", "neutral:obstacle",
                      "neutral:white", "reverse:white",
                      "reacquire:road"):
            self.assertTrue(is_motor_command_state(state), state)
        for state in ("reverse:obstacle", "stop:lane_lost", "stop:path_blocked",
                      "slow:lane_dropout"):
            self.assertFalse(is_motor_command_state(state), state)

    def test_live_throttle_limit_scales_all_forward_modes(self):
        cfg = dict(CFG, obstacle_avoid_throttle=0.16, recovery_throttle=0.11,
                   lane_reacquire_throttle=0.10, reverse_throttle=0.11,
                   throttle_limit_min=0.08, throttle_limit_max=0.60)
        ctl = AdaptiveController(cfg)
        applied = ctl.set_throttle_limit(0.48)
        self.assertEqual(applied, 0.48)
        self.assertAlmostEqual(ctl.cfg["throttle_cruise"], 0.36)
        self.assertAlmostEqual(ctl.cfg["obstacle_avoid_throttle"], 0.32)
        self.assertAlmostEqual(ctl.cfg["recovery_throttle"], 0.22)
        self.assertAlmostEqual(ctl.cfg["lane_reacquire_throttle"], 0.20)
        self.assertEqual(ctl.cfg["reverse_throttle"], 0.11)

    def test_live_throttle_limit_is_hard_clamped(self):
        cfg = dict(CFG, obstacle_avoid_throttle=0.16, recovery_throttle=0.11,
                   lane_reacquire_throttle=0.10, reverse_throttle=0.11,
                   throttle_limit_min=0.08, throttle_limit_max=0.60)
        ctl = AdaptiveController(cfg)
        self.assertEqual(ctl.set_throttle_limit(2.0), 0.60)
        self.assertLessEqual(ctl.cfg["throttle_cruise"], 0.60)
        self.assertLessEqual(ctl.cfg["obstacle_avoid_throttle"], 0.60)
        self.assertEqual(ctl.set_throttle_limit(0.01), 0.08)
        self.assertLessEqual(ctl.cfg["reverse_throttle"], 0.08)

    def test_steering_and_throttle_are_automatic(self):
        ctl = AdaptiveController(CFG)
        lane = LaneEstimate(True, 160, 150, 0.1, 0.1, 1.0, "divider")
        cmd = ctl.update(lane, 0.0, 224, 0.05)
        self.assertGreater(cmd.steering, 0)
        self.assertGreater(cmd.throttle, 0)

    def test_right_turn_anticipation_only_increases_right_turn_in(self):
        cfg = dict(CFG, kd=0.0, steering_target_alpha=1.0,
                   steering_rate=100.0, right_turn_anticipation_scale=1.10)
        right = LaneEstimate(True, 145, 112, 0.0, 0.0, 1.0, "divider")
        left = LaneEstimate(True, 79, 112, 0.0, 0.0, 1.0, "divider")
        anticipated_right = AdaptiveController(dict(cfg)).update(right, 0.0, 224, 0.05)
        base_right = AdaptiveController(dict(cfg, right_turn_anticipation_scale=1.0)).update(right, 0.0, 224, 0.05)
        anticipated_left = AdaptiveController(dict(cfg)).update(left, 0.0, 224, 0.05)
        base_left = AdaptiveController(dict(cfg, right_turn_anticipation_scale=1.0)).update(left, 0.0, 224, 0.05)
        self.assertAlmostEqual(anticipated_right.steering, base_right.steering * 1.10)
        self.assertAlmostEqual(anticipated_left.steering, base_left.steering)

    def test_semantic_detour_uses_path_target_instead_of_full_lock_latch(self):
        cfg = dict(CFG, lane_only=False, geometry_avoidance=True,
                   obstacle_slow_ratio=0.50, max_steering_step=1.0,
                   steering_target_alpha=1.0)
        ctl = AdaptiveController(cfg)
        detour = LaneEstimate(True, 70, 78, -0.2, 0.1, 0.8, "avoid")
        cmd = ctl.update(detour, 0.8, 224, 0.05, escape_steering=1.0)
        self.assertEqual(cmd.state, "avoid")
        self.assertLess(cmd.steering, 0.0)
        self.assertIsNone(ctl.maneuver)

    def test_semantic_blocked_path_stops_instead_of_reacquiring_outside_lane(self):
        cfg = dict(CFG, lane_only=False, geometry_avoidance=True,
                   lane_reacquire_throttle=0.20)
        ctl = AdaptiveController(cfg)
        ctl.seen_lane = True
        ctl.last_throttle = 0.30
        blocked = LaneEstimate(False, 112, 112, 0.0, 0.0, 0.0, "blocked")
        cmd = ctl.update(blocked, 0.9, 224, 0.05, escape_steering=1.0)
        self.assertEqual(cmd.state, "stop:path_blocked")
        self.assertEqual(cmd.throttle, 0.0)
        self.assertIsNone(ctl.maneuver)

    def test_straight_reaches_higher_target_than_curve(self):
        cfg = dict(CFG, throttle_cruise=0.23, throttle_max=0.32,
                   throttle_step_up=1.0, throttle_step_down=1.0,
                   straight_boost_start=0.06, straight_boost_end=0.22)
        straight_ctl = AdaptiveController(cfg)
        straight = LaneEstimate(True, 112, 112, 0.0, 0.0, 1.0, "divider")
        straight_cmd = straight_ctl.update(straight, 0.0, 224, 0.05)
        curve_ctl = AdaptiveController(dict(cfg))
        curve = LaneEstimate(True, 145, 120, 0.25, 0.35, 1.0, "divider")
        curve_cmd = curve_ctl.update(curve, 0.0, 224, 0.05)
        self.assertAlmostEqual(straight_cmd.throttle, 0.32)
        # High-speed control must retain a speed margin in a sharp curve.
        self.assertLess(curve_cmd.throttle, straight_cmd.throttle)

    def test_filtered_steering_reversal_does_not_snap(self):
        cfg = dict(CFG, steering_target_alpha=0.60, max_steering_step=0.16)
        ctl = AdaptiveController(cfg)
        right = LaneEstimate(True, 180, 150, 0.2, 0.1, 1.0, "divider")
        left = LaneEstimate(True, 44, 74, -0.2, 0.1, 1.0, "divider")
        first = ctl.update(right, 0.0, 224, 0.05)
        second = ctl.update(left, 0.0, 224, 0.05)
        self.assertLessEqual(abs(second.steering - first.steering), 0.16 + 1e-9)

    def test_time_based_steering_slew_is_fps_independent(self):
        cfg = dict(CFG, steering_rate=1.6, steering_target_alpha=1.0, kd=0.0)
        lane = LaneEstimate(True, 200, 160, 0.3, 0.1, 1.0, "divider")
        slow = AdaptiveController(dict(cfg)).update(lane, 0.0, 224, 0.10)
        fast_ctl = AdaptiveController(dict(cfg))
        fast_ctl.update(lane, 0.0, 224, 0.05)
        fast = fast_ctl.update(lane, 0.0, 224, 0.05)
        self.assertAlmostEqual(slow.steering, fast.steering, places=6)

    def test_close_obstacle_drives_forward_then_returns_to_divider(self):
        ctl = AdaptiveController(CFG)
        lane = LaneEstimate(True, 160, 112, 0, 0, 1, "avoid")
        avoid = ctl.update(lane, 0.9, 224, 0.05, escape_steering=-1.0)
        self.assertGreater(avoid.throttle, 0)
        self.assertEqual(avoid.state, "avoid:obstacle")
        self.assertLess(avoid.steering, 0)
        divider = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        for _ in range(45):
            avoid = ctl.update(divider, 0.0, 224, 0.05)
        self.assertEqual(avoid.state, "follow")

    def test_obstacle_forward_throttle_is_ramped(self):
        ctl = AdaptiveController(dict(CFG, obstacle_avoid_throttle=0.18,
                                      maneuver_throttle_step_up=0.03))
        lane = LaneEstimate(True, 160, 112, 0, 0, 1, "avoid")
        first = ctl.update(lane, 0.9, 224, 0.05, escape_steering=-1.0)
        second = ctl.update(lane, 0.9, 224, 0.05, escape_steering=-1.0)
        self.assertAlmostEqual(first.throttle, 0.03)
        self.assertAlmostEqual(second.throttle, 0.06)

    def test_obstacle_avoidance_times_out_without_divider(self):
        ctl = AdaptiveController(dict(CFG, obstacle_avoid_time=0.10,
                                      obstacle_avoid_max_time=0.25))
        locked = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        ctl.update(locked, 0.0, 224, 0.05)
        blocked = LaneEstimate(False, 112, 112, 0, 1, 0, "blocked")
        stopped = None
        for _ in range(4):
            stopped = ctl.update(blocked, 0.9, 224, 0.10, escape_steering=-1.0)
            if stopped.state == "stop:obstacle_no_divider":
                break
        self.assertEqual(stopped.state, "stop:obstacle_no_divider")
        self.assertEqual(stopped.throttle, 0.0)
        still_stopped = ctl.update(blocked, 0.9, 224, 0.10, escape_steering=-1.0)
        self.assertFalse(is_motor_command_state(still_stopped.state))
        self.assertEqual(still_stopped.throttle, 0.0)
        for _ in range(10):
            still_stopped = ctl.update(blocked, 0.9, 224, 0.10,
                                       escape_steering=-1.0)
            self.assertEqual(still_stopped.state, "stop:obstacle_no_divider")
            self.assertEqual(still_stopped.throttle, 0.0)
        divider = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        resumed = ctl.update(divider, 0.0, 224, 0.10)
        self.assertEqual(resumed.state, "follow")
        self.assertGreater(resumed.throttle, 0.0)

    def test_obstacle_hold_uses_wall_clock_time_at_low_fps(self):
        ctl = AdaptiveController(dict(CFG, obstacle_avoid_time=0.6))
        lane = LaneEstimate(True, 160, 112, 0, 0, 1, "avoid")
        cmd = ctl.update(lane, 0.9, 224, 0.4, escape_steering=-1.0)
        self.assertEqual(cmd.state, "avoid:obstacle")
        divider = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        cmd = ctl.update(divider, 0.0, 224, 0.4)
        self.assertEqual(cmd.state, "avoid:obstacle")
        cmd = ctl.update(divider, 0.0, 224, 0.4)
        self.assertEqual(cmd.state, "follow")

    def test_white_left_drives_forward_and_steers_right(self):
        ctl = AdaptiveController(CFG)
        lane = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        cmd = ctl.update(lane, 0.0, 224, 0.05, forbidden_left=0.30, forbidden_right=0.02)
        self.assertGreater(cmd.throttle, 0)
        self.assertGreater(cmd.steering, 0)
        self.assertEqual(cmd.state, "avoid:white")

    def test_single_front_white_frame_never_reverses(self):
        ctl = AdaptiveController(dict(CFG, white_front_reverse_threshold=0.58,
                                      white_front_reverse_frames=2))
        lane = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        cmd = ctl.update(lane, 0.0, 224, 0.05, forbidden_front=0.80)
        self.assertGreater(cmd.throttle, 0)
        self.assertEqual(cmd.state, "follow")

    def test_repeated_front_white_reverses_briefly(self):
        ctl = AdaptiveController(dict(CFG, white_front_reverse_threshold=0.58,
                                      white_front_reverse_frames=2))
        lane = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        first = ctl.update(lane, 0.0, 224, 0.05, escape_steering=-1.0,
                           forbidden_front=0.80)
        second = ctl.update(lane, 0.0, 224, 0.05, escape_steering=-1.0,
                            forbidden_front=0.80)
        self.assertGreater(first.throttle, 0)
        self.assertEqual(second.state, "neutral:white")
        reverse = None
        for _ in range(3):
            reverse = ctl.update(lane, 0.0, 224, 0.15, escape_steering=-1.0,
                                 forbidden_front=0.80)
            if reverse.state == "reverse:white":
                break
        self.assertEqual(reverse.state, "reverse:white")
        self.assertLess(reverse.throttle, 0)

    def test_normal_road_never_commands_reverse(self):
        ctl = AdaptiveController(CFG)
        lane = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        for _ in range(30):
            cmd = ctl.update(lane, 0.0, 224, 0.05)
            self.assertGreaterEqual(cmd.throttle, 0)
            self.assertEqual(cmd.state, "follow")

    def test_obstacle_preempts_active_white_recovery(self):
        ctl = AdaptiveController(CFG)
        divider = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        ctl.update(divider, 0.0, 224, 0.05, forbidden_left=0.30)
        ctl.update(divider, 0.0, 224, 0.25, forbidden_left=0.30)
        avoid = LaneEstimate(True, 160, 112, 0, 0, 1, "avoid")
        cmd = ctl.update(avoid, 0.9, 224, 0.05, forbidden_left=0.30,
                         escape_steering=-1.0)
        self.assertEqual(cmd.state, "avoid:obstacle")
        self.assertLess(cmd.steering, 0)

    def test_persistent_white_mask_does_not_latch_forever(self):
        ctl = AdaptiveController(CFG)
        lane = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        ctl.update(lane, 0.0, 224, 0.05, forbidden_left=0.30)
        ctl.update(lane, 0.0, 224, 0.25, forbidden_left=0.30)
        ctl.update(lane, 0.0, 224, 0.40, forbidden_left=0.30)
        cmd = ctl.update(lane, 0.0, 224, 0.40, forbidden_left=0.30)
        self.assertEqual(cmd.state, "follow")

    def test_blocked_obstacle_uses_wider_side_hint(self):
        ctl = AdaptiveController(CFG)
        locked = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        ctl.update(locked, 0.0, 224, 0.05)
        lane = LaneEstimate(False, 112, 112, 0, 1, 0, "blocked")
        cmd = ctl.update(lane, 0.9, 224, 0.05, escape_steering=-1.0)
        self.assertLess(cmd.steering, 0)
        self.assertEqual(cmd.state, "avoid:obstacle")
        self.assertGreater(cmd.throttle, 0)

    def test_low_fps_blocked_obstacle_still_moves_forward(self):
        ctl = AdaptiveController(CFG)
        locked = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        ctl.update(locked, 0.0, 224, 0.05)
        lane = LaneEstimate(False, 112, 112, 0, 1, 0, "blocked")
        first = ctl.update(lane, 0.9, 224, 0.4, escape_steering=1.0)
        self.assertEqual(first.state, "avoid:obstacle")
        self.assertGreater(first.throttle, 0)

    def test_obstacle_after_white_reverse_uses_neutral_then_forward(self):
        ctl = AdaptiveController(CFG)
        lane = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        ctl.update(lane, 0.0, 224, 0.05)
        ctl.last_throttle = -0.11
        blocked = LaneEstimate(False, 112, 112, 0, 1, 0, "blocked")
        neutral = ctl.update(blocked, 0.9, 224, 0.05, escape_steering=1.0)
        self.assertEqual(neutral.state, "neutral:obstacle")
        forward = None
        for _ in range(3):
            forward = ctl.update(blocked, 0.9, 224, 0.15, escape_steering=1.0)
            if forward.state == "avoid:obstacle":
                break
        self.assertEqual(forward.state, "avoid:obstacle")
        self.assertGreater(forward.throttle, 0)

    def test_lane_loss_reacquires_toward_remaining_road_after_lock(self):
        ctl = AdaptiveController(CFG)
        locked = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        ctl.update(locked, 0, 224, 0.05)
        lost = LaneEstimate(False, 112, 112, 0, 1, 0, "lost")
        for _ in range(4):
            cmd = ctl.update(lost, 0, 224, 0.05, escape_steering=-1.0)
        self.assertEqual(cmd.state, "reacquire:road")
        self.assertLess(cmd.steering, 0)
        self.assertGreater(cmd.throttle, 0)

    def test_lane_loss_stops_without_any_road_hint(self):
        ctl = AdaptiveController(CFG)
        locked = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        ctl.update(locked, 0, 224, 0.05)
        lost = LaneEstimate(False, 112, 112, 0, 1, 0, "lost")
        for _ in range(4):
            cmd = ctl.update(lost, 0, 224, 0.05)
        self.assertEqual(cmd.state, "stop:lane_lost")

    def test_startup_stays_stopped_without_a_segmented_lane(self):
        ctl = AdaptiveController(CFG)
        lost = LaneEstimate(False, 112, 112, 0, 1, 0, "lost")
        for _ in range(3):
            cmd = ctl.update(lost, 0, 224, 0.05)
            self.assertEqual(cmd.throttle, 0)
            self.assertEqual(cmd.state, "stop:lane_lost")

    def test_first_valid_lane_starts_immediately(self):
        ctl = AdaptiveController(dict(CFG))
        weak = LaneEstimate(True, 112, 112, 0, 0, 0.50, "divider")
        command = ctl.update(weak, 0, 224, 0.05)
        self.assertEqual(command.state, "follow")
        self.assertGreater(command.throttle, 0)

    def test_startup_stays_stopped_until_a_lane_is_segmented(self):
        lost = LaneEstimate(False, 112, 112, 0, 1, 0, "blocked")
        for inputs in (
                dict(forbidden_left=0.8, forbidden_front=0.9),
                dict(obstacle=0.95, escape_steering=-1.0)):
            ctl = AdaptiveController(CFG)
            obstacle = inputs.pop("obstacle", 0.0)
            cmd = ctl.update(lost, obstacle, 224, 0.05, **inputs)
            self.assertEqual(cmd.state, "stop:lane_lost")
            self.assertEqual(cmd.throttle, 0.0)

    def test_short_dropout_does_not_accelerate_blind(self):
        ctl = AdaptiveController(dict(CFG, lane_dropout_throttle_scale=0.65))
        lane = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        for _ in range(4):
            moving = ctl.update(lane, 0, 224, 0.05)
        lost = LaneEstimate(False, 112, 112, 0, 1, 0, "lost")
        dropout = ctl.update(lost, 0, 224, 0.05)
        self.assertLessEqual(dropout.throttle, moving.throttle)
        self.assertEqual(dropout.state, "slow:lane_dropout")

    def test_curve_memory_brakes_fast_and_releases_slowly(self):
        cfg = dict(CFG, throttle_cruise=0.23, throttle_max=0.32,
                   throttle_step_up=1.0, throttle_step_down=1.0,
                   throttle_target_alpha=1.0, curve_load_attack_alpha=0.8,
                   curve_load_release_alpha=0.1)
        ctl = AdaptiveController(cfg)
        straight = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        ctl.update(straight, 0, 224, 0.05)
        curve = LaneEstimate(True, 175, 150, 0.4, 0.7, 1, "divider")
        corner = ctl.update(curve, 0, 224, 0.05)
        exit_cmd = ctl.update(straight, 0, 224, 0.05)
        self.assertLess(corner.throttle, cfg["throttle_max"])
        self.assertLess(exit_cmd.throttle, cfg["throttle_max"])

    def test_good_confidence_allows_max_speed_on_straight(self):
        cfg = dict(CFG, throttle_cruise=0.75, throttle_max=1.0,
                   throttle_step_up=1.0, throttle_step_down=1.0,
                   confidence_full_speed=0.75,
                   straight_boost_start=0.10, straight_boost_end=0.34)
        ctl = AdaptiveController(cfg)
        straight = LaneEstimate(True, 112, 112, 0, 0, 0.75, "divider")
        command = ctl.update(straight, 0, 224, 0.05)
        self.assertAlmostEqual(command.throttle, 1.0)

    def test_runtime_obstacle_risk_reduces_throttle_in_geometry_mode(self):
        cfg = dict(CFG, geometry_avoidance=True,
                   throttle_step_up=1.0, throttle_step_down=1.0,
                   throttle_target_alpha=1.0)
        ctl = AdaptiveController(cfg)
        straight = LaneEstimate(True, 112, 112, 0, 0, 1, "divider")
        clear = ctl.update(straight, 0.0, 224, 0.05)
        hazard = ctl.update(straight, 0.95, 224, 0.05)
        self.assertEqual(clear.state, "follow")
        self.assertEqual(hazard.state, "slow:obstacle")
        self.assertLess(hazard.throttle, clear.throttle)


if __name__ == "__main__":
    unittest.main()
