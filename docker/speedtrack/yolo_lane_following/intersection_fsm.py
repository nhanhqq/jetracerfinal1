"""Latched intersection state machine. Uncertainty stops rather than guesses."""
from dataclasses import dataclass
from typing import Optional

from .decision import choose_branch, normalize_sign
from .smart_city_perception import SmartCityScene


@dataclass
class DrivingIntent:
    mode: str
    maneuver: Optional[str]
    speed_limit: float
    state: str


class IntersectionFSM:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.state = "FOLLOW"
        self.maneuver: Optional[str] = None
        self.clear_frames = 0
        self.stable_frames = 0
        self.turn_elapsed = 0.0
        self.stop_remaining = 0.0
        self.consumed_sign = None
        self.posted_speed_limit = 1.0

    def _line_is_at_stop_point(self, scene: SmartCityScene) -> bool:
        threshold = float(self.cfg.get("stop_line_trigger_y", .78))
        return scene.stop_line_present and scene.stop_line_y >= threshold

    def update(self, scene: SmartCityScene, dt: float) -> DrivingIntent:
        speed = self.cfg["speed"]
        cw = scene.crosswalk
        light = scene.traffic_light or cw.traffic_light
        light_state = light.state if light is not None else "UNKNOWN"
        sign = normalize_sign(scene.sign.locked)
        if scene.sign.locked is None:
            self.consumed_sign = None
        if sign and sign.startswith("SPEED_LIMIT"):
            digits = "".join(ch for ch in sign if ch.isdigit())
            speed_map = self.cfg.get("sign_speed_limits", {})
            self.posted_speed_limit = min(self.posted_speed_limit,
                                          float(speed_map.get(digits, speed_map.get("default", 1.0))))
        if sign == "STOP" and sign != self.consumed_sign and self.state in ("FOLLOW", "APPROACH"):
            self.consumed_sign = sign
            if scene.stop_line_present and not self._line_is_at_stop_point(scene):
                self.state = "APPROACH_STOP_SIGN"
            else:
                self.stop_remaining = float(self.cfg.get("stop_sign_duration_s", 1.5))
                self.state = "STOP_SIGN"
        if self.state == "APPROACH_STOP_SIGN":
            if not scene.stop_line_present or self._line_is_at_stop_point(scene):
                self.stop_remaining = float(self.cfg.get("stop_sign_duration_s", 1.5))
                self.state = "STOP_SIGN"
            else:
                return DrivingIntent("lane", None,
                                     min(speed["decision"], self.posted_speed_limit),
                                     "APPROACH_STOP_SIGN")
        if self.state == "STOP_SIGN":
            self.stop_remaining = max(0.0, self.stop_remaining - max(0.0, dt))
            if self.stop_remaining == 0.0 and light_state != "RED":
                self.state = "FOLLOW"
            return DrivingIntent("stop", None, 0.0, "STOP_SIGN")
        if self.state == "FOLLOW":
            if light_state == "RED":
                if scene.stop_line_present and not self._line_is_at_stop_point(scene):
                    self.state = "APPROACH_RED_LINE"
                    return DrivingIntent("lane", None,
                                         min(speed["decision"], self.posted_speed_limit),
                                         "APPROACH_RED_LINE")
                self.state = "WAIT_LIGHT"
                return DrivingIntent("stop", None, 0.0, "WAIT_RED")
            if cw.present:
                self.state = "APPROACH"
            target_speed = min(speed["cruise"], self.posted_speed_limit)
            if sign == "PEDESTRIAN" and cw.present:
                target_speed = min(target_speed, speed["approach"])
            return DrivingIntent("lane", None, target_speed, self.state)
        if self.state == "APPROACH_RED_LINE":
            if light_state != "RED":
                self.state = "FOLLOW"
                return DrivingIntent("lane", None,
                                     min(speed["approach"], self.posted_speed_limit), self.state)
            if not scene.stop_line_present or self._line_is_at_stop_point(scene):
                self.state = "WAIT_LIGHT"
                return DrivingIntent("stop", None, 0.0, "WAIT_RED_AT_LINE")
            return DrivingIntent("lane", None,
                                 min(speed["decision"], self.posted_speed_limit),
                                 "APPROACH_RED_LINE")
        if self.state == "APPROACH":
            if cw.y >= float(self.cfg["crosswalk"].get("approach_y", .55)) and light_state != "GREEN":
                self.state = "WAIT_LIGHT"
                return DrivingIntent("stop", None, 0.0, "WAIT_" + light_state)
            if cw.y >= float(self.cfg["crosswalk"].get("decision_y", .70)):
                self.state = "DECIDE"
            return DrivingIntent("lane", None, min(speed["approach"], self.posted_speed_limit), self.state)
        if self.state == "WAIT_LIGHT":
            if light_state == "GREEN":
                self.state = "APPROACH"
                return DrivingIntent("lane", None,
                                     min(speed["approach"], self.posted_speed_limit), self.state)
            return DrivingIntent("stop", None, 0.0, "WAIT_" + light_state)
        if self.state == "DECIDE":
            if light_state != "GREEN":
                self.state = "WAIT_LIGHT"
                return DrivingIntent("stop", None, 0.0, "WAIT_" + light_state)
            if not scene.branches.valid:
                self.state = "FAILSAFE"
                return DrivingIntent("stop", None, 0.0, "FAILSAFE:no_bev_calibration")
            route_sign = (sign if sign in {"MUST_LEFT", "MUST_RIGHT", "MUST_STRAIGHT",
                                           "NO_LEFT", "NO_RIGHT", "NO_STRAIGHT", "NO_ENTRY"}
                          else None)
            self.maneuver = choose_branch(scene.branches.available, route_sign,
                                          self.cfg["intersection"]["preferred_order"])
            if self.maneuver is None:
                self.state = "FAILSAFE"
                return DrivingIntent("stop", None, 0.0, "FAILSAFE:no_legal_branch")
            self.state = "TURN"
            self.turn_elapsed = 0.0
        if self.state == "TURN":
            self.turn_elapsed += dt
            return DrivingIntent("turn", self.maneuver,
                                 min(speed[self.maneuver], self.posted_speed_limit),
                                 "TURN_" + self.maneuver.upper())
        if self.state == "REACQUIRE":
            self.clear_frames = self.clear_frames + 1 if not cw.present else 0
            self.stable_frames = self.stable_frames + 1 if scene.lane.valid and scene.lane.confidence >= float(self.cfg["exit"]["lane_confidence"]) else 0
            if self.clear_frames >= int(self.cfg["exit"]["crosswalk_clear_frames"]) and self.stable_frames >= int(self.cfg["exit"]["lane_reacquire_frames"]):
                self.state = "FOLLOW"; self.maneuver = None
            return DrivingIntent("lane", None,
                                 min(speed["reacquire"], self.posted_speed_limit), self.state)
        return DrivingIntent("stop", None, 0.0, self.state)

    def turn_complete(self) -> None:
        if self.state == "TURN":
            self.state = "REACQUIRE"; self.clear_frames = self.stable_frames = 0
