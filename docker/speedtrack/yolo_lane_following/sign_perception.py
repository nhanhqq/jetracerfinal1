"""Single-pass traffic sign and signal detection with temporal votes."""
from collections import Counter, deque
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .decision import normalize_sign
from .traffic_light import TrafficLightEstimate


@dataclass
class SignEstimate:
    raw: Optional[str]
    confidence: float
    locked: Optional[str]
    detections: Tuple[tuple, ...] = ()  # (x1, y1, x2, y2, class, confidence)
    light: Optional[TrafficLightEstimate] = None


class SignPerception:
    """Detect objects in the upper track region using one small YOLO model.

    `locked` is a normalized traffic-rule token. Red/green lamps are voted
    separately so an unrelated sign cannot override a light decision.
    """
    def __init__(self, cfg: dict):
        self.cfg = cfg
        window = max(1, int(cfg.get("vote_window", 7)))
        self.history = deque(maxlen=window)
        self.light_history = deque(maxlen=max(1, int(cfg.get("light_vote_window", 5))))
        self.locked: Optional[str] = None
        self.last = SignEstimate(None, 0.0, None)
        self.model = None
        path = cfg.get("model")
        if path:
            from ultralytics import YOLO
            self.model = YOLO(path)

    def clear(self) -> None:
        self.history.clear()
        self.light_history.clear()
        self.locked = None
        self.last = SignEstimate(None, 0.0, None)

    def update(self, frame: np.ndarray) -> SignEstimate:
        if self.model is None:
            self.last = SignEstimate(None, 0.0, None)
            return self.last
        h, w = frame.shape[:2]
        crop_h = max(1, min(h, int(h * float(self.cfg.get("roi_bottom", .75)))))
        crop = frame[:crop_h]
        result = self.model.predict(crop, imgsz=int(self.cfg.get("imgsz", 416)),
                                    conf=float(self.cfg.get("confidence", .35)),
                                    device=self.cfg.get("device"),
                                    verbose=False)[0]
        names = result.names
        sign_candidates, light_candidates, detections = [], [], []
        boxes = result.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy().astype(int)
            configured_names = self.cfg.get("class_names", [])
            for box, conf, class_id in zip(xyxy, confs, classes):
                name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
                if str(name).isdigit() and class_id < len(configured_names):
                    name = configured_names[class_id]
                canonical = normalize_sign(str(name))
                confidence = float(conf)
                if canonical in ("RED_LIGHT", "GREEN_LIGHT"):
                    light_candidates.append((canonical, confidence))
                    detections.append((float(box[0]), float(box[1]), float(box[2]),
                                       float(box[3]), str(name), confidence))
                elif canonical in {"MUST_LEFT", "MUST_RIGHT", "MUST_STRAIGHT",
                                   "NO_ENTRY", "STOP", "PEDESTRIAN",
                                   "DIRECTION_SIGN"} or canonical.startswith("SPEED_LIMIT"):
                    sign_candidates.append((canonical, confidence))
                    detections.append((float(box[0]), float(box[1]), float(box[2]),
                                       float(box[3]), str(name), confidence))

        raw, confidence = max(sign_candidates, key=lambda item: item[1]) if sign_candidates else (None, 0.0)
        self.history.append(raw)
        self.locked = None
        valid_signs = [item for item in self.history if item]
        if valid_signs:
            label, votes = Counter(valid_signs).most_common(1)[0]
            if votes >= int(self.cfg.get("vote_min", 4)):
                self.locked = label

        light_raw = max(light_candidates, key=lambda item: item[1])[0] if light_candidates else None
        light_conf = max(light_candidates, key=lambda item: item[1])[1] if light_candidates else 0.0
        self.light_history.append(light_raw)
        red_votes = sum(item == "RED_LIGHT" for item in self.light_history)
        green_votes = sum(item == "GREEN_LIGHT" for item in self.light_history)
        required = int(self.cfg.get("light_vote_min", 2))
        state = "RED" if red_votes >= required and red_votes > green_votes else (
            "GREEN" if green_votes >= required and green_votes > red_votes else "UNKNOWN")
        estimate = TrafficLightEstimate(state,
            light_conf if light_raw == "RED_LIGHT" else 0.0,
            light_conf if light_raw == "GREEN_LIGHT" else 0.0)
        self.last = SignEstimate(raw, confidence, self.locked, tuple(detections), estimate)
        return self.last
