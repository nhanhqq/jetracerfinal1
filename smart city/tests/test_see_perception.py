import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker" / "speedtrack"))

from yolo_lane_following.decision import normalize_sign
from yolo_lane_following.sign_perception import SignPerception
from yolo_lane_following.stop_line_detector import StopLineDetector


class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.value


class FakeBoxes:
    xyxy = FakeTensor([[20, 10, 50, 35], [70, 8, 90, 30]])
    conf = FakeTensor([.91, .88])
    cls = FakeTensor([0, 1])

    def __len__(self): return 2


class FakeResult:
    names = {0: "left-turn-sign", 1: "red-light"}
    boxes = FakeBoxes()


class FakeModel:
    def predict(self, *args, **kwargs): return [FakeResult()]


def test_class_names_normalize_to_rule_tokens():
    assert normalize_sign("left-turn-sign") == "MUST_LEFT"
    assert normalize_sign("right-turn-sign") == "MUST_RIGHT"
    assert normalize_sign("straight-ahead-sign") == "MUST_STRAIGHT"
    assert normalize_sign("prohibition sign") == "NO_ENTRY"
    assert normalize_sign("stop sign") == "STOP"


def test_sign_and_red_light_are_temporally_voted_independently():
    detector = SignPerception(dict(model=None, vote_min=2, light_vote_min=2,
                                   vote_window=5, light_vote_window=3))
    detector.model = FakeModel()
    frame = np.zeros((100, 100, 3), np.uint8)
    detector.update(frame)
    estimate = detector.update(frame)
    assert estimate.locked == "MUST_LEFT"
    assert estimate.light.state == "RED"
    assert len(estimate.detections) == 2


def test_stop_line_requires_temporal_confirmation():
    detector = StopLineDetector(dict(roi_top=.4, roi_bottom=.95,
                                     min_width_ratio=.4, confirm_frames=2,
                                     history_frames=3))
    frame = np.zeros((224, 224, 3), np.uint8)
    cv2.rectangle(frame, (20, 160), (204, 166), (255, 255, 255), -1)
    assert detector.update(frame).present is False
    line = detector.update(frame)
    assert line.present is True
    assert .70 < line.y < .80
