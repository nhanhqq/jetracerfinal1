from types import SimpleNamespace

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docker" / "speedtrack"))

from yolo_lane_following.intersection_fsm import IntersectionFSM


def make_cfg():
    return {
        "speed": {"cruise": .38, "approach": .30, "decision": .20,
                  "left": .24, "right": .22, "straight": .28, "reacquire": .30},
        "crosswalk": {"approach_y": .55, "decision_y": .70,
                      "crosswalk_clear_frames": 2},
        "intersection": {"preferred_order": ["straight", "right", "left"]},
        "exit": {"crosswalk_clear_frames": 2, "lane_reacquire_frames": 2,
                 "lane_confidence": .55},
        "stop_line_trigger_y": .78,
        "stop_sign_duration_s": 1.5,
        "sign_speed_limits": {"10": .16, "20": .20, "default": .30},
    }


def scene(sign=None, light="UNKNOWN", line=False, line_y=0.0,
          crosswalk=False, crosswalk_y=0.0):
    return SimpleNamespace(
        sign=SimpleNamespace(locked=sign),
        traffic_light=SimpleNamespace(state=light),
        crosswalk=SimpleNamespace(present=crosswalk, y=crosswalk_y, traffic_light=None),
        stop_line_present=line, stop_line_y=line_y,
        branches=SimpleNamespace(valid=True, available={"left": True, "straight": True, "right": True}),
        lane=SimpleNamespace(valid=True, confidence=.9),
    )


def test_speed_limit_reduces_lane_and_turn_throttle_caps():
    fsm = IntersectionFSM(make_cfg())
    intent = fsm.update(scene("speed-limit-20"), .03)
    assert intent.mode == "lane"
    assert intent.speed_limit == .20


def test_red_light_approaches_stop_line_then_holds_until_green():
    fsm = IntersectionFSM(make_cfg())
    far = fsm.update(scene(light="RED", line=True, line_y=.60), .03)
    assert far.mode == "lane" and far.speed_limit == .20
    at_line = fsm.update(scene(light="RED", line=True, line_y=.82), .03)
    assert at_line.mode == "stop"
    still_red = fsm.update(scene(light="RED", line=True, line_y=.82), .03)
    assert still_red.mode == "stop"
    green = fsm.update(scene(light="GREEN", line=True, line_y=.82), .03)
    assert green.mode == "lane"


def test_stop_sign_approaches_line_and_completes_full_stop():
    fsm = IntersectionFSM(make_cfg())
    approach = fsm.update(scene("stop-sign", line=True, line_y=.60), .03)
    assert approach.state == "APPROACH_STOP_SIGN" and approach.mode == "lane"
    stopped = fsm.update(scene("stop-sign", line=True, line_y=.82), .03)
    assert stopped.state == "STOP_SIGN" and stopped.mode == "stop"
    assert abs(fsm.stop_remaining - 1.47) < 1e-9


def test_stop_and_pedestrian_signs_do_not_become_invalid_turn_commands():
    fsm = IntersectionFSM(make_cfg())
    fsm.state = "DECIDE"
    intent = fsm.update(scene("stop-sign", light="GREEN"), .03)
    assert intent.mode == "turn" and intent.maneuver == "straight"

    fsm.state = "DECIDE"
    intent = fsm.update(scene("pedestrian-sign", light="GREEN"), .03)
    assert intent.mode == "turn" and intent.maneuver == "straight"
