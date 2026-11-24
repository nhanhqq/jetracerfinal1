"""Pure traffic-rule decision logic; no perception or motor side effects."""
from typing import Dict, Iterable, Optional


def normalize_sign(label: Optional[str]) -> Optional[str]:
    """Normalize common detector spellings into rule-engine tokens."""
    if not label:
        return None
    value = "_".join(str(label).strip().upper().replace("-", " ").split())
    aliases = {
        "LEFT_TURN_SIGN": "MUST_LEFT", "TURN_LEFT": "MUST_LEFT",
        "RIGHT_TURN_SIGN": "MUST_RIGHT", "TURN_RIGHT": "MUST_RIGHT",
        "STRAIGHT_AHEAD_SIGN": "MUST_STRAIGHT", "GO_STRAIGHT": "MUST_STRAIGHT",
        "PROHIBITION_SIGN": "NO_ENTRY", "NO_ENTRY_SIGN": "NO_ENTRY",
        "STOP_SIGN": "STOP", "PEDESTRIAN_SIGN": "PEDESTRIAN",
        "PERSON": "PEDESTRIAN", "GREEN_LIGHT": "GREEN_LIGHT",
        "RED_LIGHT": "RED_LIGHT", "TRAFFIC_LIGHT": "TRAFFIC_LIGHT",
    }
    if value in aliases:
        return aliases[value]
    if value.startswith("SPEED_LIMIT") or value.startswith("SPEEDLIMIT"):
        digits = "".join(ch for ch in value if ch.isdigit())
        return "SPEED_LIMIT_" + digits if digits else "SPEED_LIMIT"
    return value


def choose_branch(available: Dict[str, bool], sign: Optional[str],
                  preferred: Iterable[str]) -> Optional[str]:
    legal = {name for name, exists in available.items() if exists}
    normalized = normalize_sign(sign) or ""
    forbidden = {"NO_LEFT": "left", "NO_RIGHT": "right", "NO_STRAIGHT": "straight"}
    mandatory = {"MUST_LEFT": "left", "MUST_RIGHT": "right", "MUST_STRAIGHT": "straight"}
    if normalized in forbidden:
        legal.discard(forbidden[normalized])
    elif normalized in mandatory:
        legal &= {mandatory[normalized]}
    # NO_ENTRY must first be associated with a branch by sign perception; an
    # unassociated instance is intentionally uncertain, not a guessed turn.
    elif normalized in ("NO_ENTRY", "UNKNOWN"):
        return None
    for direction in preferred:
        if direction in legal:
            return direction
    return None
