"""Camera-only stop-line detector for the fixed tabletop track."""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class StopLineEstimate:
    present: bool
    score: float
    y: float
    mask: np.ndarray


class StopLineDetector:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.history = deque(maxlen=max(1, int(cfg.get("history_frames", 5))))

    def update(self, frame: np.ndarray) -> StopLineEstimate:
        h, w = frame.shape[:2]
        y0, y1 = int(h * float(self.cfg.get("roi_top", .48))), int(h * float(self.cfg.get("roi_bottom", .94)))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, np.array([0, 0, int(self.cfg.get("white_value", 165))]),
                            np.array([180, int(self.cfg.get("white_saturation", 75)), 255]))
        roi = white[y0:y1]
        kx = max(5, int(w * float(self.cfg.get("close_width_ratio", .12))))
        roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 3)))
        count, _labels, stats, _ = cv2.connectedComponentsWithStats(roi, 8)
        candidates = []
        for x, y, bw, bh, area in stats[1:count]:
            if (bw >= w * float(self.cfg.get("min_width_ratio", .42))
                    and bh >= int(self.cfg.get("min_height_px", 2))
                    and bh <= h * float(self.cfg.get("max_height_ratio", .11))
                    and bw / max(1, bh) >= float(self.cfg.get("min_aspect", 6.0))):
                candidates.append((float(area), y0 + y + bh / 2.0, x, y, bw, bh))
        candidates.sort(reverse=True)
        best = candidates[0] if candidates else None
        self.history.append(best is not None)
        confirmed = sum(self.history) >= int(self.cfg.get("confirm_frames", 2))
        out = np.zeros((h, w), np.uint8)
        if best:
            _, cy, x, y, bw, bh = best
            out[y0 + y:y0 + y + bh, x:x + bw] = 255
            score = min(1.0, bw / max(1.0, w * float(self.cfg.get("min_width_ratio", .42))))
            return StopLineEstimate(confirmed, score, cy / h, out)
        return StopLineEstimate(False, 0.0, 0.0, out)
