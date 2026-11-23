#!/usr/bin/env python3
"""Interactively correct frame-level semantic masks from the review queue.

Mouse painting edits the right-hand overlay. Keys 0-4 select a semantic class,
S saves, N/Space advances, P goes back, F propagates reviewed edits from the
previous adjacent frame, +/- changes brush size, and Q exits. Flow-propagated
labels still require visual review. The first save of each mask creates an
immutable copy under audit/mask_backups.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
COLOURS = {
    0: (0, 0, 0),
    1: (40, 190, 40),
    2: (255, 220, 0),
    3: (0, 0, 255),
    4: (255, 0, 255),
}
NAMES = {0: "background", 1: "road", 2: "divider", 3: "forbidden", 4: "obstacle"}


def propagate_manual_corrections(previous_image: np.ndarray,
                                 current_image: np.ndarray,
                                 previous_original: np.ndarray,
                                 previous_corrected: np.ndarray,
                                 current_labels: np.ndarray,
                                 fb_error_max: float = 1.5) -> tuple[np.ndarray, int]:
    """Warp only human-edited pixels to the adjacent frame with flow checks.

    The current pseudo-mask is retained everywhere else. Forward/backward flow
    consistency rejects occlusions and unstable matches. The caller must still
    have a person review the result before marking the frame reviewed.
    """
    shape = current_labels.shape
    if (previous_original.shape != shape or previous_corrected.shape != shape or
            previous_image.shape[:2] != shape or current_image.shape[:2] != shape):
        raise ValueError("adjacent images and masks must have matching dimensions")
    changed = previous_original != previous_corrected
    if not np.any(changed):
        return current_labels.copy(), 0

    previous_gray = cv2.cvtColor(previous_image, cv2.COLOR_BGR2GRAY)
    current_gray = cv2.cvtColor(current_image, cv2.COLOR_BGR2GRAY)
    backward = cv2.calcOpticalFlowFarneback(
        current_gray, previous_gray, None, 0.5, 3, 15, 3, 5, 1.1, 0)
    forward = cv2.calcOpticalFlowFarneback(
        previous_gray, current_gray, None, 0.5, 3, 15, 3, 5, 1.1, 0)
    height, width = shape
    grid_x, grid_y = np.meshgrid(np.arange(width, dtype=np.float32),
                                 np.arange(height, dtype=np.float32))
    map_x = grid_x + backward[:, :, 0]
    map_y = grid_y + backward[:, :, 1]
    valid = ((map_x >= 0) & (map_x < width - 1) &
             (map_y >= 0) & (map_y < height - 1))
    warped_forward = cv2.remap(forward, map_x, map_y, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    fb_error = np.linalg.norm(backward + warped_forward, axis=2)
    stable = valid & (fb_error <= float(fb_error_max))
    warped_changed = cv2.remap(changed.astype(np.uint8), map_x, map_y,
                                cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=0) > 0
    apply = stable & warped_changed
    warped_labels = cv2.remap(previous_corrected, map_x, map_y,
                              cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=0)
    result = current_labels.copy()
    result[apply] = warped_labels[apply]
    return result, int(np.count_nonzero(apply))


def display_point_to_mask(x: int, y: int, display_shape: tuple[int, ...],
                          mask_shape: tuple[int, ...]) -> tuple[int, int]:
    """Map a point in the displayed image to the stored mask resolution."""
    display_h, display_w = display_shape[:2]
    mask_h, mask_w = mask_shape[:2]
    if display_h <= 0 or display_w <= 0 or mask_h <= 0 or mask_w <= 0:
        raise ValueError("display and mask dimensions must be positive")
    mx = min(mask_w - 1, max(0, int(x * mask_w / display_w)))
    my = min(mask_h - 1, max(0, int(y * mask_h / display_h)))
    return mx, my


class MaskReviewer:
    def __init__(self, data: Path, split: str, frames: list[int], brush: int,
                 audit_rows: dict[int, dict] | None = None,
                 source_video: Path | None = None):
        self.data = data
        self.split = split
        self.frames = frames
        self.index = 0
        self.brush = max(1, int(brush))
        self.class_id = 1
        self.dirty = False
        self.image = None
        self.display_image = None
        self.mask = None
        self.frame_id = None
        self.source_video = source_video
        self.capture = None
        self.capture_next_frame = 0
        self.source_frame_cache: dict[int, np.ndarray] = {}
        if source_video is not None:
            self.capture = cv2.VideoCapture(str(source_video))
            if not self.capture.isOpened():
                raise RuntimeError("Cannot open source video: " + str(source_video))
        self.backups = data / "audit" / "mask_backups"
        self.review_log = data / "audit" / (split + "_manual_review.csv")
        self.reviewed: set[int] = set()
        self.flow_assisted: set[int] = set()
        self.audit_rows = audit_rows or {}
        self.window = "JetRacer semantic mask review"
        self._load_review_log()

    def _load_review_log(self) -> None:
        if not self.review_log.exists():
            return
        with self.review_log.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row.get("status") == "reviewed":
                    frame = int(row["frame"])
                    self.reviewed.add(frame)
                    if row.get("mask_source") == "human_reviewed_flow_assisted":
                        self.flow_assisted.add(frame)

    def _record_reviewed(self, frame: int) -> None:
        self.reviewed.add(frame)
        self.review_log.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.review_log.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=(
                "split", "frame", "status", "mask_source"))
            writer.writeheader()
            for reviewed_frame in sorted(self.reviewed):
                stem = "%s_%06d.png" % (self.split, reviewed_frame)
                corrected = (self.backups / stem).exists()
                if reviewed_frame in self.flow_assisted:
                    mask_source = "human_reviewed_flow_assisted"
                elif corrected:
                    mask_source = "human_corrected"
                else:
                    mask_source = "human_reviewed_pseudo_label"
                writer.writerow({
                    "split": self.split,
                    "frame": reviewed_frame,
                    "status": "reviewed",
                    "mask_source": mask_source,
                })
        temporary.replace(self.review_log)

    def load(self) -> None:
        self.frame_id = self.frames[self.index]
        stem = "%s_%06d" % (self.split, self.frame_id)
        self.image = cv2.imread(str(self.data / "images" / self.split / (stem + ".jpg")))
        self.mask = cv2.imread(str(self.data / "masks" / self.split / (stem + ".png")), 0)
        if self.image is None or self.mask is None:
            raise RuntimeError("Missing image/mask for " + stem)
        if self.capture is None:
            self.display_image = cv2.resize(
                self.image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        else:
            self.display_image = self._read_source_frame(self.frame_id)
        self.dirty = False

    def _read_source_frame(self, frame_id: int) -> np.ndarray:
        """Decode in order so MP4 keyframe seeking cannot return a nearby frame."""
        if frame_id in self.source_frame_cache:
            return self.source_frame_cache[frame_id]
        if frame_id < self.capture_next_frame:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.capture_next_frame = 0
            self.source_frame_cache.clear()
        selected = None
        while self.capture_next_frame <= frame_id:
            current_id = self.capture_next_frame
            ok, source = self.capture.read()
            if not ok:
                raise RuntimeError("Cannot read source video frame %d" % current_id)
            self.source_frame_cache[current_id] = source
            self.capture_next_frame += 1
            selected = source if current_id == frame_id else selected
            while len(self.source_frame_cache) > 8:
                oldest = min(self.source_frame_cache)
                del self.source_frame_cache[oldest]
        if selected is None:
            raise RuntimeError("Source frame %d was not decoded" % frame_id)
        return selected

    def save(self) -> None:
        if not self.dirty:
            return
        stem = "%s_%06d" % (self.split, self.frame_id)
        mask_path = self.data / "masks" / self.split / (stem + ".png")
        self.backups.mkdir(parents=True, exist_ok=True)
        backup = self.backups / (stem + ".png")
        if not backup.exists():
            original = cv2.imread(str(mask_path), 0)
            if original is None or not cv2.imwrite(str(backup), original):
                raise OSError("Could not preserve original mask " + str(mask_path))
        if not cv2.imwrite(str(mask_path), self.mask):
            raise OSError("Could not save corrected mask " + str(mask_path))
        self.dirty = False
        print("saved", mask_path)

    def propagate_previous_corrections(self) -> None:
        if self.index == 0 or self.frame_id is None:
            print("no previous frame to propagate from")
            return
        previous_frame = self.frames[self.index - 1]
        if previous_frame != self.frame_id - 1:
            print("flow propagation requires adjacent frame IDs")
            return
        previous_stem = "%s_%06d" % (self.split, previous_frame)
        current_stem = "%s_%06d" % (self.split, self.frame_id)
        previous_backup = self.backups / (previous_stem + ".png")
        if not previous_backup.exists():
            print("previous frame has no saved human correction")
            return
        previous_image = cv2.imread(str(self.data / "images" / self.split /
                                        (previous_stem + ".jpg")))
        previous_original = cv2.imread(str(previous_backup), cv2.IMREAD_GRAYSCALE)
        previous_corrected = cv2.imread(str(self.data / "masks" / self.split /
                                            (previous_stem + ".png")),
                                       cv2.IMREAD_GRAYSCALE)
        if any(item is None for item in
               (previous_image, previous_original, previous_corrected)):
            print("could not load previous image/mask for flow propagation")
            return
        updated, count = propagate_manual_corrections(
            previous_image, self.image, previous_original,
            previous_corrected, self.mask)
        if count:
            self.mask = updated
            self.dirty = True
            self.flow_assisted.add(self.frame_id)
        print("flow-propagated %d edited pixels; inspect before marking reviewed" % count)

    def paint(self, x: int, y: int) -> None:
        if self.mask is None:
            return
        image_width = self.display_image.shape[1]
        if x < image_width:
            return
        mx, my = display_point_to_mask(
            x - image_width, y, self.display_image.shape, self.mask.shape)
        cv2.circle(self.mask, (mx, my), self.brush, self.class_id, -1)
        self.dirty = True

    def render(self) -> np.ndarray:
        image = self.display_image
        if image is None:
            image = cv2.resize(
                self.image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        display_mask = cv2.resize(
            self.mask, (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST)
        tint = image.copy()
        for class_id, colour in COLOURS.items():
            if class_id:
                tint[display_mask == class_id] = colour
        overlay = cv2.addWeighted(image, 0.56, tint, 0.44, 0)
        left = image
        right = overlay
        header = np.zeros((54, left.shape[1] * 2, 3), dtype=np.uint8)
        status = "reviewed" if self.frame_id in self.reviewed else "NOT REVIEWED"
        text = ("%s frame %d (%d/%d) | %s | class %d:%s | brush %d | "
                "0-4 select, F flow, +/- size, S save, N/P review+nav, Q quit" %
                (self.split, self.frame_id, self.index + 1, len(self.frames),
                 status, self.class_id, NAMES[self.class_id], self.brush))
        audit = self.audit_rows.get(self.frame_id, {})
        flow = audit.get("flow_agreement", "")
        scores = "flow -- R -- D -- F --"
        if flow != "":
            scores = "flow %.2f R %.2f D %.2f F %.2f" % (
                float(flow), float(audit["road_temporal_iou"]),
                float(audit["divider_temporal_iou"]),
                float(audit["forbidden_temporal_iou"]))
        color_red = audit.get("forbidden_color_iou", "")
        color_white = audit.get("divider_color_iou", "")
        if color_red != "" and color_white != "":
            scores += " | color red %.2f white %.2f" % (
                float(color_red), float(color_white))
        flags = audit.get("flags", "") or "no auto flags"
        cv2.putText(header, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX,
                    0.40, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(header, (scores + " | " + flags)[:120], (6, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, (210, 220, 255),
                    1, cv2.LINE_AA)
        return np.vstack([header, np.hstack([left, right])])

    def run(self) -> None:
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window,
                             lambda event, x, y, flags, param:
                             self.paint(x, y) if event == cv2.EVENT_LBUTTONDOWN or
                             (event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON)
                             else None)
        self.load()
        while True:
            cv2.imshow(self.window, self.render())
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                self.save()
                break
            if key in (ord("s"),):
                self.save()
            elif key in (ord("n"), ord(" ")):
                self.save()
                self._record_reviewed(self.frame_id)
                if self.index + 1 < len(self.frames):
                    self.index += 1
                    self.load()
            elif key == ord("p"):
                self.save()
                self._record_reviewed(self.frame_id)
                if self.index > 0:
                    self.index -= 1
                    self.load()
            elif key == ord("f"):
                self.propagate_previous_corrections()
            elif ord("0") <= key <= ord("4"):
                self.class_id = key - ord("0")
            elif key in (ord("+"), ord("=")):
                self.brush = min(32, self.brush + 1)
            elif key in (ord("-"), ord("_")):
                self.brush = max(1, self.brush - 1)
        cv2.destroyWindow(self.window)
        if self.capture is not None:
            self.capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "real_track_dataset")
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--all-frames", action="store_true",
                        help="review every original video frame instead of only flagged frames")
    parser.add_argument("--resume", action="store_true",
                        help="with --all-frames, start at the first not-yet-reviewed frame")
    parser.add_argument("--brush", type=int, default=3)
    parser.add_argument("--source-video", type=Path, default=None,
                        help="optional original-resolution video, frame-index aligned with the split")
    args = parser.parse_args()
    if args.all_frames:
        paths = sorted((args.data / "images" / args.split).glob(
            args.split + "_[0-9][0-9][0-9][0-9][0-9][0-9].jpg"))
        frames = [int(path.stem.rsplit("_", 1)[1]) for path in paths]
    else:
        queue = args.data / "audit" / (args.split + "_review_queue.csv")
        if not queue.exists():
            raise FileNotFoundError("Run audit_real_track_frames.py first: " + str(queue))
        with queue.open(newline="", encoding="utf-8") as stream:
            frames = [int(row["frame"]) for row in csv.DictReader(stream)]
    if not frames:
        raise SystemExit("No frames to review")
    reviewer = MaskReviewer(args.data, args.split, frames, args.brush,
                            source_video=args.source_video)
    quality_path = args.data / "audit" / (args.split + "_frame_quality.csv")
    if quality_path.exists():
        with quality_path.open(newline="", encoding="utf-8") as stream:
            reviewer.audit_rows = {
                int(row["frame"]): row for row in csv.DictReader(stream)}
    if args.resume:
        while reviewer.index < len(reviewer.frames) and reviewer.frames[reviewer.index] in reviewer.reviewed:
            reviewer.index += 1
        if reviewer.index == len(reviewer.frames):
            print("All %s frames are already marked reviewed." % args.split)
            return
    reviewer.run()


if __name__ == "__main__":
    main()
