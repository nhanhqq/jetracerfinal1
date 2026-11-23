#!/usr/bin/env python3
"""Build an auditable, one-row-per-video-frame annotation review manifest.

Masks generated from an old checkpoint remain pseudo-labels until a reviewer
records them in ``*_manual_review.csv``. This script never upgrades their
status; it only joins the per-frame audit, file integrity, source-video mapping,
and human review log into a complete inventory.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def build(data: Path, output: Path) -> dict[str, int]:
    audit = data / "audit"
    sources = {row["split"]: row for row in read_csv(audit / "source_video_mapping.csv")}
    out_rows: list[dict[str, object]] = []
    counts = {"frames": 0, "pending": 0, "human_reviewed": 0,
              "human_corrected": 0, "flow_assisted": 0}

    for split in ("train", "val"):
        source = sources[split]
        expected = int(source["source_frames"])
        quality = read_csv(audit / (split + "_frame_quality.csv"))
        if len(quality) != expected:
            raise RuntimeError("%s quality rows %d != source frames %d" %
                               (split, len(quality), expected))
        quality_by_frame = {int(row["frame"]): row for row in quality}
        if set(quality_by_frame) != set(range(expected)):
            raise RuntimeError("%s quality report has missing/duplicate frame IDs" % split)

        reviewed_rows = []
        log_path = audit / (split + "_manual_review.csv")
        if log_path.exists():
            reviewed_rows = read_csv(log_path)
        reviewed = {int(row["frame"]): row for row in reviewed_rows
                    if row.get("status") == "reviewed"}

        for frame in range(expected):
            stem = "%s_%06d" % (split, frame)
            image_rel = Path("images") / split / (stem + ".jpg")
            mask_rel = Path("masks") / split / (stem + ".png")
            image_path, mask_path = data / image_rel, data / mask_rel
            if not image_path.is_file() or not mask_path.is_file():
                raise FileNotFoundError("missing image/mask for %s frame %d" %
                                        (split, frame))
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None or image.shape[:2] != mask.shape:
                raise RuntimeError("invalid image/mask dimensions for %s frame %d" %
                                   (split, frame))
            values, pixel_counts = np.unique(mask, return_counts=True)
            if not set(map(int, values)).issubset(set(range(5))):
                raise RuntimeError("unknown class IDs in %s frame %d" % (split, frame))

            review = reviewed.get(frame)
            source_label = review.get("mask_source", "") if review else "old_model_pseudo_label"
            status = "reviewed" if review else "pending"
            counts["frames"] += 1
            counts["human_reviewed" if review else "pending"] += 1
            if source_label == "human_corrected":
                counts["human_corrected"] += 1
            if source_label == "human_reviewed_flow_assisted":
                counts["flow_assisted"] += 1

            row: dict[str, object] = {
                "split": split,
                "frame": frame,
                "source_video": source["source_video"],
                "image": image_rel.as_posix(),
                "mask": mask_rel.as_posix(),
                "review_status": status,
                "mask_source": source_label,
                "audit_flags": quality_by_frame[frame].get("flags", ""),
                "image_width": image.shape[1],
                "image_height": image.shape[0],
            }
            row.update({"class_%d_pixels" % int(class_id): int(count)
                        for class_id, count in zip(values, pixel_counts)})
            out_rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["split", "frame", "source_video", "image", "mask",
              "review_status", "mask_source", "audit_flags", "image_width",
              "image_height"] + ["class_%d_pixels" % class_id for class_id in range(5)]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "real_track_dataset_corrected")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.data / "audit" / "full_frame_review_manifest.csv"
    counts = build(args.data, output)
    print("manifest:", output)
    print("frames={frames} pending={pending} human_reviewed={human_reviewed} "
          "human_corrected={human_corrected} flow_assisted={flow_assisted}".format(**counts))


if __name__ == "__main__":
    main()
