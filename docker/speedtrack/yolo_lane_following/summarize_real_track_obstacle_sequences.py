#!/usr/bin/env python3
"""Stratify obstacle-sequence reports by straight vs. corner source frames.

Corner labels come from the dataset's per-frame pseudo-mask audit and are a
replay grouping signal, not hand-verified road geometry or real-world safety
evidence.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parent


def read_headings(path: Path) -> dict[int, float]:
    with path.open(newline="", encoding="utf-8") as stream:
        return {int(row["frame"]): float(row["heading_error"])
                for row in csv.DictReader(stream)}


def summarize(rows: list[dict[str, str]],
              headings: dict[int, float],
              corner_threshold: float) -> list[dict[str, object]]:
    for row in rows:
        frame = int(row["source_frame"])
        if frame not in headings:
            raise ValueError("source frame %d has no heading audit row" % frame)
        row["_corner"] = str(abs(headings[frame]) >= corner_threshold)

    groups = (("all", rows),
              ("corner", [row for row in rows if row["_corner"] == "True"]),
              ("straight", [row for row in rows if row["_corner"] == "False"]))
    summaries = []
    for group, subset in groups:
        if not subset:
            continue
        usable = [row for row in subset if row["path_source"] != "blocked"]
        state_counts = {name: sum(row["state"] == state for row in subset)
                        for name, state in (("follow", "follow"),
                                            ("avoid", "avoid"),
                                            ("slow_obstacle", "slow:obstacle"))}
        summaries.append({
            "group": group,
            "frames": len(subset),
            "mean_obstacle_iou": statistics.mean(
                float(row["obstacle_iou"]) for row in subset),
            "detected_rate": sum(int(row["detected"]) for row in subset) /
                            float(len(subset)),
            "path_hit_count": sum(int(row["path_hit"]) for row in usable),
            "boundary_hit_count": sum(int(row["boundary_hit"]) for row in usable),
            "blocked_count": len(subset) - len(usable),
            "road_support_below_0_8": sum(
                float(row["road_support"]) < 0.8 for row in usable),
            **state_counts,
        })
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "real_track_dataset_corrected")
    parser.add_argument("--reports", type=Path, nargs="+", required=True,
                        help="one or more obstacle-sequence report.csv files")
    parser.add_argument("--corner-threshold", type=float, default=0.18)
    parser.add_argument("--output", type=Path, default=None,
                        help="optional CSV path for the stratified summary")
    args = parser.parse_args()
    heading_path = args.data / "audit" / "val_frame_quality.csv"
    headings = read_headings(heading_path)
    output_rows = []
    for report_path in args.reports:
        with report_path.open(newline="", encoding="utf-8") as stream:
            reports = list(csv.DictReader(stream))
        summaries = summarize(reports, headings, args.corner_threshold)
        for row in summaries:
            row["candidate"] = report_path.parent.name
            output_rows.append(row)
            print("%(candidate)s %(group)s n=%(frames)d IoU=%(mean_obstacle_iou).3f "
                  "det=%(detected_rate).3f path-hit=%(path_hit_count)d "
                  "boundary-hit=%(boundary_hit_count)d blocked=%(blocked_count)d "
                  "road-low=%(road_support_below_0_8)d" % row)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fields = ("candidate", "group", "frames", "mean_obstacle_iou",
                  "detected_rate", "path_hit_count", "boundary_hit_count",
                  "blocked_count", "road_support_below_0_8", "follow", "avoid",
                  "slow_obstacle")
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(output_rows)
        print("saved", args.output)


if __name__ == "__main__":
    main()
