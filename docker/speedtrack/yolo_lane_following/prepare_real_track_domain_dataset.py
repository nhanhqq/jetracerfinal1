#!/usr/bin/env python3
"""Build a symlink-free-taxonomy training view containing only real-track data.

Legacy course images use different color/class semantics. This view keeps the
full held-out real-track validation and train-only obstacle composites while
excluding those conflicting legacy masks. Source data is read-only.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


TRAIN_PREFIXES = ("train_", "synthetic_", "realcut_", "smallobs_", "seqobs_")


def link_split(source: Path, output: Path, split: str) -> int:
    count = 0
    source_images = source / "images" / split
    source_masks = source / "masks" / split
    target_images = output / "images" / split
    target_masks = output / "masks" / split
    target_images.mkdir(parents=True, exist_ok=True)
    target_masks.mkdir(parents=True, exist_ok=True)
    for image in sorted(source_images.glob("*.jpg")):
        if split == "train":
            keep = image.name.startswith(TRAIN_PREFIXES)
        else:
            keep = image.name.startswith("val_")
        if not keep:
            continue
        mask = source_masks / (image.stem + ".png")
        if not mask.is_file():
            raise RuntimeError("missing mask for %s" % image)
        image_out = target_images / image.name
        mask_out = target_masks / mask.name
        if not image_out.exists():
            os.link(image, image_out)
        if not mask_out.exists():
            os.link(mask, mask_out)
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.data.resolve()
    output = args.output.resolve()
    if source == output or source in output.parents:
        raise SystemExit("output must be separate from source")
    counts = {split: link_split(source, output, split)
              for split in ("train", "val")}
    (output / "data.yaml").write_text(
        "path: %s\ntrain: images/train\nval: images/val\nmasks_dir: masks\nnames:\n"
        "  0: background\n  1: road\n  2: divider\n  3: forbidden\n  4: obstacle\n" % output,
        encoding="utf-8")
    print("track-only train=%d val=%d output=%s" %
          (counts["train"], counts["val"], output))


if __name__ == "__main__":
    main()
