#!/usr/bin/env python3
"""Make a symlink-only, train-only balanced view of the real-track dataset.

The full working set intentionally contains many obstacle composites. This
view caps those additions while retaining every obstacle-free real train frame
and the original training obstacle examples. Validation remains untouched.
"""
from __future__ import annotations

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def link_once(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        if destination.resolve() == source.resolve():
            return
        raise FileExistsError("Existing symlink points elsewhere: " + str(destination))
    if destination.exists():
        raise FileExistsError("Refusing to overwrite: " + str(destination))
    destination.symlink_to(source.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "real_track_dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "real_track_dataset_balanced")
    parser.add_argument("--realcut-count", type=int, default=1200)
    parser.add_argument("--hardobs-count", type=int, default=600)
    parser.add_argument("--exclude-original-obstacles", action="store_true",
                        help="omit legacy cube/still images; emphasize clean track negatives")
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    image_dir = source / "images" / "train"
    mask_dir = source / "masks" / "train"
    real_frames = sorted(image_dir.glob("train_[0-9][0-9][0-9][0-9][0-9][0-9].jpg"))
    realcuts = sorted(image_dir.glob("realcut_[0-9][0-9][0-9][0-9][0-9][0-9].jpg"))[:args.realcut_count]
    hardobs = sorted(image_dir.glob("hardobs_[0-9][0-9][0-9][0-9][0-9][0-9].jpg"))[:args.hardobs_count]
    originals = ([] if args.exclude_original_obstacles else
                 sorted(set(image_dir.glob("*cube_*.jpg")) |
                        set(image_dir.glob("*_obs.jpg")) |
                        set(image_dir.glob("synthetic_*.jpg"))))
    selected = sorted(set(real_frames + realcuts + hardobs + originals))
    if len(real_frames) != 2403:
        print("Warning: expected 2,403 real train frames, found", len(real_frames))
    if not realcuts or not hardobs:
        raise RuntimeError("Missing real-cutout or hard-shape train sources")
    if not args.exclude_original_obstacles and not originals:
        raise RuntimeError("No original obstacle images found")

    for image_path in selected:
        mask_path = mask_dir / (image_path.stem + ".png")
        if not mask_path.exists():
            raise FileNotFoundError("Missing semantic mask: " + str(mask_path))
        link_once(image_path, output / "images" / "train" / image_path.name)
        link_once(mask_path, output / "masks" / "train" / mask_path.name)

    for split in ("val",):
        link_once(source / "images" / split, output / "images" / split)
        link_once(source / "masks" / split, output / "masks" / split)

    yaml_path = output / "data.yaml"
    yaml_text = (
        "path: %s\ntrain: images/train\nval: images/val\nmasks_dir: masks\n"
        "names:\n  0: background\n  1: road\n  2: divider\n  3: forbidden\n  4: obstacle\n"
        % output.as_posix())
    if yaml_path.exists():
        if yaml_path.read_text(encoding="utf-8") != yaml_text:
            raise FileExistsError("Refusing to overwrite a different dataset YAML: " + str(yaml_path))
    else:
        yaml_path.write_text(yaml_text, encoding="utf-8")
    print("balanced image count:", len(selected))
    print("obstacle-free real track frames:", len(real_frames))
    print("real cutouts / hard shapes:", len(realcuts), len(hardobs))
    print("original obstacle images:", len(originals))
    print("dataset yaml:", yaml_path)


if __name__ == "__main__":
    main()
