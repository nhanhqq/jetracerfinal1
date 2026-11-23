#!/usr/bin/env python3
"""Create dense, frame-by-frame semantic pseudo-labels for the real track videos.

Every decoded video frame is retained. Existing semantic weights provide the
initial pixel labels; overlays and per-frame class ratios are written alongside
the dataset so the labels can be audited before fine-tuning.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
CLASSES = {0: "background", 1: "road", 2: "divider", 3: "forbidden", 4: "obstacle"}
COLOURS = {
    0: (0, 0, 0),
    1: (40, 190, 40),
    2: (255, 220, 0),
    3: (0, 0, 255),
    4: (255, 0, 255),
}


def overlay_frame(image: np.ndarray, labels: np.ndarray, frame_id: int) -> np.ndarray:
    tint = image.copy()
    for class_id, colour in COLOURS.items():
        if class_id:
            tint[labels == class_id] = colour
    out = cv2.addWeighted(image, 0.56, tint, 0.44, 0)
    obstacle = (labels == 4).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(obstacle, 8)
    for x, y, w, h, area in stats[1:count]:
        if area >= 4:
            cv2.rectangle(out, (x, y), (x + w, y + h), COLOURS[4], 1)
    cv2.putText(out, "frame %d" % frame_id, (4, 13), cv2.FONT_HERSHEY_SIMPLEX,
                0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def remap_track_semantics(labels: np.ndarray) -> np.ndarray:
    """Map the official model's red/white classes to this track's semantics.

    The source checkpoint calls class 2 an orange divider and class 3 a white
    forbidden shoulder. On this course, class-2 predictions align with the red
    no-go surface and class-3 predictions align with the white boundary.
    """
    remapped = labels.copy()
    divider = labels == 2
    forbidden = labels == 3
    remapped[divider] = 3
    remapped[forbidden] = 2
    return remapped


def clean_track_labels(labels: np.ndarray) -> np.ndarray:
    """Remap official classes, then suppress wall spill and false obstacles."""
    cleaned = remap_track_semantics(labels)
    road = cleaned == 1
    if not np.any(road):
        return cleaned
    near_road = cv2.dilate(road.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    rows = np.flatnonzero(road.any(axis=1))
    horizon = max(0, int(rows.min()) - 3)
    yy = np.arange(labels.shape[0])[:, None]
    # Red/pink markings away from the physical track are usually walls or lights.
    cleaned[(cleaned == 3) & (~near_road | (yy < horizon))] = 0
    # Keep the white boundary/divider only near the identified driveable surface.
    cleaned[(cleaned == 2) & ~near_road] = 0
    # The videos contain no obstacle placed on the lane; model-only speckles are
    # false positives. Real obstacle samples are added with exact masks below.
    cleaned[cleaned == 4] = 0
    return cleaned


def add_synthetic_obstacle(image: np.ndarray, labels: np.ndarray,
                           rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray] | None:
    """Composite a varied low-contrast object wholly inside the road mask."""
    road = labels == 1
    h, w = labels.shape
    candidates = np.argwhere(road & (np.indices((h, w))[0] > int(0.54 * h)) &
                             (np.indices((h, w))[0] < int(0.92 * h)))
    if len(candidates) < 100:
        return None
    for _ in range(40):
        cy, cx = candidates[int(rng.integers(0, len(candidates)))]
        radius_x = int(rng.integers(5, 15))
        radius_y = int(rng.integers(4, 11))
        count = int(rng.integers(6, 11))
        angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
        radii = rng.uniform(0.72, 1.22, count)
        pts = np.stack([cx + np.cos(angles) * radius_x * radii,
                        cy + np.sin(angles) * radius_y * radii], axis=1)
        pts = np.round(pts).astype(np.int32)
        obj = np.zeros((h, w), np.uint8)
        cv2.fillPoly(obj, [pts], 255)
        area = int(np.count_nonzero(obj))
        if area < 25 or np.count_nonzero((obj > 0) & road) < 0.94 * area:
            continue
        result = image.copy()
        shadow = np.zeros_like(obj)
        offset = max(1, radius_y // 3)
        shadow_pts = pts + np.array([offset, offset], np.int32)
        cv2.fillPoly(shadow, [shadow_pts], 255)
        result[shadow > 0] = (result[shadow > 0].astype(np.float32) * 0.62).astype(np.uint8)
        base = rng.integers(35, 205, size=3, dtype=np.uint8)
        alpha = float(rng.uniform(0.48, 0.90))
        fill = np.zeros_like(image)
        cv2.fillPoly(fill, [pts], tuple(int(v) for v in base))
        edge = cv2.GaussianBlur(obj, (3, 3), 0).astype(np.float32)[:, :, None] / 255.0
        blend = edge * alpha
        result = np.clip(result.astype(np.float32) * (1.0 - blend) +
                         fill.astype(np.float32) * blend, 0, 255).astype(np.uint8)
        # Add subtle internal texture so the class is not learned as a flat color.
        texture = rng.normal(0.0, 8.0, size=(h, w, 1))
        result = np.clip(result.astype(np.float32) + texture * (obj[:, :, None] > 0),
                         0, 255).astype(np.uint8)
        result_labels = labels.copy()
        result_labels[obj > 0] = 4
        return result, result_labels
    return None


def include_existing_supervised_data(output: Path) -> int:
    """Reuse the established hand-reviewed/synthetic semantic set by hard links."""
    source = ROOT / "semantic_dataset"
    linked = 0
    for split in ("train", "val"):
        for kind in ("images", "masks"):
            src_dir = source / kind / split
            dst_dir = output / kind / split
            for src in src_dir.glob("*.jpg" if kind == "images" else "*.png"):
                dst = dst_dir / ("legacy_" + src.name)
                if dst.exists():
                    continue
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
                linked += 1
    return linked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-video", type=Path, required=True)
    parser.add_argument("--val-video", type=Path, required=True)
    parser.add_argument("--model", type=Path,
                        default=ROOT / "artifacts" / "track_yolo26n_sem_cube_best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "real_track_dataset")
    parser.add_argument("--device", default="1", help="GPU id; default 1 selects the Tesla K80")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--synthetic-rate", type=float, default=0.25,
                        help="fraction of train frames receiving a synthetic obstacle instance")
    args = parser.parse_args()

    # K80 (sm_37) works with this PyTorch build, but its cuDNN convolution
    # algorithm selection fails for this checkpoint. Native CUDA convs work.
    if args.device != "cpu":
        torch.backends.cudnn.enabled = False
    model = YOLO(str(args.model), task="semantic")
    out = args.output.resolve()
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "masks" / split).mkdir(parents=True, exist_ok=True)
    (out / "previews").mkdir(parents=True, exist_ok=True)

    all_counts = {"train": 0, "val": 0}
    rng = np.random.default_rng(2608)
    for split, video_path in (("train", args.train_video), ("val", args.val_video)):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError("Cannot open video: %s" % video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        width = int(args.imgsz)
        height = int(args.imgsz)
        preview_path = out / "previews" / (split + "_all_frames.mp4")
        writer = cv2.VideoWriter(str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("Cannot create preview: %s" % preview_path)
        metrics_path = out / (split + "_frame_audit.csv")
        with metrics_path.open("w", newline="", encoding="utf-8") as stream:
            fields = ["frame", "background_ratio", "road_ratio", "divider_ratio",
                      "forbidden_ratio", "obstacle_ratio"]
            audit = csv.DictWriter(stream, fieldnames=fields)
            audit.writeheader()
            frame_index = 0
            batch_images: list[np.ndarray] = []
            batch_indices: list[int] = []

            def flush_batch() -> None:
                nonlocal batch_images, batch_indices
                if not batch_images:
                    return
                results = model.predict(batch_images, imgsz=args.imgsz, device=args.device,
                                         batch=len(batch_images), verbose=False)
                for index, image, result in zip(batch_indices, batch_images, results):
                    labels = result.semantic_mask.data.detach().cpu().numpy().astype(np.uint8)
                    if labels.shape != (height, width):
                        labels = cv2.resize(labels, (width, height),
                                            interpolation=cv2.INTER_NEAREST)
                    labels = clean_track_labels(labels)
                    cv2.imwrite(str(out / "images" / split / ("%s_%06d.jpg" % (split, index))),
                                   image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    cv2.imwrite(str(out / "masks" / split / ("%s_%06d.png" % (split, index))),
                                   labels)
                    pixels = np.bincount(labels.reshape(-1), minlength=5)
                    total = float(labels.size)
                    audit.writerow({"frame": index, **{
                        CLASSES[class_id] + "_ratio": pixels[class_id] / total
                        for class_id in range(5)
                    }})
                    writer.write(overlay_frame(image, labels, index))
                    if split == "train" and rng.random() < args.synthetic_rate:
                        synthetic = add_synthetic_obstacle(image, labels, rng)
                        if synthetic is not None:
                            synth_image, synth_labels = synthetic
                            cv2.imwrite(str(out / "images" / split /
                                            ("synthetic_%06d.jpg" % index)), synth_image,
                                        [cv2.IMWRITE_JPEG_QUALITY, 95])
                            cv2.imwrite(str(out / "masks" / split /
                                            ("synthetic_%06d.png" % index)), synth_labels)
                all_counts[split] += len(batch_images)
                if all_counts[split] % 400 < len(batch_images):
                    print("%s: processed %d frames" % (split, all_counts[split]), flush=True)
                batch_images, batch_indices = [], []

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                batch_images.append(frame)
                batch_indices.append(frame_index)
                frame_index += 1
                if len(batch_images) >= args.batch:
                    flush_batch()
            flush_batch()
        cap.release()
        writer.release()

    linked = include_existing_supervised_data(out)
    yaml = ("path: %s\ntrain: images/train\nval: images/val\nmasks_dir: masks\nnames:\n"
            "  0: background\n  1: road\n  2: divider\n  3: forbidden\n  4: obstacle\n") % out
    (out / "data.yaml").write_text(yaml, encoding="utf-8")
    print("Dataset: %s train=%d val=%d" % (out, all_counts["train"], all_counts["val"]))
    print("Linked %d image/mask files from existing supervised data." % linked)
    print("Frame-level masks are model-generated pseudo-labels; inspect previews before training.")


if __name__ == "__main__":
    main()
