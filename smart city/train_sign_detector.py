#!/usr/bin/env python3
"""Fine-tune a YOLO26 nano detector after a reviewed SEE dataset is prepared."""
import argparse
import os
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path,
                        default=ROOT / "data" / "see_rules" / "data.yaml",
                        help="reviewed YOLO detection data.yaml with train/val images and class names")
    parser.add_argument("--weights", type=Path,
                        default=ROOT / "models" / "yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--threads", type=int, default=12,
                        help="PyTorch CPU threads; important on ARM when training without CUDA")
    parser.add_argument("--resume", action="store_true",
                        help="resume the existing run from weights/last.pt")
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    parser.add_argument("--run-name", default="see_sign_yolo26n",
                        help="Ultralytics run folder name")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "models" / "traffic_sign_yolo26n.pt",
                        help="where to copy best.pt and export ONNX")
    args = parser.parse_args()
    data_path = args.data.resolve()
    if not data_path.is_file():
        raise SystemExit(f"Dataset YAML does not exist: {data_path}")
    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("names") or not data.get("train") or not data.get("val"):
        raise SystemExit("data.yaml must define train, val, and names")
    root = Path(data.get("path", data_path.parent))
    if not root.is_absolute():
        # Ultralytics resolves a relative dataset `path` from the current
        # working directory, so validate the same location before training.
        root = root.resolve()
    for split in ("train", "val"):
        split_path = Path(data[split])
        if not split_path.is_absolute():
            split_path = root / split_path
        if not split_path.exists():
            raise SystemExit(f"{split} data path does not exist: {split_path}")
    if args.resume:
        resume_weights = args.project / args.run_name / "weights" / "last.pt"
        if not resume_weights.is_file():
            raise SystemExit(f"Resume checkpoint is missing: {resume_weights}")
        weights = resume_weights
    else:
        weights = args.weights
    if not weights.is_file():
        raise SystemExit(f"YOLO26 starting checkpoint is missing: {args.weights}")

    import torch
    torch.set_num_threads(max(1, min(args.threads, os.cpu_count() or args.threads)))
    torch.set_num_interop_threads(1)
    from ultralytics import YOLO
    model = YOLO(str(weights.resolve()))
    train_args = dict(
        data=str(data_path), epochs=max(1, args.epochs), patience=20,
        imgsz=args.imgsz, batch=args.batch, workers=4, device=args.device,
        project=str(args.project), name=args.run_name, exist_ok=True,
        fliplr=0.0, degrees=8.0, scale=0.4, hsv_h=0.015, hsv_s=0.55,
        hsv_v=0.35, mosaic=0.7, close_mosaic=10, seed=42,
    )
    if args.resume:
        train_args["resume"] = True
    result = model.train(**train_args)
    best = Path(result.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit(f"Training did not produce best.pt: {best}")
    target = args.output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy2(best, target)
    YOLO(str(target)).export(format="onnx", imgsz=args.imgsz, simplify=True,
                             dynamic=False)
    print(f"Best checkpoint: {target}")
    print(f"ONNX export: {target.with_suffix('.onnx')}")


if __name__ == "__main__":
    main()
