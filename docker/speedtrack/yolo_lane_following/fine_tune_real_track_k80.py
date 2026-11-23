#!/usr/bin/env python3
"""Fine-tune the existing five-class semantic checkpoint on the real-track set."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "real_track_dataset" / "data.yaml")
    parser.add_argument("--model", type=Path,
                        default=ROOT / "artifacts" / "track_yolo26n_sem_cube_best.pt")
    parser.add_argument("--device", default="1", help="Tesla K80 is CUDA device 1 on this host")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=224,
                        help="training image size; validate with the same runtime size")
    parser.add_argument("--lr0", type=float, default=0.001,
                        help="initial learning rate; use a smaller value for warm fine-tuning")
    parser.add_argument("--optimizer", choices=("AdamW", "SGD", "auto"), default="AdamW",
                        help="explicit optimizer; auto may ignore lr0 on some Ultralytics versions")
    parser.add_argument("--warmup-epochs", type=float, default=3.0,
                        help="optimizer warm-up duration in epochs")
    parser.add_argument("--cls-pw", type=float, default=0.0,
                        help="pixel-frequency class-weight exponent for rare semantic classes")
    parser.add_argument("--name", default="track_real_video_k80")
    parser.add_argument("--output-name", default="track_real_video_k80_best.pt")
    args = parser.parse_args()

    if args.device != "cpu":
        # On this K80/Torch 1.12 stack, cuDNN cannot select a convolution
        # algorithm for this checkpoint; native CUDA kernels pass inference.
        torch.backends.cudnn.enabled = False
        torch.cuda.set_device(int(args.device))
        print("Training on", torch.cuda.get_device_name(int(args.device)), flush=True)
    model = YOLO(str(args.model))
    result = model.train(
        data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, device=args.device, workers=args.workers, cache=False,
        lr0=args.lr0, optimizer=args.optimizer, warmup_epochs=args.warmup_epochs,
        cls_pw=args.cls_pw,
        project=str(ROOT / "runs"), name=args.name, exist_ok=True,
        patience=8, seed=2608, deterministic=False, amp=False,
        degrees=3.0, translate=0.05, scale=0.12, hsv_h=0.01,
        hsv_s=0.12, hsv_v=0.18, mosaic=0.0, close_mosaic=0,
        plots=True, val=True,
    )
    best = Path(result.save_dir) / "weights" / "best.pt"
    target = ROOT / "artifacts" / args.output_name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, target)
    print("Candidate checkpoint:", target)
    print("Run directory:", result.save_dir)


if __name__ == "__main__":
    main()
