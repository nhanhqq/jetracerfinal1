#!/usr/bin/env python3
"""Create a separate semantic checkpoint with a calibrated class-logit bias.

This is an inference calibration experiment, not retraining. The source model is
never modified; output must be a new path. It targets the final classifier's
per-class bias so ordinary PyTorch/ONNX/TensorRT predictors can use the result.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--class-id", type=int, default=4)
    parser.add_argument("--delta", type=float, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite " + str(args.output))
    model = YOLO(str(args.model), task="semantic")
    head = model.model.model[-1]
    classifier = head.classifier[-1]
    if not isinstance(classifier, torch.nn.Conv2d):
        raise TypeError("Expected final semantic classifier to be Conv2d")
    if not 0 <= args.class_id < classifier.bias.numel():
        raise ValueError("class id outside classifier output channels")
    before = float(classifier.bias[args.class_id].detach().cpu())
    with torch.no_grad():
        classifier.bias[args.class_id].add_(float(args.delta))
    after = float(classifier.bias[args.class_id].detach().cpu())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.output))
    print("class_id=%d bias %.6f -> %.6f; saved %s" %
          (args.class_id, before, after, args.output.resolve()))


if __name__ == "__main__":
    main()
