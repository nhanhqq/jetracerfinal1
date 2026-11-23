#!/usr/bin/env python3
"""Create a weight-space interpolation between compatible YOLO checkpoints."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch


def model_from_checkpoint(checkpoint: dict):
    return checkpoint.get("ema") or checkpoint.get("model")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True,
                        help="fraction of adapted checkpoint weights, in [0, 1]")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        parser.error("--alpha must be between 0 and 1")

    base_ckpt = torch.load(args.base, map_location="cpu")
    adapted_ckpt = torch.load(args.adapted, map_location="cpu")
    base_model = model_from_checkpoint(base_ckpt)
    adapted_model = model_from_checkpoint(adapted_ckpt)
    base_state, adapted_state = base_model.state_dict(), adapted_model.state_dict()
    if base_state.keys() != adapted_state.keys():
        raise ValueError("Checkpoint architectures/state keys differ")

    mixed_model = copy.deepcopy(base_model)
    mixed_state = {}
    for key, base_tensor in base_state.items():
        adapted_tensor = adapted_state[key]
        if base_tensor.shape != adapted_tensor.shape:
            raise ValueError(f"Shape mismatch at {key}")
        if base_tensor.is_floating_point():
            mixed_state[key] = (base_tensor.float() * (1.0 - args.alpha) +
                                adapted_tensor.float() * args.alpha).to(base_tensor.dtype)
        else:
            mixed_state[key] = adapted_tensor
    mixed_model.load_state_dict(mixed_state)
    mixed_model.float().eval()

    output = copy.deepcopy(base_ckpt)
    output["model"] = mixed_model
    output["ema"] = None
    output["optimizer"] = None
    output["scaler"] = None
    output["epoch"] = -1
    output["best_fitness"] = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    print(f"Saved alpha={args.alpha:.3f} checkpoint: {args.output}")


if __name__ == "__main__":
    main()
