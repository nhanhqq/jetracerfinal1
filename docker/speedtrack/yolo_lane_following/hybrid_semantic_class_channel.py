#!/usr/bin/env python3
"""Transfer one semantic output channel without changing lane-class weights."""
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
    parser.add_argument("--class-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base_ckpt = torch.load(args.base, map_location="cpu")
    adapted_ckpt = torch.load(args.adapted, map_location="cpu")
    base_model, adapted_model = model_from_checkpoint(base_ckpt), model_from_checkpoint(adapted_ckpt)
    mixed = copy.deepcopy(base_model)
    base_state, adapted_state = base_model.state_dict(), adapted_model.state_dict()
    keys = ("model.17.classifier.1.weight", "model.17.classifier.1.bias",
            "model.17.aux_head.1.weight", "model.17.aux_head.1.bias")
    mixed_state = mixed.state_dict()
    for key in keys:
        if key not in base_state or base_state[key].shape != adapted_state[key].shape:
            raise ValueError(f"Incompatible semantic head tensor: {key}")
        mixed_state[key][args.class_id].copy_(adapted_state[key][args.class_id])
    mixed.load_state_dict(mixed_state)
    mixed.float().eval()
    output = copy.deepcopy(base_ckpt)
    output["model"], output["ema"] = mixed, None
    output["optimizer"], output["scaler"] = None, None
    output["epoch"], output["best_fitness"] = -1, None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    print(f"Transferred class {args.class_id} channel to {args.output}")


if __name__ == "__main__":
    main()
