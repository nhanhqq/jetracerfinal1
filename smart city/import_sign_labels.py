#!/usr/bin/env python3
"""Convert reviewed browser annotations into a YOLO26n train/val dataset."""
import argparse
import json
from pathlib import Path
import shutil

import yaml

ROOT = Path(__file__).resolve().parent
CLASSES = ["green-light", "left-turn-sign", "prohibition-sign", "red-light",
           "right-turn-sign", "straight-ahead-sign", "stop-sign", "pedestrian-sign",
           "speed-limit-10", "speed-limit-20", "speed-limit-30", "speed-limit-40",
           "speed-limit-50", "speed-limit-60", "speed-limit-70", "speed-limit-80",
           "speed-limit-90", "speed-limit-100", "speed-limit-110", "speed-limit-120"]


def split_by_time(images):
    ordered = sorted(images, key=lambda x: int(Path(x["path"]).stem.split("_")[-1]))
    groups, group = [], []
    prev = None
    for item in ordered:
        stamp = int(Path(item["path"]).stem.split("_")[-1])
        if prev is not None and stamp - prev > 3000 and group:
            groups.append(group); group = []
        group.append(item); prev = stamp
    if group: groups.append(group)
    val_ids = {i for i in range(len(groups)) if i % 5 == 4}
    if not val_ids and len(groups) > 1: val_ids = {len(groups)-1}
    return {x["path"]: ("val" if i in val_ids else "train")
            for i, g in enumerate(groups) for x in g}, len(groups)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("annotations", type=Path)
    p.add_argument("--images", type=Path, default=ROOT / "data" / "raw_captures")
    p.add_argument("--output", type=Path, default=ROOT / "data" / "manual_signs")
    a = p.parse_args()
    doc = json.loads(a.annotations.read_text(encoding="utf-8"))
    if doc.get("classes") not in (CLASSES, CLASSES[:6]):
        raise SystemExit("Unexpected class list in annotations.json")
    items = doc.get("images", [])
    missing_review = [x["path"] for x in items if not x.get("reviewed")]
    if missing_review:
        raise SystemExit(f"Review every image first; {len(missing_review)} still unreviewed (first: {missing_review[0]})")
    assignments, groups = split_by_time(items)
    if groups < 2:
        raise SystemExit("Need at least two time-separated image groups for train/val")
    counts = {"train": [0] * len(CLASSES), "val": [0] * len(CLASSES)}
    for item in items:
        name = Path(item["path"]).name
        source = a.images / name
        if not source.is_file(): raise SystemExit(f"Missing image {source}")
        split = assignments[item["path"]]
        target_image = a.output / split / "images" / name
        target_label = a.output / split / "labels" / (Path(name).stem + ".txt")
        target_image.parent.mkdir(parents=True, exist_ok=True); target_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target_image)
        rows=[]
        for box in item.get("boxes", []):
            cls=int(box["cls"]); x=float(box["x"]); y=float(box["y"]); w=float(box["w"]); h=float(box["h"])
            if cls not in range(len(CLASSES)) or min(x,y,w,h)<0 or x+w>1 or y+h>1 or w<=0 or h<=0:
                raise SystemExit(f"Invalid box in {name}: {box}")
            rows.append(f"{cls} {x+w/2:.6f} {y+h/2:.6f} {w:.6f} {h:.6f}")
            counts[split][cls]+=1
        target_label.write_text("\n".join(rows)+("\n" if rows else ""),encoding="utf-8")
    config={"path":str(a.output.resolve()),"train":"train/images","val":"val/images",
            "names":{i:name for i,name in enumerate(CLASSES)}}
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/"data.yaml").write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    (a.output/"annotation_summary.json").write_text(json.dumps({"images":len(items),"sequence_groups":groups,"instances":counts},indent=2),encoding="utf-8")
    print(json.dumps({"images":len(items),"groups":groups,"instances":counts,"yaml":str(a.output/"data.yaml")},indent=2))


if __name__ == "__main__": main()
