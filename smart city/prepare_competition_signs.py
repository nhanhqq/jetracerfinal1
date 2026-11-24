#!/usr/bin/env python3
"""Build a twenty-class SEE dataset from tabletop labels plus CC-BY road signs.

The public Hugging Face archive is read with HTTP byte ranges, so this script
extracts only the relevant labeled frames instead of downloading its 905 MB
archive. A local copy of the archive can be passed with --archive.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import urllib.request
import zipfile

import cv2
import yaml


ROOT = Path(__file__).resolve().parent
SOURCE_URL = "https://huggingface.co/datasets/star092304/Traffic-sign-detection-VietNam"
ARCHIVE_URL = SOURCE_URL + "/resolve/main/traffic-sign-detection-vietnam.zip"
ARCHIVE_SIZE = 904_774_951
CLASS_NAMES = [
    "green-light", "left-turn-sign", "prohibition-sign", "red-light",
    "right-turn-sign", "straight-ahead-sign", "stop-sign", "pedestrian-sign",
    "speed-limit-10", "speed-limit-20", "speed-limit-30", "speed-limit-40",
    "speed-limit-50", "speed-limit-60", "speed-limit-70", "speed-limit-80",
    "speed-limit-90", "speed-limit-100", "speed-limit-110", "speed-limit-120",
]
SOURCE_TO_TARGET = {
    0: 2, 52: 1, 53: 4, 54: 0, 55: 3, 64: 6,
    33: 7, 47: 7,
    57: 8, 61: 9, 62: 10, 2: 11, 39: 12, 12: 13,
    40: 14, 41: 15, 63: 16, 58: 17, 59: 18, 60: 19,
}
TARGET_IDS = set(SOURCE_TO_TARGET)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


class HttpRangeFile(io.RawIOBase):
    """Read a remote ZIP by 1 MiB ranges with a bounded LRU cache."""
    def __init__(self, url: str, size: int, block_size: int = 1 << 20,
                 max_cached_blocks: int = 32):
        from collections import OrderedDict
        self.url, self.size, self.block_size = url, size, block_size
        self.position = 0
        self.cache = OrderedDict()
        self.max_cached_blocks = max_cached_blocks

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET: self.position = offset
        elif whence == io.SEEK_CUR: self.position += offset
        elif whence == io.SEEK_END: self.position = self.size + offset
        else: raise ValueError(f"invalid whence: {whence}")
        if self.position < 0: raise ValueError("negative seek")
        return self.position

    def _block(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        start = index * self.block_size
        end = min(self.size - 1, start + self.block_size - 1)
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=90) as response:
            block = response.read()
            if response.status != 206 and not (start == 0 and len(block) == self.size):
                raise OSError(f"HTTP server did not honor byte range {start}-{end}")
        if len(block) != end - start + 1:
            raise OSError(f"short HTTP range read at {start}: {len(block)} bytes")
        self.cache[index] = block
        while len(self.cache) > self.max_cached_blocks:
            self.cache.popitem(last=False)
        return block

    def read(self, size=-1):
        if size is None or size < 0: size = self.size - self.position
        size = min(size, max(0, self.size - self.position))
        output = bytearray()
        while size:
            block_id = self.position // self.block_size
            offset = self.position % self.block_size
            block = self._block(block_id)
            chunk = block[offset:offset + min(size, self.block_size - offset)]
            if not chunk: break
            output.extend(chunk)
            self.position += len(chunk)
            size -= len(chunk)
        return bytes(output)


def parse_target_rows(text: str):
    rows, present, clipped_count = [], set(), 0
    malformed_count, malformed_target = 0, False
    for line_number, line in enumerate(text.splitlines(), 1):
        fields = line.split()
        if not fields: continue
        if len(fields) != 5:
            malformed_count += 1
            try: malformed_target |= int(fields[0]) in TARGET_IDS
            except (ValueError, IndexError): pass
            continue
        try:
            source_id = int(fields[0])
            values = [float(v) for v in fields[1:]]
        except ValueError:
            malformed_count += 1
            continue
        if source_id not in range(82) or not all(0 <= v <= 1 for v in values):
            raise ValueError(f"bad YOLO label at row {line_number}")
        cx, cy, bw, bh = values
        x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        overflow = max(0.0, -x1, -y1, x2 - 1.0, y2 - 1.0)
        if overflow > .04:
            raise ValueError(f"bbox overflows image by {overflow:.4f} at row {line_number}")
        if overflow:
            x1, y1, x2, y2 = max(0., x1), max(0., y1), min(1., x2), min(1., y2)
            values = [(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1]
            clipped_count += 1
        if source_id not in SOURCE_TO_TARGET: continue
        target_id = SOURCE_TO_TARGET[source_id]
        rows.append(f"{target_id} " + " ".join(f"{v:.6f}" for v in values))
        present.add(target_id)
    return rows, present, clipped_count, malformed_count, malformed_target


def _box_iou(left: str, right: str) -> float:
    a, b = left.split(), right.split()
    if len(a) != 5 or len(b) != 5 or a[0] != b[0]: return 0.0
    cx1, cy1, w1, h1 = map(float, a[1:]); cx2, cy2, w2, h2 = map(float, b[1:])
    x11, y11, x12, y12 = cx1-w1/2, cy1-h1/2, cx1+w1/2, cy1+h1/2
    x21, y21, x22, y22 = cx2-w2/2, cy2-h2/2, cx2+w2/2, cy2+h2/2
    inter = max(0, min(x12,x22)-max(x11,x21))*max(0,min(y12,y22)-max(y11,y21))
    union = w1*h1+w2*h2-inter
    return inter/union if union > 0 else 0.0


def relabel_tabletop(source: Path, output: Path, split: str, counts: Counter,
                     class_count: int = 6):
    images = sorted(p for p in (source / split / "images").iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    for image in images:
        label = source / split / "labels" / f"{image.stem}.txt"
        if not label.is_file(): raise FileNotFoundError(f"missing tabletop label: {label}")
        rows = []
        for line in label.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            fields = line.split()
            if len(fields) != 5 or int(fields[0]) not in range(class_count):
                raise ValueError(f"invalid tabletop label: {label}")
            rows.append(" ".join(fields))
        dst_image = output / split / "images" / image.name
        dst_label = output / split / "labels" / f"{image.stem}.txt"
        dst_image.parent.mkdir(parents=True, exist_ok=True)
        dst_label.parent.mkdir(parents=True, exist_ok=True)
        if dst_image.exists():
            if dst_image.resolve() != image.resolve() and hashlib.sha256(dst_image.read_bytes()).digest() != hashlib.sha256(image.read_bytes()).digest():
                raise ValueError(f"manual image name collides with a different sample: {image.name}")
            existing = dst_label.read_text(encoding="utf-8").splitlines() if dst_label.exists() else []
            additions = []
            for row in rows:
                if any(_box_iou(row, prior) >= .55 for prior in existing + additions):
                    continue
                additions.append(row)
            rows = additions
            existing.extend(rows)
            dst_label.write_text("\n".join(existing) + ("\n" if existing else ""), encoding="utf-8")
        else:
            dst_image.symlink_to(image.resolve())
            dst_label.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        for row in rows:
            counts[CLASS_NAMES[int(row.split()[0])]] += 1


def selected_remote_members(archive, split: str, max_per_class: int, seed: int):
    prefix = f"dataset/{split}/labels/"
    labels = [info for info in archive.infolist()
              if info.filename.startswith(prefix) and info.filename.endswith(".txt")]
    candidates = []
    clipped_total, malformed_total, malformed_target_images = 0, 0, 0
    for index, info in enumerate(labels, 1):
        try:
            rows, classes, clipped, malformed, malformed_target = parse_target_rows(
                archive.read(info).decode("utf-8"))
        except ValueError as exc:
            raise ValueError(f"{info.filename}: {exc}") from exc
        if not classes: continue
        malformed_total += malformed
        if malformed_target:
            malformed_target_images += 1
            continue
        image_path = prefix.replace("labels/", "images/") + info.filename[len(prefix):-4] + ".jpg"
        if image_path not in archive.NameToInfo: continue
        candidates.append((info.filename, image_path, rows, classes))
        clipped_total += clipped
        if index % 2000 == 0: print(f"Scanned {split} labels: {index}/{len(labels)}", flush=True)
    rng = random.Random(seed + (0 if split == "train" else 100_003))
    rng.shuffle(candidates)
    limits = {class_id: max_per_class for class_id in range(20)}
    selected, counts = [], Counter()
    for candidate in candidates:
        _, _, rows, classes = candidate
        if any(counts[c] < limits[c] for c in classes):
            selected.append(candidate)
            counts.update(int(row.split()[0]) for row in rows)
    # Do not retain an arbitrarily large tail once every requested class cap is met.
    return selected, counts, len(labels), clipped_total, malformed_total, malformed_target_images


def prepare(archive_path: Path | None, output: Path, tabletop: Path,
            max_train: int, max_val: int, seed: int, force: bool,
            manual: Path | None = None):
    if output.exists():
        if not force: raise FileExistsError(f"{output} exists; pass --force to rebuild")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    counts = {split: Counter() for split in ("train", "val")}
    for split in ("train", "val"):
        relabel_tabletop(tabletop, output, split, counts[split])
        if manual and manual.is_dir():
            relabel_tabletop(manual, output, split, counts[split], class_count=20)

    if archive_path:
        zf = zipfile.ZipFile(archive_path)
        digest = hashlib.sha256()
        with archive_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        archive_sha = digest.hexdigest()
    else:
        zf = zipfile.ZipFile(HttpRangeFile(ARCHIVE_URL, ARCHIVE_SIZE))
        archive_sha = "Hugging Face Xet SHA256 1ff61602ba2f5ff744611831d1f202fbf723a7ee871739e9006994844d2a8b42"
    source_counts, files_selected, clipped_boxes, malformed_counts = {}, {}, Counter(), {}
    duplicate_images_skipped = Counter()
    split_hashes = {
        split: {hashlib.sha256(p.read_bytes()).digest()
               for p in (output / split / "images").iterdir() if p.is_file()}
        for split in ("train", "val")
    }
    try:
        for split, cap in (("train", max_train), ("val", max_val)):
            members, selected_counts, scanned, clipped, malformed, invalid_targets = selected_remote_members(zf, split, cap, seed)
            source_counts[split] = {CLASS_NAMES[c]: selected_counts[c]
                                    for c in range(20) if selected_counts[c]}
            requested_selected = len(members)
            clipped_boxes[split] = clipped
            malformed_counts[split] = {"malformed_rows_skipped": malformed,
                                        "images_with_malformed_target_rows_skipped": invalid_targets}
            # ZIP payloads are physically ordered; sorted reads reuse each
            # byte-range block instead of refetching blocks in random order.
            members.sort(key=lambda item: zf.getinfo(item[1]).header_offset)
            actual_selected = 0
            for label_member, image_member, rows, _classes in members:
                image_name = Path(image_member).name
                output_name = f"hf_{Path(image_name).stem}.jpg"
                dst_image = output / split / "images" / output_name
                dst_label = output / split / "labels" / f"{Path(output_name).stem}.txt"
                dst_image.parent.mkdir(parents=True, exist_ok=True)
                dst_label.parent.mkdir(parents=True, exist_ok=True)
                image_bytes = zf.read(image_member)
                digest = hashlib.sha256(image_bytes).digest()
                if digest in split_hashes["train"] or digest in split_hashes["val"]:
                    duplicate_images_skipped[split] += 1
                    continue
                dst_image.write_bytes(image_bytes)
                dst_label.write_text("\n".join(rows) + "\n", encoding="utf-8")
                counts[split].update(CLASS_NAMES[int(row.split()[0])] for row in rows)
                split_hashes[split].add(digest)
                actual_selected += 1
                if counts[split].total() % 1000 < len(rows):
                    print(f"Extracted {split}: {counts[split].total()} target labels", flush=True)
            files_selected[split] = actual_selected
            source_counts[split]["selected_images_before_duplicate_filter"] = requested_selected
            source_counts[split]["scanned_label_files"] = scanned
    finally:
        zf.close()

    names = {i: name for i, name in enumerate(CLASS_NAMES)}
    config = {"path": os.path.relpath(output.resolve(), Path.cwd()), "train": "train/images",
              "val": "val/images", "names": names}
    (output / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    manifest = {
        "base_tabletop_dataset": str(tabletop.resolve()), "base_tabletop_images": 600,
        "additional_source": SOURCE_URL, "license": "CC BY 4.0",
        "archive_sha256_or_xet": archive_sha, "mapped_source_ids": SOURCE_TO_TARGET,
        "classes": CLASS_NAMES, "max_images_per_class_per_split": {"train": max_train, "val": max_val},
        "additional_images_per_split": files_selected,
        "duplicate_images_skipped_by_split": dict(duplicate_images_skipped),
        "instances_per_split": {s: dict(c) for s, c in counts.items()},
        "source_instances_and_scanned_labels": source_counts,
        "edge_boxes_clipped_for_rounding": dict(clipped_boxes),
        "malformed_source_rows": malformed_counts,
        "domain_gap": "Additional samples are outdoor Vietnamese road imagery; tabletop validation remains separate and is not replaced.",
    }
    (output / "source_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "ATTRIBUTION.txt").write_text(
        "Additional traffic-sign examples: star092304/Traffic-sign-detection-VietNam\n"
        "https://huggingface.co/datasets/star092304/Traffic-sign-detection-VietNam\n"
        "License: CC BY 4.0. Cite and retain this attribution when redistributing.\n",
        encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="local source ZIP; otherwise HTTP range reads are used")
    parser.add_argument("--tabletop", type=Path, default=ROOT / "data" / "see_signs")
    parser.add_argument("--manual", type=Path,
                        help="optional reviewed data/manual_signs set from the annotation tool")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "see_rules")
    parser.add_argument("--max-train-per-class", type=int, default=80)
    parser.add_argument("--max-val-per-class", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    manifest = prepare(args.archive.resolve() if args.archive else None,
                       args.output.resolve(), args.tabletop.resolve(),
                       args.max_train_per_class, args.max_val_per_class,
                       args.seed, args.force,
                       args.manual.resolve() if args.manual else None)
    print(json.dumps({"output": str(args.output.resolve()),
                      "additional_images_per_split": manifest["additional_images_per_split"],
                      "instances_per_split": manifest["instances_per_split"]}, indent=2))


if __name__ == "__main__": main()
