#!/usr/bin/env python3
"""Fetch the CC0 raw track captures from mducdaf2/jetracer-car."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
DEST = ROOT / "data" / "raw_captures"
API = "https://api.github.com/repos/mducdaf2/jetracer-car/git/trees/main?recursive=1"
RAW = "https://raw.githubusercontent.com/mducdaf2/jetracer-car/main/"


def fetch(item):
    target = DEST / Path(item["path"]).name
    if not target.is_file() or target.stat().st_size != item["size"]:
        request = Request(RAW + item["path"], headers={"User-Agent": "JetRacer-SEE-dataset-setup"})
        with urlopen(request, timeout=45) as response:
            body = response.read()
        if len(body) != item["size"]:
            raise RuntimeError(f"Unexpected byte count for {item['path']}: {len(body)}")
        target.write_bytes(body)
    digest = sha256(target.read_bytes()).hexdigest()
    return {"path": target.name, "source_path": item["path"],
            "bytes": target.stat().st_size, "sha256": digest}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with urlopen(Request(API, headers={"User-Agent": "JetRacer-SEE-dataset-setup"}), timeout=30) as response:
        tree = json.load(response)["tree"]
    files = [item for item in tree if item["path"].startswith("datasets/raw_captures/")
             and item["path"].lower().endswith((".jpg", ".jpeg", ".png"))]
    with ThreadPoolExecutor(max_workers=8) as pool:
        manifest = list(pool.map(fetch, files))
    record = {"source": "https://github.com/mducdaf2/jetracer-car/tree/main/datasets/raw_captures",
              "license": "CC0-1.0", "images": sorted(manifest, key=lambda row: row["path"])}
    (ROOT / "data" / "raw_captures_manifest.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8")
    print(f"Fetched {len(manifest)} images ({sum(x['bytes'] for x in manifest)/1e6:.2f} MB) to {DEST}")


if __name__ == "__main__":
    main()
