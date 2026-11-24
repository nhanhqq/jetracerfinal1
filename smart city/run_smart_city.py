#!/usr/bin/env python3
"""Launch the shared Smart City runtime from this study folder."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "docker" / "speedtrack"
if not RUNTIME.is_dir():
    raise SystemExit(f"Smart City runtime not found: {RUNTIME}")
sys.path.insert(0, str(RUNTIME))

from yolo_lane_following.run_smart_city import main

if __name__ == "__main__":
    main()
