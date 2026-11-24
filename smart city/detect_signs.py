#!/usr/bin/env python3
"""Run the YOLO26n tabletop traffic-sign detector on an image/video/camera."""
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0",
                        help="camera index, image path, video path, or image directory")
    parser.add_argument("--model", type=Path,
                        help="checkpoint (defaults to fine-tuned model when available, else YOLO26n base)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--device", default=None,
                        help="Ultralytics device, e.g. 0, cpu, or leave unset for automatic")
    parser.add_argument("--save-dir", type=Path, default=ROOT / "runs" / "sign_predictions")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    custom_candidates = [ROOT / "models" / "traffic_sign_yolo26n_see.pt",
                         ROOT / "models" / "traffic_sign_yolo26n.pt"]
    custom = next((path for path in custom_candidates if path.is_file()), None)
    model_path = (args.model or custom or ROOT / "models" / "yolo26n.pt").resolve()
    if not model_path.is_file():
        parser.error(f"YOLO26n checkpoint not found: {model_path}")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install the Ultralytics package in the runtime environment to run YOLO26n.") from exc

    using_base = model_path == (ROOT / "models" / "yolo26n.pt").resolve()
    if using_base:
        print("Using pretrained YOLO26n base weights. Fine-tune on reviewed tabletop sign boxes for custom sign classes.")
    model = YOLO(str(model_path))
    source = int(args.source) if args.source.isdecimal() else args.source
    predict_args = {
        "source": source,
        "stream": True,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "show": args.show,
        "save": not args.no_save,
        "project": str(args.save_dir.parent),
        "name": args.save_dir.name,
        "exist_ok": True,
        "verbose": False,
    }
    if args.device is not None:
        predict_args["device"] = args.device
    if using_base:
        # COCO contains only generic traffic-light and stop-sign categories;
        # hide unrelated tabletop objects such as chairs, plants, and vases.
        predict_args["classes"] = [9, 11]

    for frame_number, result in enumerate(model.predict(**predict_args)):
        for box in result.boxes or []:
            cls_id = int(box.cls.item())
            confidence = float(box.conf.item())
            x1, y1, x2, y2 = (round(float(value), 1) for value in box.xyxy[0].tolist())
            class_name = result.names.get(cls_id, str(cls_id))
            print(f"frame={frame_number} class={class_name} confidence={confidence:.3f} "
                  f"bbox_xyxy=({x1}, {y1}, {x2}, {y2})")


if __name__ == "__main__":
    main()
