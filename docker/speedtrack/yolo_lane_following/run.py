#!/usr/bin/env python3
import argparse
import copy
import csv
import signal
import statistics
import sys
import threading
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolo_lane_following.config import load_config, resolve_path
from yolo_lane_following.control import (AdaptiveController,
                                         high_speed_control_config)
from yolo_lane_following.semantic_perception import (
    YoloSemanticPerception,
    fallback_lane_is_usable,
)


class LatestFrameReader:
    """Continuously read and retain only the newest OpenCV frame."""

    def __init__(self, source):
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise RuntimeError(f"Cannot open source: {source}")
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame = None
        self._sequence = 0
        self._ended = False
        self._stopping = False
        self.thread = threading.Thread(target=self._read_loop, name="latest-frame-reader",
                                       daemon=True)
        self.thread.start()

    def _read_loop(self):
        while not self._stopping:
            ok, frame = self.capture.read()
            if not ok:
                with self._lock:
                    self._ended = True
                return
            with self._lock:
                self._frame = frame
                self._sequence += 1

    def latest(self, after_sequence):
        with self._lock:
            if self._sequence == after_sequence:
                return None, after_sequence, self._ended
            return self._frame.copy(), self._sequence, self._ended

    @property
    def fps(self):
        return self.capture.get(cv2.CAP_PROP_FPS)

    def stop(self):
        self._stopping = True
        self.capture.release()
        self.thread.join(timeout=1.0)


class CarOutput:
    def __init__(self, cfg: dict, dry_run: bool):
        self.cfg = cfg
        self.dry_run = dry_run
        self.last_effective_steering = 0.0
        self.last_effective_throttle = 0.0
        self.car = None
        if not dry_run:
            from notebook3.basic_motion import JetRacerController
            c = cfg["control"]
            self.car = JetRacerController(c["steering_gain"], c["steering_offset"],
                                          c["throttle_gain"], c["throttle_max"])

    def set(self, steering: float, throttle: float) -> None:
        effective_steering = float(steering)
        if effective_steering >= 0.0:
            effective_steering *= float(self.cfg["control"].get("steering_right_scale", 1.0))
            effective_steering = min(effective_steering, float(self.cfg["control"].get("max_steering_right", 1.0)))
        else:
            effective_steering *= float(self.cfg["control"].get("steering_left_scale", 1.0))
            effective_steering = max(effective_steering, -float(self.cfg["control"].get("max_steering_left", 1.0)))
        self.last_effective_steering = effective_steering
        self.last_effective_throttle = float(throttle)
        if self.car:
            # The steering linkage is asymmetric: on this chassis a positive
            # (right) command produces more wheel angle than a negative one.
            # Calibrate the two sides independently to avoid rollover in
            # right-hand turns while retaining the left turn response.
            self.car.set_steering(effective_steering)
            self.car.set_throttle(throttle)

    def stop(self) -> None:
        if self.car:
            self.car.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO26 lane following runtime")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--source", default="camera", help="camera, webcam index, image or video")
    parser.add_argument("--model", type=Path,
                        help="override config model (.engine, .onnx or .pt)")
    parser.add_argument("--obstacle-model", type=Path,
                        help="optional separate semantic checkpoint used only for the obstacle refinement pass")
    parser.add_argument("--imgsz", type=int,
                        help="override semantic model inference size for offline validation")
    parser.add_argument("--obstacle-imgsz", type=int,
                        help="optional higher inference size used only for obstacle masks")
    parser.add_argument("--obstacle-refine-trigger-area", type=int,
                        help="run the higher-resolution obstacle pass only when the base mask has a component this large in the lower central image; 0 means always")
    parser.add_argument("--obstacle-min-area", type=int,
                        help="ignore smaller predicted obstacle components (source-image pixels)")
    parser.add_argument("--obstacle-confirm-frames", type=int,
                        help="require this many consecutive on-path obstacle frames (1 disables debounce)")
    parser.add_argument("--swap-track-color-classes", action="store_true",
                        help="map legacy red/white class ids to this track's forbidden/divider names")
    parser.add_argument("--no-swap-track-color-classes", action="store_true",
                        help="disable class-id remapping enabled by the config")
    parser.add_argument("--refine-track-boundaries", action="store_true",
                        help="apply local color evidence to YOLO road/boundary pixels")
    parser.add_argument("--refine-red-boundary-only", action="store_true",
                        help="only apply local color correction to the red forbidden region")
    parser.add_argument("--track-red-refine-radius", type=int, default=None)
    parser.add_argument("--track-white-refine-radius", type=int, default=None)
    parser.add_argument("--fallback-model", type=Path,
                        help="optional second semantic model used only if the primary path is blocked")
    parser.add_argument("--fallback-swap-track-color-classes", action="store_true",
                        help="apply the legacy red/white class swap to the fallback model")
    parser.add_argument("--fallback-min-lane-confidence", type=float, default=None)
    parser.add_argument("--fallback-max-primary-obstacle-risk", type=float, default=None,
                        help="refuse fallback if the primary model sees an on-path obstacle")
    parser.add_argument("--no-fallback", action="store_true",
                        help="disable a fallback model declared in the config")
    parser.add_argument("--device", help="override inference device, e.g. cpu or 0")
    parser.add_argument("--sequential", action="store_true",
                        help="process every file frame in order; default keeps only the newest frame")
    parser.add_argument("--arm", action="store_true", help="enable motor output; default is safe dry-run")
    parser.add_argument("--fast-throttle", action="store_true",
                        help="disable automatic curve/confidence/obstacle throttle reduction; blocked/lost paths still stop")
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--output-video", type=Path,
                        help="save annotated segmentation/control output as MP4")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.fast_throttle:
        cfg["control"] = high_speed_control_config(
            cfg["control"], max_throttle=min(1.0, float(
                cfg["control"].get("throttle_max", 1.0))))
    if args.model:
        cfg["models"]["semantic"] = str(args.model.resolve())
    if args.obstacle_model:
        cfg["models"]["obstacle_semantic"] = str(args.obstacle_model.resolve())
    if args.imgsz:
        cfg["models"]["imgsz"] = int(args.imgsz)
    if args.obstacle_imgsz:
        cfg["models"]["obstacle_imgsz"] = int(args.obstacle_imgsz)
    if args.obstacle_refine_trigger_area is not None:
        cfg["models"]["obstacle_refine_trigger_area"] = max(
            0, int(args.obstacle_refine_trigger_area))
    if args.obstacle_min_area is not None:
        cfg["tracking"]["obstacle_min_area"] = int(args.obstacle_min_area)
    if args.obstacle_confirm_frames is not None:
        cfg["tracking"]["obstacle_confirm_frames"] = max(1, args.obstacle_confirm_frames)
    if args.device:
        cfg["models"]["device"] = args.device
    if args.swap_track_color_classes:
        cfg["models"]["swap_track_color_classes"] = True
    if args.no_swap_track_color_classes:
        cfg["models"]["swap_track_color_classes"] = False
    if args.refine_track_boundaries:
        cfg["models"]["refine_track_boundaries"] = True
    if args.refine_red_boundary_only:
        cfg["models"]["refine_track_boundaries"] = True
        cfg["models"]["track_white_refine_radius"] = 0
    if args.track_red_refine_radius is not None:
        cfg["models"]["track_red_refine_radius"] = max(0, args.track_red_refine_radius)
        cfg["models"]["refine_track_boundaries"] = True
    if args.track_white_refine_radius is not None:
        cfg["models"]["track_white_refine_radius"] = max(0, args.track_white_refine_radius)
        cfg["models"]["refine_track_boundaries"] = True
    output = CarOutput(cfg, dry_run=not args.arm)
    perception = YoloSemanticPerception(cfg)
    perception.warmup()
    fallback_perception = None
    fallback_model_path = args.fallback_model or cfg["models"].get("fallback_semantic")
    fallback_min_confidence = (
        args.fallback_min_lane_confidence
        if args.fallback_min_lane_confidence is not None else
        float(cfg["models"].get("fallback_min_lane_confidence", 0.35)))
    fallback_max_primary_risk = (
        args.fallback_max_primary_obstacle_risk
        if args.fallback_max_primary_obstacle_risk is not None else
        float(cfg["models"].get("fallback_max_primary_obstacle_risk", 0.05)))
    if fallback_model_path and not args.no_fallback:
        fallback_cfg = copy.deepcopy(cfg)
        fallback_cfg["models"]["semantic"] = str(
            resolve_path(cfg, str(fallback_model_path)))
        fallback_cfg["models"]["swap_track_color_classes"] = bool(
            args.fallback_swap_track_color_classes or
            cfg["models"].get("fallback_swap_track_color_classes", False))
        fallback_perception = YoloSemanticPerception(fallback_cfg)
        fallback_perception.warmup()
    controller_cfg = dict(
        cfg["control"],
        max_lost_frames=cfg["tracking"]["max_lost_frames"],
        lane_only=cfg["models"].get("lane_only", True),
    )
    controller = AdaptiveController(controller_cfg)

    camera = None
    reader = None
    sequential_capture = None
    if args.source == "camera":
        from jetcam.csi_camera import CSICamera
        c = cfg["camera"]
        camera = CSICamera(width=c["width"], height=c["height"], capture_fps=c["capture_fps"])
        camera.running = True
    else:
        source = int(args.source) if args.source.isdigit() else args.source
        if args.sequential:
            sequential_capture = cv2.VideoCapture(source)
            if not sequential_capture.isOpened():
                raise RuntimeError(f"Cannot open source: {source}")
        else:
            # Read in a background thread and keep only the newest frame. This
            # prevents model latency from turning live input into stale frames.
            reader = LatestFrameReader(source)

    log_dir = resolve_path(cfg, cfg["runtime"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / time.strftime("run_%Y%m%d_%H%M%S.csv")
    stopping = False
    video_writer = None
    reader_sequence = 0

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    last = time.perf_counter()
    rows = []
    fps_samples = []
    latency_samples = []
    frame_count = 0
    with log_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "fps", "latency_ms", "lane_conf", "target_x",
                         "steering", "effective_steering", "throttle", "state",
                         "fallback_used"])
        try:
            while not stopping:
                if camera is not None:
                    latest = camera.value
                    # Snapshot immediately.  jetcam may reuse/update its
                    # backing ndarray while TensorRT is still processing it.
                    frame = latest.copy() if latest is not None else None
                    ok = frame is not None
                elif sequential_capture is not None:
                    ok, frame = sequential_capture.read()
                    if not ok:
                        break
                else:
                    frame, reader_sequence, ended = reader.latest(reader_sequence)
                    if frame is None:
                        if ended:
                            break
                        time.sleep(0.001)
                        continue
                # Match the live CSI path: semantic inference, geometry and
                # control all operate on the configured 224x224 frame. Feeding
                # a 1280x720 replay here made postprocessing needlessly resize
                # full-resolution masks and hid the actual Nano throughput.
                inference_size = (int(cfg["camera"]["width"]), int(cfg["camera"]["height"]))
                if (frame.shape[1], frame.shape[0]) != inference_size:
                    frame = cv2.resize(frame, inference_size, interpolation=cv2.INTER_AREA)
                started = time.perf_counter()
                result = perception.infer(frame)
                fallback_used = False
                if (fallback_perception is not None and not result.lane.valid and
                        result.lane.source == "blocked"):
                    fallback_result = fallback_perception.infer(frame)
                    if fallback_lane_is_usable(
                            result.lane, fallback_result.lane,
                            fallback_min_confidence,
                            result.obstacle_risk,
                            bool(result.obstacle_boxes),
                            fallback_max_primary_risk,
                            primary_obstacle_boxes=result.obstacle_boxes,
                            frame_shape=frame.shape[:2],
                            fallback_obstacle_risk=fallback_result.obstacle_risk):
                        result = fallback_result
                        fallback_used = True
                now = time.perf_counter()
                dt, last = now - last, now
                command = controller.update(result.lane, result.obstacle_risk,
                                            frame.shape[1], dt,
                                            result.forbidden_left, result.forbidden_right,
                                            result.escape_steering, result.forbidden_front)
                output.set(command.steering, command.throttle)
                elapsed = time.perf_counter() - started
                annotated = result.annotated
                cv2.putText(annotated, command.state, (5, 16), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (0, 255, 255), 1, cv2.LINE_AA)
                if fallback_used:
                    cv2.putText(annotated, "FALLBACK", (5, 32),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                                (0, 255, 255), 1, cv2.LINE_AA)
                if args.output_video:
                    if video_writer is None:
                        args.output_video.parent.mkdir(parents=True, exist_ok=True)
                        if sequential_capture is not None:
                            source_fps = sequential_capture.get(cv2.CAP_PROP_FPS)
                        else:
                            source_fps = reader.fps if reader is not None else cfg["camera"]["capture_fps"]
                        if not source_fps or source_fps <= 0:
                            source_fps = 20.0
                        video_writer = cv2.VideoWriter(
                            str(args.output_video), cv2.VideoWriter_fourcc(*"mp4v"), source_fps,
                            (annotated.shape[1], annotated.shape[0]))
                        if not video_writer.isOpened():
                            raise RuntimeError(f"Cannot create output video: {args.output_video}")
                    video_writer.write(annotated)
                frame_count += 1
                # Exclude model warm-up from the performance summary.
                if frame_count > 1:
                    fps_samples.append(1.0 / max(dt, 1e-6))
                    latency_samples.append(elapsed * 1000)
                rows.append([time.time(), 1.0 / max(dt, 1e-6), elapsed * 1000,
                             result.lane.confidence, result.lane.target_x,
                             command.steering, output.last_effective_steering,
                             command.throttle, command.state,
                             int(fallback_used)])
                if len(rows) >= int(cfg["runtime"]["log_every"]):
                    writer.writerows(rows); stream.flush(); rows.clear()
                if args.display:
                    cv2.imshow("YOLO26 lane following", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            output.stop()
            if rows:
                writer.writerows(rows)
            if camera is not None:
                camera.running = False
            if reader is not None:
                reader.stop()
            if sequential_capture is not None:
                sequential_capture.release()
            if video_writer is not None:
                video_writer.release()
            if args.display:
                cv2.destroyAllWindows()
    print(f"Log: {log_path}")
    if fps_samples:
        print(f"Frames: {frame_count} | median FPS: {statistics.median(fps_samples):.1f} | "
              f"median latency: {statistics.median(latency_samples):.1f} ms")


if __name__ == "__main__":
    main()
