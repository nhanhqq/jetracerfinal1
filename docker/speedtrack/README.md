# SpeedTrack JetPack 4 image

This ARM64 image packages the live SpeedTrack notebooks, the complete controller
source extracted from the notebook, the runtime model checkpoints, JetRacer
Python API, and JetPack 4/TensorRT 8.2 compatible cuBLAS libraries.

It is intended for Jetson vehicles running the same JetPack 4 / L4T r32.7 base
as `jp4-gst-stable-20260812`. It is not a generic x86 or JetPack 5/6 image.
TensorRT engines are not included because they are specific to the Jetson GPU
and TensorRT version. The notebook builds an engine for the current vehicle on
first model warmup. Keep the engine cache volume on that vehicle only.

## Start on a Jetson

Build the image from the repository root with the canonical notebooks collected
under `speedtrack/notebooks/`:

```bash
./docker/speedtrack/build-image.sh quangnhan2006/jetracer-yolo:speedtrack_local
```

The script stages the Docker directory and copies the canonical notebook folder
into that temporary build context; there are no second notebook copies in
`docker/speedtrack/`.

```bash
docker pull quangnhan2006/jetracer-yolo:speedtrack_23112026

docker run --rm -it \
  --ipc=host \
  --runtime=nvidia \
  --privileged \
  --network=host \
  -e NVIDIA_DISABLE_REQUIRE=1 \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v /dev:/dev \
  -v speedtrack-engines:/workspace/jetracer_speedtrack/speedtrack_data/engines \
  quangnhan2006/jetracer-yolo:speedtrack_23112026
```

Open `http://<jetson-ip>:8890` and open `notebooks/speedtrack_live.ipynb`.
Run notebook cells from top to bottom. The first model warmup compiles the
vehicle-specific TensorRT engine; later starts reuse it from the named Docker
volume. To use another Jetson, give it a fresh volume name so it builds its own
engine.

The motor remains disarmed on startup. Begin with the drive wheels lifted and
the physical emergency stop ready; the live notebook starts with a 0.12 throttle
cap. Keep the Jetson camera, motor driver, and JetPack release compatible with
the base image.

The image includes inference/runtime code and runtime weights. Training ZIPs,
recorded videos, and experiment logs are excluded because they are not needed
to run the vehicle and would add several gigabytes to every pull.
