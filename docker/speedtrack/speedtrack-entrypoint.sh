#!/usr/bin/env bash
set -euo pipefail

export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libgomp.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="/opt/image-cublas/usr/local/cuda-10.2/targets/aarch64-linux/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd /workspace/jetracer_speedtrack
exec "$@"
