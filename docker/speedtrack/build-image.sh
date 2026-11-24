#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
image_tag="${1:-quangnhan2006/jetracer-yolo:speedtrack_local}"
build_context="$(mktemp -d)"
trap 'rm -rf "$build_context"' EXIT

cp -a "$repo_root/docker/speedtrack/." "$build_context/"
mkdir -p "$build_context/notebooks"
cp -a "$repo_root/speedtrack/notebooks/." "$build_context/notebooks/"
docker build -f "$build_context/Dockerfile" -t "$image_tag" "$build_context"
