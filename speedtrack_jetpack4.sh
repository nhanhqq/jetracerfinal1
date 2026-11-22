#!/usr/bin/env bash
# Run inside the JetPack 4 Docker image before starting Jupyter or Python.
set -euo pipefail

package=libcublas10
version=10.2.3.300-1
cache="${XDG_CACHE_HOME:-$HOME/.cache}/speedtrack/cublas-$version"
library_path=usr/local/cuda-10.2/targets/aarch64-linux/lib
mkdir -p "$(dirname "$cache")"
(
    flock -x 9
    if [[ ! -s "$cache/$library_path/libcublas.so.10" ||
          ! -s "$cache/$library_path/libcublasLt.so.10" ]]; then
        staging=$(mktemp -d "$(dirname "$cache")/cublas.XXXXXX")
        trap 'rm -rf -- "$staging"' EXIT
        cd "$staging"
        apt-get download "$package=$version"
        dpkg-deb -x "${package}_${version}_arm64.deb" extracted
        mkdir -p "$cache/$library_path"
        cp -a "extracted/$library_path/." "$cache/$library_path/"
    fi
) 9>"$cache.lock"
export LD_LIBRARY_PATH="$cache/$library_path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libgomp.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
exec "$@"
