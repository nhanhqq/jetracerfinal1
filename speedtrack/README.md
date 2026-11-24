# SpeedTrack

Four team notebooks are collected in [`notebooks/`](notebooks/). These notebooks
carry their runtime code and model-loader cells, and locate `speedtrack_data/`
from the Jupyter server working directory. Start Jupyter from the repository
root (or a child directory) so the project can find its data archives.

| Notebook | Purpose |
| --- | --- |
| `speedtrack_live.ipynb` | Live JetRacer controller |
| `speedtrack_fast_v2.ipynb` | Fast controller and run-time profiling |
| `1p30s.ipynb` | V3 controller iteration |
| `1p30s_v4_fast_profiler.ipynb` | V4 loss diagnostics and profiling |

The Docker runtime remains in [`../docker/speedtrack/`](../docker/speedtrack/).
Use its `build-image.sh` to stage this canonical notebook folder into the image;
start with that README for JetPack 4 setup and vehicle-specific TensorRT engines.
