# Smart City: camera SEE perception

The camera-only SEE pipeline uses **YOLO26n** for lights and traffic signs,
plus the existing semantic model for road/divider/obstacle masks. It does not
use LiDAR. Training now preserves the six tabletop classes and adds STOP,
pedestrian crossing, and each speed-limit value required by the SEE rules.
The additional examples come from outdoor Vietnamese roads, so this does not
replace capturing the same signs on the competition tabletop.

## Dataset sources and review

Run the commands below from the repository root so the relative dataset paths
resolve to `smart city/data/...` on any clone location.

The 258 raw frames from
[`mducdaf2/jetracer-car`](https://github.com/mducdaf2/jetracer-car/tree/main/datasets/raw_captures)
are under `data/raw_captures/`. They are included byte-for-byte in the labeled
600-image dataset downloaded from
[`daf2pro/jetracer-smartcity`](https://www.kaggle.com/datasets/daf2pro/jetracer-smartcity).
The archive has 600 paired YOLO labels, six classes, and 168 reviewed empty
frames. I rendered and visually reviewed all 600 label overlays. The source
archive's README states **CC BY 4.0**; `data/see_signs/ATTRIBUTION.txt` keeps
that attribution. This is more specific than the Kaggle API listing's CC0
metadata, so retain the source attribution when redistributing.

Browse the rendered overlay for every sample (including empty/background
frames) in [`review/see_labels`](review/see_labels). Recreate it with
`python "smart city/audit_sign_dataset.py" --review-dir "smart city/review/see_labels"`.

The upstream export contains only a `train` folder, despite its YAML referring
to absent `valid` and `test` folders. `data/kaggle_vietnam_signs/source_metadata.json`
records the archive checksum and the license discrepancy; the archive's own
CC BY 4.0 notice is used for attribution. Prepare a deterministic temporal split:

```bash
python "smart city/audit_sign_dataset.py"
# Rebuild the prepared split from its source archive if needed:
python "smart city/prepare_kaggle_signs.py" --force
```

The preparation groups adjacent timestamped frames (3-second gap) and assigns
whole groups to validation. It corrects only tiny edge overflow caused by
label rounding. Current prepared data: 483 train images / 117 validation
images, with all six classes represented in each split. The bbox audit passes:
no missing/orphan labels, invalid boxes, duplicate image content, or temporal
group leakage.

## Fine-tune YOLO26n

Build the combined 20-class dataset from the reviewed tabletop set and the
CC BY 4.0 Vietnamese road-sign archive, then fine-tune YOLO26n:

```bash
python "smart city/prepare_competition_signs.py"
python "smart city/train_sign_detector.py" \
  --data "smart city/data/see_rules/data.yaml" --epochs 8 --imgsz 416 \
  --batch 16 --device cpu --run-name see_sign_yolo26n_competition_416 \
  --output "smart city/models/traffic_sign_yolo26n_see.pt"
```

The preparation tool uses HTTP range reads to extract selected target classes
from the 905 MB archive, keeps its original train/validation split, clips only
small edge-rounding overflow, and records skipped malformed labels in
`data/see_rules/source_manifest.json`. It also accepts a local archive with
`--archive`; optional newly reviewed tabletop labels can be merged with
`--manual "smart city/data/manual_signs"`.

The completed eight-epoch CPU run uses the best checkpoint from
`runs/see_sign_yolo26n_competition_416/`: combined validation (380 images,
635 boxes) gave P **0.787**, R **0.600**, mAP50 **0.714**, mAP50–95 **0.516**.
The separate 117-image tabletop comparison is saved in
[`runs/tabletop_comparison.json`](runs/tabletop_comparison.json); both models
were evaluated at 416px:

| Weights | Classes | P | R | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Six-class tabletop baseline | 6 | 0.931 | 0.918 | 0.966 | 0.638 |
| SEE fine-tuned YOLO26n | 20 | 0.903 | 0.891 | 0.939 | 0.652 |

The 20-class model is configured as the SEE default so it can recognize the
additional STOP, pedestrian-crossing, and speed-limit signs. On the original
tabletop labels, the baseline has higher precision/recall and mAP50, while the
new model's mAP50–95 is slightly higher. The 20-class default therefore still
needs review on actual competition-tabletop captures, especially right-turn
signs; the six-class checkpoint remains configured as a fallback.

The standalone detector prefers `models/traffic_sign_yolo26n_see.pt` when it
exists, then falls back to the six-class baseline. Run an image, video, or camera:

```bash
python "smart city/detect_signs.py" --source "smart city/data/raw_captures/img_....jpg"
python "smart city/detect_signs.py" --source 0 --show --no-save
python "smart city/run_smart_city.py" --source "smart city/data/see_signs/val/images/IMAGE.jpg" --device cpu
```

The live camera is captured at 640×480 so small tabletop signs keep their
pixels for YOLO26n. The lane segmentation/control branch is resized to
224×224; sign boxes are mapped back onto its overlay. The image/video runner
uses the same split-resolution path.

## Six-class tabletop baseline

`models/traffic_sign_yolo26n.pt` and its ONNX file are the six-class tabletop
baseline, selected on the temporal validation split after 10 completed epochs
(best epoch 9). Validation
on 117 held-out frames / 242 labeled instances gave precision **0.972**,
recall **0.954**, mAP50 **0.980**, and mAP50-95 **0.667**. Per-class mAP50-95:
green light 0.615, left turn 0.697, prohibition 0.627, red light 0.543, right
turn 0.788, straight 0.733. The CPU validation run measured about 51 ms model
inference per image at 640px on this host; Jetson deployment speed depends on
the installed runtime and acceleration.

The run was stopped after epoch 10 because this host has no usable CUDA
runtime. Continue the six-class baseline from its saved optimizer checkpoint with:

```bash
python "smart city/train_sign_detector.py" --resume --device cpu --batch 8 --threads 12
```

Manual review of six representative held-out frames confirmed sign/light
boxes, and also found occasional confusion between cropped arrow signs. Keep
collecting tabletop views with different sign sizes, angles, and lighting
before relying on arrow direction alone.

The checked-in base weights are COCO pretrained and do not know the custom
tabletop classes. This host runs JetPack 7.1; NVIDIA publishes PyTorch for that
release in its Framework container, while Docker is not running here. For
GPU-accelerated continuation, use the matching
[NVIDIA Jetson PyTorch container](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html)
and resume from the saved checkpoint.

## Optional new annotations

For additional captures, run `python "smart city/serve_label_tool.py"`, open
`http://127.0.0.1:8765/smart%20city/label_signs.html`, review every frame, and
export `annotations.json`. Convert with
`python "smart city/import_sign_labels.py" annotations.json`; this produces a
separate `data/manual_signs/` dataset using the same 20-class order as SEE.

The reference algorithm is the
[Triple-Chicken traffic-sign notebook](https://github.com/Jetson-AI-Challenge-2026/Triple-Chicken/blob/main/notebooks_smartcity/TrafficSignModel.ipynb):
YOLO nano, 416px in its training notebook, mild rotation/scale, and no
horizontal flip because that reverses arrow meaning. This work keeps the
no-flip rule and trains/infers at 416px for the tabletop's small signs.

## Lane markings

The Smart City runtime also uses the existing five-class YOLO26 semantic model
for road, divider, forbidden area, obstacle, and background. The portable
weights are copied to `models/track_yolo26n_sem_best.pt`; a TensorRT engine is
device-specific and should be built on the Jetson. The source submodule stays
untouched. The pipeline is camera-only and does not enable LiDAR.

Audit every source image/mask pair and create full-size overlays, a browsable
gallery, and 16-frame contact sheets with:

```bash
python "smart city/audit_lane_masks.py" \
  --review-dir "smart city/review/lane_masks"
```

The audit currently reports 1,834/1,834 train and 196/196 validation pairs,
with matching dimensions and only the five configured class IDs. A CPU smoke
inference on a real validation frame produces all five semantic masks and a
valid lane estimate. The full vehicle loop can be exercised on a recorded
image/video with `--device cpu`; hardware control still requires the Jetson.
