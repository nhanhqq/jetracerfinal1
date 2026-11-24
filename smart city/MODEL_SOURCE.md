# YOLO26n checkpoint

`models/yolo26n.pt` is copied byte-for-byte from the workspace checkpoint
`jetracer_official/yolo26n.pt`. It is the pretrained YOLO26 nano detection
model.

SHA-256: `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`.

Training source data comes from
[`daf2pro/jetracer-smartcity`](https://www.kaggle.com/datasets/daf2pro/jetracer-smartcity),
which contains the six labeled tabletop classes from the
[`Vietnam Traffic Signs and Signal` project](https://universe.roboflow.com/daf2-zsuej/vietnam-traffic-signs-and-signal).
The archive README states CC BY 4.0; attribution is kept in
`data/see_signs/ATTRIBUTION.txt`.

`models/traffic_sign_yolo26n.pt` is the six-class tabletop checkpoint.
`models/traffic_sign_yolo26n_see.pt` is the fine-tuned 20-class SEE checkpoint
and its ONNX export is next to it. The Smart City runtime prefers the 20-class
checkpoint and falls back to the six-class tabletop model if the SEE weights
are absent. It does not fall back to generic COCO weights.
