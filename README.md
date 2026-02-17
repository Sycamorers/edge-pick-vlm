# edge_pick_demo

Jetson Nano edge picking demo with:
- real-time perception on-device,
- consecutive target sorting with stable pick queue,
- language-conditioned target selection,
- optional low-frequency CLIP rescoring.

This repo is Python 3.6 compatible and has a guaranteed minimal path requiring only `numpy` + `cv2`.

## Model Selection (explicit)

Primary detector (default, recommended):
- **YOLOv5n (COCO) -> ONNX -> OpenCV DNN**
- Chosen because it is small, widely deployed, and stable on Jetson Nano.

Optional comparison detector:
- **YOLOv8n (COCO) -> ONNX -> OpenCV DNN**
- Included as optional; YOLOv5n remains default for stability.

Optional VLM slow-path:
- **CLIP ViT-B/32** rescoring every N frames.
- Optional only, loaded lazily, fails gracefully.

## Repository Layout

```text
edge_pick_demo/
  README.md
  requirements_min.txt
  requirements_optional.txt
  demo_pick.py
  sort_tracker.py
  target_ranker.py
  prompt_parser.py
  detectors/
    __init__.py
    color_seg.py
    onnx_yolo.py
  scripts/
    setup_jetson_minimal.sh
    download_models.sh
    export_yolo_onnx_on_host.sh
    build_trt_engine_on_jetson.sh
    run_webcam_color.sh
    run_webcam_yolo.sh
    benchmark.sh
  models/
    README.md
  assets/
    README.md
  outputs/  # created at runtime
```

## A) Jetson Nano Minimal Setup (guaranteed path)

No venv required.

```bash
cd edge_pick_demo
./scripts/setup_jetson_minimal.sh
```

This installs/verifies:
- `python3`
- `python3-numpy`
- `python3-opencv`

Run guaranteed baseline (no model downloads):

```bash
./scripts/run_webcam_color.sh
```

Or directly:

```bash
python3 demo_pick.py --mode color --source 0 --display --prompt "pick ripe red fruits"
```

## B) YOLOv5n ONNX Pipeline (recommended)

### 1) Download model assets

```bash
cd edge_pick_demo
./scripts/download_models.sh
```

This downloads into `models/`:
- `yolov5n.pt`
- `coco.names`

### 2) Export ONNX on host machine (x86 recommended)

```bash
./scripts/export_yolo_onnx_on_host.sh --family v5n
```

This clones `ultralytics/yolov5` at pinned tag `v7.0` and exports:
- `models/yolov5n_640.onnx` with `opset=12`, static `imgsz=640`

If host is not Jetson, copy ONNX to Jetson `models/`:

```bash
# Example
scp models/yolov5n_640.onnx models/coco.names <jetson_user>@<jetson_ip>:/path/to/edge_pick_demo/models/
```

### 3) Run YOLO ONNX on Jetson

```bash
./scripts/run_webcam_yolo.sh
```

Or explicitly:

```bash
python3 demo_pick.py \
  --mode yolo_onnx \
  --yolo_family v5n \
  --onnx_model models/yolov5n_640.onnx \
  --dnn_backend cuda \
  --dnn_target fp16 \
  --source 0 \
  --display
```

If CUDA DNN is unavailable, code falls back to CPU with a warning.

## C) Optional YOLOv8n Support

Optional export on host:

```bash
./scripts/download_models.sh --with-v8
./scripts/export_yolo_onnx_on_host.sh --family v8n
```

Run with v8 ONNX:

```bash
python3 demo_pick.py \
  --mode yolo_onnx \
  --yolo_family v8n \
  --onnx_model models/yolov8n_640.onnx \
  --source 0 --display
```

Note: YOLOv5n is still the default recommendation for Jetson Nano stability.

## D) Optional TensorRT Engine Build (Jetson side)

Build an engine from ONNX:

```bash
./scripts/build_trt_engine_on_jetson.sh \
  models/yolov5n_640.onnx \
  models/yolov5n_640_fp16.engine
```

This script uses `trtexec`, tries FP16 first, and falls back to FP32 if needed.

Benchmark comparisons:

```bash
./scripts/benchmark.sh 0
```

And direct TRT throughput test:

```bash
trtexec --onnx=models/yolov5n_640.onnx --shapes=images:1x3x640x640 --fp16 --duration=10
```

Current demo runtime path uses OpenCV DNN. TRT script is included for deployment and throughput evaluation.

## E) Optional CLIP Slow-Path (low-frequency rescoring)

On JetPack 4.x + Python 3.6, PyTorch is constrained. Use NVIDIA-compatible **torch <= 1.10** builds.

Optional dependencies:

```bash
pip3 install -r requirements_optional.txt
```

If CLIP dependencies load, enable rescoring every N frames:

```bash
python3 demo_pick.py \
  --mode yolo_onnx \
  --onnx_model models/yolov5n_640.onnx \
  --prompt "pick ripe red fruits" \
  --use_clip \
  --clip_every 15
```

If CLIP fails to import, the demo continues without CLIP.

## Runtime CLI

Required behavior options:
- `--source` webcam index (`0`) or video path (`path/to.mp4`)
- `--display`
- `--prompt "pick ripe red fruits"`
- `--mode color|yolo_onnx`
- `--yolo_family v5n|v8n` (default `v5n`)
- `--onnx_model models/yolov5n_640.onnx` (auto-derived by family if omitted)
- `--imgsz 640`
- `--benchmark_seconds N`
- `--save_json outputs/pick_log.jsonl`

OpenCV DNN acceleration options:
- `--dnn_backend default|cuda`
- `--dnn_target default|fp16`

Optional CLIP:
- `--use_clip`
- `--clip_every N`

## What Each Module Does

- `detectors/color_seg.py`
  - HSV red segmentation + morphology + contours.
  - Outputs `[x1,y1,x2,y2,conf,class_id]` with `class_id=0`.
  - Confidence combines area + solidity for stable ranking.

- `detectors/onnx_yolo.py`
  - OpenCV DNN (`cv2.dnn.readNetFromONNX`) for YOLOv5/v8 ONNX.
  - Pure numpy/OpenCV pre/post processing (letterbox + NMS).
  - CUDA/FP16 flags with clean CPU fallback.

- `sort_tracker.py`
  - SORT-like tracker with NumPy Kalman filter and greedy IoU association.
  - Stable track IDs, no scipy dependency.

- `prompt_parser.py`
  - Deterministic regex/keyword policy parser.
  - Supports color preference, ordering, center, largest-first, and stability terms.

- `target_ranker.py`
  - Per-track state: age, last_seen, smoothed score.
  - Score = detector + policy terms + optional CLIP - switching penalty.
  - Hysteresis: keep current unless challenger wins by margin for K frames or current disappears.
  - Writes JSONL pick commands.

## Prompt Examples

- `pick ripe red fruits left to right`
- `pick ripe red fruits closest to center`
- `largest first, stable target, top to bottom`
- `pick red objects right to left`

## JSONL Output

Default output: `outputs/pick_log.jsonl`

Example record:

```json
{"ts_ms":1700000000000,"target_id":7,"bbox":[120,85,190,170],"priority":0.83,"reason":{"detector_conf":0.9,"red_ratio":0.72,"smoothed_score":0.83},"fps":22.4,"mode":"color"}
```

## Benchmark Mode

Headless benchmark:

```bash
python3 demo_pick.py --mode color --source 0 --benchmark_seconds 20
```

Prints:
- average FPS
- p50 loop time
- p90 loop time

## Notes

- Minimal path is robust and real-time on Nano: `color` mode with only `numpy+cv2`.
- Optional features degrade gracefully (YOLO and CLIP can be absent without breaking demo).
- `outputs/` is created at runtime.
