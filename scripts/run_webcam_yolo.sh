#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

python3 demo_pick.py \
  --mode yolo_onnx \
  --yolo_family v5n \
  --onnx_model models/yolov5n_640.onnx \
  --dnn_backend cuda \
  --dnn_target fp16 \
  --source 0 \
  --display \
  --prompt "pick ripe red fruits closest to center" \
  "$@"
