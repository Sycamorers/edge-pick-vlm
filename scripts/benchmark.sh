#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

SOURCE="${1:-0}"
SECONDS="${BENCH_SECONDS:-20}"

echo "=== Benchmark: Color Baseline ==="
python3 demo_pick.py \
  --mode color \
  --source "${SOURCE}" \
  --benchmark_seconds "${SECONDS}" \
  --prompt "pick ripe red fruits" \
  --save_json outputs/bench_color.jsonl

echo
if [[ -f models/yolov5n_640.onnx ]]; then
  echo "=== Benchmark: YOLO ONNX CPU (OpenCV DNN) ==="
  python3 demo_pick.py \
    --mode yolo_onnx \
    --yolo_family v5n \
    --onnx_model models/yolov5n_640.onnx \
    --dnn_backend default \
    --dnn_target default \
    --source "${SOURCE}" \
    --benchmark_seconds "${SECONDS}" \
    --prompt "pick ripe red fruits" \
    --save_json outputs/bench_yolo_cpu.jsonl || true

  echo
  echo "=== Benchmark: YOLO ONNX CUDA FP16 (if available) ==="
  python3 demo_pick.py \
    --mode yolo_onnx \
    --yolo_family v5n \
    --onnx_model models/yolov5n_640.onnx \
    --dnn_backend cuda \
    --dnn_target fp16 \
    --source "${SOURCE}" \
    --benchmark_seconds "${SECONDS}" \
    --prompt "pick ripe red fruits" \
    --save_json outputs/bench_yolo_cuda.jsonl || true
else
  echo "[SKIP] models/yolov5n_640.onnx not found"
fi

echo
if command -v trtexec >/dev/null 2>&1 && [[ -f models/yolov5n_640.onnx ]]; then
  echo "=== Benchmark: TensorRT trtexec throughput ==="
  trtexec \
    --onnx=models/yolov5n_640.onnx \
    --shapes=images:1x3x640x640 \
    --fp16 \
    --duration=10 || true
else
  echo "[SKIP] trtexec or ONNX model missing"
fi
