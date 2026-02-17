#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ONNX_PATH="${1:-${ROOT_DIR}/models/yolov5n_640.onnx}"
ENGINE_PATH="${2:-${ROOT_DIR}/models/yolov5n_640_fp16.engine}"

if ! command -v trtexec >/dev/null 2>&1; then
  echo "[ERROR] trtexec not found. Install TensorRT tools on Jetson first."
  exit 1
fi

if [[ ! -f "${ONNX_PATH}" ]]; then
  echo "[ERROR] ONNX not found: ${ONNX_PATH}"
  exit 1
fi

echo "[INFO] Building TensorRT engine from ${ONNX_PATH}"
if trtexec \
  --onnx="${ONNX_PATH}" \
  --saveEngine="${ENGINE_PATH}" \
  --workspace=1024 \
  --fp16 \
  --shapes=images:1x3x640x640; then
  echo "[DONE] FP16 engine: ${ENGINE_PATH}"
else
  FALLBACK_ENGINE="${ENGINE_PATH%.engine}_fp32.engine"
  echo "[WARN] FP16 build failed. Retrying FP32 engine."
  trtexec \
    --onnx="${ONNX_PATH}" \
    --saveEngine="${FALLBACK_ENGINE}" \
    --workspace=1024 \
    --shapes=images:1x3x640x640
  echo "[DONE] FP32 engine: ${FALLBACK_ENGINE}"
fi
