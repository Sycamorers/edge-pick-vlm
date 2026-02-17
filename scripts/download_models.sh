#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${ROOT_DIR}/models"
WITH_V8=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-v8)
      WITH_V8=1
      shift
      ;;
    *)
      echo "Unknown argument: $1"
      echo "Usage: $0 [--with-v8]"
      exit 1
      ;;
  esac
done

mkdir -p "${MODELS_DIR}"

fetch() {
  local url="$1"
  local dst="$2"
  echo "[DOWNLOAD] ${url} -> ${dst}"
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 3 -o "${dst}" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "${dst}" "${url}"
  else
    echo "[ERROR] curl/wget not found"
    exit 2
  fi
}

YOLOV5_PT_URL="https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.pt"
COCO_NAMES_URL="https://raw.githubusercontent.com/ultralytics/yolov5/v7.0/data/coco.names"

if [[ ! -f "${MODELS_DIR}/yolov5n.pt" ]]; then
  fetch "${YOLOV5_PT_URL}" "${MODELS_DIR}/yolov5n.pt"
else
  echo "[SKIP] ${MODELS_DIR}/yolov5n.pt already exists"
fi

if [[ ! -f "${MODELS_DIR}/coco.names" ]]; then
  fetch "${COCO_NAMES_URL}" "${MODELS_DIR}/coco.names"
else
  echo "[SKIP] ${MODELS_DIR}/coco.names already exists"
fi

if [[ "${WITH_V8}" -eq 1 ]]; then
  YOLOV8_PT_URL="https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
  if [[ ! -f "${MODELS_DIR}/yolov8n.pt" ]]; then
    fetch "${YOLOV8_PT_URL}" "${MODELS_DIR}/yolov8n.pt"
  else
    echo "[SKIP] ${MODELS_DIR}/yolov8n.pt already exists"
  fi
fi

if command -v sha256sum >/dev/null 2>&1; then
  echo "[INFO] SHA256 checksums:"
  (cd "${MODELS_DIR}" && sha256sum yolov5n.pt coco.names 2>/dev/null || true)
  if [[ "${WITH_V8}" -eq 1 ]]; then
    (cd "${MODELS_DIR}" && sha256sum yolov8n.pt 2>/dev/null || true)
  fi
fi

echo "[DONE] model assets downloaded to ${MODELS_DIR}"
echo "[NEXT] Run host-side ONNX export script for yolov5n_640.onnx"
