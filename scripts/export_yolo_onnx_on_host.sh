#!/usr/bin/env bash
set -euo pipefail

# Host-side export script (recommended on x86 with modern Python).
# Exports:
#   - YOLOv5n -> models/yolov5n_640.onnx (default)
#   - Optional YOLOv8n -> models/yolov8n_640.onnx

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${ROOT_DIR}/models"
WORK_DIR="${ROOT_DIR}/.host_export_tmp"
FAMILY="v5n"
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --family)
      FAMILY="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      echo "Usage: $0 [--family v5n|v8n|both] [--python python3]"
      exit 1
      ;;
  esac
done

if [[ "${FAMILY}" != "v5n" && "${FAMILY}" != "v8n" && "${FAMILY}" != "both" ]]; then
  echo "[ERROR] --family must be v5n, v8n, or both"
  exit 1
fi

mkdir -p "${MODELS_DIR}"
rm -rf "${WORK_DIR}"
mkdir -p "${WORK_DIR}"

"${PYTHON_BIN}" -m venv "${WORK_DIR}/venv"
# shellcheck disable=SC1091
source "${WORK_DIR}/venv/bin/activate"

python -m pip install --upgrade pip wheel setuptools

download_if_missing() {
  local url="$1"
  local dst="$2"
  if [[ -f "${dst}" ]]; then
    echo "[SKIP] ${dst} already exists"
    return
  fi
  echo "[DOWNLOAD] ${url} -> ${dst}"
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 3 -o "${dst}" "${url}"
  else
    wget -O "${dst}" "${url}"
  fi
}

export_v5() {
  local yolov5_dir="${WORK_DIR}/yolov5"
  git clone --depth 1 --branch v7.0 https://github.com/ultralytics/yolov5.git "${yolov5_dir}"

  python -m pip install -r "${yolov5_dir}/requirements.txt"
  python -m pip install "onnx>=1.10.0"

  download_if_missing \
    "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.pt" \
    "${MODELS_DIR}/yolov5n.pt"

  (cd "${yolov5_dir}" && python export.py --weights "${MODELS_DIR}/yolov5n.pt" --img 640 --batch 1 --opset 12 --include onnx)

  if [[ -f "${MODELS_DIR}/yolov5n.onnx" ]]; then
    mv -f "${MODELS_DIR}/yolov5n.onnx" "${MODELS_DIR}/yolov5n_640.onnx"
  elif [[ -f "${yolov5_dir}/yolov5n.onnx" ]]; then
    cp -f "${yolov5_dir}/yolov5n.onnx" "${MODELS_DIR}/yolov5n_640.onnx"
  else
    echo "[ERROR] YOLOv5 ONNX export output not found"
    exit 2
  fi

  echo "[DONE] ${MODELS_DIR}/yolov5n_640.onnx"
}

export_v8() {
  python -m pip install "ultralytics>=8.0.0" "onnx>=1.10.0"

  mkdir -p "${WORK_DIR}/yolov8"
  pushd "${WORK_DIR}/yolov8" >/dev/null

  python - <<'PY'
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.export(format='onnx', imgsz=640, opset=12, simplify=False)
PY

  if [[ -f "${WORK_DIR}/yolov8/yolov8n.onnx" ]]; then
    cp -f "${WORK_DIR}/yolov8/yolov8n.onnx" "${MODELS_DIR}/yolov8n_640.onnx"
  else
    echo "[ERROR] YOLOv8 ONNX export output not found"
    exit 2
  fi

  popd >/dev/null
  echo "[DONE] ${MODELS_DIR}/yolov8n_640.onnx"
}

if [[ "${FAMILY}" == "v5n" || "${FAMILY}" == "both" ]]; then
  echo "[STEP] Exporting YOLOv5n ONNX (opset 12, imgsz=640)"
  export_v5
fi

if [[ "${FAMILY}" == "v8n" || "${FAMILY}" == "both" ]]; then
  echo "[STEP] Exporting YOLOv8n ONNX (opset 12, imgsz=640)"
  export_v8
fi

echo

echo "Copy this ONNX to Jetson models/ directory if exported on another machine."
echo "Produced files in: ${MODELS_DIR}"
