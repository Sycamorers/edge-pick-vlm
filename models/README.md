# models/

This folder stores runtime model files downloaded or exported by scripts.

Expected files (not committed):
- `yolov5n.pt` (downloaded by `scripts/download_models.sh`)
- `yolov5n_640.onnx` (exported by `scripts/export_yolo_onnx_on_host.sh`)
- `yolov8n.pt` (optional)
- `yolov8n_640.onnx` (optional)
- `coco.names` (downloaded by `scripts/download_models.sh`)
- `yolov5n_640_fp16.engine` (optional TensorRT engine built on Jetson)

No large binaries are tracked in git.
