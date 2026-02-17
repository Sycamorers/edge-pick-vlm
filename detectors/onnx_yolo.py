#!/usr/bin/env python3
from __future__ import division

import os
import warnings

import cv2
import numpy as np


def _letterbox(image, new_shape=640, color=(114, 114, 114)):
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    shape = image.shape[:2]  # (h, w)
    r = min(float(new_shape[0]) / shape[0], float(new_shape[1]) / shape[1])

    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2.0
    dh /= 2.0

    if shape[::-1] != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return image, r, dw, dh


def _load_class_names(path):
    if not path or not os.path.isfile(path):
        return []
    names = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                names.append(line)
    return names


class YoloONNXDetector(object):
    """YOLOv5/YOLOv8 ONNX detector using OpenCV DNN only."""

    def __init__(
        self,
        model_path,
        imgsz=640,
        conf_thres=0.25,
        iou_thres=0.45,
        max_det=100,
        family="v5n",
        dnn_backend="default",
        dnn_target="default",
        class_names_path=None,
    ):
        if not os.path.isfile(model_path):
            raise IOError("ONNX model not found: %s" % model_path)

        self.model_path = model_path
        self.imgsz = int(imgsz)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.max_det = int(max_det)
        self.family = family.lower().strip()
        self.class_names = _load_class_names(class_names_path)

        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.active_backend = "cpu"
        self.active_target = "cpu"
        self._configure_backend(dnn_backend=dnn_backend, dnn_target=dnn_target)

    def _configure_backend(self, dnn_backend="default", dnn_target="default"):
        backend = (dnn_backend or "default").lower().strip()
        target = (dnn_target or "default").lower().strip()

        if backend == "cuda":
            cuda_devices = 0
            if hasattr(cv2, "cuda") and hasattr(cv2.cuda, "getCudaEnabledDeviceCount"):
                try:
                    cuda_devices = cv2.cuda.getCudaEnabledDeviceCount()
                except Exception:
                    cuda_devices = 0

            if cuda_devices <= 0:
                warnings.warn("CUDA backend requested but unavailable. Falling back to CPU.")
            else:
                try:
                    self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                    if target == "fp16":
                        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
                        self.active_target = "cuda_fp16"
                    else:
                        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                        self.active_target = "cuda"
                    self.active_backend = "cuda"
                    return
                except Exception as exc:
                    warnings.warn("Failed to enable CUDA DNN (%s). Falling back to CPU." % str(exc))

        # CPU fallback (or explicit default)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.active_backend = "cpu"
        self.active_target = "cpu"

    def _preprocess(self, frame_bgr):
        image, ratio, dw, dh = _letterbox(frame_bgr, self.imgsz)
        blob = cv2.dnn.blobFromImage(image, scalefactor=1.0 / 255.0, size=(self.imgsz, self.imgsz), swapRB=True, crop=False)
        return blob, ratio, dw, dh

    def _normalize_output(self, raw_output):
        if isinstance(raw_output, (tuple, list)):
            if len(raw_output) == 1:
                arr = np.array(raw_output[0])
            else:
                # Prefer the first tensor with rank >=2.
                arr = None
                for item in raw_output:
                    cand = np.array(item)
                    if cand.ndim >= 2:
                        arr = cand
                        break
                if arr is None:
                    arr = np.array(raw_output[0])
        else:
            arr = np.array(raw_output)

        while arr.ndim > 2 and arr.shape[0] == 1:
            arr = arr[0]

        if arr.ndim == 1:
            return np.zeros((0, 0), dtype=np.float32)

        if arr.ndim > 2:
            if arr.shape[0] <= 128 and arr.shape[1] > arr.shape[0]:
                arr = arr.reshape(arr.shape[0], -1).T
            else:
                arr = arr.reshape(-1, arr.shape[-1])

        if arr.ndim != 2:
            return np.zeros((0, 0), dtype=np.float32)

        # Typical transposed shapes: (84, 8400) or (85, 25200)
        if arr.shape[0] in (84, 85, 116) and arr.shape[1] > arr.shape[0]:
            arr = arr.T

        # Generic fallback if columns are too few for a detection row.
        if arr.shape[1] < 6 and arr.shape[0] >= 6:
            arr = arr.T

        return arr.astype(np.float32)

    def _decode_predictions(self, preds, frame_shape, ratio, dw, dh):
        if preds.size == 0 or preds.shape[0] == 0:
            return np.zeros((0, 6), dtype=np.float32)

        h0, w0 = frame_shape[:2]
        n = preds.shape[0]

        if self.family.startswith("v8"):
            if preds.shape[1] < 5:
                return np.zeros((0, 6), dtype=np.float32)
            boxes_xywh = preds[:, :4]
            cls_scores = preds[:, 4:]
            if cls_scores.size == 0:
                return np.zeros((0, 6), dtype=np.float32)
            cls_ids = np.argmax(cls_scores, axis=1)
            cls_conf = cls_scores[np.arange(n), cls_ids]
            conf = cls_conf
        else:
            if preds.shape[1] < 6:
                return np.zeros((0, 6), dtype=np.float32)
            boxes_xywh = preds[:, :4]
            obj = preds[:, 4]
            cls_scores = preds[:, 5:]
            if cls_scores.size == 0:
                cls_ids = np.zeros((n,), dtype=np.int32)
                cls_conf = np.ones((n,), dtype=np.float32)
            else:
                cls_ids = np.argmax(cls_scores, axis=1)
                cls_conf = cls_scores[np.arange(n), cls_ids]
            conf = obj * cls_conf

        # Some exports output normalized xywh.
        max_box_val = float(np.max(boxes_xywh)) if boxes_xywh.size else 0.0
        if max_box_val <= 2.0:
            boxes_xywh = boxes_xywh * float(self.imgsz)

        keep = conf >= self.conf_thres
        if not np.any(keep):
            return np.zeros((0, 6), dtype=np.float32)

        boxes_xywh = boxes_xywh[keep]
        conf = conf[keep]
        cls_ids = cls_ids[keep]

        cx = boxes_xywh[:, 0]
        cy = boxes_xywh[:, 1]
        bw = boxes_xywh[:, 2]
        bh = boxes_xywh[:, 3]

        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0
        x2 = cx + bw / 2.0
        y2 = cy + bh / 2.0

        # De-letterbox back to source image coordinates.
        x1 = (x1 - dw) / max(ratio, 1e-6)
        y1 = (y1 - dh) / max(ratio, 1e-6)
        x2 = (x2 - dw) / max(ratio, 1e-6)
        y2 = (y2 - dh) / max(ratio, 1e-6)

        x1 = np.clip(x1, 0, w0 - 1)
        y1 = np.clip(y1, 0, h0 - 1)
        x2 = np.clip(x2, 0, w0 - 1)
        y2 = np.clip(y2, 0, h0 - 1)

        nms_boxes = []
        for i in range(x1.shape[0]):
            w_box = float(max(0.0, x2[i] - x1[i]))
            h_box = float(max(0.0, y2[i] - y1[i]))
            nms_boxes.append([float(x1[i]), float(y1[i]), w_box, h_box])

        indices = cv2.dnn.NMSBoxes(nms_boxes, conf.tolist(), self.conf_thres, self.iou_thres)

        if indices is None or len(indices) == 0:
            return np.zeros((0, 6), dtype=np.float32)

        indices = np.array(indices).reshape(-1)
        if indices.size > self.max_det:
            order = np.argsort(-conf[indices])[: self.max_det]
            indices = indices[order]

        out = np.zeros((indices.size, 6), dtype=np.float32)
        for j, i in enumerate(indices):
            out[j, 0] = float(x1[i])
            out[j, 1] = float(y1[i])
            out[j, 2] = float(x2[i])
            out[j, 3] = float(y2[i])
            out[j, 4] = float(conf[i])
            out[j, 5] = float(cls_ids[i])

        order = np.argsort(-out[:, 4])
        return out[order]

    def detect(self, frame_bgr):
        if frame_bgr is None or frame_bgr.size == 0:
            return np.zeros((0, 6), dtype=np.float32)

        blob, ratio, dw, dh = self._preprocess(frame_bgr)
        self.net.setInput(blob)

        try:
            output = self.net.forward(self.net.getUnconnectedOutLayersNames())
        except Exception:
            output = self.net.forward()

        preds = self._normalize_output(output)
        return self._decode_predictions(preds, frame_bgr.shape, ratio, dw, dh)
