#!/usr/bin/env python3
from __future__ import division

import argparse
import os
import sys
import time

import cv2
import numpy as np

from detectors import ColorSegDetector, YoloONNXDetector
from prompt_parser import parse_prompt
from sort_tracker import SortTracker
from target_ranker import JsonlWriter, TargetRanker


class OptionalClipScorer(object):
    """Lazy optional CLIP scorer. Safe no-op when deps are unavailable."""

    def __init__(self, prompt):
        self.prompt = prompt
        self.enabled = False
        self.error = None

        self.torch = None
        self.Image = None
        self.model = None
        self.preprocess = None
        self.text_features = None

        try:
            import torch
            from PIL import Image
            import open_clip

            self.torch = torch
            self.Image = Image

            model_name = "ViT-B-32"
            pretrained = "openai"
            device = "cuda" if torch.cuda.is_available() else "cpu"

            model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
            tokenizer = open_clip.get_tokenizer(model_name)

            model = model.to(device)
            model.eval()

            with torch.no_grad():
                text = tokenizer([prompt]).to(device)
                text_features = model.encode_text(text)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            self.model = model
            self.preprocess = preprocess
            self.device = device
            self.text_features = text_features
            self.enabled = True
        except Exception as exc:
            self.error = str(exc)
            self.enabled = False

    def score(self, frame_bgr, tracks):
        if not self.enabled:
            return {}
        if frame_bgr is None or frame_bgr.size == 0:
            return {}
        if not tracks:
            return {}

        h, w = frame_bgr.shape[:2]
        crops = []
        ids = []

        for trk in tracks:
            tid = int(trk["track_id"])
            x1, y1, x2, y2 = trk["bbox"]
            x1 = int(max(0, min(w - 1, round(x1))))
            y1 = int(max(0, min(h - 1, round(y1))))
            x2 = int(max(0, min(w - 1, round(x2))))
            y2 = int(max(0, min(h - 1, round(y2))))

            if x2 <= x1 or y2 <= y1:
                continue

            roi = frame_bgr[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            pil = self.Image.fromarray(rgb)
            crops.append(self.preprocess(pil))
            ids.append(tid)

        if not crops:
            return {}

        torch = self.torch
        batch = torch.stack(crops).to(self.device)

        with torch.no_grad():
            feats = self.model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            sim = (feats @ self.text_features.T).squeeze(-1)

        sim = sim.detach().cpu().numpy().astype(np.float32)
        scores = (sim + 1.0) * 0.5
        scores = np.clip(scores, 0.0, 1.0)

        out = {}
        for i, tid in enumerate(ids):
            out[tid] = float(scores[i])
        return out


def parse_source(source):
    if isinstance(source, str) and source.isdigit() and not os.path.exists(source):
        return int(source)
    return source


def draw_overlay(frame, tracks, decision, fps, prompt, mode):
    h, w = frame.shape[:2]
    current_id = decision.get("current_target_id")

    for trk in tracks:
        tid = trk["track_id"]
        x1, y1, x2, y2 = [int(round(v)) for v in trk["bbox"]]
        conf = trk.get("conf", 0.0)

        color = (0, 180, 255)
        thickness = 2
        if current_id is not None and tid == current_id:
            color = (0, 255, 0)
            thickness = 3

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        label = "ID %d c=%.2f" % (tid, conf)
        cv2.putText(frame, label, (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    head = "FPS: %.1f | mode: %s" % (fps, mode)
    cv2.putText(frame, head, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 255, 20), 2, cv2.LINE_AA)

    if prompt:
        text = "Prompt: %s" % prompt
        cv2.putText(frame, text[: max(10, min(len(text), 100))], (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)


def default_onnx_path(repo_root, family):
    if family == "v8n":
        return os.path.join(repo_root, "models", "yolov8n_640.onnx")
    return os.path.join(repo_root, "models", "yolov5n_640.onnx")


def parse_args():
    parser = argparse.ArgumentParser(description="Edge pick demo (Jetson-friendly).")
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--display", action="store_true", help="Enable visualization window")
    parser.add_argument("--prompt", default="pick ripe red fruits left to right")
    parser.add_argument("--mode", choices=["color", "yolo_onnx"], default="color")
    parser.add_argument("--yolo_family", choices=["v5n", "v8n"], default="v5n")
    parser.add_argument("--onnx_model", default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--benchmark_seconds", type=int, default=0)
    parser.add_argument("--save_json", default="outputs/pick_log.jsonl")

    parser.add_argument("--conf_thres", type=float, default=0.25)
    parser.add_argument("--iou_thres", type=float, default=0.45)
    parser.add_argument("--dnn_backend", choices=["default", "cuda"], default="default")
    parser.add_argument("--dnn_target", choices=["default", "fp16"], default="default")

    parser.add_argument("--tracker_iou", type=float, default=0.30)
    parser.add_argument("--tracker_max_age", type=int, default=15)
    parser.add_argument("--tracker_min_hits", type=int, default=1)

    parser.add_argument("--use_clip", action="store_true", help="Optional CLIP slow-path rescoring")
    parser.add_argument("--clip_every", type=int, default=15, help="Run CLIP every N frames")

    return parser.parse_args()


def main():
    args = parse_args()

    if args.benchmark_seconds > 0 and args.display:
        print("[INFO] benchmark mode enabled: forcing headless run")
        args.display = False

    repo_root = os.path.dirname(os.path.abspath(__file__))
    onnx_model = args.onnx_model or default_onnx_path(repo_root, args.yolo_family)
    coco_names = os.path.join(repo_root, "models", "coco.names")

    policy = parse_prompt(args.prompt)
    tracker = SortTracker(max_age=args.tracker_max_age, min_hits=args.tracker_min_hits, iou_threshold=args.tracker_iou)
    ranker = TargetRanker(policy)

    detector_mode = args.mode
    detector = None

    if args.mode == "color":
        detector = ColorSegDetector()
        print("[INFO] detector=color_seg (minimal fast path)")
    else:
        if not os.path.isfile(onnx_model):
            print("[WARN] ONNX model not found: %s" % onnx_model)
            print("[WARN] Falling back to color mode. Run scripts/download_models.sh and host export first.")
            detector = ColorSegDetector()
            detector_mode = "color"
        else:
            try:
                detector = YoloONNXDetector(
                    model_path=onnx_model,
                    imgsz=args.imgsz,
                    conf_thres=args.conf_thres,
                    iou_thres=args.iou_thres,
                    family=args.yolo_family,
                    dnn_backend=args.dnn_backend,
                    dnn_target=args.dnn_target,
                    class_names_path=coco_names,
                )
                print(
                    "[INFO] detector=yolo_onnx family=%s backend=%s target=%s model=%s"
                    % (args.yolo_family, detector.active_backend, detector.active_target, onnx_model)
                )
            except Exception as exc:
                print("[WARN] Failed to initialize YOLO ONNX detector: %s" % str(exc))
                print("[WARN] Falling back to color mode.")
                detector = ColorSegDetector()
                detector_mode = "color"

    clip_scorer = None
    clip_scores = {}
    if args.use_clip:
        clip_scorer = OptionalClipScorer(args.prompt)
        if clip_scorer.enabled:
            print("[INFO] CLIP slow-path enabled. interval=%d frames" % max(1, args.clip_every))
        else:
            print("[WARN] CLIP disabled: %s" % (clip_scorer.error or "unknown import error"))

    source = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("[ERROR] failed to open source: %s" % str(args.source))
        return 2

    # Reset log file for a clean run.
    out_path = args.save_json
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with open(out_path, "w"):
        pass
    jsonl = JsonlWriter(out_path)

    loop_ms = []
    fps_ema = 0.0
    frame_count = 0
    start_ts = time.time()
    last_report = start_ts

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            t0 = time.time()

            dets = detector.detect(frame)
            tracks = tracker.update(dets)

            if clip_scorer is not None and clip_scorer.enabled:
                if frame_count % max(1, args.clip_every) == 0:
                    clip_scores = clip_scorer.score(frame, tracks)

            decision = ranker.update(tracks, frame, clip_scores=clip_scores)

            t1 = time.time()
            dt_ms = (t1 - t0) * 1000.0
            loop_ms.append(dt_ms)
            inst_fps = 1000.0 / max(dt_ms, 1e-3)
            fps_ema = inst_fps if frame_count == 0 else (0.90 * fps_ema + 0.10 * inst_fps)

            ts_ms = int(time.time() * 1000.0)
            record = ranker.make_pick_record(ts_ms, fps_ema, detector_mode, decision)
            jsonl.write(record)

            if args.display:
                draw_overlay(frame, tracks, decision, fps_ema, args.prompt, detector_mode)
                cv2.imshow("edge_pick_demo", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break

            now = time.time()
            if now - last_report >= 2.0:
                q = decision.get("queue", [])
                q_head = q[:5]
                print(
                    "[ROLLING] fps=%.2f det=%d tracks=%d current=%s queue=%s"
                    % (
                        fps_ema,
                        len(dets),
                        len(tracks),
                        str(decision.get("current_target_id")),
                        str(q_head),
                    )
                )
                last_report = now

            frame_count += 1

            if args.benchmark_seconds > 0 and (now - start_ts) >= float(args.benchmark_seconds):
                break

    finally:
        cap.release()
        if args.display:
            cv2.destroyAllWindows()

    runtime = max(1e-6, time.time() - start_ts)
    if frame_count == 0:
        print("[ERROR] no frames processed")
        return 3

    if args.benchmark_seconds > 0:
        loop_arr = np.array(loop_ms, dtype=np.float32)
        avg_loop = float(np.mean(loop_arr))
        p50 = float(np.percentile(loop_arr, 50))
        p90 = float(np.percentile(loop_arr, 90))
        avg_fps = 1000.0 / max(avg_loop, 1e-6)

        print("=== BENCHMARK RESULT ===")
        print("frames=%d runtime_s=%.2f" % (frame_count, runtime))
        print("avg_fps=%.2f" % avg_fps)
        print("loop_ms_p50=%.2f" % p50)
        print("loop_ms_p90=%.2f" % p90)
    else:
        print("[INFO] done: frames=%d runtime_s=%.2f" % (frame_count, runtime))

    print("[INFO] jsonl log: %s" % out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
