#!/usr/bin/env python3
from __future__ import division

import json
import math
import os

import cv2
import numpy as np


class _TrackState(object):
    def __init__(self):
        self.age = 0
        self.last_seen = -1
        self.smoothed_score = 0.0
        self.last_bbox = None


def _clip_bbox_xyxy(bbox, w, h):
    x1, y1, x2, y2 = bbox
    x1 = int(max(0, min(w - 1, round(x1))))
    y1 = int(max(0, min(h - 1, round(y1))))
    x2 = int(max(0, min(w - 1, round(x2))))
    y2 = int(max(0, min(h - 1, round(y2))))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


class TargetRanker(object):
    """Language-conditioned ranking with hysteresis for stable pick target selection."""

    def __init__(self, policy, smoothing=0.65, max_state_age=120):
        self.policy = policy
        self.smoothing = float(smoothing)
        self.max_state_age = int(max_state_age)

        self.track_state = {}
        self.frame_idx = 0

        self.current_target_id = None
        self.challenger_id = None
        self.challenger_count = 0

        self._last_summary_ts = 0.0

    def _red_ratio(self, frame_bgr, bbox):
        if frame_bgr is None or frame_bgr.size == 0:
            return 0.0

        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = _clip_bbox_xyxy(bbox, w, h)
        if x2 <= x1 or y2 <= y1:
            return 0.0

        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lower1 = np.array([0, 90, 70], dtype=np.uint8)
        upper1 = np.array([12, 255, 255], dtype=np.uint8)
        lower2 = np.array([165, 90, 70], dtype=np.uint8)
        upper2 = np.array([180, 255, 255], dtype=np.uint8)

        m1 = cv2.inRange(hsv, lower1, upper1)
        m2 = cv2.inRange(hsv, lower2, upper2)
        red = cv2.bitwise_or(m1, m2)

        return float(np.count_nonzero(red)) / float(red.size + 1e-6)

    def _compute_terms(self, track, frame_shape, frame_bgr, clip_scores):
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = track["bbox"]

        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        area = bw * bh
        cx = x1 + bw / 2.0
        cy = y1 + bh / 2.0

        x_norm = float(cx) / max(1.0, float(w))
        y_norm = float(cy) / max(1.0, float(h))
        area_norm = min(1.0, area / max(1.0, float(w * h)))

        dx = (cx - w / 2.0) / max(1.0, float(w) / 2.0)
        dy = (cy - h / 2.0) / max(1.0, float(h) / 2.0)
        center_dist = min(1.0, math.sqrt(dx * dx + dy * dy))
        center_pref = 1.0 - center_dist

        conf = float(track.get("conf", 0.0))
        red_ratio = self._red_ratio(frame_bgr, track["bbox"]) if self.policy.red_weight > 0.0 else 0.0

        if self.policy.horizontal_order == 1:
            horiz_pref = 1.0 - x_norm  # left first
        elif self.policy.horizontal_order == -1:
            horiz_pref = x_norm  # right first
        else:
            horiz_pref = 0.0

        if self.policy.vertical_order == 1:
            vert_pref = 1.0 - y_norm  # top first
        elif self.policy.vertical_order == -1:
            vert_pref = y_norm  # bottom first
        else:
            vert_pref = 0.0

        clip_sim = 0.0
        if clip_scores and track["track_id"] in clip_scores:
            clip_sim = float(clip_scores[track["track_id"]])

        detector_term = self.policy.detector_weight * conf
        red_term = self.policy.red_weight * red_ratio
        horiz_term = self.policy.horizontal_weight * horiz_pref
        vert_term = self.policy.vertical_weight * vert_pref
        center_term = self.policy.center_weight * center_pref
        largest_term = self.policy.largest_weight * area_norm
        clip_term = 0.20 * clip_sim

        switch_penalty = 0.0
        if self.current_target_id is not None and track["track_id"] != self.current_target_id:
            switch_penalty = self.policy.switch_penalty

        raw_score = (
            detector_term
            + red_term
            + horiz_term
            + vert_term
            + center_term
            + largest_term
            + clip_term
            - switch_penalty
        )

        reason = {
            "detector_conf": round(conf, 4),
            "detector_term": round(detector_term, 4),
            "red_ratio": round(red_ratio, 4),
            "red_term": round(red_term, 4),
            "horizontal_term": round(horiz_term, 4),
            "vertical_term": round(vert_term, 4),
            "center_term": round(center_term, 4),
            "largest_term": round(largest_term, 4),
            "clip_similarity": round(clip_sim, 4),
            "clip_term": round(clip_term, 4),
            "switch_penalty": round(switch_penalty, 4),
            "raw_score": round(raw_score, 4),
        }

        return raw_score, reason

    def _prune_state(self):
        stale_ids = []
        for tid, st in self.track_state.items():
            if self.frame_idx - st.last_seen > self.max_state_age:
                stale_ids.append(tid)
        for tid in stale_ids:
            del self.track_state[tid]

    def _update_smoothed_score(self, track_id, raw_score):
        st = self.track_state.get(track_id)
        if st is None:
            st = _TrackState()
            self.track_state[track_id] = st
            st.smoothed_score = float(raw_score)
        else:
            st.smoothed_score = self.smoothing * float(raw_score) + (1.0 - self.smoothing) * float(st.smoothed_score)

        st.age += 1
        st.last_seen = self.frame_idx
        return float(st.smoothed_score)

    def update(self, tracks, frame_bgr, clip_scores=None):
        """
        Returns:
          {
            current_target_id,
            current_bbox,
            priority,
            reason,
            queue
          }
        """
        self.frame_idx += 1

        if tracks is None:
            tracks = []
        if frame_bgr is None or frame_bgr.size == 0:
            frame_shape = (1, 1, 3)
        else:
            frame_shape = frame_bgr.shape

        scored = []
        score_map = {}
        reason_map = {}
        bbox_map = {}

        for trk in tracks:
            tid = int(trk["track_id"])
            raw_score, reason = self._compute_terms(trk, frame_shape, frame_bgr, clip_scores)
            smooth_score = self._update_smoothed_score(tid, raw_score)
            reason["smoothed_score"] = round(smooth_score, 4)

            score_map[tid] = smooth_score
            reason_map[tid] = reason
            bbox_map[tid] = [float(v) for v in trk["bbox"]]
            scored.append((tid, smooth_score))

            self.track_state[tid].last_bbox = bbox_map[tid]

        self._prune_state()

        scored.sort(key=lambda x: x[1], reverse=True)
        queue = [tid for tid, _ in scored]

        if self.current_target_id is None:
            if queue:
                self.current_target_id = queue[0]
                self.challenger_id = None
                self.challenger_count = 0
        else:
            if self.current_target_id not in score_map:
                # Current target disappeared: switch immediately.
                self.current_target_id = queue[0] if queue else None
                self.challenger_id = None
                self.challenger_count = 0
            elif queue:
                best_id = queue[0]
                curr_score = score_map[self.current_target_id]
                best_score = score_map[best_id]

                if best_id == self.current_target_id:
                    self.challenger_id = None
                    self.challenger_count = 0
                else:
                    if best_score > curr_score + self.policy.switch_margin:
                        if self.challenger_id == best_id:
                            self.challenger_count += 1
                        else:
                            self.challenger_id = best_id
                            self.challenger_count = 1

                        if self.challenger_count >= self.policy.switch_frames:
                            self.current_target_id = best_id
                            self.challenger_id = None
                            self.challenger_count = 0
                    else:
                        self.challenger_id = None
                        self.challenger_count = 0

        current_bbox = None
        current_reason = {}
        priority = 0.0

        if self.current_target_id is not None and self.current_target_id in bbox_map:
            current_bbox = bbox_map[self.current_target_id]
            current_reason = reason_map[self.current_target_id]
            priority = max(0.0, min(1.0, score_map[self.current_target_id]))

        return {
            "current_target_id": self.current_target_id,
            "current_bbox": current_bbox,
            "priority": float(priority),
            "reason": current_reason,
            "queue": queue,
            "scores": score_map,
        }

    def make_pick_record(self, ts_ms, fps, mode, decision):
        tid = decision.get("current_target_id")
        if tid is None or decision.get("current_bbox") is None:
            return None

        bbox = [int(round(v)) for v in decision["current_bbox"]]
        return {
            "ts_ms": int(ts_ms),
            "target_id": int(tid),
            "bbox": bbox,
            "priority": round(float(decision.get("priority", 0.0)), 4),
            "reason": decision.get("reason", {}),
            "fps": round(float(fps), 3),
            "mode": mode,
        }


class JsonlWriter(object):
    def __init__(self, path):
        self.path = path
        self._prepare()

    def _prepare(self):
        parent = os.path.dirname(self.path)
        if parent:
            if not os.path.isdir(parent):
                os.makedirs(parent)

    def write(self, record):
        if record is None:
            return
        with open(self.path, "a") as f:
            f.write(json.dumps(record, sort_keys=False) + "\n")
