#!/usr/bin/env python3
from __future__ import division

import itertools

import numpy as np


def iou_xyxy(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 1e-6:
        return 0.0
    return inter / union


def _bbox_to_z(bbox):
    x1, y1, x2, y2 = bbox
    w = max(1e-6, x2 - x1)
    h = max(1e-6, y2 - y1)
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0
    s = w * h
    r = w / h
    return np.array([[cx], [cy], [s], [r]], dtype=np.float32)


def _x_to_bbox(x):
    cx = float(x[0])
    cy = float(x[1])
    s = max(1e-6, float(x[2]))
    r = max(1e-6, float(x[3]))

    w = np.sqrt(s * r)
    h = s / max(w, 1e-6)

    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return np.array([x1, y1, x2, y2], dtype=np.float32)


class _KalmanTrack(object):
    _id_counter = itertools.count(1)

    def __init__(self, det):
        # State: [cx, cy, s, r, vx, vy, vs]
        self.x = np.zeros((7, 1), dtype=np.float32)
        self.F = np.eye(7, dtype=np.float32)
        self.F[0, 4] = 1.0
        self.F[1, 5] = 1.0
        self.F[2, 6] = 1.0

        self.H = np.zeros((4, 7), dtype=np.float32)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.H[3, 3] = 1.0

        self.P = np.eye(7, dtype=np.float32) * 10.0
        self.P[4:, 4:] *= 100.0

        self.Q = np.eye(7, dtype=np.float32)
        self.Q[4:, 4:] *= 0.01

        self.R = np.eye(4, dtype=np.float32) * 1.0

        self.id = next(_KalmanTrack._id_counter)
        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 1

        self.det_conf = float(det[4])
        self.class_id = int(det[5])

        z = _bbox_to_z(det[:4])
        self.x[:4] = z

    def predict(self):
        # Prevent non-physical scale values.
        if float(self.x[2] + self.x[6]) <= 1e-4:
            self.x[6] = 0.0

        self.x = np.dot(self.F, self.x)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q

        self.age += 1
        self.time_since_update += 1
        if self.time_since_update > 0:
            self.hit_streak = 0

        return _x_to_bbox(self.x)

    def update(self, det):
        z = _bbox_to_z(det[:4])
        y = z - np.dot(self.H, self.x)
        s = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        k = np.dot(np.dot(self.P, self.H.T), np.linalg.pinv(s))

        self.x = self.x + np.dot(k, y)
        i = np.eye(self.H.shape[1], dtype=np.float32)
        self.P = np.dot(i - np.dot(k, self.H), self.P)

        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1

        self.det_conf = float(det[4])
        self.class_id = int(det[5])

    def get_bbox(self):
        return _x_to_bbox(self.x)


class SortTracker(object):
    """
    SORT-style tracker with greedy IoU matching (no scipy dependency).

    Input detections: Nx6 [x1, y1, x2, y2, conf, class_id]
    Output tracks: list of dicts with stable `track_id`.
    """

    def __init__(self, max_age=15, min_hits=1, iou_threshold=0.3):
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.iou_threshold = float(iou_threshold)
        self.tracks = []
        self.frame_count = 0

    def _associate(self, predicted_boxes, detections):
        num_t = len(predicted_boxes)
        num_d = len(detections)

        if num_t == 0 or num_d == 0:
            return [], list(range(num_t)), list(range(num_d))

        iou_mat = np.zeros((num_t, num_d), dtype=np.float32)
        for t in range(num_t):
            for d in range(num_d):
                iou_mat[t, d] = iou_xyxy(predicted_boxes[t], detections[d, :4])

        matched = []
        used_t = set()
        used_d = set()

        while True:
            idx = np.unravel_index(np.argmax(iou_mat), iou_mat.shape)
            t, d = int(idx[0]), int(idx[1])
            best = float(iou_mat[t, d])
            if best < self.iou_threshold:
                break

            if t in used_t or d in used_d:
                iou_mat[t, d] = -1.0
                continue

            matched.append((t, d))
            used_t.add(t)
            used_d.add(d)

            iou_mat[t, :] = -1.0
            iou_mat[:, d] = -1.0

        unmatched_t = [i for i in range(num_t) if i not in used_t]
        unmatched_d = [i for i in range(num_d) if i not in used_d]
        return matched, unmatched_t, unmatched_d

    def update(self, detections):
        self.frame_count += 1

        if detections is None:
            detections = np.zeros((0, 6), dtype=np.float32)
        detections = np.asarray(detections, dtype=np.float32)
        if detections.ndim == 1 and detections.size == 6:
            detections = detections.reshape(1, 6)
        if detections.size == 0:
            detections = np.zeros((0, 6), dtype=np.float32)

        # Predict all tracks first.
        predicted = []
        for trk in self.tracks:
            predicted.append(trk.predict())

        matched, unmatched_t, unmatched_d = self._associate(predicted, detections)

        # Update matched tracks.
        for t, d in matched:
            self.tracks[t].update(detections[d])

        # New tracks for unmatched detections.
        for d in unmatched_d:
            self.tracks.append(_KalmanTrack(detections[d]))

        # Remove stale tracks.
        alive = []
        for i, trk in enumerate(self.tracks):
            if trk.time_since_update <= self.max_age:
                alive.append(trk)
        self.tracks = alive

        # Collect visible/usable tracks.
        outputs = []
        for trk in self.tracks:
            if trk.hits < self.min_hits and self.frame_count > self.min_hits:
                continue
            if trk.time_since_update > 1:
                continue

            bbox = trk.get_bbox().tolist()
            conf = trk.det_conf
            if trk.time_since_update == 1:
                conf *= 0.7

            outputs.append(
                {
                    "track_id": int(trk.id),
                    "bbox": [float(v) for v in bbox],
                    "conf": float(conf),
                    "class_id": int(trk.class_id),
                    "age": int(trk.age),
                    "time_since_update": int(trk.time_since_update),
                    "hits": int(trk.hits),
                }
            )

        return outputs
