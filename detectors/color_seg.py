#!/usr/bin/env python3
from __future__ import division

import cv2
import numpy as np


class ColorSegDetector(object):
    """Fast HSV-based red object detector for guaranteed baseline performance."""

    def __init__(
        self,
        min_area=250,
        hue_low_1=0,
        hue_high_1=12,
        hue_low_2=165,
        hue_high_2=180,
        sat_min=90,
        val_min=70,
    ):
        self.min_area = int(min_area)

        self.lower_red1 = np.array([hue_low_1, sat_min, val_min], dtype=np.uint8)
        self.upper_red1 = np.array([hue_high_1, 255, 255], dtype=np.uint8)
        self.lower_red2 = np.array([hue_low_2, sat_min, val_min], dtype=np.uint8)
        self.upper_red2 = np.array([hue_high_2, 255, 255], dtype=np.uint8)

        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def _find_contours(self, mask):
        out = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(out) == 2:
            return out[0]
        return out[1]

    def _contour_confidence(self, cnt, frame_area):
        area = float(cv2.contourArea(cnt))
        if area <= 0.0:
            return 0.0

        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = area / hull_area if hull_area > 1e-6 else 0.0

        # Area contribution saturates around ~3% of full frame.
        area_norm = min(area / max(1.0, 0.03 * frame_area), 1.0)
        conf = 0.60 * area_norm + 0.40 * min(max(solidity, 0.0), 1.0)
        return float(min(max(conf, 0.0), 1.0))

    def detect(self, frame_bgr):
        """
        Returns detections in shape Nx6:
          [x1, y1, x2, y2, conf, class_id]
        class_id is always 0 for the color detector.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return np.zeros((0, 6), dtype=np.float32)

        h, w = frame_bgr.shape[:2]
        frame_area = float(h * w)

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        mask1 = cv2.inRange(hsv, self.lower_red1, self.upper_red1)
        mask2 = cv2.inRange(hsv, self.lower_red2, self.upper_red2)
        mask = cv2.bitwise_or(mask1, mask2)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_close)

        contours = self._find_contours(mask)
        detections = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            x1 = float(max(0, x))
            y1 = float(max(0, y))
            x2 = float(min(w - 1, x + bw))
            y2 = float(min(h - 1, y + bh))

            conf = self._contour_confidence(cnt, frame_area)
            detections.append([x1, y1, x2, y2, conf, 0.0])

        if not detections:
            return np.zeros((0, 6), dtype=np.float32)

        dets = np.array(detections, dtype=np.float32)
        order = np.argsort(-dets[:, 4])
        return dets[order]
