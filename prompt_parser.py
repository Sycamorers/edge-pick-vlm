#!/usr/bin/env python3
from __future__ import division

import re


class PickPolicy(object):
    def __init__(
        self,
        raw_prompt,
        detector_weight=0.55,
        red_weight=0.0,
        horizontal_order=0,
        horizontal_weight=0.0,
        vertical_order=0,
        vertical_weight=0.0,
        center_weight=0.0,
        largest_weight=0.0,
        switch_margin=0.08,
        switch_frames=3,
        switch_penalty=0.05,
    ):
        self.raw_prompt = raw_prompt
        self.detector_weight = float(detector_weight)
        self.red_weight = float(red_weight)
        self.horizontal_order = int(horizontal_order)  # +1 L->R, -1 R->L, 0 off
        self.horizontal_weight = float(horizontal_weight)
        self.vertical_order = int(vertical_order)  # +1 top->bottom, -1 bottom->top, 0 off
        self.vertical_weight = float(vertical_weight)
        self.center_weight = float(center_weight)
        self.largest_weight = float(largest_weight)
        self.switch_margin = float(switch_margin)
        self.switch_frames = int(switch_frames)
        self.switch_penalty = float(switch_penalty)

    def to_dict(self):
        return {
            "raw_prompt": self.raw_prompt,
            "detector_weight": self.detector_weight,
            "red_weight": self.red_weight,
            "horizontal_order": self.horizontal_order,
            "horizontal_weight": self.horizontal_weight,
            "vertical_order": self.vertical_order,
            "vertical_weight": self.vertical_weight,
            "center_weight": self.center_weight,
            "largest_weight": self.largest_weight,
            "switch_margin": self.switch_margin,
            "switch_frames": self.switch_frames,
            "switch_penalty": self.switch_penalty,
        }


_RE_LEFT_TO_RIGHT = re.compile(r"(left\s*to\s*right|left-to-right|from\s+left|ltr)")
_RE_RIGHT_TO_LEFT = re.compile(r"(right\s*to\s*left|right-to-left|from\s+right|rtl)")
_RE_TOP_TO_BOTTOM = re.compile(r"(top\s*to\s*bottom|top-to-bottom|from\s+top)")
_RE_BOTTOM_TO_TOP = re.compile(r"(bottom\s*to\s*top|bottom-to-top|from\s+bottom)")


def parse_prompt(prompt):
    """
    Deterministic keyword/regex parser for language-conditioned selection policy.
    """
    text = (prompt or "").strip().lower()
    policy = PickPolicy(raw_prompt=prompt or "")

    # Detector confidence always contributes.
    policy.detector_weight = 0.55

    # Color preference.
    red_words = ["red", "ripe", "crimson", "scarlet", "tomato", "strawberry", "cherry"]
    if any(w in text for w in red_words):
        policy.red_weight = 0.25

    # Horizontal ordering.
    if _RE_LEFT_TO_RIGHT.search(text):
        policy.horizontal_order = 1
        policy.horizontal_weight = 0.15
    elif _RE_RIGHT_TO_LEFT.search(text):
        policy.horizontal_order = -1
        policy.horizontal_weight = 0.15

    # Vertical ordering.
    if _RE_TOP_TO_BOTTOM.search(text):
        policy.vertical_order = 1
        policy.vertical_weight = 0.12
    elif _RE_BOTTOM_TO_TOP.search(text):
        policy.vertical_order = -1
        policy.vertical_weight = 0.12

    # Center preference.
    center_words = ["center", "centre", "middle", "closest to center", "closest-to-center"]
    if any(w in text for w in center_words):
        policy.center_weight = 0.20

    # Largest preference.
    largest_words = ["largest", "biggest", "large", "max area", "largest first"]
    if any(w in text for w in largest_words):
        policy.largest_weight = 0.22

    # Stability / switching behavior.
    if "stable" in text or "sticky" in text or "avoid switching" in text or "do not switch" in text:
        policy.switch_margin = 0.12
        policy.switch_frames = 4
        policy.switch_penalty = 0.08

    if "aggressive" in text or "switch quickly" in text:
        policy.switch_margin = 0.05
        policy.switch_frames = 2
        policy.switch_penalty = 0.02

    return policy
