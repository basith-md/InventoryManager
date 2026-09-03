"""Unit tests for core.object_bbox: fast edge-based bounding box detection
and cropping. No scratch_ml_root needed -- this module touches no disk."""
from __future__ import annotations

import cv2
import numpy as np

from core import object_bbox as ob


def _blank_frame(h=200, w=300, value=200):
    return np.full((h, w, 3), value, dtype=np.uint8)


def _frame_with_square(h=200, w=300, bg=210, square_val=30, x0=90, y0=60, size=80):
    frame = _blank_frame(h, w, bg)
    cv2.rectangle(frame, (x0, y0), (x0 + size, y0 + size), (square_val, square_val, square_val), -1)
    return frame


def test_detects_a_clear_object_against_plain_background():
    frame = _frame_with_square()

    bbox = ob.detect_bbox(frame)

    assert bbox is not None
    x0, y0, x1, y1 = bbox
    # Padded box should roughly contain the drawn square (90,60)-(170,140).
    assert x0 <= 95 and y0 <= 65
    assert x1 >= 165 and y1 >= 135


def test_returns_none_on_a_blank_uniform_frame():
    frame = _blank_frame()

    assert ob.detect_bbox(frame) is None


def test_ignores_specks_smaller_than_min_area_frac():
    frame = _blank_frame(h=400, w=400)
    cv2.rectangle(frame, (10, 10), (14, 14), (0, 0, 0), -1)  # tiny 4x4 speck

    assert ob.detect_bbox(frame) is None


def test_ignores_a_contour_spanning_nearly_the_whole_frame():
    """Cluttered background / uneven lighting can bridge edges (via the
    dilation step) into one blob spanning almost the entire frame -- a live
    test surfaced this as the overlay showing a box covering the whole
    screen. That's noise, not a real detection, and should degrade to "no
    box" same as a too-small speck does."""
    h, w = 200, 300
    frame = _blank_frame(h=h, w=w, value=210)
    # A "frame" (rectangle outline near the image border) with a thick
    # stroke -- after dilation this reliably bridges into one contour
    # covering nearly the whole image, without relying on any single
    # object being literally frame-filling.
    cv2.rectangle(frame, (2, 2), (w - 3, h - 3), (20, 20, 20), thickness=6)

    assert ob.detect_bbox(frame) is None


def test_accepts_a_contour_within_max_area_frac():
    # A large-but-legitimate object (well under max_area_frac, but still
    # clearly bigger than a speck) should still be detected -- the cap
    # guards against near-total-frame blobs, not merely large ones.
    frame = _frame_with_square(h=200, w=300, x0=20, y0=20, size=150)  # ~37.5% of the frame

    bbox = ob.detect_bbox(frame)

    assert bbox is not None


def test_bbox_stays_within_frame_bounds():
    # Square is near the corner (not flush at 0,0 -- a shape touching the
    # frame edge has no gradient on that side for Canny to find, which is a
    # real but separate edge case from what this test is checking: that
    # padding around a detected box never pushes it past the frame bounds).
    frame = _frame_with_square(h=200, w=300, x0=5, y0=5, size=60)

    bbox = ob.detect_bbox(frame)

    assert bbox is not None
    x0, y0, x1, y1 = bbox
    assert x0 >= 0 and y0 >= 0
    assert x1 <= 300 and y1 <= 200


def test_never_raises_on_degenerate_input():
    assert ob.detect_bbox(np.zeros((0, 0, 3), dtype=np.uint8)) is None
    assert ob.detect_bbox(None) is None


def test_crop_to_bbox_returns_correct_region():
    frame = _blank_frame(h=100, w=100, value=0)
    frame[20:40, 30:60] = 255

    crop = ob.crop_to_bbox(frame, (30, 20, 60, 40))

    assert crop.shape == (20, 30, 3)
    assert (crop == 255).all()


def test_crop_to_bbox_with_none_returns_original_frame():
    frame = _blank_frame()

    crop = ob.crop_to_bbox(frame, None)

    assert crop is frame


def test_crop_to_bbox_degenerate_box_falls_back_to_original():
    frame = _blank_frame(h=50, w=50)

    crop = ob.crop_to_bbox(frame, (10, 10, 10, 10))  # zero-area box

    assert crop is frame
