"""Fast, per-frame object localization -- deliberately NOT
core/pseudo_label.py's GrabCut segmentation, which is accurate but far too
slow to run on every live-stream frame (iterative GMM optimization, meant
for one-shot onboarding/checkout photos, not a ~3fps continuous stream).

This trades precision for speed: edge detection + largest-contour bounding
box, a few milliseconds even on a 720p frame. Good enough for two jobs that
don't need pixel-perfect segmentation:
  1. A live "here's what I'm looking at" box drawn on the pantry worker's
     camera view (see api/server.py's per-frame "bbox" push).
  2. Cropping frames to the object *before* barcode/vision/OCR run on them
     at resolution time (streaming/parallel_resolve.py) -- countertop
     clutter in the rest of the frame is pure noise for a barcode decoder
     or OCR, and a tighter crop measurably helps both.

Returns a plain bounding box, not a mask -- there is no per-pixel
foreground/background decision here, just "where's the one big blob".
"""
from __future__ import annotations

import cv2
import numpy as np

# A contour smaller than this fraction of the frame is treated as noise
# (a shadow edge, a glare speck) rather than the object itself.
MIN_AREA_FRAC = 0.03

# Extra room added around the detected contour's bounding rect so a crop
# doesn't clip the object's edge (barcode/label text often sits right at
# an item's silhouette boundary).
MARGIN_FRAC = 0.08


def detect_bbox(frame_bgr: np.ndarray, min_area_frac: float = MIN_AREA_FRAC, margin_frac: float = MARGIN_FRAC) -> tuple[int, int, int, int] | None:
    """Return (x0, y0, x1, y1) in `frame_bgr`'s own pixel coordinates, or
    None if nothing large enough was found (empty scene, or the object
    hasn't been placed yet). Never raises -- a failed detection here should
    just mean "no box this frame", not break the caller."""
    try:
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 120)
        edges = cv2.dilate(edges, np.ones((7, 7), np.uint8), iterations=2)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    except Exception:
        return None

    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area_frac * h * w:
        return None

    x, y, bw, bh = cv2.boundingRect(largest)
    pad_x, pad_y = int(bw * margin_frac), int(bh * margin_frac)
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1, y1 = min(w, x + bw + pad_x), min(h, y + bh + pad_y)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def crop_to_bbox(frame_bgr: np.ndarray, bbox: tuple[int, int, int, int] | None) -> np.ndarray:
    """Crop `frame_bgr` to `bbox`, or return it unchanged if bbox is None
    -- callers always get back a usable frame, detection failure degrades
    to "use the whole frame" rather than dropping data."""
    if bbox is None:
        return frame_bgr
    x0, y0, x1, y1 = bbox
    crop = frame_bgr[y0:y1, x0:x1]
    return crop if crop.size > 0 else frame_bgr
