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

# A contour larger than this fraction of the frame is ALSO treated as noise,
# just the opposite failure mode: the 7x7 dilation below is aggressive
# enough that a cluttered background, uneven lighting, or a shadow/table
# edge crossing the frame can bridge otherwise-separate edges into one
# giant blob spanning nearly the whole scene -- a live test surfaced
# exactly this (the live overlay showing a box covering the entire
# screen). That's almost never a real "the object fills the frame" case at
# normal scanning distance, and confidently drawing/cropping to it is
# worse than finding nothing: crop_to_bbox() on a near-full-frame box
# doesn't actually exclude the clutter it was meant to, while a human
# watching the overlay reads a full-screen box as "it sees the item"
# when it really just saw noise.
#
# First attempt at this used 0.92 -- too generous: a second live test still
# showed a full-screen box, meaning the noise contour was landing somewhere
# in the 55-92% range, not literally ~100%. 0.55 is deliberately
# conservative -- an item actually held up for scanning at a normal
# distance has visible background/countertop around it and shouldn't need
# anywhere near half the frame; if a genuinely large item needs more,
# that's a case to loosen this for deliberately, not a default to guess
# generously at.
MAX_AREA_FRAC = 0.55

# Extra room added around the detected contour's bounding rect so a crop
# doesn't clip the object's edge (barcode/label text often sits right at
# an item's silhouette boundary).
MARGIN_FRAC = 0.08


def detect_bbox(
    frame_bgr: np.ndarray,
    min_area_frac: float = MIN_AREA_FRAC,
    margin_frac: float = MARGIN_FRAC,
    max_area_frac: float = MAX_AREA_FRAC,
) -> tuple[int, int, int, int] | None:
    """Return (x0, y0, x1, y1) in `frame_bgr`'s own pixel coordinates, or
    None if nothing usable was found: an empty scene / object not placed
    yet (too small, see min_area_frac), or the detected contour is
    suspiciously close to the whole frame (background/clutter bridged into
    one blob, see max_area_frac -- MAX_AREA_FRAC's docstring). Never
    raises -- a failed detection here should just mean "no box this
    frame", not break the caller."""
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
    area = cv2.contourArea(largest)
    if area < min_area_frac * h * w or area > max_area_frac * h * w:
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
