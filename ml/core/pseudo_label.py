"""Pseudo-labeling: segment the single product object out of a top-view photo
with no manual annotation, using GrabCut seeded by a centered-object prior.

This is the "pseudo-labelling algorithm" step of the PseudoAugment approach:
each product image shows one item roughly centered on a fairly uniform tray/
scale surface, so we can seed GrabCut with a border=background /
center=probable-foreground rectangle instead of hand-drawn masks.
"""
from __future__ import annotations

import cv2
import numpy as np


def _grabcut_mask(image_bgr: np.ndarray, margin_frac: float, iterations: int, long_edge: int | None) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    if long_edge is not None:
        scale = long_edge / max(h, w)
        pw, ph = max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)
        proxy = cv2.resize(image_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    else:
        proxy = image_bgr
        pw, ph = w, h

    mx, my = int(pw * margin_frac), int(ph * margin_frac)
    rect = (mx, my, pw - 2 * mx, ph - 2 * my)

    mask = np.zeros((ph, pw), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(proxy, mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)
    proxy_fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)

    if long_edge is not None:
        return cv2.resize(proxy_fg, (w, h), interpolation=cv2.INTER_NEAREST)
    return proxy_fg


def _largest_component(mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest, 1, 0).astype(np.uint8)


def segment_object(
    image_bgr: np.ndarray,
    margin_frac: float = 0.12,
    iterations: int = 3,
    white_sat_thresh: int = 40,
    white_val_thresh: int = 150,
    proxy_long_edge: int = 160,
) -> np.ndarray:
    """Return a uint8 0/1 mask isolating the foreground object.

    margin_frac: fraction of width/height treated as the "definitely background"
    border used to seed GrabCut's initial rectangle.

    These product photos are shot with the item on a support surface (a white
    paper/plate, or a wooden table) that often differs in color from the outer
    background, so GrabCut alone can lump "support surface" in with the object.
    As a second pass we drop low-saturation/bright pixels (paper-white) from
    the largest colorful blob still connected to the object.

    GrabCut's cost scales with pixel count, so it runs on a small downscaled
    proxy (long edge = proxy_long_edge) and the resulting mask is upscaled
    back to the original resolution -- ~10x faster with no visible quality
    loss for this dataset's fairly simple single-object silhouettes.
    """
    h, w = image_bgr.shape[:2]
    fg_mask = _grabcut_mask(image_bgr, margin_frac, iterations, long_edge=proxy_long_edge)
    fg_mask = _largest_component(fg_mask)

    if fg_mask.sum() < 0.02 * h * w:
        # The fast downscaled pass found ~nothing -- likely a busy/high-variance
        # background (e.g. patterned fabric) that confuses GrabCut's GMM at low
        # resolution. Retry once at full resolution with more iterations; this
        # slow path only fires for the rare hard case, keeping the common case fast.
        fg_mask = _grabcut_mask(image_bgr, margin_frac, iterations=5, long_edge=None)
        fg_mask = _largest_component(fg_mask)

    # Drop near-white/low-saturation pixels (paper or plate under the object)
    # from within the foreground blob, then keep only the largest remaining
    # "colorful" component -- this is the actual object.
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    is_white = (sat < white_sat_thresh) & (val > white_val_thresh)
    colorful = fg_mask & (~is_white).astype(np.uint8)

    kernel = np.ones((5, 5), np.uint8)
    colorful = cv2.morphologyEx(colorful, cv2.MORPH_OPEN, kernel)
    colorful = _largest_component(colorful)

    if colorful.sum() < 0.15 * fg_mask.sum():
        # Removing "white" ate away too much (e.g. a pale-skinned fruit) --
        # fall back to the plain GrabCut mask rather than over-trim.
        colorful = fg_mask

    # Close small holes (e.g. glare removed from the fruit skin itself), then
    # flood-fill any fully enclosed holes that survive the closing.
    fg_mask = cv2.morphologyEx(colorful, cv2.MORPH_CLOSE, kernel, iterations=3)
    filled = fg_mask.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(filled, ff_mask, (0, 0), 1)
    holes = (filled == 0).astype(np.uint8)
    fg_mask = fg_mask | holes
    return fg_mask


def crop_to_mask(image_bgr: np.ndarray, mask: np.ndarray, pad: int = 4):
    """Return (cropped_bgr, cropped_alpha_mask) tightly bounding the foreground, or None if empty."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    h, w = mask.shape
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, w)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, h)
    return image_bgr[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1].copy()


def find_instances(
    image_bgr: np.ndarray,
    margin_frac: float = 0.12,
    iterations: int = 3,
    white_sat_thresh: int = 40,
    white_val_thresh: int = 150,
    proxy_long_edge: int = 160,
    min_area_frac: float = 0.004,
) -> list[dict]:
    """Like segment_object, but returns *every* plausible object candidate in
    the frame instead of collapsing to the single largest blob.

    This is what a multi-item "container/tray" onboarding photo needs (several
    units of a new product photographed together, per the PseudoAugment
    "delivered in boxes" trick) -- each surviving connected component becomes
    one candidate instance. Candidates are deliberately *not* filtered by
    absolute size/shape here (e.g. no roundness check); that judgement is left
    to the caller, which can use physical signals like weight-per-candidate-area
    consistency to reject bad ones.

    Returns a list of dicts: {mask, crop_bgr, crop_alpha, bbox, area_px}.
    """
    h, w = image_bgr.shape[:2]
    fg_mask = _grabcut_mask(image_bgr, margin_frac, iterations, long_edge=proxy_long_edge)

    if fg_mask.sum() < 0.02 * h * w:
        fg_mask = _grabcut_mask(image_bgr, margin_frac, iterations=5, long_edge=None)

    kernel = np.ones((5, 5), np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Split into candidate objects using genuine physical gaps in the raw
    # foreground mask *first*. Splitting by color/whiteness instead (as a
    # single global step) is unsafe here: a single pale-skinned fruit can have
    # a low-saturation patch that disconnects it into false "instances".
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    min_area = min_area_frac * h * w

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    is_white = (sat < white_sat_thresh) & (val > white_val_thresh)

    instances = []
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        comp_mask = (labels == label).astype(np.uint8)

        # Per-instance white-surface cleanup (trim plate/paper bleed) without
        # letting it fragment this single object into multiple pieces: keep
        # only the largest colorful sub-blob, falling back to the untrimmed
        # component if trimming removes too much (e.g. a genuinely pale fruit).
        colorful = comp_mask & (~is_white).astype(np.uint8)
        colorful = cv2.morphologyEx(colorful, cv2.MORPH_OPEN, kernel)
        colorful = _largest_component(colorful)
        if colorful.sum() >= 0.15 * comp_mask.sum():
            comp_mask = colorful

        # Fill any enclosed holes within this component only (glare spots etc.).
        x, y, bw, bh = cv2.boundingRect(comp_mask)
        sub = comp_mask[y : y + bh, x : x + bw].copy()
        filled = sub.copy()
        ff_mask = np.zeros((bh + 2, bw + 2), np.uint8)
        cv2.floodFill(filled, ff_mask, (0, 0), 1)
        holes = (filled == 0).astype(np.uint8)
        sub = sub | holes
        comp_mask = np.zeros_like(comp_mask)
        comp_mask[y : y + bh, x : x + bw] = sub

        result = crop_to_mask(image_bgr, comp_mask)
        if result is None:
            continue
        crop_bgr, crop_alpha = result
        instances.append(
            {
                "mask": comp_mask,
                "crop_bgr": crop_bgr,
                "crop_alpha": crop_alpha,
                "bbox": (x, y, x + bw, y + bh),
                "area_px": int(crop_alpha.sum()),
            }
        )

    return instances
