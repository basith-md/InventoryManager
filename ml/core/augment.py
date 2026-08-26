"""Synthetic-composite augmentation: paste a pseudo-labeled object crop onto a
random background at a random scale/rotation/position/brightness, producing a
labeled training image with zero manual annotation (the PseudoAugment step).
"""
from __future__ import annotations

import random

import cv2
import numpy as np


def _rotate_rgba(bgr: np.ndarray, alpha: np.ndarray, angle_deg: float):
    h, w = alpha.shape
    diag = int(np.ceil((h**2 + w**2) ** 0.5))
    pad_y, pad_x = (diag - h) // 2 + 1, (diag - w) // 2 + 1
    bgr_p = cv2.copyMakeBorder(bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0)
    alpha_p = cv2.copyMakeBorder(alpha, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0)
    ph, pw = alpha_p.shape
    m = cv2.getRotationMatrix2D((pw / 2, ph / 2), angle_deg, 1.0)
    bgr_r = cv2.warpAffine(bgr_p, m, (pw, ph), flags=cv2.INTER_LINEAR, borderValue=0)
    alpha_r = cv2.warpAffine(alpha_p, m, (pw, ph), flags=cv2.INTER_NEAREST, borderValue=0)

    ys, xs = np.where(alpha_r > 0)
    if len(xs) == 0:
        return bgr, alpha
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return bgr_r[y0:y1, x0:x1], alpha_r[y0:y1, x0:x1]


def _jitter_brightness_contrast(bgr: np.ndarray, brightness_delta=0.15, contrast_delta=0.15) -> np.ndarray:
    b = 1.0 + random.uniform(-brightness_delta, brightness_delta)
    c = 1.0 + random.uniform(-contrast_delta, contrast_delta)
    out = bgr.astype(np.float32)
    mean = out.mean()
    out = (out - mean) * c + mean * b
    return np.clip(out, 0, 255).astype(np.uint8)


def composite(
    crop_bgr: np.ndarray,
    crop_alpha: np.ndarray,
    background_bgr: np.ndarray,
    out_size: tuple[int, int] = (384, 288),
    scale_range: tuple[float, float] = (0.5, 1.4),
    rotation_range: tuple[float, float] = (-30, 30),
    feather_px: int = 3,
):
    """Paste one object instance onto a randomly-cropped region of a background.

    Returns (composite_bgr, bbox) where bbox is (x0, y0, x1, y1) in the output frame.
    """
    out_w, out_h = out_size

    bg = cv2.resize(background_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
    bg = _jitter_brightness_contrast(bg, 0.12, 0.1)

    angle = random.uniform(*rotation_range)
    obj_bgr, obj_alpha = _rotate_rgba(crop_bgr, crop_alpha, angle)
    if random.random() < 0.5:
        obj_bgr, obj_alpha = obj_bgr[:, ::-1], obj_alpha[:, ::-1]

    oh, ow = obj_alpha.shape
    # Target the object's longest side to a random fraction of the output frame's
    # shortest side, so it reads as "one item on a scale" at a plausible size.
    target_long = random.uniform(*scale_range) * min(out_w, out_h) * 0.55
    src_long = max(oh, ow)
    scale = target_long / max(src_long, 1)
    new_w, new_h = max(int(ow * scale), 4), max(int(oh * scale), 4)
    new_w, new_h = min(new_w, out_w - 2), min(new_h, out_h - 2)
    obj_bgr = cv2.resize(obj_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    obj_alpha = cv2.resize(obj_alpha, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    obj_bgr = _jitter_brightness_contrast(obj_bgr, 0.15, 0.15)

    if feather_px > 0:
        alpha_f = cv2.GaussianBlur((obj_alpha * 255).astype(np.uint8), (0, 0), feather_px)
    else:
        alpha_f = obj_alpha * 255
    alpha_f = alpha_f.astype(np.float32) / 255.0

    x0 = random.randint(0, out_w - new_w)
    y0 = random.randint(0, out_h - new_h)

    canvas = bg.astype(np.float32)
    region = canvas[y0 : y0 + new_h, x0 : x0 + new_w]
    a = alpha_f[:, :, None]
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = region * (1 - a) + obj_bgr.astype(np.float32) * a
    composite_img = np.clip(canvas, 0, 255).astype(np.uint8)

    ys, xs = np.where(obj_alpha > 0)
    if len(xs) == 0:
        bbox = (x0, y0, x0 + new_w, y0 + new_h)
    else:
        bbox = (x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1)
    return composite_img, bbox
