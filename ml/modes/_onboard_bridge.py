"""Write in-memory frames to a scratch temp dir and run them through
core.onboard_new_product.onboard() -- that function's interface takes a
DIRECTORY of frame image files on disk, not in-memory frames, and is not
being changed here (per the integration-stage spec). This is the same
write-to-disk-then-onboard-then-cleanup pattern the old, now-retired
scan_pipeline.py's _onboard_frames() helper used; shared here so
modes/online_mode.py and modes/training_mode.py don't each reimplement it.
"""
from __future__ import annotations

import os
import uuid

import cv2

from core import onboard_new_product as onboard_mod
from core.paths import ML_ROOT

_TMP_SCAN_DIR = os.path.join(ML_ROOT, "cache", "_tmp_scan")


def onboard_frames(frames: list, class_name: str, weight_g: float | None) -> dict:
    """Write `frames` out as a throwaway directory of JPEGs, run
    core.onboard_new_product.onboard() over it, then remove the scratch
    directory either way. Raises ValueError (same as onboard() itself) if
    no usable object candidates were found in any frame -- callers should
    treat that as "nothing to learn from this scan", not a crash."""
    if not frames:
        raise ValueError("onboard_frames() needs at least one frame.")

    tmp_dir = os.path.join(_TMP_SCAN_DIR, uuid.uuid4().hex)
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        for i, frame in enumerate(frames):
            cv2.imwrite(os.path.join(tmp_dir, f"frame_{i:03d}.jpg"), frame)
        return onboard_mod.onboard(tmp_dir, class_name, weight_g)
    finally:
        for f in os.listdir(tmp_dir):
            os.remove(os.path.join(tmp_dir, f))
        os.rmdir(tmp_dir)
