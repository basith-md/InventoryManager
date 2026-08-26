"""Extract frames from an actual video file -- the real version of what
we've been simulating with folders of separate photos so far. This is what
turns "take a video of the object" into the frame list every other piece
(barcode detection, the vision classifier, onboarding) already expects.
"""
from __future__ import annotations

import cv2
import numpy as np


def extract_frames(video_path: str, max_frames: int = 16) -> list[np.ndarray]:
    """Evenly sample up to max_frames frames across the video's full duration
    (not just the first N frames -- a slow top-view rotation needs coverage
    from start to end, not just the first second)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        # Some containers/codecs don't report frame count reliably -- fall
        # back to reading sequentially and sampling every Nth frame.
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        if not frames:
            return []
        idx = np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).astype(int)
        return [frames[i] for i in sorted(set(idx))]

    n = min(max_frames, total)
    indices = np.linspace(0, total - 1, n).astype(int)

    frames = []
    for idx in sorted(set(indices.tolist())):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames
