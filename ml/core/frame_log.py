"""Rolling storage of raw incoming frames, for training/diagnosing later --
distinct from everything else that touches disk in this codebase (which
only ever saves a handful of representative crops for items that actually
got learned from, see core/onboard_new_product.py). This instead samples
the *entire* live feed, including items that resolved cleanly, ones that
landed in the pending tray, and ones nobody ever confirmed -- exactly the
raw material needed to diagnose something like "why did vision confidently
call this banana unknown_other" after the fact, without having to catch it
live.

Two things keep this from becoming an unbounded disk sink:
  - Throttled to one frame per second per session (push_frame() fires at
    stream framerate, ~3fps -- logging every frame would triple write
    volume for no diagnostic benefit over a 1fps sample).
  - Pruned on a rolling window (RETENTION_HOURS) -- old frames are deleted
    automatically, not kept forever. "A bit" of history for diagnosing a
    recent issue, not a permanent archive.

No background thread/scheduler: prune runs opportunistically from inside
log_frame() itself, rate-limited to once per PRUNE_INTERVAL_S so it's cheap
even though it's checked on every call. Same "no extra moving parts"
philosophy as settings/store.py's plain JSON file -- this doesn't need a
cron job any more than that needed a database.
"""
from __future__ import annotations

import os
import time

import cv2

from core.paths import ML_ROOT

FRAME_LOG_DIR = os.path.join(ML_ROOT, "cache", "frame_log")

THROTTLE_S = 1.0            # at most one logged frame per second per session
RETENTION_HOURS = 72        # "a bit" -- enough to diagnose a recent session, not a permanent archive
PRUNE_INTERVAL_S = 3600     # how often log_frame() bothers re-checking for old files to delete
JPEG_QUALITY = 85           # full-frame diagnostic image, not a training crop -- worth real fidelity

_last_logged: dict[str, float] = {}   # session_id -> last logged timestamp
_last_prune = 0.0


def log_frame(frame, station_id: str, session_id: str, mode: str, timestamp: float | None = None) -> bool:
    """Save `frame` to the rolling log if this session hasn't logged one in
    the last THROTTLE_S seconds. Returns whether it actually wrote a file
    (callers don't need this, but it's useful for tests). Never raises --
    a diagnostic side-channel failing shouldn't take down a live scan."""
    now = timestamp if timestamp is not None else time.time()

    last = _last_logged.get(session_id, 0.0)
    if now - last < THROTTLE_S:
        return False

    try:
        day_dir = os.path.join(FRAME_LOG_DIR, _safe(station_id), time.strftime("%Y-%m-%d", time.localtime(now)))
        os.makedirs(day_dir, exist_ok=True)
        fname = f"{time.strftime('%H%M%S', time.localtime(now))}_{int((now % 1) * 1000):03d}_{session_id[:8]}_{mode}.jpg"
        cv2.imwrite(os.path.join(day_dir, fname), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        _last_logged[session_id] = now
    except Exception:
        return False

    _prune_if_due(now)
    return True


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name) or "station"


def _prune_if_due(now: float, retention_hours: float = RETENTION_HOURS) -> None:
    global _last_prune
    if now - _last_prune < PRUNE_INTERVAL_S:
        return
    _last_prune = now
    prune_frame_log(retention_hours=retention_hours, now=now)


def prune_frame_log(retention_hours: float = RETENTION_HOURS, now: float | None = None) -> int:
    """Delete every day-folder older than the retention window, and any
    station folder left empty afterward. Returns how many day-folders were
    removed. Safe to call directly (tests do) as well as via the
    opportunistic path above."""
    now = now if now is not None else time.time()
    cutoff = now - retention_hours * 3600
    removed = 0

    if not os.path.isdir(FRAME_LOG_DIR):
        return 0

    for station in os.listdir(FRAME_LOG_DIR):
        station_dir = os.path.join(FRAME_LOG_DIR, station)
        if not os.path.isdir(station_dir):
            continue
        for day in os.listdir(station_dir):
            day_dir = os.path.join(station_dir, day)
            if not os.path.isdir(day_dir):
                continue
            try:
                day_end = time.mktime(time.strptime(day, "%Y-%m-%d")) + 86400
            except ValueError:
                continue  # not a date folder -- leave it alone rather than guess
            if day_end < cutoff:
                for f in os.listdir(day_dir):
                    os.remove(os.path.join(day_dir, f))
                os.rmdir(day_dir)
                removed += 1
        if not os.listdir(station_dir):
            os.rmdir(station_dir)

    return removed


def get_stats() -> dict:
    """File count, total bytes, and oldest/newest timestamp -- what the
    admin console's debug view needs to show this isn't silently filling
    the disk. Cheap enough to compute on request (a `find`-and-`stat` pass
    over a few thousand small JPEGs); not cached, since it's only ever
    polled by a human looking at a dashboard, not per-frame."""
    count = 0
    total_bytes = 0
    oldest = None
    newest = None

    if os.path.isdir(FRAME_LOG_DIR):
        for root, _dirs, files in os.walk(FRAME_LOG_DIR):
            for f in files:
                path = os.path.join(root, f)
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                count += 1
                total_bytes += st.st_size
                if oldest is None or st.st_mtime < oldest:
                    oldest = st.st_mtime
                if newest is None or st.st_mtime > newest:
                    newest = st.st_mtime

    return {
        "file_count": count,
        "total_bytes": total_bytes,
        "oldest_timestamp": oldest,
        "newest_timestamp": newest,
        "retention_hours": RETENTION_HOURS,
        "throttle_s": THROTTLE_S,
    }
