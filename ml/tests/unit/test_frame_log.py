"""Unit tests for core.frame_log: throttling, retention pruning, and stats.

Isolation note: frame_log.FRAME_LOG_DIR is derived from core.paths.ML_ROOT
at import time, same hazard as every other ML_ROOT-derived module in this
suite -- _fresh_frame_log() reloads core.paths then core.frame_log, in that
order, after scratch_ml_root has set SCANNER_ML_ROOT, so this test's writes
land in its own scratch dir rather than a stale cached one."""
from __future__ import annotations

import importlib
import os
import time

import numpy as np
import pytest


def _fresh_frame_log():
    import core.paths as paths_mod

    importlib.reload(paths_mod)
    import core.frame_log as fl_mod

    importlib.reload(fl_mod)
    # Reloading resets the module-level throttle/prune state too -- exactly
    # what each test wants, not a side effect to work around.
    return fl_mod


@pytest.fixture
def frame():
    return np.full((64, 64, 3), 100, dtype=np.uint8)


def test_first_frame_for_a_session_is_logged(scratch_ml_root, frame):
    fl = _fresh_frame_log()

    wrote = fl.log_frame(frame, station_id="station-a", session_id="sess1", mode="online")

    assert wrote is True
    stats = fl.get_stats()
    assert stats["file_count"] == 1


def test_second_frame_within_throttle_window_is_skipped(scratch_ml_root, frame):
    fl = _fresh_frame_log()
    now = time.time()

    first = fl.log_frame(frame, station_id="station-a", session_id="sess1", mode="online", timestamp=now)
    second = fl.log_frame(frame, station_id="station-a", session_id="sess1", mode="online", timestamp=now + 0.3)

    assert first is True
    assert second is False
    assert fl.get_stats()["file_count"] == 1


def test_frame_logged_again_after_throttle_window_passes(scratch_ml_root, frame):
    fl = _fresh_frame_log()
    now = time.time()

    fl.log_frame(frame, station_id="station-a", session_id="sess1", mode="online", timestamp=now)
    wrote_later = fl.log_frame(frame, station_id="station-a", session_id="sess1", mode="online", timestamp=now + fl.THROTTLE_S + 0.1)

    assert wrote_later is True
    assert fl.get_stats()["file_count"] == 2


def test_different_sessions_each_get_their_own_throttle(scratch_ml_root, frame):
    fl = _fresh_frame_log()
    now = time.time()

    a = fl.log_frame(frame, station_id="station-a", session_id="sess1", mode="online", timestamp=now)
    b = fl.log_frame(frame, station_id="station-a", session_id="sess2", mode="online", timestamp=now)

    assert a is True
    assert b is True
    assert fl.get_stats()["file_count"] == 2


def test_log_frame_never_raises_on_bad_input(scratch_ml_root):
    fl = _fresh_frame_log()

    # None isn't a valid frame for cv2.imwrite -- this should degrade to
    # "didn't write", never propagate an exception into the WS handler.
    wrote = fl.log_frame(None, station_id="station-a", session_id="sess1", mode="online")

    assert wrote is False


def test_prune_removes_day_folders_older_than_retention(scratch_ml_root, frame):
    fl = _fresh_frame_log()
    now = time.time()

    old_day = time.strftime("%Y-%m-%d", time.localtime(now - 10 * 86400))
    recent_day = time.strftime("%Y-%m-%d", time.localtime(now))

    old_dir = os.path.join(fl.FRAME_LOG_DIR, "station-a", old_day)
    recent_dir = os.path.join(fl.FRAME_LOG_DIR, "station-a", recent_day)
    os.makedirs(old_dir, exist_ok=True)
    os.makedirs(recent_dir, exist_ok=True)
    with open(os.path.join(old_dir, "frame.jpg"), "wb") as f:
        f.write(b"fake")
    with open(os.path.join(recent_dir, "frame.jpg"), "wb") as f:
        f.write(b"fake")

    removed = fl.prune_frame_log(retention_hours=72, now=now)

    assert removed == 1
    assert not os.path.isdir(old_dir)
    assert os.path.isdir(recent_dir)


def test_prune_removes_empty_station_dir(scratch_ml_root):
    fl = _fresh_frame_log()
    now = time.time()

    old_day = time.strftime("%Y-%m-%d", time.localtime(now - 10 * 86400))
    old_dir = os.path.join(fl.FRAME_LOG_DIR, "station-a", old_day)
    os.makedirs(old_dir, exist_ok=True)
    with open(os.path.join(old_dir, "frame.jpg"), "wb") as f:
        f.write(b"fake")

    fl.prune_frame_log(retention_hours=72, now=now)

    assert not os.path.isdir(os.path.join(fl.FRAME_LOG_DIR, "station-a"))


def test_get_stats_on_empty_log(scratch_ml_root):
    fl = _fresh_frame_log()

    stats = fl.get_stats()

    assert stats["file_count"] == 0
    assert stats["total_bytes"] == 0
    assert stats["oldest_timestamp"] is None
    assert stats["newest_timestamp"] is None
    assert stats["retention_hours"] == fl.RETENTION_HOURS


def test_station_id_is_sanitized_for_filesystem_safety(scratch_ml_root, frame):
    fl = _fresh_frame_log()

    fl.log_frame(frame, station_id="weird/station:name", session_id="sess1", mode="online")

    # Didn't escape FRAME_LOG_DIR or throw on path-hostile characters.
    entries = os.listdir(fl.FRAME_LOG_DIR)
    assert len(entries) == 1
    assert "/" not in entries[0] and ":" not in entries[0]
