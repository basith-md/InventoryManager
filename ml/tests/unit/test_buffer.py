from __future__ import annotations

from streaming.buffer import FrameBuffer


def test_push_and_latest(fake_frame):
    buf = FrameBuffer(maxlen=10)
    buf.push(fake_frame, weight_g=100.0, timestamp=1.0)
    buf.push(fake_frame, weight_g=105.0, timestamp=2.0)

    latest = buf.latest()
    assert latest.timestamp == 2.0
    assert latest.weight_g == 105.0
    assert len(buf) == 2


def test_latest_on_empty_buffer_is_none():
    buf = FrameBuffer(maxlen=5)
    assert buf.latest() is None


def test_push_defaults_timestamp_to_now(fake_frame):
    buf = FrameBuffer(maxlen=5)
    import time

    before = time.time()
    buf.push(fake_frame)
    after = time.time()
    assert before <= buf.latest().timestamp <= after


def test_maxlen_caps_frame_count(fake_frame):
    buf = FrameBuffer(maxlen=3)
    for i in range(10):
        buf.push(fake_frame, timestamp=float(i))
    assert len(buf) == 3
    # only the last 3 pushes should survive
    timestamps = [e.timestamp for e in buf]
    assert timestamps == [7.0, 8.0, 9.0]


def test_max_age_evicts_stale_entries(fake_frame):
    buf = FrameBuffer(maxlen=100, max_age_s=5.0)
    buf.push(fake_frame, timestamp=0.0)
    buf.push(fake_frame, timestamp=1.0)
    buf.push(fake_frame, timestamp=10.0)  # more than 5s after the first two

    # entries older than (10 - 5) = 5.0 should have been evicted
    timestamps = [e.timestamp for e in buf]
    assert timestamps == [10.0]


def test_backtrack_returns_window_ending_at_latest_by_default(fake_frame):
    buf = FrameBuffer(maxlen=100)
    for t in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
        buf.push(fake_frame, timestamp=t)

    window = buf.backtrack(2.0)
    assert [e.timestamp for e in window] == [3.0, 4.0, 5.0]


def test_backtrack_with_explicit_end_time(fake_frame):
    buf = FrameBuffer(maxlen=100)
    for t in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
        buf.push(fake_frame, timestamp=t)

    # anchor at an earlier "event" time, not the buffer's latest push
    window = buf.backtrack(1.5, end_time=2.0)
    assert [e.timestamp for e in window] == [1.0, 2.0]


def test_backtrack_beyond_buffer_history_returns_oldest_available(fake_frame):
    buf = FrameBuffer(maxlen=100)
    for t in [3.0, 4.0, 5.0]:
        buf.push(fake_frame, timestamp=t)

    window = buf.backtrack(100.0)
    assert [e.timestamp for e in window] == [3.0, 4.0, 5.0]


def test_backtrack_on_empty_buffer_returns_empty_list():
    buf = FrameBuffer(maxlen=5)
    assert buf.backtrack(5.0) == []


def test_clear_empties_the_buffer(fake_frame):
    buf = FrameBuffer(maxlen=5)
    buf.push(fake_frame)
    buf.push(fake_frame)
    buf.clear()
    assert len(buf) == 0
    assert buf.latest() is None


def test_entries_carry_the_frame_and_weight(fake_frame):
    buf = FrameBuffer(maxlen=5)
    buf.push(fake_frame, weight_g=42.0, timestamp=1.0)
    entry = buf.latest()
    assert entry.frame is fake_frame
    assert entry.weight_g == 42.0


def test_weight_defaults_to_none(fake_frame):
    buf = FrameBuffer(maxlen=5)
    buf.push(fake_frame, timestamp=1.0)
    assert buf.latest().weight_g is None


def test_invalid_maxlen_raises():
    import pytest

    with pytest.raises(ValueError):
        FrameBuffer(maxlen=0)
