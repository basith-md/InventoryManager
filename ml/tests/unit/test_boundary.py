from __future__ import annotations

import numpy as np
import pytest

from streaming.boundary import BoundaryDetector, BoundaryEvent, SettleDetector
from streaming.buffer import FrameBuffer


# -- SettleDetector -----------------------------------------------------------

def test_settle_detector_detects_genuine_settle():
    sd = SettleDetector(window=5, tolerance_g=2.0)
    settled = False
    for w in [100.0, 101.0, 99.5, 100.5, 100.0]:
        settled = sd.push(w)
    assert settled is True
    assert sd.settled_value == pytest.approx(100.2, rel=0.01)


def test_settle_detector_rejects_noisy_non_settled_readings():
    sd = SettleDetector(window=5, tolerance_g=2.0)
    noisy = [0.0, 15.0, 3.0, 20.0, 5.0, 25.0, 1.0, 30.0]
    settled_flags = [sd.push(w) for w in noisy]
    assert not any(settled_flags)
    assert sd.settled_value is None


def test_settle_detector_needs_a_full_window_first():
    sd = SettleDetector(window=5, tolerance_g=2.0)
    assert sd.push(100.0) is False
    assert sd.push(100.0) is False
    assert sd.push(100.0) is False
    assert sd.push(100.0) is False  # only 4 readings so far


# -- BoundaryDetector: weight-only -------------------------------------------

def test_weight_only_trigger():
    det = BoundaryDetector(settle_window=3, settle_tolerance_g=2.0, weight_min_change_g=10.0, coalesce_window_s=1.0)

    # settle at a baseline first, then discard that event -- we only care
    # about the *transition* to a new stable value below.
    for i, w in enumerate([0.0, 1.0, 0.5]):
        det.observe(frame=None, weight_g=w, timestamp=i * 0.1)
    det.flush()

    events = []
    ts = 5.0
    for w in [200.0, 201.0, 199.0]:
        ev = det.observe(frame=None, weight_g=w, timestamp=ts)
        if ev is not None:
            events.append(ev)
        ts += 0.1

    assert events == []  # not flushed yet -- coalescing window still open

    # advance past the coalescing window with no further triggers
    ev = det.observe(frame=None, weight_g=199.0, timestamp=ts + 2.0)
    if ev is not None:
        events.append(ev)

    assert len(events) == 1
    assert events[0].triggers == ["weight"]
    assert events[0].weight_g == pytest.approx(200.0, abs=1.0)


def test_settled_weight_below_min_change_does_not_retrigger():
    det = BoundaryDetector(settle_window=3, settle_tolerance_g=2.0, weight_min_change_g=10.0, coalesce_window_s=1.0)
    ts = 0.0
    for w in [100.0, 101.0, 99.5]:
        det.observe(frame=None, weight_g=w, timestamp=ts)
        ts += 0.1
    first = det.flush()
    assert first is not None and first.triggers == ["weight"]

    # small jitter within min_change_g of the announced value -- should not
    # produce a second boundary
    for w in [102.0, 101.5, 100.5]:
        ev = det.observe(frame=None, weight_g=w, timestamp=ts)
        ts += 0.1
        assert ev is None
    assert det.flush() is None


# -- BoundaryDetector: visual-only -------------------------------------------

def _gray(value):
    return np.full((64, 64, 3), value, dtype=np.uint8)


def test_visual_only_trigger():
    frame_a = _gray(50)
    frame_b = _gray(220)
    det = BoundaryDetector(detect_barcodes_fn=lambda f: [], visual_diff_threshold=18.0, coalesce_window_s=1.0)

    det.observe(frame=frame_a, weight_g=None, timestamp=0.0)
    ev = det.observe(frame=frame_b, weight_g=None, timestamp=0.1)
    assert ev is None  # coalescing window still open

    ev2 = det.observe(frame=frame_b, weight_g=None, timestamp=2.0)
    assert ev2 is not None
    assert ev2.triggers == ["visual"]


def test_visual_trigger_ignores_small_frame_changes():
    frame_a = _gray(120)
    frame_b = _gray(122)  # well under the diff threshold
    det = BoundaryDetector(detect_barcodes_fn=lambda f: [], visual_diff_threshold=18.0, coalesce_window_s=1.0)

    det.observe(frame=frame_a, weight_g=None, timestamp=0.0)
    ev = det.observe(frame=frame_b, weight_g=None, timestamp=0.1)
    assert ev is None
    ev2 = det.observe(frame=frame_b, weight_g=None, timestamp=2.0)
    assert ev2 is None


# -- BoundaryDetector: barcode --------------------------------------------

def test_barcode_only_trigger():
    barcode = {"type": "EAN13", "data": "0123456789012"}
    seen = {"first": True}

    def fake_detect(frame):
        if seen["first"]:
            seen["first"] = False
            return []
        return [barcode]

    frame = _gray(100)
    det = BoundaryDetector(detect_barcodes_fn=fake_detect)
    det.observe(frame=frame, weight_g=None, timestamp=0.0)  # no barcode yet
    ev = det.observe(frame=frame, weight_g=None, timestamp=0.1)  # barcode appears
    assert ev is None  # still inside coalescing window

    flushed = det.flush()
    assert flushed is not None
    assert flushed.triggers == ["barcode"]
    assert flushed.barcode == barcode


def test_same_barcode_seen_again_does_not_retrigger():
    barcode = {"type": "EAN13", "data": "0123456789012"}
    frame = _gray(100)
    det = BoundaryDetector(detect_barcodes_fn=lambda f: [barcode])

    det.observe(frame=frame, weight_g=None, timestamp=0.0)
    det.flush()  # discard the initial "new barcode" event

    ev = det.observe(frame=frame, weight_g=None, timestamp=1.0)
    assert ev is None
    assert det.flush() is None


# -- BoundaryDetector: barcode grace period after a prior event ---------------
# Regression coverage for a real duplicate-item bug: an item placed with its
# barcode not yet readable (angle/focus) settled its own boundary event via
# weight/vision first; the barcode then became readable a moment later and,
# unguarded, opened a SECOND boundary event for the very same still-present
# item -- one physical scan producing two ledger-bound resolutions (one via
# Gemini/vision, one via barcode), doubling the recorded quantity.

def test_late_solo_barcode_after_recent_event_is_suppressed():
    frame = _gray(100)
    seen = {"first": True}

    def fake_detect(f):
        if seen["first"]:
            return []  # barcode not readable yet during the first event's window
        return [{"type": "EAN13", "data": "0123456789012"}]

    det = BoundaryDetector(
        settle_window=3, settle_tolerance_g=2.0, weight_min_change_g=10.0,
        visual_diff_threshold=18.0, coalesce_window_s=1.0, detect_barcodes_fn=fake_detect,
    )

    # First event: weight settles on the item, no barcode visible yet.
    ts = 0.0
    for w in [200.0, 201.0, 199.0]:
        det.observe(frame=frame, weight_g=w, timestamp=ts)
        ts += 0.1
    first = det.observe(frame=frame, weight_g=199.0, timestamp=ts + 2.0)
    assert first is not None and first.triggers == ["weight"]

    seen["first"] = False  # barcode becomes readable shortly after
    # Same weight (no settle re-trigger), same static frame (no visual
    # diff) -- just the barcode catching up, well within the grace window.
    ev = det.observe(frame=frame, weight_g=199.0, timestamp=ts + 2.5)
    assert ev is None
    assert det.flush() is None  # nothing pending -- correctly suppressed, not just delayed


def test_barcode_after_grace_window_elapses_still_fires():
    frame = _gray(100)
    seen = {"first": True}

    def fake_detect(f):
        if seen["first"]:
            return []
        return [{"type": "EAN13", "data": "0123456789012"}]

    det = BoundaryDetector(
        settle_window=3, settle_tolerance_g=2.0, weight_min_change_g=10.0,
        visual_diff_threshold=18.0, coalesce_window_s=1.0, barcode_grace_s=4.0,
        detect_barcodes_fn=fake_detect,
    )

    ts = 0.0
    for w in [200.0, 201.0, 199.0]:
        det.observe(frame=frame, weight_g=w, timestamp=ts)
        ts += 0.1
    first = det.observe(frame=frame, weight_g=199.0, timestamp=ts + 2.0)
    assert first is not None

    seen["first"] = False
    # Well past the grace window -- a genuinely new item is plausible here,
    # so the barcode is trusted again.
    ev = det.observe(frame=frame, weight_g=199.0, timestamp=ts + 10.0)
    assert ev is None  # still inside its own coalescing window
    flushed = det.flush()
    assert flushed is not None
    assert flushed.triggers == ["barcode"]


def test_barcode_with_concurrent_visual_change_is_not_suppressed():
    """A barcode arriving alongside a real visual change (a plausible new
    placement, not just the same item's label catching up) must still fire,
    even inside the grace window."""
    frame_a = _gray(50)
    frame_b = _gray(220)
    seen = {"first": True}

    def fake_detect(f):
        if seen["first"]:
            return []
        return [{"type": "EAN13", "data": "0123456789012"}]

    det = BoundaryDetector(
        settle_window=3, settle_tolerance_g=2.0, weight_min_change_g=10.0,
        visual_diff_threshold=18.0, coalesce_window_s=1.0, detect_barcodes_fn=fake_detect,
    )

    ts = 0.0
    for w in [200.0, 201.0, 199.0]:
        det.observe(frame=frame_a, weight_g=w, timestamp=ts)
        ts += 0.1
    first = det.observe(frame=frame_a, weight_g=199.0, timestamp=ts + 2.0)
    assert first is not None

    seen["first"] = False
    ev = det.observe(frame=frame_b, weight_g=199.0, timestamp=ts + 2.5)
    assert ev is None  # inside its own coalescing window
    flushed = det.flush()
    assert flushed is not None
    assert set(flushed.triggers) == {"visual", "barcode"}


# -- BoundaryDetector: coalescing --------------------------------------------

def test_both_triggers_close_together_coalesce_into_one_event():
    frame_a = _gray(50)
    frame_b = _gray(220)
    det = BoundaryDetector(
        settle_window=3,
        settle_tolerance_g=2.0,
        weight_min_change_g=10.0,
        visual_diff_threshold=18.0,
        coalesce_window_s=1.0,
        detect_barcodes_fn=lambda f: [],
    )

    # settle at a baseline, discard
    for i, w in enumerate([0.0, 1.0, 0.5]):
        det.observe(frame=frame_a, weight_g=w, timestamp=i * 0.1)
    det.flush()

    # weight settles at a new value -- fires a "weight" trigger
    ts = 5.0
    for w in [200.0, 201.0, 199.0]:
        ev = det.observe(frame=frame_a, weight_g=w, timestamp=ts)
        ts += 0.1
    assert ev is None

    # a visual change lands well within the coalescing window of that trigger
    ev = det.observe(frame=frame_b, weight_g=199.0, timestamp=5.5)
    assert ev is None

    # advance past the window with no further triggers
    final = det.observe(frame=frame_b, weight_g=199.0, timestamp=7.0)
    assert final is not None
    assert set(final.triggers) == {"weight", "visual"}
    assert len(final.triggers) == 2  # exactly one event, not two


def test_triggers_far_apart_produce_two_separate_events():
    frame_a = _gray(50)
    frame_b = _gray(220)
    det = BoundaryDetector(
        settle_window=3,
        settle_tolerance_g=2.0,
        weight_min_change_g=10.0,
        visual_diff_threshold=18.0,
        coalesce_window_s=1.0,
        detect_barcodes_fn=lambda f: [],
    )

    for i, w in enumerate([0.0, 1.0, 0.5]):
        det.observe(frame=frame_a, weight_g=w, timestamp=i * 0.1)
    det.flush()

    ts = 5.0
    for w in [200.0, 201.0, 199.0]:
        det.observe(frame=frame_a, weight_g=w, timestamp=ts)
        ts += 0.1
    first = det.observe(frame=frame_a, weight_g=199.0, timestamp=ts + 2.0)
    assert first is not None
    assert first.triggers == ["weight"]

    # a visual change long after the first event's window has closed
    det.observe(frame=frame_b, weight_g=199.0, timestamp=ts + 2.1)
    second = det.observe(frame=frame_b, weight_g=199.0, timestamp=ts + 4.0)
    assert second is not None
    assert second.triggers == ["visual"]


# -- window_for() / FrameBuffer integration ----------------------------------

def test_window_for_anchors_on_event_timestamp_not_buffer_latest(fake_frame):
    buf = FrameBuffer(maxlen=100)
    for t in [0.0, 1.0, 2.0, 3.0, 4.0]:
        buf.push(fake_frame, timestamp=t)

    det = BoundaryDetector(detect_barcodes_fn=lambda f: [])
    event = BoundaryEvent(timestamp=2.0, triggers=["weight"])

    window = det.window_for(event, buf, lookback_s=1.5)
    assert [e.timestamp for e in window] == [1.0, 2.0]
