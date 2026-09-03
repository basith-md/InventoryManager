"""Dual-trigger item-boundary detection for the continuous camera stream.

A continuous stream needs to be segmented into "this is one physical item"
windows. Two independent signals can mark a boundary:

  - Weight trigger: the scale reading *settles* at a new stable value (an
    item was placed, or removed and the reading dropped back toward
    baseline). "Settled" = several consecutive readings landing within a
    small tolerance of their own mean, after having been anything else.
  - Visual/barcode trigger: a newly decoded barcode different from the
    currently-open item's, OR a cheap frame-difference heuristic (mean
    absolute pixel difference between consecutive frames) crossing a
    threshold -- the view visibly changed/emptied. Barcode *decoding* itself
    is core.barcode_lookup.detect_barcodes; this module calls it, it does
    not reimplement it.

Coalescing: if both triggers fire within a short window of each other for
what's clearly the same physical placement, that's ONE BoundaryEvent, not
two. Because of that, BoundaryDetector.observe() only *returns* an event
once the coalescing window has safely closed (either because a later
observe() call lands past the window, or the caller explicitly flush()es at
the end of a stream) -- this trades a small, fixed latency for not
double-firing on the same placement.

Buffer integration: BoundaryEvent carries the timestamp the boundary was
anchored at, so a caller can do `buffer.backtrack(seconds, end_time=event.timestamp)`
itself. BoundaryDetector.window_for() is a thin convenience wrapper around
exactly that, for callers that don't want to know FrameBuffer's API.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from core import barcode_lookup as bl

# -- weight settle-detector defaults -----------------------------------------
SETTLE_WINDOW = 5             # consecutive readings considered for settling
SETTLE_TOLERANCE_G = 3.0      # readings within +/- this of their own mean count as settled
WEIGHT_MIN_CHANGE_G = 10.0    # a new settle must differ from the last announced one by
                               # at least this much to count as a boundary (ignores re-settling
                               # at essentially the same value)

# -- visual trigger defaults --------------------------------------------------
VISUAL_DIFF_THRESHOLD = 18.0   # mean abs pixel diff (0-255 scale) between consecutive frames

# -- coalescing ---------------------------------------------------------------
COALESCE_WINDOW_S = 1.0

# How long after a boundary event closes a *lone* barcode decode (no
# accompanying weight settle or visual change in that same tick) is still
# treated as "the same item that was already announced, its barcode just
# took a moment longer to become readable" rather than a new placement --
# see BoundaryDetector._merge_trigger's caller in observe() for why this
# exists. Deliberately longer than COALESCE_WINDOW_S: coalescing merges
# triggers that land in the same instant, this bridges the much longer,
# ordinary delay of a person turning an item over to find its barcode
# *after* the camera/scale already settled on it.
BARCODE_GRACE_S = 4.0


class SettleDetector:
    """Detects when a stream of weight readings has settled to a new stable
    value: the last `window` readings are all within +/- `tolerance_g` of
    their own mean. Deliberately simple (no debouncing/hysteresis beyond the
    window itself) -- noisy-but-moving readings never satisfy this, so a
    scale that's still trending up/down does not falsely read as settled.
    """

    def __init__(self, window: int = SETTLE_WINDOW, tolerance_g: float = SETTLE_TOLERANCE_G):
        if window < 2:
            raise ValueError("window must be >= 2")
        self.window = window
        self.tolerance_g = tolerance_g
        self._readings: deque[float] = deque(maxlen=window)

    def push(self, weight_g: float) -> bool:
        """Add a reading. Returns True iff the window is full and settled."""
        self._readings.append(weight_g)
        return self.is_settled()

    def is_settled(self) -> bool:
        if len(self._readings) < self.window:
            return False
        mean = sum(self._readings) / len(self._readings)
        return all(abs(r - mean) <= self.tolerance_g for r in self._readings)

    @property
    def settled_value(self) -> float | None:
        if not self.is_settled():
            return None
        return sum(self._readings) / len(self._readings)

    def reset(self) -> None:
        self._readings.clear()


def _mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Cheap frame-difference heuristic: mean absolute pixel difference.
    A shape change (camera reframed/resized) is treated as maximal
    difference rather than raising or silently comparing incompatible
    arrays."""
    if a is None or b is None:
        return 0.0
    if getattr(a, "shape", None) != getattr(b, "shape", None):
        return 255.0
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


@dataclass
class BoundaryEvent:
    timestamp: float
    triggers: list[str] = field(default_factory=list)  # subset of {"weight", "visual", "barcode"}
    weight_g: float | None = None
    barcode: dict | None = None

    def __contains__(self, trigger: str) -> bool:
        return trigger in self.triggers


class BoundaryDetector:
    """Feed frames/weight readings incrementally via observe(); get back
    None (no boundary yet) or a BoundaryEvent when one settles out."""

    def __init__(
        self,
        settle_window: int = SETTLE_WINDOW,
        settle_tolerance_g: float = SETTLE_TOLERANCE_G,
        weight_min_change_g: float = WEIGHT_MIN_CHANGE_G,
        visual_diff_threshold: float = VISUAL_DIFF_THRESHOLD,
        coalesce_window_s: float = COALESCE_WINDOW_S,
        barcode_grace_s: float = BARCODE_GRACE_S,
        detect_barcodes_fn: Callable[[Any], list[dict]] | None = None,
    ):
        self._settle = SettleDetector(settle_window, settle_tolerance_g)
        self.weight_min_change_g = weight_min_change_g
        self.visual_diff_threshold = visual_diff_threshold
        self.coalesce_window_s = coalesce_window_s
        self.barcode_grace_s = barcode_grace_s
        self._detect_barcodes = detect_barcodes_fn or bl.detect_barcodes

        self._last_announced_weight: float | None = None
        self._prev_frame: Any = None
        self._current_barcode: str | None = None
        self._pending: BoundaryEvent | None = None
        # Timestamp of the last BoundaryEvent actually returned to the
        # caller -- see the grace-period check in observe() below.
        self._last_event_ts: float | None = None

    # -- individual trigger checks -------------------------------------------

    def _check_weight(self, weight_g: float | None) -> bool:
        if weight_g is None:
            return False
        settled = self._settle.push(weight_g)
        if not settled:
            return False
        sv = self._settle.settled_value
        if self._last_announced_weight is not None and abs(sv - self._last_announced_weight) < self.weight_min_change_g:
            return False
        self._last_announced_weight = sv
        return True

    def _check_visual(self, frame: Any) -> bool:
        if frame is None:
            return False
        fired = self._prev_frame is not None and _mean_abs_diff(self._prev_frame, frame) >= self.visual_diff_threshold
        self._prev_frame = frame
        return fired

    def _check_barcode(self, frame: Any) -> dict | None:
        if frame is None:
            return None
        codes = self._detect_barcodes(frame)
        if not codes:
            return None
        hit = codes[0]
        if hit["data"] == self._current_barcode:
            return None
        self._current_barcode = hit["data"]
        return hit

    # -- main entry point -----------------------------------------------------

    def observe(self, frame: Any = None, weight_g: float | None = None, timestamp: float | None = None) -> BoundaryEvent | None:
        """Feed one (frame, weight) sample. Returns a BoundaryEvent once a
        prior trigger's coalescing window has safely closed, else None."""
        ts = timestamp if timestamp is not None else time.time()

        weight_fired = self._check_weight(weight_g)
        visual_fired = self._check_visual(frame)
        barcode_hit = self._check_barcode(frame)

        # A barcode decode that arrives ALONE (no weight settle, no visual
        # change, in this same tick) after a previous boundary event has
        # already closed is almost always the SAME still-present item whose
        # barcode simply took longer to become readable (camera focus, the
        # item needing to be turned to find its label) than the short
        # coalescing window above allows for -- not a new placement. Left
        # unguarded, this opened a second BoundaryEvent for one physical
        # scan: the first (barcode not yet readable) resolving via
        # vision/OCR/Gemini into the pending tray, the second (barcode now
        # readable) auto-resolving via barcode -- two ledger-bound entries,
        # and double the quantity, for a single item. A concurrent weight
        # or visual trigger is NOT suppressed here -- either is real
        # evidence something in the scene actually changed (a new item
        # arriving almost always moves the scale or the frame), so a
        # genuinely new placement whose barcode happens to be readable
        # immediately still fires normally.
        if (
            barcode_hit is not None
            and not weight_fired
            and not visual_fired
            and self._pending is None
            and self._last_event_ts is not None
            and (ts - self._last_event_ts) < self.barcode_grace_s
        ):
            barcode_hit = None

        if weight_fired or visual_fired or barcode_hit is not None:
            self._merge_trigger(ts, weight_fired, visual_fired, barcode_hit)

        event = self._maybe_flush(ts)
        if event is not None:
            self._last_event_ts = ts
        return event

    def _merge_trigger(self, ts: float, weight_fired: bool, visual_fired: bool, barcode_hit: dict | None) -> None:
        if self._pending is not None and (ts - self._pending.timestamp) <= self.coalesce_window_s:
            ev = self._pending
        else:
            # Any previous pending event is stale (past its coalescing
            # window) -- it should already have been returned by
            # _maybe_flush before we get here, but guard anyway rather than
            # silently dropping it.
            ev = self._pending = BoundaryEvent(timestamp=ts)

        if weight_fired and "weight" not in ev.triggers:
            ev.triggers.append("weight")
            ev.weight_g = self._last_announced_weight
        if visual_fired and "visual" not in ev.triggers:
            ev.triggers.append("visual")
        if barcode_hit is not None and "barcode" not in ev.triggers:
            ev.triggers.append("barcode")
            ev.barcode = barcode_hit

    def _maybe_flush(self, ts: float) -> BoundaryEvent | None:
        if self._pending is not None and (ts - self._pending.timestamp) > self.coalesce_window_s:
            event = self._pending
            self._pending = None
            return event
        return None

    def flush(self, timestamp: float | None = None) -> BoundaryEvent | None:
        """Force out a still-pending event (e.g. at the end of a stream,
        where no further observe() call will arrive to close its coalescing
        window naturally). Returns None if nothing is pending."""
        if self._pending is None:
            return None
        event = self._pending
        self._pending = None
        self._last_event_ts = event.timestamp if timestamp is None else timestamp
        return event

    def window_for(self, event: BoundaryEvent, buffer, lookback_s: float = 3.0):
        """Convenience: the frames belonging to `event` from `buffer`,
        anchored at the event's own timestamp (not the buffer's latest
        push) -- weight-settle lags behind the item visually appearing, so
        anchoring "now" would miss the frames that actually show it."""
        return buffer.backtrack(lookback_s, end_time=event.timestamp)
