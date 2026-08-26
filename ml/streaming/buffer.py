"""Rolling frame+weight buffer for the continuous camera stream.

Online Mode needs to look "a few seconds into the past" once a boundary
trigger fires (see boundary.py) -- a weight settling lags behind the item
actually appearing in frame, so by the time we *know* an item was placed,
the frames that show it clearly are already a couple of seconds old. This
buffer keeps a short rolling window of (timestamp, frame, weight) so that
past window is still available when the trigger fires, without holding
an unbounded amount of video in memory.

Bounding strategy: this is capped by **frame count** (`maxlen`), not
wall-clock time, as the primary bound -- it's a hard, trivial-to-reason-about
memory ceiling (`maxlen` frames of whatever resolution, always) that doesn't
depend on knowing the camera's frame rate up front. An optional time-based
eviction (`max_age_s`) can be layered on top for callers that *do* know their
target frame rate and want "keep the last N seconds" semantics -- when both
are set, whichever is more restrictive at any given moment wins.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any

DEFAULT_MAXLEN = 150  # e.g. ~5s of buffer at 30fps, ~15s at 10fps


@dataclass
class BufferEntry:
    timestamp: float
    frame: Any
    weight_g: float | None = None


class FrameBuffer:
    """A bounded ring buffer of (timestamp, frame, weight_g) entries."""

    def __init__(self, maxlen: int = DEFAULT_MAXLEN, max_age_s: float | None = None):
        if maxlen is not None and maxlen <= 0:
            raise ValueError("maxlen must be positive")
        self.maxlen = maxlen
        self.max_age_s = max_age_s
        self._entries: deque[BufferEntry] = deque(maxlen=maxlen)

    def push(self, frame: Any, weight_g: float | None = None, timestamp: float | None = None) -> BufferEntry:
        """Append one entry. Oldest entries beyond `maxlen` are dropped
        automatically by the underlying deque; entries older than
        `max_age_s` (if set) are dropped explicitly on every push."""
        ts = timestamp if timestamp is not None else time.time()
        entry = BufferEntry(timestamp=ts, frame=frame, weight_g=weight_g)
        self._entries.append(entry)
        self._evict_stale(ts)
        return entry

    def _evict_stale(self, now: float) -> None:
        if self.max_age_s is None:
            return
        while self._entries and (now - self._entries[0].timestamp) > self.max_age_s:
            self._entries.popleft()

    def latest(self) -> BufferEntry | None:
        """Most recently pushed entry, or None if the buffer is empty."""
        return self._entries[-1] if self._entries else None

    def backtrack(self, seconds: float, end_time: float | None = None) -> list[BufferEntry]:
        """Entries from `end_time - seconds` to `end_time`, inclusive.

        `end_time` defaults to the timestamp of the most recent entry (i.e.
        "the last `seconds` seconds of buffered history"). Callers that want
        the window anchored to a specific *event* time instead (e.g.
        boundary.BoundaryEvent.timestamp, which can be earlier than "now" by
        the time it's handled) can pass that timestamp explicitly -- see
        boundary.BoundaryDetector.window_for().

        If the buffer doesn't go back that far, returns whatever's available
        (i.e. the oldest entries), never raises.
        """
        if not self._entries:
            return []
        anchor = end_time if end_time is not None else self._entries[-1].timestamp
        cutoff = anchor - seconds
        return [e for e in self._entries if cutoff <= e.timestamp <= anchor]

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    def clear(self) -> None:
        self._entries.clear()
