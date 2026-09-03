"""Session: the pure, transport-agnostic piece of state a future socket
handler will drive with plain method calls -- push a frame, push a weight
reading, read the pending tray, confirm/reject a pending item, read the
results feed. No actual WebSocket bytes or JSON serialization live here
(that's a later stage, per the streaming/ package docstring); this is the
piece that stage's transport layer will wrap, and it's fully testable today
by calling its methods directly with in-memory frames.

Session owns the shared bookkeeping every mode needs:
  - a FrameBuffer (rolling frame+weight history)
  - a BoundaryDetector (Online Mode only -- Training Mode segments
    specimens on explicit human signal, not automatic boundary detection)
  - a pending tray (dict of item_id -> mode-specific pending-item record)
  - a results feed (list of mode-specific resolved-item/summary records)

Which mode-specific controller (modes.online_mode.OnlineModeController or
modes.training_mode.TrainingModeController) actually decides what a
push_frame()/confirm_pending_item()/finish_capture() call *means* is chosen
once at construction and never switches mid-session -- a scanning station
either opens an Online Mode session (fast, non-blocking, many items) or a
Training Mode session (deliberate, one product, thorough capture), never
both at once. Session itself stays mode-agnostic bookkeeping plus dispatch;
see modes/online_mode.py and modes/training_mode.py for the actual
decision logic.
"""
from __future__ import annotations

import time
import uuid
from typing import Any

from modes.online_mode import DEFAULT_WINDOW_LOOKBACK_S, OnlineModeController
from modes.training_mode import TrainingModeController
from settings.store import get_settings
from streaming.boundary import BoundaryDetector
from streaming.buffer import FrameBuffer

VALID_MODES = ("online", "training")
VALID_DIRECTIONS = ("check_in", "check_out")


class Session:
    def __init__(
        self,
        mode: str,
        classifier: Any,
        station_id: str = "default-station",
        direction: str | None = None,
        category_list: list[str] | None = None,
        gemini_fn=None,
        detect_barcodes_fn=None,
        lookup_barcode_fn=None,
        search_text_fn=None,
        buffer_kwargs: dict | None = None,
        boundary_kwargs: dict | None = None,
        window_lookback_s: float = DEFAULT_WINDOW_LOOKBACK_S,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}.")
        if mode == "online" and direction not in VALID_DIRECTIONS:
            raise ValueError(
                f"Online Mode sessions require direction to be one of {VALID_DIRECTIONS}, got {direction!r}."
            )

        self.session_id = uuid.uuid4().hex
        self.mode = mode
        self.station_id = station_id
        self.direction = direction if mode == "online" else None
        self.classifier = classifier
        self.created_at = time.time()

        self.buffer = FrameBuffer(**(buffer_kwargs or {}))
        self.pending_tray: dict[str, Any] = {}
        self.results_feed: list[Any] = []

        if mode == "online":
            # boundary_kwargs, when the caller passes it explicitly (as
            # tests do), always wins -- settings.store.get_settings() is
            # only the fallback for whatever it doesn't specify, so a
            # runtime settings change (via POST /admin/settings) takes
            # effect for every new session that doesn't override a given
            # knob itself.
            resolved_kwargs = get_settings()
            resolved_kwargs.update(boundary_kwargs or {})
            self.boundary: BoundaryDetector | None = BoundaryDetector(**resolved_kwargs)
            self._impl = OnlineModeController(
                classifier,
                category_list=category_list,
                gemini_fn=gemini_fn,
                detect_barcodes_fn=detect_barcodes_fn,
                lookup_barcode_fn=lookup_barcode_fn,
                search_text_fn=search_text_fn,
                window_lookback_s=window_lookback_s,
            )
        else:
            self.boundary = None
            self._impl = TrainingModeController(
                classifier,
                category_list=category_list,
                gemini_fn=gemini_fn,
                detect_barcodes_fn=detect_barcodes_fn,
                lookup_barcode_fn=lookup_barcode_fn,
                search_text_fn=search_text_fn,
            )

    # -- shared surface, both modes -----------------------------------------

    def push_frame(self, frame, weight_g: float | None = None, timestamp: float | None = None):
        """Feed one frame (+ optional weight reading) into the session.
        Never blocks on a human -- an item that can't resolve outright is
        filed into the pending tray, and this call still returns."""
        return self._impl.push_frame(self, frame, weight_g, timestamp)

    def push_weight(self, weight_g: float, timestamp: float | None = None):
        """A weight reading with no accompanying frame (e.g. the scale
        settling between camera frames)."""
        return self._impl.push_weight(self, weight_g, timestamp)

    def get_pending_tray(self) -> list:
        return list(self.pending_tray.values())

    def get_results_feed(self) -> list:
        return list(self.results_feed)

    # -- Online Mode only -----------------------------------------------------

    def confirm_pending_item(
        self, item_id: str, class_name: str | None = None, quantity: int | None = None, accept: bool = True
    ):
        """A human resolves one pending-tray item: confirms/corrects the
        name, optionally overrides the suggested quantity, and either
        accepts it (writes the ledger event) or rejects it (drops it from
        the tray with no ledger write, accept=False)."""
        self._require_mode("online", "confirm_pending_item")
        return self._impl.confirm_pending_item(self, item_id, class_name, quantity, accept)

    def flush(self) -> None:
        """End-of-stream: force out a still-pending boundary event rather
        than losing it. No-op for Training Mode (there's no boundary
        detector to flush -- see modes/training_mode.py's docstring)."""
        if self.mode == "online":
            self._impl.flush(self)

    # -- Training Mode only -----------------------------------------------------

    def resolve_name(self, frames: list, weight_g: float | None = None):
        """Run the shared naming chain synchronously, up front."""
        self._require_mode("training", "resolve_name")
        return self._impl.resolve_name(self, frames, weight_g)

    def confirm_name(self, class_name: str) -> str:
        self._require_mode("training", "confirm_name")
        return self._impl.confirm_name(class_name)

    def next_specimen(self) -> None:
        self._require_mode("training", "next_specimen")
        return self._impl.next_specimen()

    def finish_capture(self, write_checkin: bool = False, quantity: int | None = None) -> dict:
        self._require_mode("training", "finish_capture")
        return self._impl.finish_capture(self, write_checkin, quantity)

    def get_naming_suggestion(self):
        self._require_mode("training", "get_naming_suggestion")
        return self._impl.naming_result

    # -- internal -----------------------------------------------------------

    def _require_mode(self, expected: str, method_name: str) -> None:
        if self.mode != expected:
            raise RuntimeError(
                f"{method_name}() is only valid for {expected!r} mode sessions (this session is {self.mode!r})."
            )
