"""The one record type in the ledger: a single check-in or check-out scan.

Deliberately flat and append-only -- see inventory/store.py for why. Every
field here maps 1:1 to a column in the inventory_events table."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

EventType = Literal["check_in", "check_out"]

CHECK_IN: EventType = "check_in"
CHECK_OUT: EventType = "check_out"


@dataclass
class InventoryEvent:
    """One scan's worth of ledger entry.

    id: None until the row has been written (append_event fills it in from
        SQLite's autoincrement rowid and returns it).
    timestamp: unix epoch seconds. Caller may supply one (e.g. to backfill);
        store.append_event() fills in time.time() if left as None.
    station_id: which PC/session sent this -- lets two scanning stations
        write to the same ledger without stepping on each other, and lets an
        audit view filter "what did station B do today".
    source: identification-source concept from the rest of this project --
        e.g. "barcode_match", "vision_match", "gemini_confirmed", "manual".
    """

    station_id: str
    class_name: str
    event_type: EventType
    quantity: int
    barcode: str | None = None
    weight_g: float | None = None
    source: str | None = None
    confidence: float | None = None
    timestamp: float | None = None
    id: int | None = None
