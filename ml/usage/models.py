"""The one record type in the API usage ledger: one external HTTP/SDK call,
whichever of Open Food Facts / Open Products Facts / USDA FDC / Gemini made
it.

Deliberately flat and append-only, matching inventory/models.py's
InventoryEvent -- see usage/store.py for why. Every field here maps 1:1 to a
column in the api_calls table.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Outcome = Literal["hit", "miss", "error", "not_configured"]

HIT: Outcome = "hit"
MISS: Outcome = "miss"
ERROR: Outcome = "error"
NOT_CONFIGURED: Outcome = "not_configured"


@dataclass
class ApiCallRecord:
    """One external API call's worth of usage-ledger entry.

    source: which external service, e.g. "openfoodfacts", "openproductsfacts",
        "usda_fdc", "gemini".
    operation: what this project was trying to do, e.g. "barcode_lookup",
        "identify_item".
    query: a short, non-sensitive descriptor of what was asked for -- a
        barcode digit string, a model name -- never full image/frame bytes or
        anything else that could bloat the ledger or leak sensitive data.
    outcome: "hit" (got a usable result), "miss" (asked, got nothing useful --
        still consumes rate-limit quota), "error" (the call itself broke:
        network/HTTP/parse failure), or "not_configured" (skipped entirely,
        e.g. no API key set -- does NOT consume quota, which is why it's
        tracked separately from "miss").
    http_status: nullable -- not every failure mode has one (e.g. a timeout,
        or a "not_configured" skip that never made a request).
    latency_ms: nullable, same reasoning -- None for calls that were never
        actually made (not_configured).
    error_message: nullable, populated for outcome="error".
    id: None until the row has been written (store.record_call() fills it in
        from SQLite's autoincrement rowid and returns it).
    timestamp: unix epoch seconds. Caller may supply one; store.record_call()
        fills in time.time() if left as None.
    """

    source: str
    operation: str
    outcome: Outcome
    query: str | None = None
    http_status: int | None = None
    latency_ms: float | None = None
    error_message: str | None = None
    timestamp: float | None = None
    id: int | None = None
