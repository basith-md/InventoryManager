"""Cloud API: the piece a phone app talks to. It never needs the ML stack
installed locally -- it sends a photo (and, if it has one, a weight reading
from the ESP32 on the local WiFi) and gets back a decision.

Endpoints:
  GET  /health
  GET  /classes                 -- trained class names
  GET  /weight-profiles         -- per-class weight stats + whether it's a
                                    literature estimate or real measurements
  POST /resolve                 -- image [+ grams] -> accept/confirm/unknown
  POST /onboard                 -- scan frames + class_name + total_weight_g
                                    -> new product learned (pseudo-labeling +
                                    weight filtering + weight profile update)
  POST /inventory/check-in      -- record stock received (append-only ledger)
  POST /inventory/check-out     -- record stock distributed
  POST /inventory/purge-before  -- DELETE every ledger row older than a
                                    given timestamp -- an explicit, admin-
                                    only exception to the append-only
                                    design; irreversible
  GET  /inventory/events        -- raw ledger rows (JSON), filterable by
                                    ?station_id= / ?class_name= / ?event_type=
                                    / ?limit= -- the admin console's activity
                                    log
  GET  /inventory/current       -- derived current stock per class (JSON)
  GET  /inventory/current.csv   -- same, as CSV (Excel "Get Data > From Web")
  GET  /inventory/export.csv    -- full event ledger, as CSV
  GET  /debug/api-usage         -- external API call volume, all-time + last
                                    24h (+ optional ?since_hours=N), per
                                    source/outcome -- budget/rate-limit
                                    visibility, see usage/store.py
  GET  /debug/api-usage/recent  -- recent external API calls, filterable by
                                    ?source= / ?outcome= / ?limit=
  GET  /debug/api-usage/errors  -- recent external API calls that errored
  GET  /debug/api-usage/export.csv -- full external-API-call log, as CSV
  GET  /debug/frame-log         -- rolling raw-frame log stats (file count,
                                    disk usage, retention -- core/frame_log.py)
  GET  /admin/settings          -- current boundary-detection tuning
                                    settings + schema (bounds/descriptions)
  POST /admin/settings          -- update one or more boundary-detection
                                    settings (settings/store.py)
  POST /admin/settings/reset    -- drop overrides, back to hardcoded
                                    defaults
  POST /admin/shutdown          -- stop the server process (dashboard's
                                    "Stop Server" button); restart via
                                    "Start Scanner.bat" at the project root
  WS   /ws/scan                 -- live camera-stream scanning session: video
                                    in, decision out, superseding the old
                                    one-shot POST /scan (barcode lookup, or
                                    vision fallback, or on-the-spot learning
                                    of a new item -- see the protocol
                                    docstring above ws_scan() below for the
                                    full message vocabulary)

Run with: uvicorn api.server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import base64
import csv
import io
import os
import time
import traceback
from datetime import datetime, timezone

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core import frame_log
from core import object_bbox as obbox
from core import onboard_new_product as onboard_mod
from core import weight_profile as wp
from core.infer import ProduceClassifier
from core.paths import ML_ROOT
from core.resolve import resolve_scan
from inventory import store as inv_store
from inventory.models import InventoryEvent
from settings import store as settings_store
from streaming.session import VALID_DIRECTIONS, VALID_MODES, Session
from training import retrain_manager as rt
from usage import store as usage_store
from usage.models import ApiCallRecord

app = FastAPI(title="Smart Inventory Scanner API")

STATIC_DIR = os.path.join(ML_ROOT, "static")
app.mount("/app", StaticFiles(directory=STATIC_DIR, html=True), name="static")

_classifier = None


def get_classifier():
    """Which vision backend actually runs is picked once, at first use, by
    the SCANNER_CLASSIFIER_BACKEND env var: "mobilenet" (default) for the
    trained-from-scratch checkpoint (core/infer.py), or "clip" for the
    CLIP-embedding few-shot alternative (core/clip_classifier.py) -- an
    experiment aimed at the studio-vs-real-countertop generalization gap a
    live test surfaced. Both expose the same .classes / .predict_proba()
    contract, so nothing downstream (resolve.py, parallel_resolve.py) needs
    to know or care which one is loaded."""
    global _classifier
    if _classifier is None:
        _classifier = _build_classifier()
    return _classifier


def _build_classifier():
    backend = os.environ.get("SCANNER_CLASSIFIER_BACKEND", "mobilenet").lower()
    if backend == "clip":
        from core.clip_classifier import ClipFewShotClassifier

        return ClipFewShotClassifier()
    return ProduceClassifier()


def _disabled_gemini_fn(*args, **kwargs):
    """Stand-in for streaming.gemini_fallback.identify_item when
    SCANNER_DISABLE_GEMINI is set -- raising GeminiNotConfiguredError is
    exactly the "this path isn't available right now" signal
    resolution_chain.py already handles gracefully (degrades to
    STATUS_NEEDS_HUMAN with a gemini_error message), not a new code path.
    Useful while debugging: it's the single slowest, priciest link in the
    naming chain, so ruling it out isolates whether a problem (a stuck
    resolution, a dead connection) is coming from Gemini specifically."""
    from streaming.gemini_fallback import GeminiNotConfiguredError

    raise GeminiNotConfiguredError("Gemini is disabled (SCANNER_DISABLE_GEMINI is set).")


def _gemini_fn_for_session():
    if os.environ.get("SCANNER_DISABLE_GEMINI", "").lower() in ("1", "true", "yes"):
        return _disabled_gemini_fn
    return None  # None -> resolution_chain.py's own default (streaming.gemini_fallback.identify_item)


@app.post("/reload-model")
def reload_model():
    """The server keeps the trained model loaded in memory, so a completed
    retrain doesn't take effect on its own -- call this after /retrain/status
    shows "done" to actually pick up the new checkpoint. Kept as an explicit
    step rather than auto-reloading, so a retrain finishing never silently
    swaps the model out from under an in-flight /resolve request. Rebuilds
    whichever backend SCANNER_CLASSIFIER_BACKEND currently selects -- for
    the CLIP backend this also picks up any newly-onboarded crops, since
    build_prototypes() re-embeds any class whose crop count changed."""
    global _classifier
    _classifier = _build_classifier()
    return {"reloaded": True, "classes": _classifier.classes}


@app.post("/admin/shutdown")
def admin_shutdown():
    """Stops the server process itself -- the dashboard's "Stop Server"
    button. There's no way to gracefully hand back a live TCP listener from
    inside the process that owns it, so this replies first, then exits the
    process a moment later from a background thread (letting the response
    actually reach the browser before the process disappears). Restarting
    is a double-click of "Start Scanner.bat" at the project root -- that's
    the other half of this control, and it has to live outside the process
    since a stopped server obviously can't serve its own restart button."""
    import threading

    def _exit_soon():
        time.sleep(0.3)
        os._exit(0)

    threading.Thread(target=_exit_soon, daemon=True).start()
    return {"stopping": True}


async def _read_image(upload: UploadFile) -> np.ndarray:
    data = await upload.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, f"Could not decode image: {upload.filename}")
    return img


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/classes")
def classes():
    clf = get_classifier()
    return {"classes": clf.classes}


@app.get("/weight-profiles")
def weight_profiles():
    profiles = wp.load_profiles()
    out = {}
    for class_name in profiles:
        stats = wp.class_stats(profiles, class_name)
        if stats is None:
            continue
        out[class_name] = {
            "mean_g": round(stats.mean, 1),
            "std_g": round(stats.std, 1),
            "n_samples": stats.n,
            "median_g": round(stats.median, 1),
            "ll_g": round(stats.ll, 1),
            "ul_g": round(stats.ul, 1),
            "range_g": round(stats.range_g, 1),
            "is_estimated": wp.is_estimated(profiles, class_name),
        }
    return out


class ResolveResponse(BaseModel):
    decision: str
    top_class: str | None
    confidence: float
    candidates: list[tuple[str, float]]
    quantity: int
    unit_weight_g: float | None
    total_weight_g: float | None


@app.post("/resolve", response_model=ResolveResponse)
async def resolve(image: UploadFile = File(...), grams: float | None = Form(None)):
    clf = get_classifier()
    img = await _read_image(image)
    profiles = wp.load_profiles()
    result = resolve_scan(img, grams, clf, profiles)
    return ResolveResponse(
        decision=result.decision,
        top_class=result.top_class,
        confidence=result.confidence,
        candidates=result.candidates,
        quantity=result.quantity,
        unit_weight_g=result.unit_weight_g,
        total_weight_g=result.total_weight_g,
    )


@app.post("/onboard")
async def onboard(
    class_name: str = Form(...),
    total_weight_g: float = Form(...),
    frames: list[UploadFile] = File(...),
):
    if len(frames) < 3:
        raise HTTPException(400, "Provide at least a few scan frames (aim for ~14-20)")

    tmp_dir = os.path.join(ML_ROOT, "cache", "_tmp_onboard", class_name)
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        for i, frame in enumerate(frames):
            data = await frame.read()
            with open(os.path.join(tmp_dir, f"frame_{i:03d}.jpg"), "wb") as f:
                f.write(data)

        result = onboard_mod.onboard(tmp_dir, class_name, total_weight_g)
    finally:
        for f in os.listdir(tmp_dir):
            os.remove(os.path.join(tmp_dir, f))
        os.rmdir(tmp_dir)

    result["note"] = (
        "Crops and weight profile saved. Classifier not retrained yet -- "
        "call POST /retrain to batch this (and any other pending classes) in."
    )
    return result


@app.post("/retrain")
def trigger_retrain(mode: str = "incremental"):
    """Kick off a batch retrain covering every class currently pending
    (added via /onboard since the last successful training run). Runs as a
    background subprocess -- this returns immediately; poll /retrain/status.

    mode="incremental" (default): freeze the backbone, fine-tune only the
    final layer on the new classes -- cheap, preserves existing classes.
    mode="full": retrain everything from scratch on the combined dataset."""
    return rt.start_job(mode=mode)


@app.get("/retrain/status")
def retrain_status():
    return rt.get_status()


@app.get("/retrain/log")
def retrain_log(lines: int = 40):
    return {"lines": rt.get_log_tail(lines)}


# -- Admin settings (boundary-detection tuning) --------------------------
# Runtime-configurable knobs for streaming/boundary.py's SettleDetector /
# BoundaryDetector, persisted via settings/store.py -- see that module's
# docstring for the full rationale (JSON file, not SQLite; new streaming
# sessions pick up a change, in-flight ones don't need to).


class SettingsUpdateRequest(BaseModel):
    settle_window: int | None = None
    settle_tolerance_g: float | None = None
    weight_min_change_g: float | None = None
    visual_diff_threshold: float | None = None
    coalesce_window_s: float | None = None


@app.get("/admin/settings")
def admin_get_settings():
    """Current effective boundary-detection settings (hardcoded defaults,
    with any persisted overrides layered on top), plus the schema (bounds +
    plain-language description) a client needs to render a settings form."""
    return {"values": settings_store.get_settings(), "schema": settings_store.SETTINGS_SCHEMA}


@app.post("/admin/settings")
def admin_update_settings(body: SettingsUpdateRequest):
    """Merge in whichever fields were provided (None fields are left
    untouched), validate against SETTINGS_SCHEMA's bounds, persist, and
    return the full resulting settings. New streaming sessions
    (streaming/session.py) pick this up immediately; sessions already in
    flight keep whatever they were constructed with."""
    partial = {k: v for k, v in body.model_dump().items() if v is not None}
    try:
        values = settings_store.update_settings(partial)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"values": values, "schema": settings_store.SETTINGS_SCHEMA}


@app.post("/admin/settings/reset")
def admin_reset_settings():
    """Drop all persisted overrides, back to the boundary module's
    hardcoded defaults."""
    return {"values": settings_store.reset_settings(), "schema": settings_store.SETTINGS_SCHEMA}


# -- Inventory ledger ---------------------------------------------------
# Two (or more) scanning stations share one inventory count by talking to
# this server, which is the ledger's only writer. Each scan appends one
# event row (never mutates an existing one); current stock is always
# SUM(check_in) - SUM(check_out) computed on read. See inventory/store.py
# for the full design rationale.


class CheckEventRequest(BaseModel):
    class_name: str
    quantity: int
    station_id: str
    barcode: str | None = None
    weight_g: float | None = None
    source: str | None = None
    confidence: float | None = None


class InventoryEventResponse(BaseModel):
    id: int
    timestamp: float
    station_id: str
    class_name: str
    barcode: str | None
    event_type: str
    quantity: int
    weight_g: float | None
    source: str | None
    confidence: float | None
    current_stock: int


def _record_event(body: CheckEventRequest, event_type: str) -> InventoryEventResponse:
    if body.quantity <= 0:
        raise HTTPException(400, "quantity must be a positive integer")

    event = InventoryEvent(
        station_id=body.station_id,
        class_name=body.class_name,
        event_type=event_type,
        quantity=body.quantity,
        barcode=body.barcode,
        weight_g=body.weight_g,
        source=body.source,
        confidence=body.confidence,
        timestamp=time.time(),
    )
    event.id = inv_store.append_event(event)
    return InventoryEventResponse(
        id=event.id,
        timestamp=event.timestamp,
        station_id=event.station_id,
        class_name=event.class_name,
        barcode=event.barcode,
        event_type=event.event_type,
        quantity=event.quantity,
        weight_g=event.weight_g,
        source=event.source,
        confidence=event.confidence,
        current_stock=inv_store.current_stock_for(event.class_name),
    )


@app.post("/inventory/check-in", response_model=InventoryEventResponse)
def inventory_check_in(body: CheckEventRequest):
    """Record stock received. Appends one check_in event to the ledger; never
    updates an existing row, so this is safe to call concurrently from
    multiple stations without any locking on the caller's end."""
    return _record_event(body, "check_in")


@app.post("/inventory/check-out", response_model=InventoryEventResponse)
def inventory_check_out(body: CheckEventRequest):
    """Record stock distributed. Same shape as /inventory/check-in, appends
    a check_out event instead."""
    return _record_event(body, "check_out")


class PurgeBeforeRequest(BaseModel):
    before_timestamp: float


class PurgeBeforeResponse(BaseModel):
    deleted: int


@app.post("/inventory/purge-before", response_model=PurgeBeforeResponse)
def inventory_purge_before(body: PurgeBeforeRequest):
    """Permanently DELETE every ledger row older than `before_timestamp`
    (unix seconds) -- a deliberate, explicit exception to the ledger's
    append-only design (see inventory/store.py's module docstring: every
    other write path only ever INSERTs). This is an admin/dev utility for
    clearing out old test/junk data, not something any scan/check-in/
    check-out flow calls. Irreversible -- the admin console confirms before
    calling this."""
    deleted = inv_store.delete_events_before(body.before_timestamp)
    return PurgeBeforeResponse(deleted=deleted)


@app.get("/inventory/events", response_model=list[InventoryEventResponse])
def inventory_events(
    limit: int = 50,
    station_id: str | None = None,
    class_name: str | None = None,
    event_type: str | None = None,
):
    """Raw ledger rows, most-recent-first -- the admin console's activity
    log. Unlike /inventory/current.csv and /inventory/export.csv this is
    JSON, capped by default (`limit`, default 50, matching what the console
    actually renders), and filterable, so the UI can poll it directly
    without downloading the whole ledger."""
    if event_type is not None and event_type not in ("check_in", "check_out"):
        raise HTTPException(400, "event_type must be 'check_in' or 'check_out'")
    events = inv_store.all_events(
        limit=limit, station_id=station_id, class_name=class_name, event_type=event_type
    )
    stock = inv_store.current_stock()  # one grouped aggregate, not one query per row
    return [
        InventoryEventResponse(
            id=e.id,
            timestamp=e.timestamp,
            station_id=e.station_id,
            class_name=e.class_name,
            barcode=e.barcode,
            event_type=e.event_type,
            quantity=e.quantity,
            weight_g=e.weight_g,
            source=e.source,
            confidence=e.confidence,
            current_stock=stock.get(e.class_name, 0),
        )
        for e in events
    ]


@app.get("/inventory/current")
def inventory_current():
    """{class_name: net_quantity} for every class with any ledger activity,
    derived fresh from the ledger on every call -- there's no separately
    stored "current count" to go stale."""
    return inv_store.current_stock()


@app.get("/inventory/export.csv")
def inventory_export_csv():
    """The full event ledger as CSV, most recent first -- an audit trail,
    and consumable directly by Excel's "Get Data > From Web" with no extra
    tooling."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["id", "timestamp", "station_id", "class_name", "barcode", "event_type", "quantity", "weight_g", "source", "confidence"]
    )
    for e in inv_store.all_events():
        writer.writerow([e.id, e.timestamp, e.station_id, e.class_name, e.barcode, e.event_type, e.quantity, e.weight_g, e.source, e.confidence])
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=inventory_ledger.csv"},
    )


@app.get("/inventory/current.csv")
def inventory_current_csv():
    """Just the derived current-stock snapshot as CSV -- for a pantry admin
    who wants "what do we have right now" rather than the full audit trail."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["class_name", "current_stock"])
    for class_name, qty in sorted(inv_store.current_stock().items()):
        writer.writerow([class_name, qty])
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=inventory_current.csv"},
    )


# -- API usage / debug dashboard ------------------------------------------
# Read-only visibility into every external API call this project makes --
# Open Food Facts, Open Products Facts, USDA FDC (core/barcode_lookup.py)
# and Gemini (streaming/gemini_fallback.py) -- against free-tier/rate-limit
# budgets, and a fast path to "what broke recently". See usage/store.py for
# the schema/query design; static/debug.html is the dashboard page that
# consumes these. This is a debugging surface for the project owner, not
# pantry-facing.

_ONE_DAY_S = 24 * 60 * 60


def _serialize_usage_record(r: ApiCallRecord) -> dict:
    return {
        "id": r.id,
        "timestamp": r.timestamp,
        "source": r.source,
        "operation": r.operation,
        "query": r.query,
        "outcome": r.outcome,
        "http_status": r.http_status,
        "latency_ms": r.latency_ms,
        "error_message": r.error_message,
    }


@app.get("/debug/api-usage")
def debug_api_usage(since_hours: float | None = None):
    """All-time per-source/outcome counts, plus a last_24h breakdown always
    included alongside it -- "am I about to blow my daily budget" is the
    actual question this answers, so that window is never optional.
    ?since_hours=N additionally includes a third breakdown restricted to
    the last N hours, for a narrower window than a day."""
    now = time.time()
    out = {
        "all_time": usage_store.summary(),
        "last_24h": usage_store.summary(since=now - _ONE_DAY_S),
    }
    if since_hours is not None:
        out["since_hours"] = since_hours
        out["since_hours_summary"] = usage_store.summary(since=now - since_hours * 3600)
    return out


@app.get("/debug/api-usage/recent")
def debug_api_usage_recent(limit: int = 50, source: str | None = None, outcome: str | None = None):
    """Most recent external API calls, most-recent-first, optionally
    filtered by source and/or outcome -- the debugging view."""
    records = usage_store.recent_calls(limit=limit, source=source, outcome=outcome)
    return [_serialize_usage_record(r) for r in records]


@app.get("/debug/api-usage/errors")
def debug_api_usage_errors(limit: int = 50):
    """Convenience alias for /debug/api-usage/recent?outcome=error -- the
    fast path to "what broke recently"."""
    records = usage_store.error_calls(limit=limit)
    return [_serialize_usage_record(r) for r in records]


@app.get("/debug/api-usage/export.csv")
def debug_api_usage_export_csv():
    """The full external-API-call log as CSV, most recent first -- same
    StreamingResponse pattern as /inventory/export.csv. `timestamp` is the
    raw unix epoch float (for anyone re-importing this programmatically);
    `datetime` alongside it is that same instant as a human-readable UTC
    string, since a bare epoch number is useless to skim in a spreadsheet."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["id", "timestamp", "datetime", "source", "operation", "query", "outcome", "http_status", "latency_ms", "error_message"]
    )
    for r in usage_store.recent_calls(limit=None):
        dt = datetime.fromtimestamp(r.timestamp, tz=timezone.utc).isoformat() if r.timestamp else ""
        writer.writerow([r.id, r.timestamp, dt, r.source, r.operation, r.query, r.outcome, r.http_status, r.latency_ms, r.error_message])
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=api_usage_log.csv"},
    )


@app.get("/debug/frame-log")
def debug_frame_log():
    """Rolling raw-frame log stats (core/frame_log.py) -- file count, disk
    usage, oldest/newest timestamp, and the current retention/throttle
    settings, so it's visible this isn't silently filling the disk."""
    return frame_log.get_stats()


# -- Live streaming session (WebSocket) ----------------------------------
#
# Protocol for ws://.../ws/scan. One connection == one streaming.session.Session
# (created fresh per connection, discarded on disconnect). Every message
# either direction is a JSON object with a "type" key.
#
# CLIENT -> SERVER
#   First message (required, before anything else):
#     {"type": "start", "mode": "online" | "training",
#      "direction": "check_in" | "check_out",   # online mode only, required
#      "station_id": "..."}                     # optional, defaults below
#   Then, in any order/interleaving, for the rest of the connection:
#     {"type": "frame", "data": "<base64 jpeg, optionally a data: URL>",
#      "weight_g": <float | null>}
#       Online mode: fed straight into Session.push_frame() -- boundary
#       detection + naming-chain resolution happen synchronously in this
#       call, but never blocks on a human, so the client is free to keep
#       streaming frames for whatever's next regardless of how many items
#       are already sitting in the pending tray.
#       Training mode: while no name has been confirmed yet (phase
#       "naming"), frames are buffered server-side (not yet pushed into
#       Session) for {"type": "resolve_name"} to run the naming chain over;
#       once a name is confirmed (phase "capturing"), frames instead feed
#       Session.push_frame()'s specimen capture, exactly as in
#       modes/training_mode.py.
#     {"type": "confirm_pending", "item_id": "...", "quantity": <int|null>,
#      "corrected_name": <str|null>}
#     {"type": "quantity_confirm", "item_id": "...", "quantity": <int|null>,
#      "corrected_name": <str|null>}
#       Online mode only. Session.confirm_pending_item() takes a single
#       (name, quantity) pair and there is no separate "just the quantity"
#       method on Session -- these two message types are therefore handled
#       identically (quantity_confirm is accepted as a same-shaped alias for
#       callers whose UI only ever edits the quantity field). Neither can
#       affect an item that already auto-resolved (Session has no API to
#       revise an already-written ledger event); that produces an "error".
#     {"type": "reject_pending", "item_id": "..."}
#       Online mode only, addition beyond the brief's starting-point list:
#       Session.confirm_pending_item(..., accept=False) is directly
#       supported, so exposing it costs nothing and is the only way for a
#       human to discard a bad tray entry.
#     {"type": "flush"}
#       Online mode only: forces out a still-open boundary window (e.g. the
#       human is done scanning for now) via Session.flush(), same as
#       end-of-stream handling on disconnect below.
#     {"type": "resolve_name"}
#       Training mode only, addition beyond the brief's starting-point list
#       (required because Session.resolve_name() is a distinct explicit
#       call in modes/training_mode.py, separate from push_frame()). Runs
#       the naming chain over whatever "frame" messages were buffered
#       during the "naming" phase.
#     {"type": "confirm_name", "class_name": "..."}
#       Training mode only, same rationale as resolve_name -- wraps
#       Session.confirm_name(). Moves the connection from phase "naming" to
#       "capturing"; every "frame" message from here on feeds specimen
#       capture instead of the naming buffer.
#     {"type": "capture_specimen_done"}
#       Training mode only. Session.next_specimen().
#     {"type": "finish_capture", "write_checkin": <bool>, "quantity": <int|null>}
#       Training mode only. Session.finish_capture(write_checkin, quantity).
#
# SERVER -> CLIENT (pushed whenever it happens, not necessarily one push
# per client message -- see modes/online_mode.py's non-blocking docstring)
#   {"type": "session_started", "session_id": "...", "mode": "..."}
#   {"type": "bbox", "box": [x0,y0,x1,y1] | null, "frame_size": [w,h]}
#       Pushed after every "frame" message, both modes -- a cheap live
#       object-localization box (core/object_bbox.py) in that frame's own
#       pixel coordinates, purely for the client to draw a "here's what I'm
#       tracking" overlay. box is null when nothing was detected (empty
#       scene, nothing placed yet). Unrelated to the crop resolve_parallel()
#       applies once per item at resolution time -- this fires every frame.
#   {"type": "item_resolved", "item": {...}}            -- online, one new
#       ResolvedItem, pushed the instant it lands in the results feed,
#       whether auto-resolved or via a tray confirmation. Includes "trace":
#       a human-readable step log of what the resolution pipeline actually
#       did for this item (object detection, barcode value(s) tried, OCR
#       text read, what was sent to Gemini and what it said back -- see
#       streaming/resolution_chain.py's ChainResult.trace) -- static/
#       index.html renders this under each item so a pantry worker (or
#       whoever's debugging) can see what happened without touching logs.
#   {"type": "results_feed_update", "feed": [...]}       -- online, the
#       full current results feed, pushed alongside item_resolved so a
#       client can either append incrementally or just re-render the list.
#   {"type": "pending_tray_update", "tray": [...]}       -- online, the
#       full current pending tray, pushed whenever it changes (a new item
#       lands in it, or one leaves via confirm/reject). Tray items carry
#       "trace" too, same meaning as above.
#   {"type": "naming_result", "result": {...}}           -- training, the
#       ChainResult from resolve_name().
#   {"type": "name_confirmed", "class_name": "..."}      -- training.
#   {"type": "specimen_captured", "count": <int>}        -- training, the
#       running specimen count (Session/TrainingModeController don't expose
#       one directly, so the transport layer counts successful
#       capture_specimen_done calls itself).
#   {"type": "capture_finished", "result": {...}}        -- training, the
#       dict Session.finish_capture() returns (class_name, specimens
#       captured, frames used, total weight, onboard_result, checkin).
#   {"type": "error", "message": "..."}
#
# Disconnects: a dropped connection (browser closed mid-scan) is caught as
# WebSocketDisconnect around the receive loop -- for an online-mode
# session, Session.flush() is still called so a boundary window that was
# mid-coalesce isn't silently lost (it either resolves and writes its
# ledger event, or lands in the now-unreachable pending tray, exactly as
# flush() already behaves for a clean end-of-stream in the Session-level
# tests). Nothing is sent back to a socket that's already gone. No global
# session table is kept -- Session lives only in this connection's Python
# stack frame, so a crashed/closed connection cannot leak state into a
# later one.


DEFAULT_STATION_ID = "default-station"


def _decode_frame(data_b64: str) -> np.ndarray | None:
    """Base64 (optionally a `data:image/jpeg;base64,...` URL, which is what
    canvas.toDataURL() produces client-side) -> decoded BGR image, or None
    if it wasn't valid image bytes."""
    if not data_b64:
        return None
    if "," in data_b64 and data_b64.strip().lower().startswith("data:"):
        data_b64 = data_b64.split(",", 1)[1]
    try:
        raw = base64.b64decode(data_b64)
    except Exception:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _serialize_quantity_detail(qd) -> dict | None:
    if qd is None:
        return None
    return {
        "quantity": qd.quantity,
        "count_source": qd.count_source,
        "vision_instance_count": qd.vision_instance_count,
        "weight_derived_count": qd.weight_derived_count,
        "derived_unit_weight_g": qd.derived_unit_weight_g,
        "mixed_bag_plausible": qd.mixed_bag_plausible,
        "tentative_class": qd.tentative_class,
    }


def _serialize_resolved_item(item) -> dict:
    return {
        "item_id": item.item_id,
        "class_name": item.class_name,
        "quantity": item.quantity,
        "weight_g": item.weight_g,
        "source": item.source,
        "confidence": item.confidence,
        "auto": item.auto,
        "inventory_event_id": item.inventory_event_id,
        "onboarded": item.onboarded,
        "resolved_at": item.resolved_at,
        "quantity_detail": _serialize_quantity_detail(item.quantity_detail),
        "trace": item.trace,
    }


def _serialize_pending_item(p) -> dict:
    return {
        "item_id": p.item_id,
        "created_at": p.created_at,
        "weight_g": p.weight_g,
        "reason": p.reason,  # "needs_confirm" | "needs_human"
        "suggested_class_name": p.chain_result.class_name,
        "confidence": p.chain_result.confidence,
        "source": p.chain_result.source,
        "barcode": p.chain_result.barcode,
        "suggested_quantity": p.quantity_detail.quantity if p.quantity_detail else 1,
        "quantity_detail": _serialize_quantity_detail(p.quantity_detail),
        "trace": p.chain_result.trace,
    }


def _serialize_chain_result(c) -> dict:
    return {
        "status": c.status,
        "source": c.source,
        "class_name": c.class_name,
        "confidence": c.confidence,
        "barcode": c.barcode,
        "gemini_error": c.gemini_error,
        "trace": c.trace,
    }


class _ConnState:
    """Per-connection bookkeeping the transport layer needs that Session
    itself doesn't track: which training-mode phase we're in, frames
    collected for naming before capture starts, a running specimen counter,
    and the last tray/feed snapshot pushed (so updates are only sent when
    something actually changed)."""

    def __init__(self):
        self.session: Session | None = None
        self.phase = "naming"  # training mode only: "naming" -> "capturing" -> "done"
        self.naming_frames: list = []
        self.naming_weight_g: float | None = None
        self.specimen_count = 0
        self.last_pending_ids: set[str] = set()
        self.last_results_len = 0
        self.last_bbox_time: float = 0.0
        self.last_bbox: dict | None = None  # last {"box", "frame_size"} sent, replayed on throttled frames
        self.frames_received = 0  # diagnostic only -- see ws_scan()'s disconnect/error logging


async def _push_online_updates(websocket: WebSocket, state: "_ConnState") -> None:
    """After anything that could have changed Online Mode's results feed
    and/or pending tray, push whatever's new. No-op for Training Mode."""
    session = state.session
    if session is None or session.mode != "online":
        return

    results = session.get_results_feed()
    if len(results) > state.last_results_len:
        for item in results[state.last_results_len:]:
            await websocket.send_json({"type": "item_resolved", "item": _serialize_resolved_item(item)})
        state.last_results_len = len(results)
        await websocket.send_json(
            {"type": "results_feed_update", "feed": [_serialize_resolved_item(i) for i in results]}
        )

    tray = session.get_pending_tray()
    ids = {p.item_id for p in tray}
    if ids != state.last_pending_ids:
        state.last_pending_ids = ids
        await websocket.send_json(
            {"type": "pending_tray_update", "tray": [_serialize_pending_item(p) for p in tray]}
        )


async def _handle_ws_message(websocket: WebSocket, state: "_ConnState", msg: dict) -> None:
    session = state.session
    mtype = msg.get("type")

    if mtype == "frame":
        state.frames_received += 1
        img = _decode_frame(msg.get("data", ""))
        if img is None:
            await websocket.send_json({"type": "error", "message": "Could not decode frame image."})
            return
        weight_g = msg.get("weight_g")

        frame_log.log_frame(img, station_id=session.station_id, session_id=session.session_id, mode=session.mode)

        # Cheap per-frame localization (core/object_bbox.py -- edge
        # detection, not the much slower GrabCut segmentation) purely for
        # the client's live "here's what I'm looking at" overlay. This is
        # NOT the crop resolve_parallel() uses at boundary-resolution time
        # -- that happens separately, once per item, inside the naming
        # chain -- this is just visual feedback so a pantry worker can see
        # when the camera has actually locked onto the item before a
        # boundary event even fires.
        #
        # Throttled to ~2/sec (not every frame): this is a synchronous cv2
        # call sharing the same single-threaded event loop as everything
        # else per frame (barcode decode, frame logging) -- running it on
        # every frame at stream framerate visibly starved the server under
        # live testing (health checks stalling 5-15s). A box moving twice a
        # second reads as live to a human; the server staying responsive
        # matters far more than the overlay's update rate.
        now = time.time()
        if now - state.last_bbox_time >= 0.5 or state.last_bbox is None:
            h, w = img.shape[:2]
            box = obbox.detect_bbox(img)
            state.last_bbox = {"type": "bbox", "box": list(box) if box else None, "frame_size": [w, h]}
            state.last_bbox_time = now
        await websocket.send_json(state.last_bbox)

        if session.mode == "training" and state.phase == "naming":
            state.naming_frames.append(img)
            if weight_g is not None:
                state.naming_weight_g = weight_g
            return

        # Most calls just buffer a frame and return fast -- but whichever
        # call happens to complete a boundary window runs the full naming
        # chain synchronously inside it: up to 4 sequential blocking
        # barcode HTTP calls, vision inference, OCR, maybe a multi-second
        # Gemini call. Calling that directly here would block this
        # process's ONE asyncio event loop for however long that takes --
        # not just this connection, every connection, including the
        # ping/pong keepalive traffic that keeps a WebSocket alive at all.
        # A live test's connections kept dying mid-scan with code 1006
        # (abnormal closure, the signature of a socket that went quiet too
        # long) -- to_thread() moves the blocking work off the event loop
        # so it stays free to service keepalives (and other connections)
        # while resolution runs.
        await asyncio.to_thread(session.push_frame, img, weight_g=weight_g)
        await _push_online_updates(websocket, state)
        return

    if mtype in ("confirm_pending", "quantity_confirm"):
        if session.mode != "online":
            await websocket.send_json({"type": "error", "message": f"{mtype} is only valid for online-mode sessions."})
            return
        item_id = msg.get("item_id")
        if not item_id:
            await websocket.send_json({"type": "error", "message": f"{mtype} needs an item_id."})
            return
        try:
            # accept=True always here (accept=False is "reject_pending"
            # below) so this always writes a ledger event and appends to
            # the results feed -- _push_online_updates() below is what
            # actually notifies the client (item_resolved +
            # results_feed_update from the feed-length diff, plus
            # pending_tray_update from the tray losing this item), so
            # there is no separate explicit push here to avoid double-
            # sending item_resolved for the same item.
            session.confirm_pending_item(
                item_id,
                class_name=msg.get("corrected_name"),
                quantity=msg.get("quantity"),
                accept=True,
            )
        except (KeyError, ValueError) as e:
            await websocket.send_json({"type": "error", "message": str(e)})
            return
        await _push_online_updates(websocket, state)
        return

    if mtype == "reject_pending":
        if session.mode != "online":
            await websocket.send_json({"type": "error", "message": "reject_pending is only valid for online-mode sessions."})
            return
        item_id = msg.get("item_id")
        try:
            session.confirm_pending_item(item_id, accept=False)
        except KeyError as e:
            await websocket.send_json({"type": "error", "message": str(e)})
            return
        await _push_online_updates(websocket, state)
        return

    if mtype == "flush":
        if session.mode == "online":
            # Same blocking-work concern as the "frame" branch above --
            # flush() can trigger the full naming chain for a still-open
            # boundary window.
            await asyncio.to_thread(session.flush)
            await _push_online_updates(websocket, state)
        return

    if mtype == "resolve_name":
        if session.mode != "training":
            await websocket.send_json({"type": "error", "message": "resolve_name is only valid for training-mode sessions."})
            return
        if not state.naming_frames:
            await websocket.send_json({"type": "error", "message": "No frames collected yet to resolve a name from."})
            return
        chain_result = session.resolve_name(state.naming_frames, weight_g=state.naming_weight_g)
        await websocket.send_json({"type": "naming_result", "result": _serialize_chain_result(chain_result)})
        return

    if mtype == "confirm_name":
        if session.mode != "training":
            await websocket.send_json({"type": "error", "message": "confirm_name is only valid for training-mode sessions."})
            return
        class_name = msg.get("class_name")
        if not class_name:
            await websocket.send_json({"type": "error", "message": "confirm_name needs a class_name."})
            return
        confirmed = session.confirm_name(class_name)
        state.phase = "capturing"
        await websocket.send_json({"type": "name_confirmed", "class_name": confirmed})
        return

    if mtype == "capture_specimen_done":
        if session.mode != "training":
            await websocket.send_json({"type": "error", "message": "capture_specimen_done is only valid for training-mode sessions."})
            return
        try:
            session.next_specimen()
        except ValueError as e:
            await websocket.send_json({"type": "error", "message": str(e)})
            return
        state.specimen_count += 1
        await websocket.send_json({"type": "specimen_captured", "count": state.specimen_count})
        return

    if mtype == "finish_capture":
        if session.mode != "training":
            await websocket.send_json({"type": "error", "message": "finish_capture is only valid for training-mode sessions."})
            return
        try:
            result = session.finish_capture(
                write_checkin=bool(msg.get("write_checkin", False)),
                quantity=msg.get("quantity"),
            )
        except ValueError as e:
            await websocket.send_json({"type": "error", "message": str(e)})
            return
        state.phase = "done"
        serialized = dict(result)
        if serialized.get("checkin"):
            checkin = dict(serialized["checkin"])
            checkin["quantity_detail"] = _serialize_quantity_detail(checkin["quantity_detail"])
            serialized["checkin"] = checkin
        await websocket.send_json({"type": "capture_finished", "result": serialized})
        return

    await websocket.send_json({"type": "error", "message": f"Unknown message type: {mtype!r}"})


@app.websocket("/ws/scan")
async def ws_scan(websocket: WebSocket):
    """Drive one streaming.session.Session per connection. See the protocol
    docstring above for the full message vocabulary; this function is just
    the accept -> start -> receive-loop -> cleanup shell around it.

    Diagnostic logging: uvicorn's own access log shows a connection's
    open/close but nothing about *why* -- an app-level rejection (bad
    mode/direction) or an exception mid-session used to be caught and
    reported only back to that one socket, with zero server-side trace.
    That made "phone connected then went silent, nothing got scanned"
    reports (a real one came up live) undiagnosable after the fact. The
    print()s below are deliberately just connection-lifecycle events (open
    with mode/station, close with how many frames actually arrived, any
    rejection/exception) -- not per-frame, which would be exactly the kind
    of per-frame stdout noise the rest of this module avoids."""
    await websocket.accept()
    state = _ConnState()

    try:
        start_msg = await websocket.receive_json()
        if start_msg.get("type") not in (None, "start"):
            print(f"[ws] rejected: first message type was {start_msg.get('type')!r}, not 'start'", flush=True)
            await websocket.send_json({"type": "error", "message": "First message must be a 'start' message."})
            await websocket.close(code=1008)
            return

        mode = start_msg.get("mode")
        if mode not in VALID_MODES:
            print(f"[ws] rejected: invalid mode {mode!r}", flush=True)
            await websocket.send_json({"type": "error", "message": f"mode must be one of {VALID_MODES}, got {mode!r}."})
            await websocket.close(code=1008)
            return

        direction = start_msg.get("direction")
        if mode == "online" and direction not in VALID_DIRECTIONS:
            print(f"[ws] rejected: invalid direction {direction!r} for online mode", flush=True)
            await websocket.send_json(
                {"type": "error", "message": f"Online mode needs direction to be one of {VALID_DIRECTIONS}, got {direction!r}."}
            )
            await websocket.close(code=1008)
            return

        station_id = start_msg.get("station_id") or DEFAULT_STATION_ID
        classifier = get_classifier()
        state.session = Session(
            mode=mode, classifier=classifier, station_id=station_id, direction=direction,
            gemini_fn=_gemini_fn_for_session(),
        )

        print(f"[ws] session started: mode={mode} station={station_id!r} session_id={state.session.session_id}", flush=True)
        await websocket.send_json({"type": "session_started", "session_id": state.session.session_id, "mode": mode})

        while True:
            msg = await websocket.receive_json()
            await _handle_ws_message(websocket, state, msg)

    except WebSocketDisconnect as e:
        print(f"[ws] disconnected: code={e.code} frames_received={state.frames_received}", flush=True)
        if state.session is not None and state.session.mode == "online":
            try:
                state.session.flush()
            except Exception:
                pass
    except Exception as e:  # noqa: BLE001 - never let a bad message crash the server
        print(f"[ws] EXCEPTION after {state.frames_received} frame(s): {e!r}", flush=True)
        traceback.print_exc()
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
