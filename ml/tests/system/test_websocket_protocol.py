"""System/e2e tests for the api.server:/ws/scan WebSocket endpoint --
scripts through the protocol documented in the comment block above
ws_scan() in api/server.py, using FastAPI's TestClient WebSocket support
(an in-process ASGI transport, not real network sockets) so the tests run
fast and deterministically without a browser or camera.

Isolation note: same pattern as tests/system/test_inventory_api_e2e.py's
api_client fixture, extended with the additional ML_ROOT-derived leaf
modules tests/system/test_online_mode_e2e.py's _reload_ml_modules()
reloads (core.barcode_lookup, core.onboard_new_product, streaming.
resolution_chain, etc) -- api.server pulls in Session, which pulls in all
of those, so every one of them needs to be reloaded against *this* test
module's own scratch SCANNER_ML_ROOT before api.server itself is reloaded,
or api.server would silently keep whichever ML_ROOT was cached from an
earlier test file's import.

Barcode/Gemini mocking: the WebSocket protocol has no field for injecting
detect_barcodes_fn/lookup_barcode_fn/gemini_fn (that's an internal wiring
detail, not something a phone client should control) -- ws_scan() always
constructs Session with the real defaults, so tests mock the underlying
modules those defaults resolve to at call time (core.barcode_lookup.
detect_barcodes/.lookup_barcode, streaming.gemini_fallback.identify_item),
same approach tests/system/test_online_mode_e2e.py uses at the Session level.
"""
from __future__ import annotations

import base64
import importlib
import os

import cv2
import numpy as np
import pytest


def _jpeg_b64(value: int = 128, size: int = 64) -> str:
    """A tiny synthetic JPEG (a solid-color square), base64-encoded --
    stands in for a real camera frame without needing an actual image file
    or a real camera."""
    frame = np.full((size, size, 3), value, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _send_frame(ws, data, weight_g=None):
    """Send a frame message and drain the "bbox" reply the server always
    pushes right after (api/server.py's per-frame live-tracking-overlay
    push, core/object_bbox.py) -- these tests care about the substantive
    messages that follow a frame, not this per-frame visual-feedback one."""
    ws.send_json({"type": "frame", "data": data, "weight_g": weight_g})
    bbox_msg = ws.receive_json()
    assert bbox_msg["type"] == "bbox"


@pytest.fixture
def ws_client(tmp_path_factory, monkeypatch):
    """Fresh scratch ML_ROOT + a reloaded api.server per test (function
    scope, unlike test_inventory_api_e2e.py's module-scoped api_client) --
    these tests mutate barcode/Gemini mocks and the inventory ledger enough
    per-test that sharing one app instance across tests would entangle
    them."""
    root = tmp_path_factory.mktemp("ws_scan_root")
    os.makedirs(os.path.join(root, "cache"), exist_ok=True)
    os.makedirs(os.path.join(root, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(root, "static"), exist_ok=True)

    monkeypatch.setenv("SCANNER_ML_ROOT", str(root))

    import core.paths as paths_mod

    importlib.reload(paths_mod)
    import core.weight_profile as wp_mod

    importlib.reload(wp_mod)
    import core.barcode_lookup as bl_mod

    importlib.reload(bl_mod)
    import core.onboard_new_product as onboard_mod

    importlib.reload(onboard_mod)
    import inventory.store as store_mod

    importlib.reload(store_mod)
    import modes._onboard_bridge as onboard_bridge_mod

    importlib.reload(onboard_bridge_mod)
    import streaming.resolution_chain as resolution_chain_mod

    importlib.reload(resolution_chain_mod)
    import streaming.gemini_fallback as gemini_fallback_mod

    import api.server as server_mod

    importlib.reload(server_mod)

    # Deterministic, network-free defaults: no barcode found, Gemini not
    # configured. Individual tests override these via monkeypatch as needed.
    monkeypatch.setattr(bl_mod, "detect_barcodes", lambda frame: [])
    monkeypatch.setattr(bl_mod, "lookup_barcode", lambda barcode, use_cache=True: None)

    def _no_gemini(frames, category_list, weight_g=None, **kwargs):
        raise gemini_fallback_mod.GeminiNotConfiguredError("no api key in test env")

    monkeypatch.setattr(gemini_fallback_mod, "identify_item", _no_gemini)

    class FakeClassifier:
        def __init__(self, classes, fixed_probs=None):
            self.classes = classes
            self._fixed_probs = fixed_probs

        def predict_proba(self, frame):
            if self._fixed_probs is not None:
                return dict(self._fixed_probs)
            p = 1.0 / len(self.classes)
            return {c: p for c in self.classes}

    fake_clf = FakeClassifier(classes=["mystery1", "mystery2", "mystery3"])
    monkeypatch.setattr(server_mod, "get_classifier", lambda: fake_clf)

    from fastapi.testclient import TestClient

    with TestClient(server_mod.app) as client:
        yield client, server_mod, bl_mod, gemini_fallback_mod, store_mod, FakeClassifier


# -- Online mode ----------------------------------------------------------


def test_online_session_start_and_barcode_resolved_item(ws_client):
    client, server_mod, bl_mod, _, store_mod, _ = ws_client

    def detect_barcodes(frame):
        return [{"type": "EAN13", "data": "1111111111111"}]

    def lookup_barcode(barcode, use_cache=True):
        assert barcode == "1111111111111"
        return {"barcode": barcode, "name": "Canned Green Beans", "category": "Canned Vegetables"}

    bl_mod.detect_barcodes = detect_barcodes
    bl_mod.lookup_barcode = lookup_barcode

    with client.websocket_connect("/ws/scan") as ws:
        ws.send_json({"type": "start", "mode": "online", "direction": "check_in", "station_id": "station-1"})
        started = ws.receive_json()
        assert started["type"] == "session_started"
        assert started["mode"] == "online"

        frame = _jpeg_b64(200)
        for _ in range(3):
            _send_frame(ws, frame, weight_g=None)

        # advance past the boundary coalescing window with no new trigger
        ws.send_json({"type": "flush"})

        # Exactly two pushes follow a resolution: item_resolved, then
        # results_feed_update (the tray itself never changed, so no
        # pending_tray_update is sent -- see _push_online_updates()).
        resolved_msg = ws.receive_json()
        feed_msg = ws.receive_json()
        assert resolved_msg["type"] == "item_resolved"
        assert feed_msg["type"] == "results_feed_update"
        item = resolved_msg["item"]

        assert item["source"] == "barcode_match"
        assert item["auto"] is True
        assert item["quantity"] == 1

        # The trace is the human-readable "what did the backend actually
        # do" log a live UI can render -- must actually name the barcode
        # value, not just say "a barcode was found".
        assert any("1111111111111" in step for step in item["trace"])

    events = store_mod.all_events()
    assert len(events) == 1
    assert events[0].barcode == "1111111111111"
    assert events[0].event_type == "check_in"


def test_pending_item_trace_shows_ocr_text_and_gemini_request(ws_client, monkeypatch):
    """End-to-end proof that the trace surfaces exactly what the user asked
    for: what OCR read, and what was sent to Gemini (frame count, category
    count, the OCR hint) -- not just the final outcome.

    Uses monkeypatch (not a raw attribute assignment) for core.ocr_lookup
    specifically because -- unlike core.barcode_lookup, which the ws_client
    fixture reloads fresh every test -- ocr_lookup is never reloaded, so a
    plain `ocr_mod.extract_text = ...` here would leak into every later
    test in the same pytest process (this bit a first version of this
    test: it broke tests/unit/test_ocr_lookup.py, which runs later in the
    same session and never expected extract_text to already be replaced)."""
    client, server_mod, bl_mod, gemini_fallback_mod, store_mod, _ = ws_client

    monkeypatch.setattr(bl_mod, "detect_barcodes", lambda frame: [])  # no barcode on this item

    import core.ocr_lookup as ocr_mod

    monkeypatch.setattr(ocr_mod, "extract_text", lambda frame: ["MYSTERY BRAND", "NET WT 12 OZ"])

    def gemini_stub(frames, category_list, weight_g=None, **kwargs):
        return {"category": "mystery1", "specific_guess": "a mystery product", "confidence": "medium"}

    monkeypatch.setattr(gemini_fallback_mod, "identify_item", gemini_stub)

    with client.websocket_connect("/ws/scan") as ws:
        ws.send_json({"type": "start", "mode": "online", "direction": "check_in", "station_id": "s1"})
        ws.receive_json()

        _send_frame(ws, _jpeg_b64(30), weight_g=None)
        _send_frame(ws, _jpeg_b64(220), weight_g=None)
        ws.send_json({"type": "flush"})

        pending_msg = ws.receive_json()
        assert pending_msg["type"] == "pending_tray_update"
        tray = pending_msg["tray"]
        assert tray and len(tray) == 1
        trace = tray[0]["trace"]

    joined = " | ".join(trace)
    assert "MYSTERY BRAND" in joined
    assert "NET WT 12 OZ" in joined
    assert "Sending" in joined and "Gemini" in joined  # the "what was sent" step
    assert "mystery1" in joined  # the "what Gemini said" step


def test_online_second_item_frames_processed_while_first_pending(ws_client):
    """The non-blocking property proven at the Session level in
    test_online_mode_e2e.py, now proven over the actual WebSocket
    transport: item 2's frames must be accepted and resolved without
    waiting for item 1 (stuck needs_human, Gemini unavailable) to be
    confirmed via confirm_pending first."""
    client, server_mod, bl_mod, _, store_mod, FakeClassifier = ws_client

    def detect_barcodes(f):
        val = int(f[0, 0, 0])
        if val == 50:
            return [{"type": "EAN13", "data": "9999999999999"}]
        if val == 200:
            return [{"type": "EAN13", "data": "1111111111111"}]
        return []

    def lookup_barcode(barcode, use_cache=True):
        if barcode == "1111111111111":
            return {"barcode": barcode, "name": "Canned Corn", "category": "Canned Vegetables"}
        return None

    bl_mod.detect_barcodes = detect_barcodes
    bl_mod.lookup_barcode = lookup_barcode

    with client.websocket_connect("/ws/scan") as ws:
        ws.send_json({"type": "start", "mode": "online", "direction": "check_in", "station_id": "station-1"})
        assert ws.receive_json()["type"] == "session_started"

        item1_frame = _jpeg_b64(50)
        for _ in range(3):
            _send_frame(ws, item1_frame, weight_g=None)
        ws.send_json({"type": "flush"})

        # item 1 is unrecognized (no barcode match, uniform classifier probs,
        # Gemini unavailable) -- must land in the pending tray, not resolve.
        # Results feed is untouched, so only pending_tray_update is pushed
        # (see _push_online_updates()) -- exactly one message.
        pending_msg = ws.receive_json()
        assert pending_msg["type"] == "pending_tray_update"
        assert len(pending_msg["tray"]) == 1
        item1_id = pending_msg["tray"][0]["item_id"]
        assert pending_msg["tray"][0]["reason"] == "needs_human"

        # --- item 2's frames pushed WITHOUT resolving item 1 first ---
        item2_frame = _jpeg_b64(200)
        for _ in range(3):
            _send_frame(ws, item2_frame, weight_g=None)
        ws.send_json({"type": "flush"})

        # item 2 resolves via barcode; the tray itself is untouched (item 1
        # still sits there, unaffected) so only item_resolved +
        # results_feed_update are pushed -- no pending_tray_update.
        item2_resolved_msg = ws.receive_json()
        feed_msg = ws.receive_json()
        assert item2_resolved_msg["type"] == "item_resolved"
        assert feed_msg["type"] == "results_feed_update"
        item2_resolved = item2_resolved_msg["item"]
        feed_after = feed_msg["feed"]

        assert item2_resolved["source"] == "barcode_match"
        assert len(feed_after) == 1

        events = store_mod.all_events()
        assert len(events) == 1  # only item 2 has committed so far

        # --- now confirm item 1 via the tray ---
        # Both the results feed (item 1 now resolved) and the tray (item 1
        # leaves it) change from this one confirm -> three pushes.
        ws.send_json({"type": "confirm_pending", "item_id": item1_id, "corrected_name": "mystery item", "quantity": 1})
        confirm_msgs = [ws.receive_json() for _ in range(3)]
        resolved_types = [m["type"] for m in confirm_msgs]
        assert resolved_types == ["item_resolved", "results_feed_update", "pending_tray_update"]
        tray_update = confirm_msgs[2]
        assert tray_update["tray"] == []
        assert confirm_msgs[0]["item"]["class_name"] == "mystery_item"

    events_after = store_mod.all_events()
    assert len(events_after) == 2


def test_online_reject_pending_drops_without_ledger_write(ws_client):
    client, server_mod, bl_mod, _, store_mod, _ = ws_client
    # no barcode, uniform vision probs, no gemini -> needs_human every time.
    # No barcode/weight trigger is available here, so the boundary
    # detector's visual-diff trigger has to be the one that fires: two
    # sufficiently different-colored frames in a row cross
    # VISUAL_DIFF_THRESHOLD, unlike identical frames which never trigger a
    # boundary event at all (and so would never enter the pending tray).
    with client.websocket_connect("/ws/scan") as ws:
        ws.send_json({"type": "start", "mode": "online", "direction": "check_in", "station_id": "s1"})
        ws.receive_json()

        _send_frame(ws, _jpeg_b64(30), weight_g=None)
        _send_frame(ws, _jpeg_b64(220), weight_g=None)
        ws.send_json({"type": "flush"})

        pending_msg = ws.receive_json()
        assert pending_msg["type"] == "pending_tray_update"
        tray = pending_msg["tray"]
        assert tray and len(tray) == 1
        item_id = tray[0]["item_id"]

        ws.send_json({"type": "reject_pending", "item_id": item_id})
        update = ws.receive_json()
        assert update["type"] == "pending_tray_update"
        assert update["tray"] == []

    assert store_mod.all_events() == []


def test_scanner_disable_gemini_env_var_skips_gemini_even_when_it_would_succeed(ws_client, monkeypatch):
    """SCANNER_DISABLE_GEMINI is a debug toggle for isolating whether a
    problem is coming from Gemini specifically (it's the slowest, priciest
    link in the chain) -- prove it actually short-circuits the call rather
    than merely relying on the fixture's own "not configured" default by
    stubbing identify_item to a call that WOULD succeed, then asserting the
    item still lands needs_human (i.e. that stub was never reached)."""
    client, server_mod, bl_mod, gemini_fallback_mod, store_mod, _ = ws_client
    monkeypatch.setenv("SCANNER_DISABLE_GEMINI", "1")

    called = []

    def gemini_would_succeed(frames, category_list, weight_g=None, **kwargs):
        called.append(True)
        return {"category": "mystery1", "specific_guess": "should never be reached", "confidence": "high"}

    monkeypatch.setattr(gemini_fallback_mod, "identify_item", gemini_would_succeed)

    with client.websocket_connect("/ws/scan") as ws:
        ws.send_json({"type": "start", "mode": "online", "direction": "check_in", "station_id": "s1"})
        ws.receive_json()

        _send_frame(ws, _jpeg_b64(30), weight_g=None)
        _send_frame(ws, _jpeg_b64(220), weight_g=None)
        ws.send_json({"type": "flush"})

        pending_msg = ws.receive_json()
        assert pending_msg["type"] == "pending_tray_update"
        tray = pending_msg["tray"]
        assert tray and len(tray) == 1
        assert tray[0]["reason"] == "needs_human"
        assert tray[0]["suggested_class_name"] is None

    assert called == []  # the stub was never invoked


def test_online_unknown_message_type_returns_error_not_crash(ws_client):
    client, *_ = ws_client
    with client.websocket_connect("/ws/scan") as ws:
        ws.send_json({"type": "start", "mode": "online", "direction": "check_in"})
        ws.receive_json()

        ws.send_json({"type": "not_a_real_type"})
        err = ws.receive_json()
        assert err["type"] == "error"

        # connection must still be alive/usable afterward
        frame = _jpeg_b64(77)
        _send_frame(ws, frame, weight_g=None)
        # no crash -- if the server died this would raise on close


def test_bad_start_message_closes_with_error(ws_client):
    client, *_ = ws_client
    with client.websocket_connect("/ws/scan") as ws:
        ws.send_json({"type": "start", "mode": "not_a_mode"})
        err = ws.receive_json()
        assert err["type"] == "error"


# -- Training mode ----------------------------------------------------------


def test_training_session_naming_then_capture_two_specimens_onboards(ws_client, monkeypatch):
    client, server_mod, bl_mod, gemini_mod, store_mod, FakeClassifier = ws_client

    def detect_barcodes(f):
        return [{"type": "EAN13", "data": "2222222222222"}]

    def lookup_barcode(barcode, use_cache=True):
        return {"barcode": barcode, "name": "Canned Peas", "category": "Canned Vegetables"}

    bl_mod.detect_barcodes = detect_barcodes
    bl_mod.lookup_barcode = lookup_barcode

    # Real onboarding runs pseudo-labeling (GrabCut) over each frame to find
    # object candidates -- meaningless on our synthetic solid-color JPEGs
    # (no real produce silhouette to segment), so, like
    # tests/system/test_online_mode_e2e.py's quantity-crossvalidation test
    # does for the same reason, find_instances() is faked to return exactly
    # one uniform instance per frame. That's enough for
    # core.onboard_new_product.onboard()'s real accept/reject/crop-writing
    # logic to run for real and actually populate the scratch crop cache --
    # only the vision segmentation itself is stubbed. Patched in both
    # modules that import it directly (onboard_new_product for the real
    # onboarding call, quantity for the optional check-in's quantity
    # cross-validation).
    import core.onboard_new_product as onboard_mod
    import core.quantity as quantity_mod

    def fake_find_instances(image_bgr):
        return [{"crop_bgr": image_bgr, "crop_alpha": np.ones(image_bgr.shape[:2], dtype=np.uint8), "area_px": 100}]

    monkeypatch.setattr(onboard_mod, "find_instances", fake_find_instances)
    monkeypatch.setattr(quantity_mod, "find_instances", fake_find_instances)

    with client.websocket_connect("/ws/scan") as ws:
        ws.send_json({"type": "start", "mode": "training", "station_id": "station-1"})
        started = ws.receive_json()
        assert started["type"] == "session_started"
        assert started["mode"] == "training"

        # naming phase: a frame that resolves via barcode
        naming_frame = _jpeg_b64(210)
        _send_frame(ws, naming_frame, weight_g=None)
        ws.send_json({"type": "resolve_name"})
        naming_msg = ws.receive_json()
        assert naming_msg["type"] == "naming_result"
        assert naming_msg["result"]["status"] == "resolved"
        assert naming_msg["result"]["source"] == "barcode"

        ws.send_json({"type": "confirm_name", "class_name": naming_msg["result"]["class_name"]})
        confirmed = ws.receive_json()
        assert confirmed["type"] == "name_confirmed"
        class_name = confirmed["class_name"]

        # specimen 1
        specimen1_frame = _jpeg_b64(30)
        for _ in range(3):
            _send_frame(ws, specimen1_frame, weight_g=100.0)
        ws.send_json({"type": "capture_specimen_done"})
        spec_msg = ws.receive_json()
        assert spec_msg["type"] == "specimen_captured"
        assert spec_msg["count"] == 1

        # specimen 2
        specimen2_frame = _jpeg_b64(31)
        for _ in range(3):
            _send_frame(ws, specimen2_frame, weight_g=110.0)

        # finish_capture without an explicit second capture_specimen_done --
        # Session.finish_capture() auto-closes the trailing open specimen.
        ws.send_json({"type": "finish_capture", "write_checkin": True})
        finished = ws.receive_json()
        assert finished["type"] == "capture_finished"
        result = finished["result"]
        assert result["class_name"] == class_name
        assert result["specimens_captured"] == 2
        assert result["frames_used"] == 6
        assert result["checkin"] is not None
        assert result["checkin"]["quantity"] >= 1

    # onboarding actually ran: crops were written to the scratch crop cache
    import core.onboard_new_product as onboard_mod

    class_dir = os.path.join(onboard_mod.CROP_CACHE_DIR, class_name)
    assert os.path.isdir(class_dir)
    assert len(os.listdir(class_dir)) > 0

    events = store_mod.all_events()
    assert len(events) == 1
    assert events[0].event_type == "check_in"
    assert events[0].class_name == class_name


def test_training_mode_frame_before_name_confirmed_buffers_not_captures(ws_client):
    """Frames sent during the 'naming' phase must not be treated as
    specimen-capture frames -- capture_specimen_done before any name is
    confirmed should fail cleanly (Session.next_specimen() with no frames
    pushed into the actual capture loop yet)."""
    client, *_ = ws_client
    with client.websocket_connect("/ws/scan") as ws:
        ws.send_json({"type": "start", "mode": "training"})
        ws.receive_json()

        frame = _jpeg_b64(150)
        _send_frame(ws, frame, weight_g=None)  # buffered as a naming frame
        ws.send_json({"type": "capture_specimen_done"})
        err = ws.receive_json()
        assert err["type"] == "error"


def test_training_resolve_name_with_no_frames_is_an_error(ws_client):
    client, *_ = ws_client
    with client.websocket_connect("/ws/scan") as ws:
        ws.send_json({"type": "start", "mode": "training"})
        ws.receive_json()
        ws.send_json({"type": "resolve_name"})
        err = ws.receive_json()
        assert err["type"] == "error"
