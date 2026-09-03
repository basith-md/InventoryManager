"""System/e2e tests for streaming.session.Session in Online Mode: a
continuous push_frame()/push_weight() stream, segmented by
streaming.boundary.BoundaryDetector into per-item windows, each resolved
through the shared naming chain (streaming/resolution_chain.py) and
core.quantity's cross-validation, landing either straight in the results
feed (auto-resolved) or in the pending tray (needs a human tap).

Imports of streaming.session (and everything it pulls in -- core.paths,
core.weight_profile, inventory.store, etc, all of which read
core.paths.ML_ROOT at their own first import) happen inside each test body,
after the scratch_ml_root fixture has set SCANNER_ML_ROOT, per this
repo's established convention (see tests/system/test_barcode_weight_wiring.py's
module docstring for the full rationale).
"""
from __future__ import annotations

import importlib

import numpy as np
import pytest


def _reload_ml_modules():
    """core.paths.ML_ROOT (and every other module's own ML_ROOT-derived
    path constant -- PROFILE_PATH, DB_PATH, CROP_CACHE_DIR, _TMP_SCAN_DIR)
    is computed once at first import in the whole pytest session. If an
    earlier test file already imported any of these before this test's
    scratch_ml_root fixture set SCANNER_ML_ROOT, a bare import would
    silently reuse that earlier scratch root instead of this test's own --
    see tests/system/test_barcode_weight_wiring.py's module docstring for
    the full explanation. Reloading each leaf module (not the higher-level
    modes/session modules that merely hold references to them) is enough:
    reload mutates a module's namespace in place, so anything that did
    `from inventory import store as inv_store` (a module reference) sees
    the update automatically, and anything holding a direct function
    reference (e.g. `from modes._onboard_bridge import onboard_frames`)
    still reads the same, now-updated, module globals dict at call time."""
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

    return store_mod, wp_mod


def test_online_mode_single_item_barcode_match_writes_one_event(
    scratch_ml_root, fake_frame, fake_classifier
):
    inv_store, _ = _reload_ml_modules()
    from streaming.resolution_chain import slugify
    from streaming.session import Session

    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.5, "banana": 0.5})

    def detect_barcodes(frame):
        return [{"type": "EAN13", "data": "1111111111111"}]

    def lookup_barcode(barcode, use_cache=True):
        assert barcode == "1111111111111"
        return {"barcode": barcode, "name": "Canned Green Beans", "category": "Canned Vegetables"}

    session = Session(
        mode="online",
        classifier=classifier,
        station_id="station-1",
        direction="check_in",
        detect_barcodes_fn=detect_barcodes,
        lookup_barcode_fn=lookup_barcode,
        boundary_kwargs={"coalesce_window_s": 1.0, "detect_barcodes_fn": detect_barcodes},
    )

    ts = 0.0
    for _ in range(3):
        session.push_frame(fake_frame, weight_g=None, timestamp=ts)
        ts += 0.1
    # advance past the coalescing window with no new trigger -- flushes the event
    session.push_frame(fake_frame, weight_g=None, timestamp=ts + 2.0)

    results = session.get_results_feed()
    assert len(results) == 1
    item = results[0]
    # class_name is the exact product name, not the (deliberately broad,
    # vision-training-only) category -- see resolution_chain.py's barcode
    # branch: a barcode already IS exact-SKU identity, so it should say
    # what the product actually is, not settle for its shelf grouping.
    assert item.class_name == slugify("Canned Green Beans")
    assert item.source == "barcode_match"
    assert item.auto is True
    assert item.quantity == 1
    assert session.get_pending_tray() == []

    # a redundant flush() after everything already settled must be a no-op
    session.flush()
    assert session.get_results_feed() == results

    events = inv_store.all_events()
    assert len(events) == 1
    assert events[0].event_type == "check_in"
    assert events[0].class_name == slugify("Canned Green Beans")
    assert events[0].quantity == 1
    assert events[0].barcode == "1111111111111"


def test_online_mode_barcode_falls_back_to_specific_category_when_no_name(
    scratch_ml_root, fake_frame, fake_classifier
):
    """None of the four real barcode sources actually return a product
    without a name (OFF/OPF/USDA/UPCitemdb all treat a missing name as a
    miss) -- but the fallback chain in resolution_chain.py's barcode branch
    (name -> specific_category -> category -> "unknown_item") should still
    behave correctly if a source ever did, rather than silently landing on
    the broad category as its only option."""
    inv_store, _ = _reload_ml_modules()
    from streaming.resolution_chain import slugify
    from streaming.session import Session

    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.5, "banana": 0.5})

    def detect_barcodes(frame):
        return [{"type": "EAN13", "data": "3333333333333"}]

    def lookup_barcode(barcode, use_cache=True):
        return {
            "barcode": barcode,
            "category": "Plant Based Foods",
            "specific_category": "Potato Crisps",
        }  # no "name" -- the fallback case

    session = Session(
        mode="online",
        classifier=classifier,
        station_id="station-1",
        direction="check_in",
        detect_barcodes_fn=detect_barcodes,
        lookup_barcode_fn=lookup_barcode,
        boundary_kwargs={"coalesce_window_s": 1.0, "detect_barcodes_fn": detect_barcodes},
    )

    ts = 0.0
    for _ in range(3):
        session.push_frame(fake_frame, weight_g=None, timestamp=ts)
        ts += 0.1
    session.push_frame(fake_frame, weight_g=None, timestamp=ts + 2.0)

    results = session.get_results_feed()
    assert len(results) == 1
    assert results[0].class_name == slugify("Potato Crisps")  # specific_category, not the broad category


def test_online_mode_second_item_frames_accepted_while_first_pending(
    scratch_ml_root, fake_classifier, monkeypatch
):
    """The core non-blocking claim: pushing frames for a brand new item
    must not wait on, or be affected by, an earlier item still sitting
    unresolved in the pending tray."""
    inv_store, _ = _reload_ml_modules()
    from streaming import gemini_fallback
    from streaming.resolution_chain import slugify
    from streaming.session import Session

    def fake_identify(frames, category_list, weight_g=None, **kwargs):
        raise gemini_fallback.GeminiNotConfiguredError("no api key in test env")

    monkeypatch.setattr(gemini_fallback, "identify_item", fake_identify)

    # Uniform-ish distribution across 3 classes -> vision never clears the
    # CONFIRM threshold on its own, so item 1 (unrecognized barcode) must
    # fall all the way through to the Gemini fallback.
    classifier = fake_classifier(
        classes=["mystery1", "mystery2", "mystery3"],
        fixed_probs={"mystery1": 1 / 3, "mystery2": 1 / 3, "mystery3": 1 / 3},
    )

    def frame(value):
        return np.full((64, 64, 3), value, dtype=np.uint8)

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
        return None  # item 1's barcode: unrecognized by OFF

    session = Session(
        mode="online",
        classifier=classifier,
        station_id="station-1",
        direction="check_in",
        detect_barcodes_fn=detect_barcodes,
        lookup_barcode_fn=lookup_barcode,
        boundary_kwargs={"coalesce_window_s": 1.0, "detect_barcodes_fn": detect_barcodes},
    )

    item1_frame = frame(50)
    session.push_frame(item1_frame, timestamp=0.0)
    session.push_frame(item1_frame, timestamp=0.1)
    session.push_frame(item1_frame, timestamp=0.2)
    # advance past the coalescing window, same barcode (no new trigger) -- flushes item 1's event
    session.push_frame(item1_frame, timestamp=1.5)

    tray = session.get_pending_tray()
    assert len(tray) == 1
    pending_item1 = tray[0]
    assert pending_item1.reason == "needs_human"  # Gemini unavailable -> no suggestion at all
    assert session.get_results_feed() == []

    # --- item 2's frames get pushed WITHOUT resolving item 1 first ---
    item2_frame = frame(200)
    session.push_frame(item2_frame, timestamp=10.0)  # new barcode -> triggers
    session.push_frame(item2_frame, timestamp=10.1)
    session.push_frame(item2_frame, timestamp=12.5)  # past coalescing window -- flushes item 2's event

    # item 1 is completely untouched: still exactly one pending entry, unresolved
    tray_after = session.get_pending_tray()
    assert len(tray_after) == 1
    assert tray_after[0].item_id == pending_item1.item_id
    assert tray_after[0].reason == "needs_human"

    # item 2 resolved entirely on its own, independently, via barcode auto-match
    results = session.get_results_feed()
    assert len(results) == 1
    assert results[0].source == "barcode_match"
    assert results[0].auto is True
    assert results[0].class_name == slugify("Canned Corn")  # exact product name, not the broad category

    events = inv_store.all_events()
    assert len(events) == 1  # only item 2 has committed a ledger row so far
    assert events[0].event_type == "check_in"

    # --- now resolve item 1 via the tray -- a human types in a name ---
    resolved1 = session.confirm_pending_item(pending_item1.item_id, class_name="mystery item")
    assert resolved1.class_name == slugify("mystery item")
    assert resolved1.auto is False
    assert session.get_pending_tray() == []
    assert len(session.get_results_feed()) == 2

    events_after = inv_store.all_events()
    assert len(events_after) == 2


def test_online_mode_same_class_bag_quantity_flows_to_inventory_event(
    scratch_ml_root, fake_classifier, monkeypatch
):
    """A weight consistent with N units of an already-profiled class:
    core.quantity.resolve_quantity()'s cross-validated count must flow all
    the way through to the written inventory event's quantity field."""
    inv_store, wp = _reload_ml_modules()
    import core.quantity as quantity_mod
    from streaming.session import Session

    profiles: dict = {}
    wp.add_samples(profiles, "apple", [148, 150, 152, 149, 151], source=wp.SOURCE_ONBOARDING)  # median 150
    wp.save_profiles(profiles)

    n_items = 4
    total_weight_g = 150.0 * n_items  # 600g -- exact agreement with vision's count

    fake_instances = [{"crop_bgr": np.zeros((8, 8, 3), dtype=np.uint8)} for _ in range(n_items)]
    monkeypatch.setattr(quantity_mod, "find_instances", lambda image_bgr: fake_instances)

    classifier = fake_classifier(classes=["apple", "other"], fixed_probs={"apple": 0.95, "other": 0.05})

    def no_barcodes(frame):
        return []

    session = Session(
        mode="online",
        classifier=classifier,
        station_id="station-1",
        direction="check_in",
        detect_barcodes_fn=no_barcodes,
        lookup_barcode_fn=lambda b, use_cache=True: None,
        boundary_kwargs={
            "settle_window": 3,
            "settle_tolerance_g": 2.0,
            "weight_min_change_g": 10.0,
            "coalesce_window_s": 1.0,
            "detect_barcodes_fn": no_barcodes,
        },
    )

    frame = np.full((64, 64, 3), 128, dtype=np.uint8)

    ts = 0.0
    for w in [total_weight_g - 1, total_weight_g + 1, total_weight_g]:
        session.push_frame(frame, weight_g=w, timestamp=ts)
        ts += 0.1
    # advance past the coalescing window with no further trigger -- flushes the event
    session.push_frame(frame, weight_g=total_weight_g, timestamp=ts + 2.0)

    results = session.get_results_feed()
    assert len(results) == 1
    item = results[0]
    assert item.class_name == "apple"
    assert item.quantity == n_items
    assert item.quantity_detail is not None
    assert item.quantity_detail.count_source == "vision_weight_agreement"
    assert item.quantity_detail.derived_unit_weight_g == pytest.approx(150.0)

    events = inv_store.all_events()
    assert len(events) == 1
    assert events[0].quantity == n_items
    assert events[0].weight_g == pytest.approx(total_weight_g)
    assert events[0].class_name == "apple"


def test_online_mode_barcode_match_with_parseable_off_quantity_adds_weight_sample(
    scratch_ml_root, fake_frame, fake_classifier
):
    """A barcode match's contribution to the weight profile from Open Food
    Facts' own declared package weight (product["off_quantity"]) -- ported
    into modes.online_mode._add_off_quantity_as_weight_sample() from the
    now-retired scan_pipeline.process_scan(), which used to be the only
    thing exercising this path (see the old
    tests/system/test_barcode_weight_wiring.py, retired alongside it). Goes
    through Session.push_frame() end to end, same as
    test_online_mode_single_item_barcode_match_writes_one_event above, so
    this proves the real /ws/scan-facing path adds the sample, not just the
    helper function in isolation."""
    inv_store, wp = _reload_ml_modules()
    from streaming.resolution_chain import slugify
    from streaming.session import Session

    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.5, "banana": 0.5})

    def detect_barcodes(frame):
        return [{"type": "EAN13", "data": "0000000000001"}]

    def lookup_barcode(barcode, use_cache=True):
        assert barcode == "0000000000001"
        return {
            "barcode": barcode,
            "name": "Test Canned Beans",
            "category": "canned-beans",
            "image_url": None,  # no OFF photo -- keeps this test network-free
            "off_quantity": "400 g",
        }

    session = Session(
        mode="online",
        classifier=classifier,
        station_id="station-1",
        direction="check_in",
        detect_barcodes_fn=detect_barcodes,
        lookup_barcode_fn=lookup_barcode,
        boundary_kwargs={"coalesce_window_s": 1.0, "detect_barcodes_fn": detect_barcodes},
    )

    ts = 0.0
    for _ in range(3):
        session.push_frame(fake_frame, weight_g=None, timestamp=ts)
        ts += 0.1
    # advance past the coalescing window with no new trigger -- flushes the event
    session.push_frame(fake_frame, weight_g=None, timestamp=ts + 2.0)

    results = session.get_results_feed()
    assert len(results) == 1
    # The ledger's class_name is the exact product name now (see
    # resolution_chain.py's barcode branch); the weight profile below is
    # still correctly keyed by the broad category -- that grouping is
    # deliberate and unrelated to this change (see online_mode.py's
    # training_label split).
    assert results[0].class_name == slugify("Test Canned Beans")
    assert results[0].source == "barcode_match"

    profiles = wp.load_profiles()
    stats = wp.class_stats(profiles, slugify("canned-beans"))
    assert stats is not None
    assert stats.n == 1
    assert stats.mean == pytest.approx(400.0)
    samples = profiles[slugify("canned-beans")]["samples"]
    assert samples[-1]["source"] == "off_declared_weight"


def test_online_mode_barcode_match_with_unparseable_off_quantity_adds_no_sample(
    scratch_ml_root, fake_frame, fake_classifier
):
    """The negative case alongside the test above: a multipack off_quantity
    string that core.barcode_lookup.parse_off_quantity_to_grams() can't
    parse to a single mass must not land a bad sample in the weight
    profile."""
    inv_store, wp = _reload_ml_modules()
    from streaming.session import Session

    classifier = fake_classifier(classes=["snacks", "other"], fixed_probs={"snacks": 0.5, "other": 0.5})

    def detect_barcodes(frame):
        return [{"type": "EAN13", "data": "0000000000002"}]

    def lookup_barcode(barcode, use_cache=True):
        return {
            "barcode": barcode,
            "name": "Test Multipack Snacks",
            "category": "snacks",
            "image_url": None,
            "off_quantity": "6 x 100g",  # multipack -- should not parse
        }

    session = Session(
        mode="online",
        classifier=classifier,
        station_id="station-1",
        direction="check_in",
        detect_barcodes_fn=detect_barcodes,
        lookup_barcode_fn=lookup_barcode,
        boundary_kwargs={"coalesce_window_s": 1.0, "detect_barcodes_fn": detect_barcodes},
    )

    ts = 0.0
    for _ in range(3):
        session.push_frame(fake_frame, weight_g=None, timestamp=ts)
        ts += 0.1
    session.push_frame(fake_frame, weight_g=None, timestamp=ts + 2.0)

    results = session.get_results_feed()
    assert len(results) == 1
    assert results[0].source == "barcode_match"

    profiles = wp.load_profiles()
    assert wp.class_stats(profiles, "snacks") is None
