"""System/e2e tests for streaming.session.Session in Training Mode: the
shared naming chain resolved synchronously up front, a human-paced
multi-specimen capture loop with no automatic early cutoff, one onboarding
call across every specimen's frames, and an optional inventory check-in.

Imports happen inside each test body, after scratch_ml_root has set
SCANNER_ML_ROOT -- see test_online_mode_e2e.py's module docstring for why.
"""
from __future__ import annotations

import importlib

import pytest


def _reload_ml_modules():
    """See test_online_mode_e2e.py's _reload_ml_modules() docstring: every
    ML_ROOT-derived path constant (PROFILE_PATH, DB_PATH, CROP_CACHE_DIR,
    _TMP_SCAN_DIR) is computed once at first import in the whole pytest
    session, so it must be refreshed against *this* test's scratch_ml_root
    by reloading each leaf module that computes one."""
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


def test_training_mode_naming_chain_resolves_via_barcode(scratch_ml_root, fake_frame, fake_classifier):
    _reload_ml_modules()
    from streaming.resolution_chain import slugify
    from streaming.session import Session

    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.5, "banana": 0.5})

    def detect_barcodes(f):
        return [{"type": "EAN13", "data": "2222222222222"}]

    def lookup_barcode(barcode, use_cache=True):
        return {"barcode": barcode, "name": "Canned Peas", "category": "Canned Vegetables"}

    session = Session(
        mode="training",
        classifier=classifier,
        station_id="station-1",
        detect_barcodes_fn=detect_barcodes,
        lookup_barcode_fn=lookup_barcode,
    )

    chain_result = session.resolve_name([fake_frame])

    assert chain_result.status == "resolved"
    assert chain_result.source == "barcode"
    assert chain_result.class_name == slugify("Canned Peas")  # exact product name, not the broad category
    assert session.get_naming_suggestion() is chain_result


def test_training_mode_capture_no_early_cutoff_and_onboards_all_specimens(
    scratch_ml_root, fake_frame, fake_classifier, monkeypatch
):
    inv_store, _ = _reload_ml_modules()
    import modes.training_mode as training_mode
    from streaming.session import Session

    # Confident enough that, in Online Mode, this would AUTO_ACCEPT
    # mid-capture -- Training Mode must ignore that entirely and keep
    # capturing until the human explicitly signals done.
    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.99, "banana": 0.01})

    session = Session(mode="training", classifier=classifier, station_id="station-1")
    session.confirm_name("apple")

    captured = {}

    def spy_onboard_frames(frames, class_name, weight_g):
        captured["frames"] = list(frames)
        captured["class_name"] = class_name
        captured["weight_g"] = weight_g
        return {"class_name": class_name, "accepted": len(frames), "rejected": 0, "frames_scanned": len(frames)}

    monkeypatch.setattr(training_mode, "onboard_frames", spy_onboard_frames)

    specimen1_frames = [fake_frame.copy() for _ in range(4)]
    specimen2_frames = [fake_frame.copy() for _ in range(3)]

    for f in specimen1_frames:
        session.push_frame(f, weight_g=100.0)
    session.next_specimen()

    for f in specimen2_frames:
        session.push_frame(f, weight_g=110.0)
    # Deliberately no next_specimen()/finish_capture() yet -- proves capture
    # doesn't auto-stop despite a would-be-confident mid-capture signal.
    assert session.get_results_feed() == []

    result = session.finish_capture()

    assert result["specimens_captured"] == 2
    assert result["frames_used"] == len(specimen1_frames) + len(specimen2_frames)
    assert result["total_weight_g"] == pytest.approx(210.0)
    assert result["checkin"] is None  # write_checkin defaults to off

    # the onboarding call ran across frames from ALL specimens combined
    assert captured["class_name"] == "apple"
    assert len(captured["frames"]) == len(specimen1_frames) + len(specimen2_frames)
    assert captured["weight_g"] == pytest.approx(210.0)

    assert session.get_results_feed() == [result]

    assert inv_store.all_events() == []  # no check-in written by default


def test_training_mode_optional_checkin_flag_on_and_off(
    scratch_ml_root, fake_frame, fake_classifier, monkeypatch
):
    import numpy as np

    inv_store, wp = _reload_ml_modules()
    import core.quantity as quantity_mod
    import modes.training_mode as training_mode
    from streaming.session import Session

    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.9, "banana": 0.1})

    def fake_onboard_frames(frames, class_name, weight_g):
        return {"class_name": class_name, "accepted": len(frames), "rejected": 0}

    monkeypatch.setattr(training_mode, "onboard_frames", fake_onboard_frames)

    # --- flag off (default): no ledger write ---
    session_off = Session(mode="training", classifier=classifier, station_id="station-1")
    session_off.confirm_name("apple")
    session_off.push_frame(fake_frame, weight_g=100.0)
    result_off = session_off.finish_capture()
    assert result_off["checkin"] is None
    assert inv_store.all_events() == []

    # --- flag on: writes a check-in event with a cross-validated quantity ---
    profiles: dict = {}
    wp.add_samples(profiles, "apple", [95, 100, 105, 98, 102], source=wp.SOURCE_ONBOARDING)  # median 100
    wp.save_profiles(profiles)

    fake_instances = [{"crop_bgr": np.zeros((8, 8, 3), dtype=np.uint8)} for _ in range(2)]
    monkeypatch.setattr(quantity_mod, "find_instances", lambda image_bgr: fake_instances)

    session_on = Session(mode="training", classifier=classifier, station_id="station-1")
    session_on.confirm_name("apple")
    for f in [fake_frame.copy() for _ in range(2)]:
        session_on.push_frame(f, weight_g=100.0)
    session_on.next_specimen()
    for f in [fake_frame.copy() for _ in range(2)]:
        session_on.push_frame(f, weight_g=100.0)

    result_on = session_on.finish_capture(write_checkin=True)

    assert result_on["checkin"] is not None
    assert result_on["checkin"]["quantity"] == 2  # 200g total / 100g median, agrees with vision's count of 2
    assert result_on["checkin"]["quantity_detail"].count_source == "vision_weight_agreement"

    events = inv_store.all_events()
    assert len(events) == 1
    assert events[0].event_type == "check_in"
    assert events[0].class_name == "apple"
    assert events[0].quantity == 2
    assert events[0].weight_g == pytest.approx(200.0)
