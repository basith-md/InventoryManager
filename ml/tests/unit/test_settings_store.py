"""Unit tests for settings/store.py -- the JSON-file-backed boundary-tuning
settings store. Follows the scratch_ml_root + importlib.reload() isolation
pattern documented in tests/conftest.py: settings.store reads ML_ROOT (via
core.paths) at import time to compute SETTINGS_PATH, so a test that wants a
fresh scratch file must reload both core.paths and settings.store *after*
scratch_ml_root has set SCANNER_ML_ROOT, not import them at module top-level.
"""
from __future__ import annotations

import importlib
import os

import pytest


def _fresh_settings_store():
    import core.paths as paths_mod

    importlib.reload(paths_mod)

    import streaming.boundary as boundary_mod

    importlib.reload(boundary_mod)

    import settings.store as settings_mod

    importlib.reload(settings_mod)
    return settings_mod


def test_defaults_returned_when_no_file_exists_yet(scratch_ml_root):
    store = _fresh_settings_store()
    assert not os.path.exists(store.SETTINGS_PATH)

    values = store.get_settings()
    assert values == store._defaults()
    # Sanity: matches the actual hardcoded boundary.py constants.
    import streaming.boundary as boundary_mod

    assert values["settle_window"] == boundary_mod.SETTLE_WINDOW
    assert values["settle_tolerance_g"] == boundary_mod.SETTLE_TOLERANCE_G
    assert values["weight_min_change_g"] == boundary_mod.WEIGHT_MIN_CHANGE_G
    assert values["visual_diff_threshold"] == boundary_mod.VISUAL_DIFF_THRESHOLD
    assert values["coalesce_window_s"] == boundary_mod.COALESCE_WINDOW_S


def test_partial_update_merges_correctly(scratch_ml_root):
    store = _fresh_settings_store()

    result = store.update_settings({"settle_tolerance_g": 5.0})
    assert result["settle_tolerance_g"] == 5.0
    # Untouched keys keep their defaults.
    assert result["settle_window"] == store.SETTINGS_SCHEMA["settle_window"]["default"]

    # A second, different partial update doesn't clobber the first.
    result2 = store.update_settings({"coalesce_window_s": 2.5})
    assert result2["settle_tolerance_g"] == 5.0
    assert result2["coalesce_window_s"] == 2.5


def test_out_of_bounds_values_rejected(scratch_ml_root):
    store = _fresh_settings_store()

    with pytest.raises(ValueError):
        store.update_settings({"settle_tolerance_g": -1.0})

    with pytest.raises(ValueError):
        store.update_settings({"settle_window": 1})  # min is 2

    with pytest.raises(ValueError):
        store.update_settings({"visual_diff_threshold": 999.0})  # max is 255

    with pytest.raises(ValueError):
        store.update_settings({"not_a_real_setting": 1.0})

    # None of the rejected updates should have partially written anything.
    assert store.get_settings() == store._defaults()


def test_file_persists_across_a_fresh_get_settings_call(scratch_ml_root):
    store = _fresh_settings_store()
    store.update_settings({"settle_tolerance_g": 7.5, "settle_window": 8})
    assert os.path.exists(store.SETTINGS_PATH)

    # Simulate a fresh process reading the store back.
    store2 = _fresh_settings_store()
    values = store2.get_settings()
    assert values["settle_tolerance_g"] == 7.5
    assert values["settle_window"] == 8


def test_reset_settings_drops_overrides(scratch_ml_root):
    store = _fresh_settings_store()
    store.update_settings({"settle_tolerance_g": 42.0})
    assert store.get_settings()["settle_tolerance_g"] == 42.0

    reset_values = store.reset_settings()
    assert reset_values == store._defaults()
