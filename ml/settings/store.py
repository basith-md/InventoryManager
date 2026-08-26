"""Runtime-configurable tuning settings, persisted as a small JSON file.

Right now this covers exactly one thing: the boundary-detection constants in
streaming/boundary.py (SettleDetector + BoundaryDetector), which used to be
hardcoded module-level defaults with no way to change them without editing
code and restarting the server. This store lets a human tune them at runtime
via GET/POST /admin/settings (api/server.py) and have new streaming sessions
(streaming/session.py) pick the new values up immediately -- no code change,
no restart.

Deliberately NOT SQLite: this is a handful of scalar values a human
occasionally tunes by hand, not a growing append-only log -- a single JSON
file at ML_ROOT/cache/settings.json, read-modify-write under a lock, is all
the concurrency this needs. Compare usage/store.py and inventory/store.py,
which really do need SQLite's write concurrency for many-writers-at-once
event logs; this module has one writer at a time, rarely.
"""
from __future__ import annotations

import json
import os
import threading

from core.paths import ML_ROOT
from streaming import boundary as boundary_mod

CACHE_DIR = os.path.join(ML_ROOT, "cache")
SETTINGS_PATH = os.path.join(CACHE_DIR, "settings.json")

_lock = threading.Lock()

# Every boundary-tuning constant, its hardcoded module default (the
# fallback used for any key not yet overridden in the JSON file), and a
# (min, max) validation bound. Bounds are deliberately generous but not
# unlimited -- e.g. tolerance_g shouldn't go negative, coalesce window
# shouldn't be able to swallow an entire session.
SETTINGS_SCHEMA: dict[str, dict] = {
    "settle_window": {
        "default": boundary_mod.SETTLE_WINDOW,
        "min": 2,
        "max": 50,
        "type": "int",
        "description": "How many consecutive weight readings in a row must agree before we call the scale 'settled'.",
    },
    "settle_tolerance_g": {
        "default": boundary_mod.SETTLE_TOLERANCE_G,
        "min": 0.0,
        "max": 500.0,
        "type": "float",
        "description": "How much a weight reading can wobble (in grams, +/- around the window's own mean) before we call it 'settled'.",
    },
    "weight_min_change_g": {
        "default": boundary_mod.WEIGHT_MIN_CHANGE_G,
        "min": 0.0,
        "max": 2000.0,
        "type": "float",
        "description": "How much the settled weight must differ from the last item's settled weight (in grams) to count as a new item, rather than the scale re-settling at essentially the same value.",
    },
    "visual_diff_threshold": {
        "default": boundary_mod.VISUAL_DIFF_THRESHOLD,
        "min": 0.0,
        "max": 255.0,
        "type": "float",
        "description": "How much consecutive camera frames must visually differ (mean pixel brightness difference, 0-255) before we treat the view as having changed.",
    },
    "coalesce_window_s": {
        "default": boundary_mod.COALESCE_WINDOW_S,
        "min": 0.05,
        "max": 30.0,
        "type": "float",
        "description": "How many seconds of grace we give near-simultaneous triggers (weight settling, visual change, a new barcode) to merge into one item boundary instead of firing twice.",
    },
}


def _cast(key: str, value):
    spec = SETTINGS_SCHEMA[key]
    try:
        if spec["type"] == "int":
            value = int(value)
        else:
            value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key!r} must be a {spec['type']}, got {value!r}") from None
    if not (spec["min"] <= value <= spec["max"]):
        raise ValueError(f"{key!r} must be between {spec['min']} and {spec['max']}, got {value}")
    return value


def _defaults() -> dict:
    return {key: spec["default"] for key, spec in SETTINGS_SCHEMA.items()}


def _load_raw() -> dict:
    if not os.path.exists(SETTINGS_PATH):
        return {}
    with open(SETTINGS_PATH) as f:
        return json.load(f)


def _save_raw(overrides: dict) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(SETTINGS_PATH, "w") as f:
        json.dump(overrides, f, indent=2)


def get_settings() -> dict:
    """Current effective settings: hardcoded boundary-module defaults, with
    any persisted overrides from settings.json layered on top. Missing keys
    (file doesn't exist yet, or was written by an older schema) silently
    fall back to their default rather than raising."""
    with _lock:
        overrides = _load_raw()
    result = _defaults()
    for key, value in overrides.items():
        if key in SETTINGS_SCHEMA:
            result[key] = value
    return result


def update_settings(partial: dict) -> dict:
    """Merge `partial` onto the current persisted overrides, validate every
    changed value against SETTINGS_SCHEMA's bounds, write the result, and
    return the full resulting effective settings. Raises ValueError (with a
    clear message) on an unknown key or an out-of-bounds/wrong-type value --
    nothing is written if any single field in the update is invalid."""
    unknown = [k for k in partial if k not in SETTINGS_SCHEMA]
    if unknown:
        raise ValueError(f"Unknown setting(s): {sorted(unknown)}")

    validated = {key: _cast(key, value) for key, value in partial.items()}

    with _lock:
        overrides = _load_raw()
        overrides.update(validated)
        _save_raw(overrides)

    return get_settings()


def reset_settings() -> dict:
    """Drop all persisted overrides, back to the boundary module's hardcoded
    defaults."""
    with _lock:
        _save_raw({})
    return get_settings()
