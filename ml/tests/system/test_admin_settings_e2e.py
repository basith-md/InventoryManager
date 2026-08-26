"""End-to-end tests for GET/POST /admin/settings in api/server.py, exercised
through FastAPI's TestClient against the real app -- mirrors
tests/system/test_debug_api_usage_e2e.py's structure and isolation fixture.

Also confirms the actual wiring promised in settings/store.py's docstring:
a settings change made through the HTTP endpoint is picked up by a
streaming.session.Session constructed *after* the change, by inspecting the
real BoundaryDetector/SettleDetector instance's attributes -- not just that
the HTTP call returned 200.
"""
from __future__ import annotations

import importlib
import os

import pytest


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    root = tmp_path
    os.makedirs(os.path.join(root, "cache"), exist_ok=True)
    os.makedirs(os.path.join(root, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(root, "static"), exist_ok=True)

    monkeypatch.setenv("SCANNER_ML_ROOT", str(root))

    import core.paths as paths_mod

    importlib.reload(paths_mod)

    import streaming.boundary as boundary_mod

    importlib.reload(boundary_mod)

    import settings.store as settings_mod

    importlib.reload(settings_mod)

    import streaming.session as session_mod

    importlib.reload(session_mod)

    import inventory.store as inv_store_mod

    importlib.reload(inv_store_mod)

    import usage.store as usage_store_mod

    importlib.reload(usage_store_mod)

    import api.server as server_mod

    importlib.reload(server_mod)

    from fastapi.testclient import TestClient

    with TestClient(server_mod.app) as client:
        yield client, settings_mod, session_mod


def test_get_settings_returns_defaults_and_schema(api_client):
    client, settings_mod, _ = api_client
    resp = client.get("/admin/settings")
    assert resp.status_code == 200
    body = resp.json()
    assert body["values"] == settings_mod.get_settings()
    for key in settings_mod.SETTINGS_SCHEMA:
        assert key in body["schema"]
        assert "min" in body["schema"][key]
        assert "max" in body["schema"][key]
        assert "description" in body["schema"][key]


def test_post_settings_updates_and_persists(api_client):
    client, settings_mod, _ = api_client
    resp = client.post("/admin/settings", json={"settle_tolerance_g": 9.0, "coalesce_window_s": 2.0})
    assert resp.status_code == 200
    body = resp.json()
    assert body["values"]["settle_tolerance_g"] == 9.0
    assert body["values"]["coalesce_window_s"] == 2.0

    # Persisted -- a fresh GET (or a fresh module read) sees it too.
    resp2 = client.get("/admin/settings")
    assert resp2.json()["values"]["settle_tolerance_g"] == 9.0


def test_post_settings_rejects_out_of_bounds_value(api_client):
    client, _, _ = api_client
    resp = client.post("/admin/settings", json={"settle_tolerance_g": -5.0})
    assert resp.status_code == 400


def test_reset_settings_endpoint(api_client):
    client, settings_mod, _ = api_client
    client.post("/admin/settings", json={"settle_window": 9})
    assert client.get("/admin/settings").json()["values"]["settle_window"] == 9

    resp = client.post("/admin/settings/reset")
    assert resp.status_code == 200
    assert resp.json()["values"] == settings_mod._defaults()


def test_settings_change_takes_effect_for_a_new_session(api_client, fake_classifier):
    """The real point of this whole feature: a POST /admin/settings change
    must actually reach a freshly-constructed streaming Session's
    BoundaryDetector/SettleDetector, not just be readable back over HTTP."""
    client, settings_mod, session_mod = api_client

    resp = client.post(
        "/admin/settings",
        json={
            "settle_window": 11,
            "settle_tolerance_g": 13.5,
            "weight_min_change_g": 42.0,
            "visual_diff_threshold": 77.0,
            "coalesce_window_s": 3.25,
        },
    )
    assert resp.status_code == 200

    classifier = fake_classifier(classes=["apple", "banana"])
    session = session_mod.Session(
        mode="online",
        classifier=classifier,
        station_id="station-1",
        direction="check_in",
    )

    boundary = session.boundary
    assert boundary is not None
    assert boundary.weight_min_change_g == 42.0
    assert boundary.visual_diff_threshold == 77.0
    assert boundary.coalesce_window_s == 3.25
    assert boundary._settle.window == 11
    assert boundary._settle.tolerance_g == 13.5
