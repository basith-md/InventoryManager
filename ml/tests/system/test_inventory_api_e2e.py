"""End-to-end HTTP tests for the /inventory/* endpoints in api/server.py,
exercised through FastAPI's TestClient against the real app -- not just the
inventory.store functions directly.

Isolation note: core/paths.py's ML_ROOT (and every path derived from it --
inventory/store.py's DB_PATH, api/server.py's STATIC_DIR, etc.) is a plain
module-level constant computed once at import time. Once a module has been
imported anywhere in the pytest process, a later test that only changes the
SCANNER_ML_ROOT env var and re-imports it gets the *same cached module
object* back with its *original* paths -- a plain import is a no-op after
the first time. Since this test file runs in the same pytest session as
tests/unit/test_inventory_store.py and tests/system/test_inventory_ledger_e2e.py
(which import core.paths / inventory.store first), this fixture explicitly
importlib.reload()s core.paths, inventory.store, and api.server (in that
dependency order) after setting its own SCANNER_ML_ROOT, so this file's
scratch root -- not whichever root happened to be cached from an earlier
test file -- is what api/server.py actually reads and writes.

api/server.py also mounts StaticFiles(directory=ML_ROOT/"static") at import
time, which raises if that directory doesn't exist -- so the fixture creates
it before importing/reloading api.server, same as tests/conftest.py's
scratch_ml_root fixture does for cache/ and checkpoints/.
"""
from __future__ import annotations

import csv
import importlib
import io
import os

import pytest


@pytest.fixture(scope="module")
def api_client(tmp_path_factory):
    root = tmp_path_factory.mktemp("inventory_api_root")
    os.makedirs(os.path.join(root, "cache"), exist_ok=True)
    os.makedirs(os.path.join(root, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(root, "static"), exist_ok=True)

    old_value = os.environ.get("SCANNER_ML_ROOT")
    os.environ["SCANNER_ML_ROOT"] = str(root)
    try:
        import core.paths as paths_mod

        importlib.reload(paths_mod)

        import inventory.store as store_mod

        importlib.reload(store_mod)

        import api.server as server_mod

        importlib.reload(server_mod)

        from fastapi.testclient import TestClient

        with TestClient(server_mod.app) as client:
            yield client
    finally:
        if old_value is None:
            os.environ.pop("SCANNER_ML_ROOT", None)
        else:
            os.environ["SCANNER_ML_ROOT"] = old_value


def test_check_in_creates_event_and_returns_current_stock(api_client):
    resp = api_client.post(
        "/inventory/check-in",
        json={"class_name": "canned_corn", "quantity": 6, "station_id": "front-desk"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["event_type"] == "check_in"
    assert body["class_name"] == "canned_corn"
    assert body["quantity"] == 6
    assert body["station_id"] == "front-desk"
    assert body["current_stock"] == 6
    assert isinstance(body["id"], int)
    assert isinstance(body["timestamp"], float)


def test_check_out_creates_event_and_nets_against_check_in(api_client):
    api_client.post(
        "/inventory/check-in",
        json={"class_name": "canned_peas", "quantity": 10, "station_id": "front-desk"},
    )
    resp = api_client.post(
        "/inventory/check-out",
        json={"class_name": "canned_peas", "quantity": 4, "station_id": "back-room"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["event_type"] == "check_out"
    assert body["current_stock"] == 6


def test_check_in_with_optional_fields(api_client):
    resp = api_client.post(
        "/inventory/check-in",
        json={
            "class_name": "cereal_box",
            "quantity": 2,
            "station_id": "front-desk",
            "barcode": "0123456789012",
            "weight_g": 850.0,
            "source": "barcode_match",
            "confidence": 0.99,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["barcode"] == "0123456789012"
    assert body["weight_g"] == 850.0
    assert body["source"] == "barcode_match"
    assert body["confidence"] == 0.99


def test_non_positive_quantity_is_rejected(api_client):
    resp = api_client.post(
        "/inventory/check-in",
        json={"class_name": "canned_corn", "quantity": 0, "station_id": "front-desk"},
    )
    assert resp.status_code == 400

    resp = api_client.post(
        "/inventory/check-out",
        json={"class_name": "canned_corn", "quantity": -3, "station_id": "front-desk"},
    )
    assert resp.status_code == 400


def test_get_current_reflects_all_recorded_classes(api_client):
    api_client.post(
        "/inventory/check-in",
        json={"class_name": "rice_5lb", "quantity": 20, "station_id": "front-desk"},
    )
    api_client.post(
        "/inventory/check-out",
        json={"class_name": "rice_5lb", "quantity": 5, "station_id": "front-desk"},
    )

    resp = api_client.get("/inventory/current")
    assert resp.status_code == 200
    stock = resp.json()
    assert stock["rice_5lb"] == 15
    # Classes touched by earlier tests in this module should still be present
    # too -- /inventory/current always reflects the full ledger.
    assert "canned_corn" in stock


def test_export_csv_contains_full_ledger(api_client):
    api_client.post(
        "/inventory/check-in",
        json={"class_name": "pasta_box", "quantity": 8, "station_id": "front-desk"},
    )

    resp = api_client.get("/inventory/export.csv")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/csv")

    reader = csv.reader(io.StringIO(resp.text))
    rows = list(reader)
    header, data_rows = rows[0], rows[1:]
    assert header == [
        "id", "timestamp", "station_id", "class_name", "barcode",
        "event_type", "quantity", "weight_g", "source", "confidence",
    ]
    assert len(data_rows) >= 1
    class_names_in_export = {row[3] for row in data_rows}
    assert "pasta_box" in class_names_in_export


def test_current_csv_matches_current_json(api_client):
    api_client.post(
        "/inventory/check-in",
        json={"class_name": "oats_canister", "quantity": 3, "station_id": "front-desk"},
    )

    json_resp = api_client.get("/inventory/current")
    csv_resp = api_client.get("/inventory/current.csv")

    assert csv_resp.status_code == 200
    assert csv_resp.headers["content-type"].startswith("text/csv")

    reader = csv.reader(io.StringIO(csv_resp.text))
    rows = list(reader)
    header, data_rows = rows[0], rows[1:]
    assert header == ["class_name", "current_stock"]

    csv_stock = {row[0]: int(row[1]) for row in data_rows}
    assert csv_stock == json_resp.json()
    assert csv_stock["oats_canister"] == 3
