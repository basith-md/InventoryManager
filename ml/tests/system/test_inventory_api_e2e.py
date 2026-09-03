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


def test_events_endpoint_returns_recent_rows_most_recent_first(api_client):
    api_client.post(
        "/inventory/check-in",
        json={"class_name": "events_test_item", "quantity": 3, "station_id": "front-desk"},
    )
    api_client.post(
        "/inventory/check-out",
        json={"class_name": "events_test_item", "quantity": 1, "station_id": "front-desk"},
    )

    resp = api_client.get("/inventory/events?class_name=events_test_item")
    assert resp.status_code == 200
    rows = resp.json()
    assert len(rows) == 2
    assert rows[0]["event_type"] == "check_out"
    assert rows[1]["event_type"] == "check_in"
    assert rows[0]["current_stock"] == 2


def test_events_endpoint_filters_by_event_type_and_station(api_client):
    api_client.post(
        "/inventory/check-in",
        json={"class_name": "filter_test_item", "quantity": 5, "station_id": "station-x"},
    )
    api_client.post(
        "/inventory/check-out",
        json={"class_name": "filter_test_item", "quantity": 2, "station_id": "station-y"},
    )

    check_ins = api_client.get("/inventory/events?class_name=filter_test_item&event_type=check_in").json()
    assert len(check_ins) == 1
    assert check_ins[0]["station_id"] == "station-x"

    station_y = api_client.get("/inventory/events?class_name=filter_test_item&station_id=station-y").json()
    assert len(station_y) == 1
    assert station_y[0]["event_type"] == "check_out"


def test_events_endpoint_respects_limit_and_rejects_bad_event_type(api_client):
    for _ in range(3):
        api_client.post(
            "/inventory/check-in",
            json={"class_name": "limit_test_item", "quantity": 1, "station_id": "front-desk"},
        )

    resp = api_client.get("/inventory/events?class_name=limit_test_item&limit=2")
    assert resp.status_code == 200
    assert len(resp.json()) == 2

    bad = api_client.get("/inventory/events?event_type=not_a_real_type")
    assert bad.status_code == 400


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


# -- purge-before: deliberately last in this file. api_client is module-
# scoped (one shared ledger across every test above), and this is the one
# endpoint in the whole API that actually deletes rows -- running it earlier
# would destroy fixture data later tests in this file still depend on.

def test_purge_before_ancient_cutoff_deletes_nothing(api_client):
    """Every row in this module's shared ledger was created "just now"
    during this test run -- a cutoff from 1970 should match none of them.
    Safe to run without disturbing other tests' data."""
    resp = api_client.post("/inventory/purge-before", json={"before_timestamp": 1.0})
    assert resp.status_code == 200
    assert resp.json() == {"deleted": 0}


def test_purge_before_actually_deletes_old_rows_only(api_client):
    import inventory.store as store_mod
    from inventory.models import InventoryEvent

    # A genuinely old row, inserted directly (the API always stamps
    # check-in/check-out with time.time(), so there's no HTTP-level way to
    # create one this old) -- and a fresh one via the real API, to prove
    # the cutoff is selective, not "delete everything".
    store_mod.append_event(InventoryEvent(
        station_id="front-desk", class_name="ancient_item", event_type="check_in", quantity=1, timestamp=100.0,
    ))
    api_client.post(
        "/inventory/check-in",
        json={"class_name": "fresh_item", "quantity": 1, "station_id": "front-desk"},
    )

    cutoff = 200.0  # after the ancient row, long before "now"
    resp = api_client.post("/inventory/purge-before", json={"before_timestamp": cutoff})
    assert resp.status_code == 200
    assert resp.json()["deleted"] >= 1  # at least ancient_item -- other tests' fixture data is all from "now"

    stock = api_client.get("/inventory/current").json()
    assert "ancient_item" not in stock
    assert stock.get("fresh_item") == 1  # untouched -- created after the cutoff
    # Unrelated data from earlier tests in this module survives too --
    # everything else here was created during this same test run.
    assert "oats_canister" in stock
