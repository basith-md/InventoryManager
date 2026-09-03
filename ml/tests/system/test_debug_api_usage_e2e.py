"""End-to-end HTTP tests for the /debug/api-usage* endpoints in
api/server.py, exercised through FastAPI's TestClient against the real app
-- not just usage.store's functions directly. Mirrors
tests/system/test_inventory_api_e2e.py's structure and isolation fixture
almost exactly; see that file's module docstring for the full rationale on
why the reload chain (core.paths -> ... -> api.server) is required here.

Test data is seeded by calling usage.store.record_call() directly (there's
no POST endpoint for this ledger -- it's populated internally by tracked
external API calls, e.g. core.barcode_lookup.lookup_barcode()), then the
GET endpoints are exercised through the real HTTP layer to confirm a
recorded call surfaces correctly end to end.
"""
from __future__ import annotations

import csv
import importlib
import io
import os

import pytest


@pytest.fixture(scope="module")
def api_client(tmp_path_factory):
    root = tmp_path_factory.mktemp("api_usage_api_root")
    os.makedirs(os.path.join(root, "cache"), exist_ok=True)
    os.makedirs(os.path.join(root, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(root, "static"), exist_ok=True)

    old_value = os.environ.get("SCANNER_ML_ROOT")
    os.environ["SCANNER_ML_ROOT"] = str(root)
    try:
        import core.paths as paths_mod

        importlib.reload(paths_mod)

        import inventory.store as inv_store_mod

        importlib.reload(inv_store_mod)

        import usage.store as usage_store_mod

        importlib.reload(usage_store_mod)

        import usage.tracking as usage_tracking_mod

        importlib.reload(usage_tracking_mod)

        import api.server as server_mod

        importlib.reload(server_mod)

        from fastapi.testclient import TestClient

        with TestClient(server_mod.app) as client:
            yield client, usage_store_mod
    finally:
        if old_value is None:
            os.environ.pop("SCANNER_ML_ROOT", None)
        else:
            os.environ["SCANNER_ML_ROOT"] = old_value


def _seed(usage_store_mod, **overrides):
    from usage.models import ApiCallRecord

    kwargs = dict(source="openfoodfacts", operation="barcode_lookup", outcome="hit", query="012345")
    kwargs.update(overrides)
    return usage_store_mod.record_call(ApiCallRecord(**kwargs))


def test_recorded_call_shows_up_in_summary(api_client):
    client, usage_store_mod = api_client
    _seed(usage_store_mod, source="openfoodfacts", outcome="hit")
    _seed(usage_store_mod, source="openfoodfacts", outcome="miss")
    _seed(usage_store_mod, source="usda_fdc", outcome="not_configured")

    resp = client.get("/debug/api-usage")
    assert resp.status_code == 200
    body = resp.json()

    assert "all_time" in body and "last_24h" in body
    off = body["all_time"]["by_source"]["openfoodfacts"]
    assert off["hit"] >= 1
    assert off["miss"] >= 1
    usda = body["all_time"]["by_source"]["usda_fdc"]
    assert usda["not_configured"] >= 1

    # A call recorded "now" (default timestamp) must also appear in the
    # last_24h breakdown -- that's the whole point of that field.
    off_24h = body["last_24h"]["by_source"]["openfoodfacts"]
    assert off_24h["hit"] >= 1


def test_since_hours_param_adds_a_third_breakdown(api_client):
    client, usage_store_mod = api_client
    _seed(usage_store_mod, source="gemini", operation="identify_item", outcome="error")

    resp = client.get("/debug/api-usage?since_hours=1")
    assert resp.status_code == 200
    body = resp.json()
    assert body["since_hours"] == 1
    assert "since_hours_summary" in body
    assert body["since_hours_summary"]["by_source"]["gemini"]["error"] >= 1


def test_recent_endpoint_returns_most_recent_first_and_full_shape(api_client):
    client, usage_store_mod = api_client
    _seed(usage_store_mod, source="openproductsfacts", operation="barcode_lookup", outcome="miss", query="0555")

    resp = client.get("/debug/api-usage/recent?limit=5")
    assert resp.status_code == 200
    records = resp.json()
    assert len(records) > 0
    latest = records[0]
    for key in ("id", "timestamp", "source", "operation", "query", "outcome", "http_status", "latency_ms", "error_message"):
        assert key in latest


def test_recent_endpoint_filters_by_source_and_outcome(api_client):
    client, usage_store_mod = api_client
    _seed(usage_store_mod, source="usda_fdc", operation="barcode_lookup", outcome="miss", query="0777")

    resp = client.get("/debug/api-usage/recent?source=usda_fdc&outcome=miss&limit=10")
    assert resp.status_code == 200
    records = resp.json()
    assert len(records) >= 1
    assert all(r["source"] == "usda_fdc" and r["outcome"] == "miss" for r in records)


def test_errors_endpoint_returns_only_errors(api_client):
    client, usage_store_mod = api_client
    _seed(usage_store_mod, source="gemini", operation="identify_item", outcome="error", error_message="timeout")

    resp = client.get("/debug/api-usage/errors")
    assert resp.status_code == 200
    records = resp.json()
    assert len(records) >= 1
    assert all(r["outcome"] == "error" for r in records)
    assert any(r["error_message"] == "timeout" for r in records)


def test_export_csv_contains_full_log(api_client):
    client, usage_store_mod = api_client
    _seed(usage_store_mod, source="openfoodfacts", operation="barcode_lookup", outcome="hit", query="0999900001111")

    resp = client.get("/debug/api-usage/export.csv")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/csv")

    reader = csv.reader(io.StringIO(resp.text))
    rows = list(reader)
    header, data_rows = rows[0], rows[1:]
    assert header == [
        "id", "timestamp", "datetime", "source", "operation", "query", "outcome", "http_status", "latency_ms", "error_message",
    ]
    assert len(data_rows) >= 1
    queries_in_export = {row[5] for row in data_rows}
    assert "0999900001111" in queries_in_export

    # `datetime` is a human-readable rendering of the same `timestamp` --
    # not just a raw epoch number dumped into a spreadsheet (a live
    # complaint: "the api usage logs does not have ... datetime").
    row = next(r for r in data_rows if r[5] == "0999900001111")
    assert row[2]  # non-empty ISO datetime string
    assert "T" in row[2]  # ISO 8601
