"""Unit tests for core.barcode_lookup.lookup_barcode()'s three-source
fallback chain: Open Food Facts (OFF) -> Open Products Facts (OPF) -> USDA
FoodData Central (FDC). All three HTTP sources are mocked -- no real network
access -- via monkeypatching core.barcode_lookup.requests.get with a fake
that branches on which host is being hit.

Isolation note: core.barcode_lookup now imports usage.tracking.track_call,
which itself imports usage.store.record_call, which derives its DB path
from core.paths.ML_ROOT -- all plain module-level bindings computed once at
import time. Same hazard test_inventory_store.py's module docstring
describes for core.paths.ML_ROOT alone: a bare import in a later test
function would silently reuse whichever scratch root got cached from an
earlier test file. _fresh_barcode_lookup() below reloads the whole chain
(core.paths -> usage.store -> usage.tracking -> core.barcode_lookup) in that
dependency order, after scratch_ml_root has set this test's own
SCANNER_ML_ROOT, so every usage-ledger row this test's calls produce lands
in this test's own scratch db, not a stale one.
"""
from __future__ import annotations

import importlib


def _fresh_barcode_lookup():
    import core.paths as paths_mod

    importlib.reload(paths_mod)
    import usage.store as usage_store_mod

    importlib.reload(usage_store_mod)
    import usage.tracking as usage_tracking_mod

    importlib.reload(usage_tracking_mod)
    import core.barcode_lookup as bl_mod

    importlib.reload(bl_mod)
    return bl_mod, usage_store_mod


class _FakeResponse:
    def __init__(self, json_data, status_code=200):
        self._json_data = json_data
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"{self.status_code} error")

    def json(self):
        return self._json_data


def _off_hit_body(name="Canned Green Beans", categories=None):
    return {
        "status": 1,
        "product": {
            "product_name": name,
            "categories_tags": categories or ["en:canned-vegetables", "en:canned-green-beans"],
            "image_url": "https://example.com/photo.jpg",
            "quantity": "400 g",
        },
    }


_OFF_MISS_BODY = {"status": 0}
_OPF_MISS_BODY = {"status": 0}


def _make_fake_get(*, off=None, opf=None, usda=None, calls=None):
    """Builds a fake requests.get(url, ...) that branches on which host's
    being hit and returns the corresponding canned _FakeResponse, appending
    every call's URL to `calls` (if given) so a test can assert exactly
    which sources were actually contacted."""

    def fake_get(url, params=None, headers=None, timeout=None):
        if calls is not None:
            calls.append(url)
        if "openfoodfacts.org" in url:
            return off if off is not None else _FakeResponse(_OFF_MISS_BODY)
        if "openproductsfacts.org" in url:
            return opf if opf is not None else _FakeResponse(_OPF_MISS_BODY)
        if "api.nal.usda.gov" in url:
            return usda if usda is not None else _FakeResponse({"foods": []})
        raise AssertionError(f"Unexpected URL in test: {url}")

    return fake_get


# -- OFF hit short-circuits ------------------------------------------------

def test_off_hit_short_circuits_before_trying_others(scratch_ml_root, monkeypatch):
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    calls = []
    fake_get = _make_fake_get(off=_FakeResponse(_off_hit_body()), calls=calls)
    monkeypatch.setattr(bl.requests, "get", fake_get)

    result = bl.lookup_barcode("0123456789012", use_cache=False)

    assert result is not None
    assert result["source"] == "openfoodfacts"
    assert result["name"] == "Canned Green Beans"
    assert result["barcode"] == "0123456789012"
    assert result["off_quantity"] == "400 g"

    # Only OFF should have been contacted -- OPF and USDA never tried.
    assert len(calls) == 1
    assert "openfoodfacts.org" in calls[0]

    records = usage_store.recent_calls(limit=10)
    assert len(records) == 1
    assert records[0].source == "openfoodfacts"
    assert records[0].outcome == "hit"


# -- OFF miss falls to OPF -------------------------------------------------

def test_off_miss_falls_to_open_products_facts(scratch_ml_root, monkeypatch):
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    calls = []
    fake_get = _make_fake_get(
        off=_FakeResponse(_OFF_MISS_BODY),
        opf=_FakeResponse(_off_hit_body(name="Dish Soap", categories=["en:cleaning-products"])),
        calls=calls,
    )
    monkeypatch.setattr(bl.requests, "get", fake_get)

    result = bl.lookup_barcode("9998887776665", use_cache=False)

    assert result is not None
    assert result["source"] == "openproductsfacts"
    assert result["name"] == "Dish Soap"

    # Both OFF and OPF contacted, USDA never reached (OPF hit first).
    assert len(calls) == 2
    assert "openfoodfacts.org" in calls[0]
    assert "openproductsfacts.org" in calls[1]

    records = {r.source: r.outcome for r in usage_store.recent_calls(limit=10)}
    assert records["openfoodfacts"] == "miss"
    assert records["openproductsfacts"] == "hit"


# -- both miss falls to USDA FDC -------------------------------------------

def test_off_and_opf_miss_falls_to_usda_fdc(scratch_ml_root, monkeypatch):
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    barcode = "0445566778899"
    usda_body = {
        "foods": [
            {
                "description": "Whole Wheat Crackers",
                "gtinUpc": barcode,
                "brandedFoodCategory": "Crackers",
                "packageWeight": "8 oz",
            }
        ]
    }
    calls = []
    fake_get = _make_fake_get(
        off=_FakeResponse(_OFF_MISS_BODY),
        opf=_FakeResponse(_OPF_MISS_BODY),
        usda=_FakeResponse(usda_body),
        calls=calls,
    )
    monkeypatch.setattr(bl.requests, "get", fake_get)

    result = bl.lookup_barcode(barcode, use_cache=False)

    assert result is not None
    assert result["source"] == "usda_fdc"
    assert result["name"] == "Whole Wheat Crackers"
    assert result["category"] == "Crackers"
    assert result["off_quantity"] == "8 oz"
    assert result["barcode"] == barcode
    assert result["image_url"] is None

    assert len(calls) == 3

    outcomes = {r.source: r.outcome for r in usage_store.recent_calls(limit=10)}
    assert outcomes["openfoodfacts"] == "miss"
    assert outcomes["openproductsfacts"] == "miss"
    assert outcomes["usda_fdc"] == "hit"


# -- USDA fuzzy-match verification ------------------------------------------

def test_usda_fuzzy_match_with_wrong_gtin_is_discarded_as_a_miss(scratch_ml_root, monkeypatch):
    """/foods/search is a text search, not a barcode lookup -- a candidate
    whose gtinUpc doesn't actually match the barcode searched for must be
    discarded, not returned as a guessed product."""
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    barcode = "0111122223333"
    usda_body = {
        "foods": [
            {
                "description": "Some Unrelated Snack",
                "gtinUpc": "9999999999999",  # does NOT match the searched barcode
                "brandedFoodCategory": "Snacks",
            }
        ]
    }
    fake_get = _make_fake_get(
        off=_FakeResponse(_OFF_MISS_BODY),
        opf=_FakeResponse(_OPF_MISS_BODY),
        usda=_FakeResponse(usda_body),
    )
    monkeypatch.setattr(bl.requests, "get", fake_get)

    result = bl.lookup_barcode(barcode, use_cache=False)

    assert result is None

    outcomes = {r.source: r.outcome for r in usage_store.recent_calls(limit=10)}
    assert outcomes["usda_fdc"] == "miss"


def test_usda_gtin_match_tolerates_leading_zero_padding(scratch_ml_root, monkeypatch):
    """UPC-A codes are routinely zero-padded to EAN-13 length by different
    systems -- a genuine match shouldn't be rejected over that."""
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    barcode = "012345678905"  # UPC-A, 12 digits
    usda_body = {
        "foods": [
            {
                "description": "Padded GTIN Product",
                "gtinUpc": "0" + barcode,  # zero-padded to EAN-13 length
            }
        ]
    }
    fake_get = _make_fake_get(
        off=_FakeResponse(_OFF_MISS_BODY),
        opf=_FakeResponse(_OPF_MISS_BODY),
        usda=_FakeResponse(usda_body),
    )
    monkeypatch.setattr(bl.requests, "get", fake_get)

    result = bl.lookup_barcode(barcode, use_cache=False)

    assert result is not None
    assert result["name"] == "Padded GTIN Product"


# -- USDA skipped when not configured ---------------------------------------

def test_usda_skipped_and_marked_not_configured_without_api_key(scratch_ml_root, monkeypatch):
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.delenv("USDA_FDC_API_KEY", raising=False)
    monkeypatch.delenv("FDA_API_KEY", raising=False)

    calls = []
    fake_get = _make_fake_get(
        off=_FakeResponse(_OFF_MISS_BODY),
        opf=_FakeResponse(_OPF_MISS_BODY),
        calls=calls,
    )
    monkeypatch.setattr(bl.requests, "get", fake_get)

    result = bl.lookup_barcode("0555566667777", use_cache=False)

    assert result is None
    # No HTTP request to USDA at all -- only OFF and OPF were contacted.
    assert len(calls) == 2
    assert not any("usda.gov" in c for c in calls)

    outcomes = {r.source: r.outcome for r in usage_store.recent_calls(limit=10)}
    assert outcomes["usda_fdc"] == "not_configured"
    # not_configured records no real request latency.
    [usda_record] = [r for r in usage_store.recent_calls(limit=10) if r.source == "usda_fdc"]
    assert usda_record.latency_ms is None
    assert usda_record.http_status is None


# -- all three miss ----------------------------------------------------------

def test_all_three_sources_miss_returns_none(scratch_ml_root, monkeypatch):
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    fake_get = _make_fake_get(
        off=_FakeResponse(_OFF_MISS_BODY),
        opf=_FakeResponse(_OPF_MISS_BODY),
        usda=_FakeResponse({"foods": []}),
    )
    monkeypatch.setattr(bl.requests, "get", fake_get)

    result = bl.lookup_barcode("0999988887777", use_cache=False)

    assert result is None

    # Every source that was actually tried gets its own recorded row --
    # three misses, not silently zero.
    records = usage_store.recent_calls(limit=10)
    assert len(records) == 3
    assert {r.source for r in records} == {"openfoodfacts", "openproductsfacts", "usda_fdc"}
    assert all(r.outcome == "miss" for r in records)


# -- request-level errors are tracked distinctly, chain still proceeds -----

def test_off_request_error_is_tracked_as_error_and_chain_continues(scratch_ml_root, monkeypatch):
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    def flaky_get(url, params=None, headers=None, timeout=None):
        if "openfoodfacts.org" in url:
            raise ConnectionError("network is down")
        if "openproductsfacts.org" in url:
            return _FakeResponse(_off_hit_body(name="Backup Match"))
        raise AssertionError("USDA should not be reached")

    monkeypatch.setattr(bl.requests, "get", flaky_get)

    result = bl.lookup_barcode("0123123123123", use_cache=False)

    assert result is not None
    assert result["source"] == "openproductsfacts"

    outcomes = {r.source: r.outcome for r in usage_store.recent_calls(limit=10)}
    assert outcomes["openfoodfacts"] == "error"
    assert outcomes["openproductsfacts"] == "hit"
