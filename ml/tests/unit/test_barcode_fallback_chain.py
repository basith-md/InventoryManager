"""Unit tests for core.barcode_lookup.lookup_barcode()'s fallback chain:
Open Food Facts (OFF) -> Open Products Facts (OPF) -> USDA FoodData Central
(FDC) -> UPCitemdb. All HTTP sources are mocked -- no real network access --
via monkeypatching core.barcode_lookup's module-level `_session` (a
requests.Session, reused across calls for connection pooling -- see that
module's docstring) `.get` method with a fake that branches on which host is
being hit.

OFF and OPF are queried CONCURRENTLY (see lookup_barcode()'s docstring), so
a test asserting which sources got contacted can rely on set/count checks
but NOT on the order two concurrently-fired calls land in `calls` --
thread completion order isn't guaranteed. USDA and UPCitemdb remain
strictly sequential, so ordering assertions involving those two are still
safe.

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
_UPCITEMDB_MISS_BODY = {"code": "OK", "total": 0, "items": []}


def _upcitemdb_hit_body(title="Generic Widget", category="Electronics > Accessories"):
    return {
        "code": "OK",
        "total": 1,
        "items": [
            {
                "title": title,
                "category": category,
                "images": ["https://example.com/widget.jpg"],
            }
        ],
    }


def _make_fake_get(*, off=None, opf=None, usda=None, upcitemdb=None, calls=None):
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
        if "api.upcitemdb.com" in url:
            return upcitemdb if upcitemdb is not None else _FakeResponse(_UPCITEMDB_MISS_BODY)
        raise AssertionError(f"Unexpected URL in test: {url}")

    return fake_get


# -- OFF hit wins priority even though OPF is queried concurrently --------

def test_off_hit_wins_priority_over_concurrently_queried_opf(scratch_ml_root, monkeypatch):
    """OFF and OPF are now fired concurrently (see lookup_barcode()'s
    docstring) rather than OPF only starting once OFF is confirmed to have
    missed -- so OPF DOES get contacted here too, its result is just not
    the one used, since OFF (higher priority) also came back with a hit.
    USDA/UPCitemdb, still strictly sequential and gated behind both OFF
    and OPF missing, are never reached."""
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    calls = []
    fake_get = _make_fake_get(off=_FakeResponse(_off_hit_body()), calls=calls)
    monkeypatch.setattr(bl._session, "get", fake_get)

    result = bl.lookup_barcode("0123456789012", use_cache=False)

    assert result is not None
    assert result["source"] == "openfoodfacts"
    assert result["name"] == "Canned Green Beans"
    assert result["barcode"] == "0123456789012"
    assert result["off_quantity"] == "400 g"

    # OFF and OPF both contacted (concurrently -- order not guaranteed);
    # USDA/UPCitemdb never reached.
    assert len(calls) == 2
    assert {("openfoodfacts.org" in c) for c in calls} == {True, False}
    assert not any("usda.gov" in c or "upcitemdb" in c for c in calls)

    outcomes = {r.source: r.outcome for r in usage_store.recent_calls(limit=10)}
    assert outcomes["openfoodfacts"] == "hit"
    assert outcomes["openproductsfacts"] == "miss"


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
    monkeypatch.setattr(bl._session, "get", fake_get)

    result = bl.lookup_barcode("9998887776665", use_cache=False)

    assert result is not None
    assert result["source"] == "openproductsfacts"
    assert result["name"] == "Dish Soap"

    # Both OFF and OPF contacted (concurrently -- order not guaranteed),
    # USDA never reached (OFF missed, OPF -- higher priority than USDA -- hit).
    assert len(calls) == 2
    assert any("openfoodfacts.org" in c for c in calls)
    assert any("openproductsfacts.org" in c for c in calls)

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
    monkeypatch.setattr(bl._session, "get", fake_get)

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
        # upcitemdb defaults to a miss too -- chain falls all the way through
    )
    monkeypatch.setattr(bl._session, "get", fake_get)

    result = bl.lookup_barcode(barcode, use_cache=False)

    assert result is None

    outcomes = {r.source: r.outcome for r in usage_store.recent_calls(limit=10)}
    assert outcomes["usda_fdc"] == "miss"
    assert outcomes["upcitemdb"] == "miss"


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
    monkeypatch.setattr(bl._session, "get", fake_get)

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
    monkeypatch.setattr(bl._session, "get", fake_get)

    result = bl.lookup_barcode("0555566667777", use_cache=False)

    assert result is None
    # No HTTP request to USDA at all -- OFF, OPF, and upcitemdb (unlike
    # USDA, it needs no key so it's still tried) were contacted.
    assert len(calls) == 3
    assert not any("usda.gov" in c for c in calls)

    outcomes = {r.source: r.outcome for r in usage_store.recent_calls(limit=10)}
    assert outcomes["usda_fdc"] == "not_configured"
    assert outcomes["upcitemdb"] == "miss"
    # not_configured records no real request latency.
    [usda_record] = [r for r in usage_store.recent_calls(limit=10) if r.source == "usda_fdc"]
    assert usda_record.latency_ms is None
    assert usda_record.http_status is None


# -- all four miss ----------------------------------------------------------

def test_all_four_sources_miss_returns_none(scratch_ml_root, monkeypatch):
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    fake_get = _make_fake_get(
        off=_FakeResponse(_OFF_MISS_BODY),
        opf=_FakeResponse(_OPF_MISS_BODY),
        usda=_FakeResponse({"foods": []}),
        upcitemdb=_FakeResponse(_UPCITEMDB_MISS_BODY),
    )
    monkeypatch.setattr(bl._session, "get", fake_get)

    result = bl.lookup_barcode("0999988887777", use_cache=False)

    assert result is None

    # Every source that was actually tried gets its own recorded row --
    # four misses, not silently zero.
    records = usage_store.recent_calls(limit=10)
    assert len(records) == 4
    assert {r.source for r in records} == {"openfoodfacts", "openproductsfacts", "usda_fdc", "upcitemdb"}
    assert all(r.outcome == "miss" for r in records)


# -- UPCitemdb: the general (non-food) fallback ------------------------------

def test_all_food_sources_miss_falls_to_upcitemdb(scratch_ml_root, monkeypatch):
    """The actual point of adding this source: a non-food item (nothing
    OFF/OPF/USDA would ever carry) still gets identified instead of the
    chain giving up and falling all the way to a slow Gemini vision call."""
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    calls = []
    fake_get = _make_fake_get(
        off=_FakeResponse(_OFF_MISS_BODY),
        opf=_FakeResponse(_OPF_MISS_BODY),
        usda=_FakeResponse({"foods": []}),
        upcitemdb=_FakeResponse(_upcitemdb_hit_body(title="Gaming Mouse", category="Electronics > Computer Accessories")),
        calls=calls,
    )
    monkeypatch.setattr(bl._session, "get", fake_get)

    result = bl.lookup_barcode("0444455556666", use_cache=False)

    assert result is not None
    assert result["source"] == "upcitemdb"
    assert result["name"] == "Gaming Mouse"
    assert result["category"] == "Electronics"  # first segment of the '>'-delimited hierarchy
    assert result["image_url"] == "https://example.com/widget.jpg"

    assert len(calls) == 4
    outcomes = {r.source: r.outcome for r in usage_store.recent_calls(limit=10)}
    assert outcomes["upcitemdb"] == "hit"


def test_upcitemdb_empty_items_is_a_miss(scratch_ml_root, monkeypatch):
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    fake_get = _make_fake_get(
        off=_FakeResponse(_OFF_MISS_BODY),
        opf=_FakeResponse(_OPF_MISS_BODY),
        usda=_FakeResponse({"foods": []}),
        upcitemdb=_FakeResponse(_UPCITEMDB_MISS_BODY),
    )
    monkeypatch.setattr(bl._session, "get", fake_get)

    result = bl.lookup_barcode("0333322221111", use_cache=False)

    assert result is None
    outcomes = {r.source: r.outcome for r in usage_store.recent_calls(limit=10)}
    assert outcomes["upcitemdb"] == "miss"


def test_upcitemdb_over_quota_response_is_tracked_as_error_not_miss(scratch_ml_root, monkeypatch):
    """The trial tier's rate-limit/bad-input responses come back as HTTP
    200 with a non-"OK" code, not a 4xx/5xx -- must not be misread as a
    clean "doesn't have this product"."""
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    over_quota_body = {"code": "OVER_QUOTA_DAILY", "message": "Daily quota exceeded"}
    fake_get = _make_fake_get(
        off=_FakeResponse(_OFF_MISS_BODY),
        opf=_FakeResponse(_OPF_MISS_BODY),
        usda=_FakeResponse({"foods": []}),
        upcitemdb=_FakeResponse(over_quota_body),
    )
    monkeypatch.setattr(bl._session, "get", fake_get)

    result = bl.lookup_barcode("0222233334444", use_cache=False)

    assert result is None
    [upcitemdb_record] = [r for r in usage_store.recent_calls(limit=10) if r.source == "upcitemdb"]
    assert upcitemdb_record.outcome == "error"
    assert "Daily quota exceeded" in upcitemdb_record.error_message


def test_upcitemdb_hit_short_circuited_by_earlier_source(scratch_ml_root, monkeypatch):
    """upcitemdb is last in the chain -- an earlier hit means it's never
    contacted at all, same short-circuit behavior as OPF/USDA."""
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    calls = []
    fake_get = _make_fake_get(off=_FakeResponse(_off_hit_body()), calls=calls)
    monkeypatch.setattr(bl._session, "get", fake_get)

    result = bl.lookup_barcode("0123456789012", use_cache=False)

    assert result["source"] == "openfoodfacts"
    assert not any("upcitemdb" in c for c in calls)


# -- category granularity: broad (_simplify_category) vs specific ----------
# A live test scanned a real product (Boulder Canyon "Spicy Green Chili
# Flavored Kettle Style Potato Chips") and the ledger ended up calling it
# "Plant_Based_Foods" -- accurate but useless next to the actual name.
# _simplify_category() deliberately stays broad (vision-training/weight-
# profile grouping); _specific_category() and the name-first class_name
# priority below exist to fix the human-facing granularity without
# touching that.

_CHIPS_CATEGORIES_TAGS = [
    "en:plant-based-foods-and-beverages",
    "en:plant-based-foods",
    "en:snacks",
    "en:cereals-and-potatoes",
    "en:salty-snacks",
    "en:appetizers",
    "en:chips-and-fries",
    "en:potatoes-and-their-products",
    "en:crisps",
    "en:salty-snacks-made-from-potato",
    "en:potato-crisps",
]


def test_specific_category_picks_the_deepest_tag_unlike_simplify_category(scratch_ml_root):
    bl, _ = _fresh_barcode_lookup()

    broad = bl._simplify_category(_CHIPS_CATEGORIES_TAGS)
    specific = bl._specific_category(_CHIPS_CATEGORIES_TAGS)

    assert broad == "Plant Based Foods"
    assert specific == "Potato Crisps"


def test_specific_category_none_for_empty_tags(scratch_ml_root):
    bl, _ = _fresh_barcode_lookup()

    assert bl._specific_category([]) is None


def test_off_hit_carries_name_brand_and_both_category_granularities(scratch_ml_root, monkeypatch):
    bl, _ = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    body = {
        "status": 1,
        "product": {
            "product_name": "Spicy Green Chili Flavored Kettle Style Potato Chips",
            "brands": "Boulder Canyon, Boulder Canyon Authentic Foods",
            "categories_tags": _CHIPS_CATEGORIES_TAGS,
            "image_url": "https://example.com/chips.jpg",
            "quantity": "142 g",
        },
    }
    fake_get = _make_fake_get(off=_FakeResponse(body))
    monkeypatch.setattr(bl._session, "get", fake_get)

    result = bl.lookup_barcode("0708163275647", use_cache=False)

    assert result["name"] == "Spicy Green Chili Flavored Kettle Style Potato Chips"
    assert result["brand"] == "Boulder Canyon"  # first of the comma-separated list, not the redundant duplicate
    assert result["category"] == "Plant Based Foods"
    assert result["specific_category"] == "Potato Crisps"


def test_off_request_fields_include_brands(scratch_ml_root, monkeypatch):
    """A live test found `brands` was never even being requested from the
    API -- silently unavailable no matter what the product actually had."""
    bl, _ = _fresh_barcode_lookup()

    captured_params = {}

    def fake_get(url, params=None, headers=None, timeout=None):
        captured_params.update(params or {})
        return _FakeResponse(_OFF_MISS_BODY)

    monkeypatch.setattr(bl._session, "get", fake_get)
    bl.lookup_barcode("0999999999999", use_cache=False)

    assert "brands" in captured_params.get("fields", "")


# -- short-lived (10s) miss dedup across separate lookup_barcode() calls ----

def test_repeated_miss_within_window_skips_external_calls_entirely(scratch_ml_root, monkeypatch):
    """The same barcode re-detected a few seconds later (e.g. a separate
    boundary event for an item that's still in frame, or several retried
    scan attempts) shouldn't re-run all four sources from scratch -- a live
    test surfaced exactly this pattern."""
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    calls = []
    fake_get = _make_fake_get(
        off=_FakeResponse(_OFF_MISS_BODY),
        opf=_FakeResponse(_OPF_MISS_BODY),
        usda=_FakeResponse({"foods": []}),
        upcitemdb=_FakeResponse(_UPCITEMDB_MISS_BODY),
        calls=calls,
    )
    monkeypatch.setattr(bl._session, "get", fake_get)

    first = bl.lookup_barcode("0111199998888", use_cache=True)
    assert first is None
    assert len(calls) == 4  # one full pass

    second = bl.lookup_barcode("0111199998888", use_cache=True)
    assert second is None
    assert len(calls) == 4  # no new calls -- served from the recent-miss dedup

    # A different barcode is unaffected -- dedup is per-barcode.
    third = bl.lookup_barcode("0222299998888", use_cache=True)
    assert third is None
    assert len(calls) == 8


def test_repeated_miss_outside_window_re_queries(scratch_ml_root, monkeypatch):
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    calls = []
    fake_get = _make_fake_get(
        off=_FakeResponse(_OFF_MISS_BODY),
        opf=_FakeResponse(_OPF_MISS_BODY),
        usda=_FakeResponse({"foods": []}),
        upcitemdb=_FakeResponse(_UPCITEMDB_MISS_BODY),
        calls=calls,
    )
    monkeypatch.setattr(bl._session, "get", fake_get)

    fake_now = [1000.0]
    monkeypatch.setattr(bl.time, "time", lambda: fake_now[0])

    bl.lookup_barcode("0333399998888", use_cache=True)
    assert len(calls) == 4

    fake_now[0] += bl.RECENT_MISS_WINDOW_S + 1  # advance past the window
    bl.lookup_barcode("0333399998888", use_cache=True)
    assert len(calls) == 8  # window elapsed -- re-queried for real


def test_use_cache_false_bypasses_recent_miss_dedup_too(scratch_ml_root, monkeypatch):
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    calls = []
    fake_get = _make_fake_get(
        off=_FakeResponse(_OFF_MISS_BODY),
        opf=_FakeResponse(_OPF_MISS_BODY),
        usda=_FakeResponse({"foods": []}),
        upcitemdb=_FakeResponse(_UPCITEMDB_MISS_BODY),
        calls=calls,
    )
    monkeypatch.setattr(bl._session, "get", fake_get)

    bl.lookup_barcode("0444499998888", use_cache=True)
    assert len(calls) == 4

    bl.lookup_barcode("0444499998888", use_cache=False)
    assert len(calls) == 8  # use_cache=False means exactly that -- no dedup either


def test_a_hit_clears_any_recent_miss_record(scratch_ml_root, monkeypatch):
    """Not that it should matter in practice (a hit is served from the
    permanent cache from then on regardless), but a stale miss record
    shouldn't be able to shadow a now-real hit."""
    bl, usage_store = _fresh_barcode_lookup()
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-usda-key")

    barcode = "0555599998888"
    calls = []
    responses = {"n": 0}

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append(url)
        if "openfoodfacts.org" in url and responses["n"] > 0:
            return _FakeResponse(_off_hit_body(name="Now In Stock"))
        if "openfoodfacts.org" in url:
            return _FakeResponse(_OFF_MISS_BODY)
        if "openproductsfacts.org" in url:
            return _FakeResponse(_OPF_MISS_BODY)
        if "api.nal.usda.gov" in url:
            return _FakeResponse({"foods": []})
        if "api.upcitemdb.com" in url:
            return _FakeResponse(_UPCITEMDB_MISS_BODY)
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(bl._session, "get", fake_get)

    fake_now = [1000.0]
    monkeypatch.setattr(bl.time, "time", lambda: fake_now[0])

    assert bl.lookup_barcode(barcode, use_cache=True) is None
    responses["n"] = 1  # now OFF would find it
    fake_now[0] += bl.RECENT_MISS_WINDOW_S + 1  # advance the SAME fake clock past the window

    result = bl.lookup_barcode(barcode, use_cache=True)
    assert result is not None
    assert result["name"] == "Now In Stock"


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

    monkeypatch.setattr(bl._session, "get", flaky_get)

    result = bl.lookup_barcode("0123123123123", use_cache=False)

    assert result is not None
    assert result["source"] == "openproductsfacts"

    outcomes = {r.source: r.outcome for r in usage_store.recent_calls(limit=10)}
    assert outcomes["openfoodfacts"] == "error"
    assert outcomes["openproductsfacts"] == "hit"


# -- search_off_by_text(): OCR-driven text search fallback ------------------

def _off_search_body(*products):
    return {"products": list(products)}


def _search_product(code="", name="Boulder Canyon Kettle Chips", categories=None):
    return {
        "code": code,
        "product_name": name,
        "categories_tags": categories or ["en:snacks", "en:salty-snacks"],
        "brands": "Boulder Canyon",
        "image_url": "https://example.com/chips.jpg",
        "quantity": "142 g",
    }


def test_search_off_by_text_returns_top_result_unverified(scratch_ml_root, monkeypatch):
    bl, usage_store = _fresh_barcode_lookup()

    def fake_get(url, params=None, headers=None, timeout=None):
        assert "cgi/search.pl" in url
        assert params["search_terms"] == "boulder canyon kettle chips"
        return _FakeResponse(_off_search_body(_search_product(code="0708163275647")))

    monkeypatch.setattr(bl._session, "get", fake_get)

    result = bl.search_off_by_text("boulder canyon kettle chips")

    assert result is not None
    assert result["name"] == "Boulder Canyon Kettle Chips"
    assert result["verified_by_barcode"] is False

    records = usage_store.recent_calls(limit=10)
    assert len(records) == 1
    assert records[0].source == "openfoodfacts"
    assert records[0].outcome == "hit"


def test_search_off_by_text_verifies_against_detected_barcode(scratch_ml_root, monkeypatch):
    """A candidate among the search results carrying the exact barcode that
    was actually read off the packaging (just not recognized by
    lookup_barcode()'s own /product/{barcode} lookup) is as trustworthy as
    a real barcode hit -- promoted over the plain top result."""
    bl, usage_store = _fresh_barcode_lookup()

    products = [
        _search_product(code="1111111111111", name="Wrong Match"),
        _search_product(code="0708163275647", name="Correct Match"),
    ]

    def fake_get(url, params=None, headers=None, timeout=None):
        return _FakeResponse(_off_search_body(*products))

    monkeypatch.setattr(bl._session, "get", fake_get)

    result = bl.search_off_by_text("kettle chips", verify_barcode="0708163275647")

    assert result is not None
    assert result["name"] == "Correct Match"
    assert result["verified_by_barcode"] is True


def test_search_off_by_text_no_verification_when_no_candidate_matches(scratch_ml_root, monkeypatch):
    bl, usage_store = _fresh_barcode_lookup()

    def fake_get(url, params=None, headers=None, timeout=None):
        return _FakeResponse(_off_search_body(_search_product(code="9999999999999")))

    monkeypatch.setattr(bl._session, "get", fake_get)

    result = bl.search_off_by_text("kettle chips", verify_barcode="0708163275647")

    assert result is not None
    assert result["verified_by_barcode"] is False


def test_search_off_by_text_empty_results_is_a_miss(scratch_ml_root, monkeypatch):
    bl, usage_store = _fresh_barcode_lookup()

    monkeypatch.setattr(bl._session, "get", lambda *a, **k: _FakeResponse(_off_search_body()))

    result = bl.search_off_by_text("something nobody sells")

    assert result is None
    outcomes = {r.source: r.outcome for r in usage_store.recent_calls(limit=10)}
    assert outcomes["openfoodfacts"] == "miss"


def test_search_off_by_text_blank_query_short_circuits_with_no_request(scratch_ml_root, monkeypatch):
    bl, usage_store = _fresh_barcode_lookup()

    def fake_get(*a, **k):
        raise AssertionError("should not be called for a blank query")

    monkeypatch.setattr(bl._session, "get", fake_get)

    assert bl.search_off_by_text("") is None
    assert bl.search_off_by_text("   ") is None
    assert usage_store.recent_calls(limit=10) == []
