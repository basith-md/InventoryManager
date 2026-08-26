"""Unit tests for usage/store.py -- the append-only SQLite external-API-call
ledger. Mirrors tests/unit/test_inventory_store.py's structure and isolation
pattern exactly (see that file's module docstring for the reload-chain
rationale); the only difference is the module chain being reloaded, since
usage.store also sits directly on core.paths.ML_ROOT.
"""
from __future__ import annotations

import importlib


def _fresh_store():
    import core.paths as paths_mod

    importlib.reload(paths_mod)
    import usage.store as store_mod

    importlib.reload(store_mod)
    return store_mod


def _record(store_mod, **overrides):
    from usage.models import ApiCallRecord

    kwargs = dict(source="openfoodfacts", operation="barcode_lookup", outcome="hit", query="012345")
    kwargs.update(overrides)
    return ApiCallRecord(**kwargs)


def test_record_call_returns_incrementing_ids(scratch_ml_root):
    store = _fresh_store()

    id1 = store.record_call(_record(store))
    id2 = store.record_call(_record(store))

    assert id2 > id1


def test_record_call_preserves_all_fields(scratch_ml_root):
    store = _fresh_store()

    new_id = store.record_call(
        _record(
            store,
            source="usda_fdc",
            operation="barcode_lookup",
            query="099988887777",
            outcome="error",
            http_status=500,
            latency_ms=123.4,
            error_message="boom",
        )
    )

    [stored] = store.recent_calls(limit=1)
    assert stored.id == new_id
    assert stored.source == "usda_fdc"
    assert stored.operation == "barcode_lookup"
    assert stored.query == "099988887777"
    assert stored.outcome == "error"
    assert stored.http_status == 500
    assert stored.latency_ms == 123.4
    assert stored.error_message == "boom"
    assert isinstance(stored.timestamp, float)


def test_record_call_fills_in_timestamp_when_omitted(scratch_ml_root):
    store = _fresh_store()

    store.record_call(_record(store, timestamp=None))

    [stored] = store.recent_calls(limit=1)
    assert stored.timestamp is not None
    assert stored.timestamp > 0


# -- summary() grouping math ------------------------------------------------

def test_summary_counts_per_source_and_outcome(scratch_ml_root):
    store = _fresh_store()

    store.record_call(_record(store, source="openfoodfacts", outcome="hit"))
    store.record_call(_record(store, source="openfoodfacts", outcome="hit"))
    store.record_call(_record(store, source="openfoodfacts", outcome="miss"))
    store.record_call(_record(store, source="openproductsfacts", outcome="miss"))
    store.record_call(_record(store, source="usda_fdc", outcome="not_configured"))
    store.record_call(_record(store, source="gemini", operation="identify_item", outcome="error"))

    result = store.summary()

    assert result["total_calls"] == 6
    assert result["by_source"]["openfoodfacts"] == {
        "hit": 2, "miss": 1, "error": 0, "not_configured": 0, "total": 3,
    }
    assert result["by_source"]["openproductsfacts"] == {
        "hit": 0, "miss": 1, "error": 0, "not_configured": 0, "total": 1,
    }
    assert result["by_source"]["usda_fdc"] == {
        "hit": 0, "miss": 0, "error": 0, "not_configured": 1, "total": 1,
    }
    assert result["by_source"]["gemini"] == {
        "hit": 0, "miss": 0, "error": 1, "not_configured": 0, "total": 1,
    }


def test_summary_with_no_calls_is_empty_but_well_shaped(scratch_ml_root):
    store = _fresh_store()

    result = store.summary()

    assert result == {"total_calls": 0, "by_source": {}}


def test_summary_since_restricts_to_calls_at_or_after_that_time(scratch_ml_root):
    store = _fresh_store()

    store.record_call(_record(store, source="openfoodfacts", outcome="hit", timestamp=1000.0))
    store.record_call(_record(store, source="openfoodfacts", outcome="miss", timestamp=2000.0))
    store.record_call(_record(store, source="openfoodfacts", outcome="hit", timestamp=3000.0))

    result = store.summary(since=2000.0)

    assert result["total_calls"] == 2
    assert result["by_source"]["openfoodfacts"]["hit"] == 1
    assert result["by_source"]["openfoodfacts"]["miss"] == 1


# -- recent_calls() filtering -------------------------------------------------

def test_recent_calls_most_recent_first(scratch_ml_root):
    store = _fresh_store()

    id1 = store.record_call(_record(store))
    id2 = store.record_call(_record(store))
    id3 = store.record_call(_record(store))

    records = store.recent_calls(limit=10)
    assert [r.id for r in records] == [id3, id2, id1]


def test_recent_calls_respects_limit(scratch_ml_root):
    store = _fresh_store()

    for _ in range(5):
        store.record_call(_record(store))

    records = store.recent_calls(limit=2)
    assert len(records) == 2


def test_recent_calls_limit_none_returns_everything(scratch_ml_root):
    store = _fresh_store()

    for _ in range(5):
        store.record_call(_record(store))

    records = store.recent_calls(limit=None)
    assert len(records) == 5


def test_recent_calls_filters_by_source(scratch_ml_root):
    store = _fresh_store()

    store.record_call(_record(store, source="openfoodfacts"))
    store.record_call(_record(store, source="usda_fdc"))
    store.record_call(_record(store, source="openfoodfacts"))

    records = store.recent_calls(limit=10, source="usda_fdc")
    assert len(records) == 1
    assert records[0].source == "usda_fdc"


def test_recent_calls_filters_by_outcome(scratch_ml_root):
    store = _fresh_store()

    store.record_call(_record(store, outcome="hit"))
    store.record_call(_record(store, outcome="miss"))
    store.record_call(_record(store, outcome="miss"))

    records = store.recent_calls(limit=10, outcome="miss")
    assert len(records) == 2
    assert all(r.outcome == "miss" for r in records)


def test_recent_calls_filters_by_source_and_outcome_together(scratch_ml_root):
    store = _fresh_store()

    store.record_call(_record(store, source="openfoodfacts", outcome="miss"))
    store.record_call(_record(store, source="openfoodfacts", outcome="hit"))
    store.record_call(_record(store, source="usda_fdc", outcome="miss"))

    records = store.recent_calls(limit=10, source="openfoodfacts", outcome="miss")
    assert len(records) == 1
    assert records[0].source == "openfoodfacts"
    assert records[0].outcome == "miss"


# -- error_calls() -----------------------------------------------------------

def test_error_calls_returns_only_errors_most_recent_first(scratch_ml_root):
    store = _fresh_store()

    store.record_call(_record(store, outcome="hit"))
    err1 = store.record_call(_record(store, outcome="error", error_message="first"))
    store.record_call(_record(store, outcome="miss"))
    err2 = store.record_call(_record(store, outcome="error", error_message="second"))

    records = store.error_calls(limit=10)
    assert [r.id for r in records] == [err2, err1]
    assert all(r.outcome == "error" for r in records)


def test_error_calls_respects_limit(scratch_ml_root):
    store = _fresh_store()

    for i in range(5):
        store.record_call(_record(store, outcome="error", error_message=str(i)))

    records = store.error_calls(limit=2)
    assert len(records) == 2


# -- schema idempotency --------------------------------------------------

def test_schema_created_idempotently(scratch_ml_root):
    """Same guarantee as inventory.store: repeatedly opening connections
    (each store call opens its own) must not error re-creating the
    table/indexes."""
    store = _fresh_store()

    store.record_call(_record(store))
    store.summary()
    store.record_call(_record(store))
    assert len(store.recent_calls(limit=10)) == 2
