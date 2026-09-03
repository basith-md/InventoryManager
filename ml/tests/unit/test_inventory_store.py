"""Unit tests for inventory/store.py -- the append-only SQLite ledger.

Design note on negative stock: a class with more recorded check-outs than
check-ins is allowed and reported as a negative number rather than raised as
an error. At a small pantry, paperwork legitimately lags reality (stock goes
out the door before the receiving scan for a matching delivery is entered,
or a count correction is entered as a check-out against inventory that was
never formally checked in). Rejecting that would either lose the event
entirely or force an awkward workaround; reporting the true (possibly
negative) net and letting a human notice and reconcile it keeps the ledger
an honest record of what was actually scanned.

Import note: core.paths.ML_ROOT (and inventory.store.DB_PATH, derived from
it) is a plain module-level constant computed once at first import. A bare
`from inventory import store` in a *second* test function would silently
get back the module cached from the *first* test's scratch_ml_root, pointed
at that first test's (already torn-down) tmp_path -- not this test's. Each
test below goes through _fresh_store(), which explicitly reloads core.paths
then inventory.store after scratch_ml_root has set this test's own
SCANNER_ML_ROOT, so DB_PATH always matches the fixture that's actually
active for that test.
"""
from __future__ import annotations

import importlib


def _fresh_store():
    import core.paths as paths_mod

    importlib.reload(paths_mod)
    import inventory.store as store_mod

    importlib.reload(store_mod)
    return store_mod


def test_check_in_and_check_out_net_correctly(scratch_ml_root):
    store = _fresh_store()
    from inventory.models import InventoryEvent

    store.append_event(InventoryEvent(station_id="A", class_name="apples", event_type="check_in", quantity=10))
    store.append_event(InventoryEvent(station_id="A", class_name="apples", event_type="check_out", quantity=3))
    store.append_event(InventoryEvent(station_id="B", class_name="apples", event_type="check_in", quantity=5))

    assert store.current_stock_for("apples") == 12
    assert store.current_stock() == {"apples": 12}


def test_class_with_only_check_ins(scratch_ml_root):
    store = _fresh_store()
    from inventory.models import InventoryEvent

    store.append_event(InventoryEvent(station_id="A", class_name="beans", event_type="check_in", quantity=4))
    store.append_event(InventoryEvent(station_id="A", class_name="beans", event_type="check_in", quantity=6))

    assert store.current_stock_for("beans") == 10
    assert store.current_stock() == {"beans": 10}


def test_check_outs_exceeding_check_ins_go_negative_not_error(scratch_ml_root):
    store = _fresh_store()
    from inventory.models import InventoryEvent

    store.append_event(InventoryEvent(station_id="A", class_name="rice", event_type="check_in", quantity=2))
    store.append_event(InventoryEvent(station_id="A", class_name="rice", event_type="check_out", quantity=9))

    # Allowed, not raised -- see module docstring for the reasoning.
    assert store.current_stock_for("rice") == -7
    assert store.current_stock() == {"rice": -7}


def test_current_stock_for_unknown_class_is_zero(scratch_ml_root):
    store = _fresh_store()

    assert store.current_stock_for("nonexistent") == 0
    assert store.current_stock() == {}


def test_multiple_classes_tracked_independently(scratch_ml_root):
    store = _fresh_store()
    from inventory.models import InventoryEvent

    store.append_event(InventoryEvent(station_id="A", class_name="apples", event_type="check_in", quantity=10))
    store.append_event(InventoryEvent(station_id="A", class_name="beans", event_type="check_in", quantity=3))
    store.append_event(InventoryEvent(station_id="A", class_name="beans", event_type="check_out", quantity=1))

    stock = store.current_stock()
    assert stock == {"apples": 10, "beans": 2}


def test_append_event_returns_incrementing_ids(scratch_ml_root):
    store = _fresh_store()
    from inventory.models import InventoryEvent

    id1 = store.append_event(InventoryEvent(station_id="A", class_name="apples", event_type="check_in", quantity=1))
    id2 = store.append_event(InventoryEvent(station_id="A", class_name="apples", event_type="check_in", quantity=1))

    assert id2 > id1


def test_all_events_filters_by_station_id(scratch_ml_root):
    store = _fresh_store()
    from inventory.models import InventoryEvent

    store.append_event(InventoryEvent(station_id="station-a", class_name="apples", event_type="check_in", quantity=1))
    store.append_event(InventoryEvent(station_id="station-b", class_name="apples", event_type="check_in", quantity=2))
    store.append_event(InventoryEvent(station_id="station-a", class_name="beans", event_type="check_out", quantity=1))

    a_events = store.all_events(station_id="station-a")
    b_events = store.all_events(station_id="station-b")

    assert len(a_events) == 2
    assert all(e.station_id == "station-a" for e in a_events)
    assert len(b_events) == 1
    assert b_events[0].station_id == "station-b"

    all_ev = store.all_events()
    assert len(all_ev) == 3


def test_all_events_filters_by_class_name_and_event_type(scratch_ml_root):
    store = _fresh_store()
    from inventory.models import InventoryEvent

    store.append_event(InventoryEvent(station_id="A", class_name="apples", event_type="check_in", quantity=1))
    store.append_event(InventoryEvent(station_id="A", class_name="apples", event_type="check_out", quantity=1))
    store.append_event(InventoryEvent(station_id="A", class_name="beans", event_type="check_in", quantity=1))

    apple_events = store.all_events(class_name="apples")
    assert len(apple_events) == 2
    assert all(e.class_name == "apples" for e in apple_events)

    check_ins = store.all_events(event_type="check_in")
    assert len(check_ins) == 2
    assert all(e.event_type == "check_in" for e in check_ins)

    apple_check_ins = store.all_events(class_name="apples", event_type="check_in")
    assert len(apple_check_ins) == 1
    assert apple_check_ins[0].class_name == "apples"
    assert apple_check_ins[0].event_type == "check_in"


def test_all_events_most_recent_first(scratch_ml_root):
    store = _fresh_store()
    from inventory.models import InventoryEvent

    id1 = store.append_event(InventoryEvent(station_id="A", class_name="apples", event_type="check_in", quantity=1))
    id2 = store.append_event(InventoryEvent(station_id="A", class_name="apples", event_type="check_in", quantity=1))
    id3 = store.append_event(InventoryEvent(station_id="A", class_name="apples", event_type="check_in", quantity=1))

    events = store.all_events()
    assert [e.id for e in events] == [id3, id2, id1]


def test_all_events_respects_limit(scratch_ml_root):
    store = _fresh_store()
    from inventory.models import InventoryEvent

    for _ in range(5):
        store.append_event(InventoryEvent(station_id="A", class_name="apples", event_type="check_in", quantity=1))

    events = store.all_events(limit=2)
    assert len(events) == 2


def test_append_event_preserves_optional_fields(scratch_ml_root):
    store = _fresh_store()
    from inventory.models import InventoryEvent

    event = InventoryEvent(
        station_id="A",
        class_name="apples",
        event_type="check_in",
        quantity=7,
        barcode="012345",
        weight_g=1234.5,
        source="barcode_match",
        confidence=0.97,
    )
    new_id = store.append_event(event)

    [stored] = store.all_events(limit=1)
    assert stored.id == new_id
    assert stored.barcode == "012345"
    assert stored.weight_g == 1234.5
    assert stored.source == "barcode_match"
    assert stored.confidence == 0.97


def test_delete_events_before_removes_only_older_rows(scratch_ml_root):
    store = _fresh_store()
    from inventory.models import InventoryEvent

    store.append_event(InventoryEvent(station_id="A", class_name="old_item", event_type="check_in", quantity=1, timestamp=1000.0))
    store.append_event(InventoryEvent(station_id="A", class_name="old_item", event_type="check_in", quantity=2, timestamp=1500.0))
    store.append_event(InventoryEvent(station_id="A", class_name="new_item", event_type="check_in", quantity=3, timestamp=2000.0))

    deleted = store.delete_events_before(1800.0)

    assert deleted == 2
    remaining = store.all_events()
    assert len(remaining) == 1
    assert remaining[0].class_name == "new_item"
    assert store.current_stock() == {"new_item": 3}


def test_delete_events_before_with_no_matching_rows_deletes_nothing(scratch_ml_root):
    store = _fresh_store()
    from inventory.models import InventoryEvent

    store.append_event(InventoryEvent(station_id="A", class_name="item", event_type="check_in", quantity=1, timestamp=5000.0))

    deleted = store.delete_events_before(1000.0)

    assert deleted == 0
    assert len(store.all_events()) == 1


def test_delete_events_before_exact_timestamp_is_exclusive(scratch_ml_root):
    """Boundary check: cutoff itself is kept, only strictly-older rows go --
    "before" should mean "<", not "<="."""
    store = _fresh_store()
    from inventory.models import InventoryEvent

    store.append_event(InventoryEvent(station_id="A", class_name="item", event_type="check_in", quantity=1, timestamp=1000.0))

    deleted = store.delete_events_before(1000.0)

    assert deleted == 0
    assert len(store.all_events()) == 1


def test_schema_created_idempotently(scratch_ml_root):
    """Calling into the store repeatedly (each call opens its own
    connection) must not error out on re-creating the table/indexes."""
    store = _fresh_store()
    from inventory.models import InventoryEvent

    store.append_event(InventoryEvent(station_id="A", class_name="apples", event_type="check_in", quantity=1))
    store.current_stock()
    store.append_event(InventoryEvent(station_id="A", class_name="apples", event_type="check_in", quantity=1))
    assert store.current_stock_for("apples") == 2
