"""Concurrency-safety proof for the append-only ledger design: two simulated
scanning stations firing writes at the same SQLite file at the same time,
via real OS threads, must not lose or corrupt any row.

This directly exercises the design claim in inventory/store.py's module
docstring -- since every write is a plain INSERT (never an UPDATE of an
existing row), there is nothing for two concurrent writers to race over;
worst case one thread's INSERT waits briefly (absorbed by WAL mode + the
busy_timeout) while the other's commits, and both end up landing correctly.

Import note: see tests/unit/test_inventory_store.py's module docstring for
why each test below goes through _fresh_store() rather than a bare
`from inventory import store` -- core.paths.ML_ROOT and inventory.store's
DB_PATH are computed once at first import, so a bare import in a later test
(or a later test *file*, in the same pytest session) would silently reuse
whatever scratch root got cached first instead of this test's own.
"""
from __future__ import annotations

import importlib
from concurrent.futures import ThreadPoolExecutor, as_completed


def _fresh_store():
    import core.paths as paths_mod

    importlib.reload(paths_mod)
    import inventory.store as store_mod

    importlib.reload(store_mod)
    return store_mod


def test_two_stations_concurrent_writes_are_all_landed_correctly(scratch_ml_root):
    store = _fresh_store()
    from inventory.models import InventoryEvent

    n_per_station = 50
    stations = {
        "station-a": "check_in",
        "station-b": "check_out",
    }

    def fire(station_id: str, event_type: str) -> int:
        event = InventoryEvent(
            station_id=station_id,
            class_name="canned_beans",
            event_type=event_type,
            quantity=1,
        )
        return store.append_event(event)

    tasks = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for station_id, event_type in stations.items():
            for _ in range(n_per_station):
                tasks.append(pool.submit(fire, station_id, event_type))

        results = [fut.result() for fut in as_completed(tasks)]

    total_events = len(stations) * n_per_station

    # Every append_event call returned a distinct row id -- nothing silently
    # dropped, nothing overwritten.
    assert len(results) == total_events
    assert len(set(results)) == total_events

    events = store.all_events()
    assert len(events) == total_events

    a_events = [e for e in events if e.station_id == "station-a"]
    b_events = [e for e in events if e.station_id == "station-b"]
    assert len(a_events) == n_per_station
    assert len(b_events) == n_per_station

    # 50 check-ins of qty 1 from station-a, 50 check-outs of qty 1 from
    # station-b -> net exactly 0. Any lost/duplicated row would break this.
    assert store.current_stock_for("canned_beans") == 0
    assert store.current_stock() == {"canned_beans": 0}


def test_many_interleaved_check_ins_sum_exactly(scratch_ml_root):
    """A second, simpler concurrency angle: both stations only check in (no
    cancellation between them), so the final count must equal exactly the
    number of successful appends -- easy to verify precisely."""
    store = _fresh_store()
    from inventory.models import InventoryEvent

    n_per_station = 50
    station_ids = ["station-a", "station-b"]

    def fire(station_id: str) -> int:
        event = InventoryEvent(
            station_id=station_id,
            class_name="rice_bags",
            event_type="check_in",
            quantity=2,
        )
        return store.append_event(event)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fire, sid) for sid in station_ids for _ in range(n_per_station)]
        ids = [f.result() for f in futures]

    total_events = len(station_ids) * n_per_station
    assert len(set(ids)) == total_events  # no duplicate/lost row ids

    events = store.all_events()
    assert len(events) == total_events

    # Every event was a check_in of quantity 2.
    assert store.current_stock_for("rice_bags") == total_events * 2
