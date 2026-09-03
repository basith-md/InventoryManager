"""The shared inventory ledger: a single SQLite file, append-only.

Why append-only rather than a mutable "current count" row per class: two
scanning stations both need to read/write the same inventory count, cheaply,
with no extra infrastructure. If each station wrote directly to a shared
mutable "count" table, two concurrent updates would race (read-modify-write on
the same row from two processes). Instead, every scan just INSERTs one new
event row -- a check-in when receiving stock, a check-out when distributing
it -- and current stock is *derived* on read as
SUM(check_in qty) - SUM(check_out qty) per class, never stored/mutated
directly. That sidesteps the conflict entirely: there is nothing to
overwrite, so two inserts landing "at the same time" just become two rows,
both correctly counted.

This still requires a single writer process serializing the actual disk
writes (SQLite allows only one writer at a time regardless), which is exactly
what api/server.py is: both stations talk to one central API server, not to
this database file directly, so the server naturally serializes access -- no
file-locking problem for the stations to worry about.

Style precedent: like core/weight_profile.py and training/retrain_manager.py,
this is deliberately simple -- no ORM, no connection pool library, one
connection opened and closed per call. SQLite handles that fine at this
(small nonprofit pantry) scale; WAL mode plus a generous busy_timeout absorb
the brief overlap when two writes land in the same instant (see the
concurrency e2e test).
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time

from core.paths import ML_ROOT
from inventory.models import InventoryEvent

DB_PATH = os.path.join(ML_ROOT, "cache", "inventory.db")

# Switching journal_mode to WAL requires SQLite to briefly get exclusive
# access to the file -- if several threads in this process race to be the
# first connection and all issue "PRAGMA journal_mode=WAL" at once, that can
# raise "database is locked" immediately (busy_timeout does not smooth over
# this particular operation the way it does ordinary reads/writes). This
# lock plus per-path memo makes only the first connection in this process
# attempt the switch; every later connection (already WAL, or waiting on the
# lock and thus not yet holding any SQLite-level lock itself) just skips it.
_wal_lock = threading.Lock()
_wal_enabled_paths: set[str] = set()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS inventory_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    station_id TEXT NOT NULL,
    class_name TEXT NOT NULL,
    barcode TEXT,
    event_type TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    weight_g REAL,
    source TEXT,
    confidence REAL
);
CREATE INDEX IF NOT EXISTS idx_inventory_events_class_name
    ON inventory_events(class_name);
CREATE INDEX IF NOT EXISTS idx_inventory_events_station_id
    ON inventory_events(station_id);
"""


def _connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    """One connection per call -- opened, used, closed (or used as a context
    manager) by the caller. `timeout=30` makes SQLite retry for up to 30s
    instead of raising "database is locked" immediately if another write is
    mid-flight; WAL mode lets readers proceed without waiting on a writer at
    all. Schema creation is idempotent (CREATE TABLE/INDEX IF NOT EXISTS) so
    every call self-heals a fresh or missing db file with no separate
    migration step."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0)
    if db_path not in _wal_enabled_paths:
        with _wal_lock:
            if db_path not in _wal_enabled_paths:
                try:
                    conn.execute("PRAGMA journal_mode=WAL")
                except sqlite3.OperationalError:
                    # Another process has it locked right now -- this
                    # connection still works fine via the rollback journal
                    # (just without WAL's extra read/write concurrency); a
                    # later connection will retry the switch.
                    pass
                else:
                    _wal_enabled_paths.add(db_path)
    conn.executescript(_SCHEMA)
    return conn


def append_event(event: InventoryEvent, db_path: str = DB_PATH) -> int:
    """Insert one ledger row. Never updates an existing row -- that's the
    whole point (see module docstring). Returns the new row's id."""
    ts = event.timestamp if event.timestamp is not None else time.time()
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO inventory_events
                (timestamp, station_id, class_name, barcode, event_type,
                 quantity, weight_g, source, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                event.station_id,
                event.class_name,
                event.barcode,
                event.event_type,
                event.quantity,
                event.weight_g,
                event.source,
                event.confidence,
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def current_stock(db_path: str = DB_PATH) -> dict[str, int]:
    """{class_name: net_quantity} for every class with at least one event.
    Computed by a single grouped SQL aggregate, not a Python loop over all
    rows, so this stays fast as the ledger grows unbounded.

    A class can legitimately go negative here (check-outs recorded before
    the matching check-in's paperwork catches up, at a small pantry that's
    reality, not corruption) -- see the module docstring in
    tests/unit/test_inventory_store.py for the reasoning; this function just
    reports whatever the arithmetic says, it never clamps or raises."""
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT class_name,
                   SUM(CASE WHEN event_type = 'check_in' THEN quantity
                            ELSE -quantity END) AS net_qty
            FROM inventory_events
            GROUP BY class_name
            """
        ).fetchall()
    finally:
        conn.close()
    return {class_name: int(net_qty) for class_name, net_qty in rows}


def current_stock_for(class_name: str, db_path: str = DB_PATH) -> int:
    """Net quantity for a single class. 0 if the class has no events at all
    (indistinguishable from "exactly balanced" -- both are legitimately 0)."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT SUM(CASE WHEN event_type = 'check_in' THEN quantity
                             ELSE -quantity END)
            FROM inventory_events
            WHERE class_name = ?
            """,
            (class_name,),
        ).fetchone()
    finally:
        conn.close()
    net_qty = row[0] if row is not None else None
    return int(net_qty) if net_qty is not None else 0


def all_events(
    limit: int | None = None,
    station_id: str | None = None,
    class_name: str | None = None,
    event_type: str | None = None,
    db_path: str = DB_PATH,
) -> list[InventoryEvent]:
    """Most-recent-first, optionally filtered by station/class/event type
    and/or capped to the most recent `limit` rows. Used for the CSV audit
    export and any UI that wants the raw ledger rather than the derived
    stock totals -- e.g. the admin console's activity log."""
    query = "SELECT id, timestamp, station_id, class_name, barcode, event_type, quantity, weight_g, source, confidence FROM inventory_events"
    conditions = []
    params: list = []
    if station_id is not None:
        conditions.append("station_id = ?")
        params.append(station_id)
    if class_name is not None:
        conditions.append("class_name = ?")
        params.append(class_name)
    if event_type is not None:
        conditions.append("event_type = ?")
        params.append(event_type)
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY id DESC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(limit)

    conn = _connect(db_path)
    try:
        rows = conn.execute(query, params).fetchall()
    finally:
        conn.close()

    return [
        InventoryEvent(
            id=row[0],
            timestamp=row[1],
            station_id=row[2],
            class_name=row[3],
            barcode=row[4],
            event_type=row[5],
            quantity=row[6],
            weight_g=row[7],
            source=row[8],
            confidence=row[9],
        )
        for row in rows
    ]


def delete_events_before(cutoff_timestamp: float, db_path: str = DB_PATH) -> int:
    """Permanently remove every ledger row with timestamp < cutoff_timestamp.

    This is a deliberate, explicit exception to the append-only design this
    whole module's docstring argues for -- a real DELETE, not another
    INSERT. It exists as an admin/dev utility for clearing out old test/
    junk data (a live test session generated a lot of it: repeated scans of
    a test object, manual test check-ins/outs) so the ledger can be reset
    to a clean starting point, NOT as something any normal scan/check-in/
    check-out flow calls -- nothing else in this codebase ever deletes a
    row. Returns the number of rows actually removed."""
    conn = _connect(db_path)
    try:
        cur = conn.execute("DELETE FROM inventory_events WHERE timestamp < ?", (cutoff_timestamp,))
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()
