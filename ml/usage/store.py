"""The external API usage ledger: a single SQLite file, append-only.

Exact sibling of inventory/store.py -- same reasons apply here nearly
verbatim, just for a different kind of event (one external API call instead
of one stock movement): several code paths (barcode lookup's three sources,
the Gemini fallback) can log a call "at the same time", api/server.py is the
one process that ends up serializing writes to it, and there's nothing here
that ever needs to be mutated after the fact -- a call either happened or it
didn't, and its outcome is fixed the instant it's recorded. So this is the
same append-only-rows-plus-derived-aggregates shape, with the same
connection-per-call, WAL-mode, in-process-lock-around-the-first-connection
concurrency handling. See inventory/store.py's module docstring for the full
rationale; it isn't repeated here.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time

from core.paths import ML_ROOT
from usage.models import ApiCallRecord

DB_PATH = os.path.join(ML_ROOT, "cache", "api_usage.db")

# Same "only the first connection in this process tries the WAL switch"
# guard as inventory/store.py -- see that module's docstring for why a bare
# per-connection PRAGMA attempt can raise "database is locked" under
# concurrent first-use.
_wal_lock = threading.Lock()
_wal_enabled_paths: set[str] = set()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    source TEXT NOT NULL,
    operation TEXT NOT NULL,
    query TEXT,
    outcome TEXT NOT NULL,
    http_status INTEGER,
    latency_ms REAL,
    error_message TEXT
);
CREATE INDEX IF NOT EXISTS idx_api_calls_source ON api_calls(source);
CREATE INDEX IF NOT EXISTS idx_api_calls_timestamp ON api_calls(timestamp);
CREATE INDEX IF NOT EXISTS idx_api_calls_outcome ON api_calls(outcome);
"""


def _connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    """One connection per call -- see inventory/store.py's _connect() for the
    full rationale (identical here: timeout=30 retry instead of raising
    "database is locked" immediately, WAL for concurrent readers, idempotent
    schema creation so a fresh or missing db file self-heals with no separate
    migration step)."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0)
    if db_path not in _wal_enabled_paths:
        with _wal_lock:
            if db_path not in _wal_enabled_paths:
                try:
                    conn.execute("PRAGMA journal_mode=WAL")
                except sqlite3.OperationalError:
                    pass
                else:
                    _wal_enabled_paths.add(db_path)
    conn.executescript(_SCHEMA)
    return conn


def record_call(record: ApiCallRecord, db_path: str = DB_PATH) -> int:
    """Insert one usage-ledger row. Never updates an existing row -- same
    append-only reasoning as inventory.store.append_event(). Returns the new
    row's id."""
    ts = record.timestamp if record.timestamp is not None else time.time()
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO api_calls
                (timestamp, source, operation, query, outcome, http_status, latency_ms, error_message)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                record.source,
                record.operation,
                record.query,
                record.outcome,
                record.http_status,
                record.latency_ms,
                record.error_message,
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


_OUTCOMES = ("hit", "miss", "error", "not_configured")


def summary(since: float | None = None, db_path: str = DB_PATH) -> dict:
    """Per-source counts of hit/miss/error/not_configured plus a total,
    computed by a single grouped SQL query (not a Python loop over every
    row) -- same style as inventory.store.current_stock(). `since`
    (unix epoch seconds), if given, restricts to calls at or after that time
    -- e.g. for a "last 24h" view.

    Shape:
        {
            "total_calls": int,
            "by_source": {
                "<source>": {"hit": int, "miss": int, "error": int,
                              "not_configured": int, "total": int},
                ...
            },
        }
    Sources with zero recorded calls simply don't appear in "by_source".
    """
    conn = _connect(db_path)
    try:
        query = "SELECT source, outcome, COUNT(*) FROM api_calls"
        params: list = []
        if since is not None:
            query += " WHERE timestamp >= ?"
            params.append(since)
        query += " GROUP BY source, outcome"
        rows = conn.execute(query, params).fetchall()
    finally:
        conn.close()

    by_source: dict[str, dict[str, int]] = {}
    total_calls = 0
    for source, outcome, count in rows:
        bucket = by_source.setdefault(source, {o: 0 for o in _OUTCOMES})
        bucket[outcome] = bucket.get(outcome, 0) + count
        total_calls += count
    for bucket in by_source.values():
        bucket["total"] = sum(bucket[o] for o in _OUTCOMES)

    return {"total_calls": total_calls, "by_source": by_source}


def _row_to_record(row) -> ApiCallRecord:
    return ApiCallRecord(
        id=row[0],
        timestamp=row[1],
        source=row[2],
        operation=row[3],
        query=row[4],
        outcome=row[5],
        http_status=row[6],
        latency_ms=row[7],
        error_message=row[8],
    )


def recent_calls(
    limit: int | None = 50,
    source: str | None = None,
    outcome: str | None = None,
    db_path: str = DB_PATH,
) -> list[ApiCallRecord]:
    """Most-recent-first, optionally filtered by source and/or outcome, capped
    to `limit` rows -- the debugging view ("what has this project been
    calling, and how'd it go"). limit=None removes the cap entirely (same
    "None means unlimited" convention as inventory.store.all_events()) --
    used by the CSV export for the full ledger rather than a windowed view."""
    query = "SELECT id, timestamp, source, operation, query, outcome, http_status, latency_ms, error_message FROM api_calls"
    clauses = []
    params: list = []
    if source is not None:
        clauses.append("source = ?")
        params.append(source)
    if outcome is not None:
        clauses.append("outcome = ?")
        params.append(outcome)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY id DESC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(limit)

    conn = _connect(db_path)
    try:
        rows = conn.execute(query, params).fetchall()
    finally:
        conn.close()
    return [_row_to_record(row) for row in rows]


def error_calls(limit: int = 50, db_path: str = DB_PATH) -> list[ApiCallRecord]:
    """Convenience wrapper: the fast path to "what broke recently"."""
    return recent_calls(limit=limit, outcome="error", db_path=db_path)
