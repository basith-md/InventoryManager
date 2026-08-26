"""Shared inventory ledger: an append-only event log of check-in / check-out
scans, used to derive current stock on read. See inventory/store.py for the
design rationale (why append-only, why SQLite)."""
