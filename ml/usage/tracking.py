"""track_call(): the small helper every external-API call site in this
project uses to record its usage-ledger entry, instead of hand-rolling
try/except/time.monotonic()/store.record_call() at every call site.

A context manager (rather than a decorator) because every call site here
needs to inspect *what happened* (an HTTP status, a parsed miss vs. hit,
which of several outcomes applies) to decide the outcome -- that's naturally
expressed as "do the call inline, then tell the tracker how it went" rather
than wrapping a whole function whose return value alone doesn't say hit vs.
miss vs. not_configured.
"""
from __future__ import annotations

import time

from usage.models import ApiCallRecord
from usage.store import record_call


class track_call:
    """Instruments one external API call: times it, catches any exception
    raised in the `with` block as outcome="error" (capturing str(exc) as
    error_message), and records exactly one ApiCallRecord when the block
    exits -- whether it hit, missed, errored, or was skipped as
    not_configured.

    The block sets the outcome via the yielded tracker before falling out
    normally:

        with track_call("openfoodfacts", "barcode_lookup", query=barcode, suppress=True) as call:
            resp = requests.get(...)
            call.http_status = resp.status_code
            resp.raise_for_status()
            data = resp.json()
            if <found>:
                call.mark("hit")
            else:
                call.mark("miss")
        if call.outcome == "hit":
            return result

    An uncaught exception inside the block is recorded as outcome="error"
    automatically and, by default, re-raised after recording -- pass
    suppress=True to swallow it instead (the normal mode for a fallback
    chain: one source erroring shouldn't stop the loop from trying the
    next one; the caller just checks `call.outcome` afterwards same as the
    non-exception paths).

    For a source that's skipped outright (e.g. no API key configured), never
    even attempt the call -- just `call.mark("not_configured", error_message=...)`
    inside the block. latency_ms is recorded as None for that outcome,
    since no request was actually made and a near-zero elapsed time would be
    misleading.
    """

    def __init__(self, source: str, operation: str, query: str | None = None, suppress: bool = False):
        self.source = source
        self.operation = operation
        self.query = query
        self.suppress = suppress
        self.outcome: str | None = None
        self.http_status: int | None = None
        self.error_message: str | None = None
        self._start: float | None = None

    def mark(self, outcome: str, http_status: int | None = None, error_message: str | None = None) -> None:
        self.outcome = outcome
        if http_status is not None:
            self.http_status = http_status
        if error_message is not None:
            self.error_message = error_message

    def __enter__(self) -> "track_call":
        self._start = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None:
            if self.outcome is None:
                # Nothing classified this yet -- the exception itself is the
                # classification.
                self.outcome = "error"
                self.error_message = str(exc)
            elif self.error_message is None:
                # Body already called mark(...) (e.g. "not_configured", or
                # "error" with its own message) and then raised/re-raised --
                # respect that classification rather than stomping it with a
                # generic "error", but still backfill a message if the body
                # didn't provide one.
                self.error_message = str(exc)
        elif self.outcome is None:
            # The block fell out normally without calling mark() -- that's a
            # bug at the call site (every path should classify its outcome).
            # Recording it as "error" rather than silently defaulting to
            # "hit"/"miss" makes that bug loud in the debug dashboard instead
            # of quietly corrupting the usage counts.
            self.outcome = "error"
            self.error_message = self.error_message or "track_call block exited without recording an outcome."

        latency_ms = None if self.outcome == "not_configured" else (time.monotonic() - self._start) * 1000.0

        record_call(
            ApiCallRecord(
                source=self.source,
                operation=self.operation,
                query=self.query,
                outcome=self.outcome,
                http_status=self.http_status,
                latency_ms=latency_ms,
                error_message=self.error_message,
            )
        )
        return self.suppress and exc is not None
