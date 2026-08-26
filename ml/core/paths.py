"""Shared filesystem root for the ml/ package tree.

Every module that needs to find cache/, checkpoints/, or static/ should
derive the path from ML_ROOT rather than its own os.path.dirname(__file__)
-- the latter breaks silently once a module lives one level deeper than
ml/ (e.g. under core/, training/, scripts/, or api/), pointing at a
nonexistent or wrong subdirectory instead of raising an error.

SCANNER_ML_ROOT overrides this (same precedent as SCANNER_CKPT_DIR) so
tests can point every path-derived module at a scratch directory instead
of the real ml/cache and ml/checkpoints -- set it via monkeypatch.setenv
*before* importing anything that reads ML_ROOT at module-import time.

Also loads ml/../.env (the project root, one level above ml/) on import, if
present -- this is where secrets like GEMINI_API_KEY live. Deliberately
derived from the REAL ml/ location, not the possibly-overridden ML_ROOT, so
a test redirecting ML_ROOT to a scratch cache dir doesn't also lose access
to real API credentials that have nothing to do with filesystem isolation.
"""
import os

_REAL_ML_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_ROOT = os.environ.get("SCANNER_ML_ROOT") or _REAL_ML_ROOT

try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(_REAL_ML_ROOT), ".env"))
except ImportError:
    pass
