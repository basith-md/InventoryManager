"""Batch retraining as a background job the API can kick off and report on,
instead of blocking a request for ~20+ minutes or retraining after every
single onboarding call.

Model: one job runs at a time (train.py itself isn't safe to run twice
concurrently -- both would fight over the same checkpoint files). /onboard
calls just accumulate new classes in the crop cache; nothing retrains until
something explicitly calls start_job(), so multiple onboarded products can be
batched into one training run. Status is written to disk so `GET
/retrain/status` reflects reality even if asked from a different request/
process than the one that started the job.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

from core.paths import ML_ROOT

CACHE_DIR = os.path.join(ML_ROOT, "cache")
STATE_PATH = os.path.join(CACHE_DIR, "retrain_job.json")
LOG_DIR = os.path.join(CACHE_DIR, "retrain_logs")
CKPT_CLASSES_PATH = os.path.join(ML_ROOT, "checkpoints", "classes.json")

_lock = threading.Lock()


def _load_state() -> dict:
    if not os.path.exists(STATE_PATH):
        return {"status": "idle"}
    with open(STATE_PATH) as f:
        return json.load(f)


def _save_state(state: dict) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(STATE_PATH, "w") as f:
        json.dump(state, f, indent=2)


def get_pending_classes() -> list[str]:
    """Classes that have crops available but aren't in the currently deployed
    checkpoint yet -- what a retrain would newly pick up."""
    from core import dataset  # local import: dataset.py scans the crop cache at import time

    available = set(dataset.discover_produce_classes())
    deployed = set()
    if os.path.exists(CKPT_CLASSES_PATH):
        with open(CKPT_CLASSES_PATH) as f:
            deployed = set(json.load(f)["classes"])
    return sorted(available - deployed)


def _pid_alive(pid: int) -> bool:
    # os.kill(pid, 0) is a POSIX liveness-check idiom that does NOT work on
    # Windows (raises WinError 87 regardless of whether the process is
    # alive), so this relies on psutil for a check that's actually correct
    # on both platforms.
    import psutil

    return psutil.pid_exists(pid)


def _reconcile(state: dict) -> dict:
    """Self-healing: if the state file says "running" but the watcher thread
    that would normally flip it to done/failed never got to (e.g. the server
    process that started the job was restarted), and the tracked pid is no
    longer alive, resolve the outcome from the log file directly instead of
    leaving the job stuck showing "running" forever."""
    if state.get("status") != "running":
        return state
    pid = state.get("pid")
    if pid is not None and _pid_alive(pid):
        return state

    finished_at = time.time()
    best_val_acc = None
    saw_done = False
    log_path = state.get("log_path")
    if log_path and os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                if "TRAINING DONE" in line and "best_val_acc=" in line:
                    best_val_acc = float(line.strip().split("best_val_acc=")[-1])
                    saw_done = True

    state["status"] = "done" if saw_done else "failed"
    state["finished_at"] = finished_at
    state["duration_s"] = round(finished_at - state.get("started_at", finished_at), 1)
    state["best_val_acc"] = best_val_acc
    state["reconciled"] = True  # flags that the watcher thread didn't handle this one
    _save_state(state)
    return state


def get_status() -> dict:
    state = _reconcile(_load_state())
    state["pending_classes"] = get_pending_classes()
    return state


def _watch(proc: subprocess.Popen, job_id: str, log_path: str, started_at: float) -> None:
    proc.wait()
    finished_at = time.time()

    best_val_acc = None
    try:
        with open(log_path) as f:
            for line in f:
                if "TRAINING DONE" in line and "best_val_acc=" in line:
                    best_val_acc = float(line.strip().split("best_val_acc=")[-1])
    except OSError:
        pass

    with _lock:
        state = _load_state()
        if state.get("job_id") != job_id:
            return  # a newer job superseded this one somehow; don't clobber its state
        state["status"] = "done" if proc.returncode == 0 else "failed"
        state["finished_at"] = finished_at
        state["duration_s"] = round(finished_at - started_at, 1)
        state["return_code"] = proc.returncode
        state["best_val_acc"] = best_val_acc
        _save_state(state)


def start_job(mode: str = "incremental") -> dict:
    """mode="incremental" (default): freeze the backbone, fine-tune only the
    final layer on the new classes (training/finetune.py) -- the paper's
    approach, cheap, preserves existing classes' learned weights. mode="full":
    retrain everything from scratch on the combined dataset (training/train.py)
    -- much more expensive, only really needed if you suspect the frozen-
    backbone features themselves need to change (e.g. the new classes look
    nothing like anything the backbone has ever had to distinguish)."""
    if mode not in ("incremental", "full"):
        raise ValueError(f"mode must be 'incremental' or 'full', got {mode!r}")

    with _lock:
        # Reconcile first, not just _load_state() -- otherwise a job whose
        # watcher thread never got to run (e.g. the process that started it
        # was restarted) leaves status stuck at "running" forever, permanently
        # blocking any new job even though the old one actually finished.
        current = _reconcile(_load_state())
        if current.get("status") == "running":
            return {"started": False, "reason": "a retrain job is already running", "status": current}

        pending = get_pending_classes()
        if mode == "incremental" and not pending:
            return {"started": False, "reason": "no pending classes to fine-tune", "status": current}

        job_id = time.strftime("%Y%m%d-%H%M%S")
        os.makedirs(LOG_DIR, exist_ok=True)
        log_path = os.path.join(LOG_DIR, f"{job_id}.log")
        started_at = time.time()

        module = "training.finetune" if mode == "incremental" else "training.train"
        log_file = open(log_path, "w")
        proc = subprocess.Popen(
            [sys.executable, "-m", module],
            cwd=ML_ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

        state = {
            "status": "running",
            "mode": mode,
            "job_id": job_id,
            "pid": proc.pid,
            "started_at": started_at,
            "log_path": log_path,
            "classes_pending_at_start": pending,
        }
        _save_state(state)

    threading.Thread(target=_watch, args=(proc, job_id, log_path, started_at), daemon=True).start()
    return {"started": True, "status": state}


def get_log_tail(n_lines: int = 40) -> list[str]:
    state = _load_state()
    log_path = state.get("log_path")
    if not log_path or not os.path.exists(log_path):
        return []
    with open(log_path) as f:
        lines = f.readlines()
    return [line.rstrip("\n") for line in lines[-n_lines:]]
