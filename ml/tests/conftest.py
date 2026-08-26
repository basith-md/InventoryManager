"""Shared fixtures for the whole test suite.

Individual test files should prefer adding their own local fixtures over
editing this file, to keep parallel work on different modules from
colliding on a shared file.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def scratch_ml_root(tmp_path, monkeypatch):
    """Redirects every ML_ROOT-derived path (cache/, checkpoints/, etc.) at
    a throwaway directory instead of the real ml/cache and ml/checkpoints.
    Must be requested before importing any module that reads core.paths.ML_ROOT
    at module-import time -- import inside the test function, after this
    fixture has set the env var, not at file top-level."""
    monkeypatch.setenv("SCANNER_ML_ROOT", str(tmp_path))
    os.makedirs(os.path.join(tmp_path, "cache"), exist_ok=True)
    os.makedirs(os.path.join(tmp_path, "checkpoints"), exist_ok=True)
    return tmp_path


@pytest.fixture
def fake_frame():
    """A single synthetic BGR frame (cv2 convention), plain mid-gray."""
    return np.full((192, 192, 3), 128, dtype=np.uint8)


@pytest.fixture
def fake_frames(fake_frame):
    """A short sequence of synthetic frames, standing in for a scan video."""
    return [fake_frame.copy() for _ in range(8)]


class FakeClassifier:
    """Drop-in for core.infer.ProduceClassifier with fixed, controllable
    outputs -- avoids loading the real ~1.6M-param model in unit tests."""

    def __init__(self, classes: list[str], fixed_probs: dict[str, float] | None = None):
        self.classes = classes
        self._fixed_probs = fixed_probs

    def predict_proba(self, frame) -> dict[str, float]:
        if self._fixed_probs is not None:
            return dict(self._fixed_probs)
        # Uniform distribution if the test didn't specify one.
        p = 1.0 / len(self.classes)
        return {c: p for c in self.classes}


@pytest.fixture
def fake_classifier():
    return FakeClassifier
