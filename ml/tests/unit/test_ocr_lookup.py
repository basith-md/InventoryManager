"""Unit tests for core.ocr_lookup: text extraction (mocked -- no real
RapidOCR engine load in tests) and the local fuzzy category matcher, which
uses no network/model at all and is tested directly."""
from __future__ import annotations

from core import ocr_lookup as ocr


# --- extract_text() ---------------------------------------------------

def test_extract_text_returns_lines_from_engine_result(monkeypatch):
    def fake_engine():
        class _Engine:
            def __call__(self, frame):
                return [
                    [[[0, 0], [1, 0], [1, 1], [0, 1]], "Great Value", 0.99],
                    [[[0, 2], [1, 2], [1, 3], [0, 3]], "Green Beans", 0.95],
                ], 0.05
        return _Engine()

    monkeypatch.setattr(ocr, "_get_engine", fake_engine)

    lines = ocr.extract_text(object())

    assert lines == ["Great Value", "Green Beans"]


def test_extract_text_returns_empty_list_when_engine_unavailable(monkeypatch):
    def raise_unavailable():
        raise ocr.OCRNotAvailableError("not installed")

    monkeypatch.setattr(ocr, "_get_engine", raise_unavailable)

    assert ocr.extract_text(object()) == []


def test_extract_text_returns_empty_list_when_engine_raises(monkeypatch):
    def fake_engine():
        class _Engine:
            def __call__(self, frame):
                raise RuntimeError("decode failure")
        return _Engine()

    monkeypatch.setattr(ocr, "_get_engine", fake_engine)

    assert ocr.extract_text(object()) == []


def test_extract_text_handles_no_detections(monkeypatch):
    def fake_engine():
        class _Engine:
            def __call__(self, frame):
                return None, 0.0
        return _Engine()

    monkeypatch.setattr(ocr, "_get_engine", fake_engine)

    assert ocr.extract_text(object()) == []


# --- match_category() ---------------------------------------------------

def test_match_category_finds_substring_hit():
    lines = ["GREAT VALUE", "CANNED GREEN BEANS", "NET WT 14.5 OZ"]
    categories = ["canned_green_beans", "canned_corn", "unknown_other"]

    match = ocr.match_category(lines, categories)

    assert match is not None
    assert match[0] == "canned_green_beans"
    assert match[1] >= 0.6


def test_match_category_returns_none_below_threshold():
    lines = ["XYZ RANDOM PACKAGING TEXT"]
    categories = ["canned_green_beans", "canned_corn"]

    assert ocr.match_category(lines, categories) is None


def test_match_category_returns_none_for_empty_inputs():
    assert ocr.match_category([], ["canned_corn"]) is None
    assert ocr.match_category(["some text"], []) is None


def test_match_category_picks_best_of_several_candidates():
    lines = ["campbell's chicken noodle soup"]
    categories = ["canned_green_beans", "canned_chicken_noodle_soup", "canned_corn"]

    match = ocr.match_category(lines, categories)

    assert match[0] == "canned_chicken_noodle_soup"
