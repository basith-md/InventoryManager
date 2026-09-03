"""Unit tests for streaming/resolution_chain.py's Gemini branch: the
pending tray's suggested name must default to Gemini's actual free-text
`specific_guess` ("canned green beans"), not just the constrained `category`
it was forced to pick from the known taxonomy (which can be far broader
than what Gemini actually saw -- e.g. "canned_vegetables"). Same
name-first-then-broader-fallback priority the barcode branch already uses,
for the same reason (see tests/unit/test_barcode_fallback_chain.py's
granularity tests).
"""
from __future__ import annotations

from streaming.resolution_chain import run_naming_chain


def _no_crop(frame):
    return None


def test_gemini_specific_guess_wins_over_broad_category(fake_frames, fake_classifier):
    classifier = fake_classifier(
        classes=["apple", "banana", "carrot"],
        fixed_probs={"apple": 1 / 3, "banana": 1 / 3, "carrot": 1 / 3},
    )

    def gemini_fn(frames, cats, weight_g=None, ocr_text=None):
        return {"category": "canned_vegetables", "specific_guess": "canned green beans", "confidence": "medium"}

    result = run_naming_chain(
        fake_frames,
        classifier,
        profiles={},
        category_list=["canned_vegetables"],
        detect_barcodes_fn=lambda f: [],
        lookup_barcode_fn=lambda b: None,
        extract_ocr_fn=lambda f: [],
        search_text_fn=lambda q, verify_barcode=None: None,
        gemini_fn=gemini_fn,
        detect_bbox_fn=_no_crop,
    )

    assert result.status == "needs_confirm"
    assert result.source == "gemini"
    assert result.class_name == "canned_green_beans"  # not "canned_vegetables"


def test_gemini_falls_back_to_category_when_no_specific_guess(fake_frames, fake_classifier):
    classifier = fake_classifier(
        classes=["apple", "banana", "carrot"],
        fixed_probs={"apple": 1 / 3, "banana": 1 / 3, "carrot": 1 / 3},
    )

    def gemini_fn(frames, cats, weight_g=None, ocr_text=None):
        return {"category": "canned_vegetables", "specific_guess": None, "confidence": "low"}

    result = run_naming_chain(
        fake_frames,
        classifier,
        profiles={},
        category_list=["canned_vegetables"],
        detect_barcodes_fn=lambda f: [],
        lookup_barcode_fn=lambda b: None,
        extract_ocr_fn=lambda f: [],
        search_text_fn=lambda q, verify_barcode=None: None,
        gemini_fn=gemini_fn,
        detect_bbox_fn=_no_crop,
    )

    assert result.class_name == "canned_vegetables"
