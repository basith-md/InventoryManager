"""Unit tests for streaming/resolution_chain.py's ocr_search branch: when
barcode search fails (undecodable, or decoded but unrecognized), OCR's
text is used as a real Open Food Facts search rather than just a local
category-fuzzy-match. See streaming/parallel_resolve.py's ocr_search
branch (what produces this ParallelResolveResult) and
core.barcode_lookup.search_off_by_text() (what the search itself calls).

Uses run_naming_chain() directly with a scratch category list of [] (empty
-- category_list=[] rather than None skips get_category_list()'s own
crop-directory/weight-profile disk scan, keeping this a pure unit test with
no filesystem dependency) and detect_bbox_fn stubbed to a no-op crop so a
plain gray fake_frame passes through untouched.
"""
from __future__ import annotations

from streaming.resolution_chain import run_naming_chain


def _no_crop(frame):
    return None  # object_bbox.crop_to_bbox(frame, None) returns frame as-is


def test_verified_ocr_search_auto_resolves_like_a_barcode_match(fake_frames, fake_classifier):
    classifier = fake_classifier(
        classes=["apple", "banana", "carrot"],
        fixed_probs={"apple": 1 / 3, "banana": 1 / 3, "carrot": 1 / 3},
    )

    def detect_barcodes(frame):
        return [{"type": "EAN13", "data": "0708163275647"}]

    def extract_ocr(frame):
        return ["boulder canyon kettle chips"]

    def search_text(query_text, verify_barcode=None):
        return {
            "barcode": "0708163275647",
            "name": "Boulder Canyon Kettle Chips",
            "category": "Snacks",
            "specific_category": "Potato Crisps",
            "verified_by_barcode": True,
        }

    result = run_naming_chain(
        fake_frames,
        classifier,
        profiles={},
        category_list=[],
        detect_barcodes_fn=detect_barcodes,
        lookup_barcode_fn=lambda b: None,  # decoded but not recognized directly
        extract_ocr_fn=extract_ocr,
        search_text_fn=search_text,
        detect_bbox_fn=_no_crop,
    )

    assert result.status == "resolved"
    assert result.source == "barcode"  # verified -- same trust/onboarding path as a real barcode hit
    assert result.class_name == "Boulder_Canyon_Kettle_Chips"
    assert result.confidence == 1.0
    assert result.barcode_product["name"] == "Boulder Canyon Kettle Chips"


def test_unverified_ocr_search_needs_a_human_tap(fake_frames, fake_classifier):
    classifier = fake_classifier(
        classes=["apple", "banana", "carrot"],
        fixed_probs={"apple": 1 / 3, "banana": 1 / 3, "carrot": 1 / 3},
    )

    def extract_ocr(frame):
        return ["boulder canyon kettle chips"]

    def search_text(query_text, verify_barcode=None):
        return {"barcode": None, "name": "Boulder Canyon Kettle Chips", "category": "Snacks"}

    result = run_naming_chain(
        fake_frames,
        classifier,
        profiles={},
        category_list=[],
        detect_barcodes_fn=lambda f: [],  # no barcode at all
        lookup_barcode_fn=lambda b: None,
        extract_ocr_fn=extract_ocr,
        search_text_fn=search_text,
        detect_bbox_fn=_no_crop,
    )

    assert result.status == "needs_confirm"
    assert result.source == "ocr_search"
    assert result.class_name == "Boulder_Canyon_Kettle_Chips"
    assert result.confidence < 1.0
    assert result.barcode is None
    assert result.barcode_product is None  # not promoted -- unverified


def test_ocr_search_miss_falls_through_to_gemini(fake_frames, fake_classifier):
    classifier = fake_classifier(
        classes=["apple", "banana", "carrot"],
        fixed_probs={"apple": 1 / 3, "banana": 1 / 3, "carrot": 1 / 3},
    )

    gemini_calls = []

    def fake_gemini(frames, cats, weight_g=None, ocr_text=None):
        gemini_calls.append(ocr_text)
        return None  # no usable guess -- degrades to needs_human

    result = run_naming_chain(
        fake_frames,
        classifier,
        profiles={},
        category_list=[],
        detect_barcodes_fn=lambda f: [],
        lookup_barcode_fn=lambda b: None,
        extract_ocr_fn=lambda f: ["nothing matches this"],
        search_text_fn=lambda query_text, verify_barcode=None: None,
        gemini_fn=fake_gemini,
        detect_bbox_fn=_no_crop,
    )

    assert result.status == "needs_human"
    assert len(gemini_calls) == 1  # ocr_search missed -- chain still reached Gemini as the last resort
