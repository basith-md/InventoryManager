from __future__ import annotations

from streaming.parallel_resolve import resolve_parallel


def _no_barcodes(frame):
    return []


def test_barcode_found_and_recognized_wins_even_though_vision_is_confident(fake_frames, fake_classifier):
    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.95, "banana": 0.05})

    def detect(frame):
        return [{"type": "EAN13", "data": "0000111122223"}]

    def lookup(barcode):
        assert barcode == "0000111122223"
        return {"barcode": barcode, "name": "Canned Green Beans", "category": "Canned Vegetables"}

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=detect,
        lookup_barcode_fn=lookup,
    )

    assert result.resolution_source == "barcode"
    assert result.barcode_product["name"] == "Canned Green Beans"
    assert result.confidence == 1.0
    # vision still ran concurrently (not short-circuited) even though barcode wins
    assert result.vision_result is not None
    assert result.vision_result.top_class == "apple"


def test_barcode_trace_names_the_exact_product_and_specific_category(fake_frames, fake_classifier):
    """A live test's ledger ended up calling a bag of chips "Plant_Based_
    Foods" -- the trace (and, via resolution_chain.py, the actual class_name)
    must surface the real product name and a granular category, not just
    "a barcode was recognized"."""
    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.95, "banana": 0.05})

    def detect(frame):
        return [{"type": "EAN13", "data": "0708163275647"}]

    def lookup(barcode):
        return {
            "barcode": barcode,
            "name": "Spicy Green Chili Flavored Kettle Style Potato Chips",
            "category": "Plant Based Foods",
            "specific_category": "Potato Crisps",
        }

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=detect,
        lookup_barcode_fn=lookup,
    )

    joined = " | ".join(result.trace)
    assert "Spicy Green Chili Flavored Kettle Style Potato Chips" in joined
    assert "Potato Crisps" in joined  # the specific category, not the broad "Plant Based Foods"


def test_barcode_detected_but_unrecognized_falls_through_to_vision(fake_frames, fake_classifier):
    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.95, "banana": 0.05})

    def detect(frame):
        return [{"type": "EAN13", "data": "unknown-code"}]

    def lookup(barcode):
        return None  # OFF doesn't recognize it

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=detect,
        lookup_barcode_fn=lookup,
    )

    assert result.resolution_source == "vision"
    assert result.barcode_product is None
    assert result.vision_result.top_class == "apple"


def test_repeated_barcode_across_frames_is_looked_up_only_once(fake_frames, fake_classifier):
    """A steady barcode decodes in most/all frames of a window -- a live
    test surfaced this calling the (miss-uncached, real external-API-backed)
    lookup once per frame instead of once per distinct barcode value, taking
    20+ seconds for a single item that was never going to resolve. Same
    barcode string on every frame here should mean exactly one lookup call,
    not eight."""
    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.95, "banana": 0.05})
    call_count = [0]

    def detect(frame):
        return [{"type": "EAN13", "data": "0000111122223"}]

    def lookup(barcode):
        call_count[0] += 1
        return None  # every frame's decode is the same unrecognized barcode

    resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=detect,
        lookup_barcode_fn=lookup,
    )

    assert call_count[0] == 1


def test_distinct_barcodes_across_frames_are_each_looked_up(fake_frames, fake_classifier):
    """Dedup is by barcode *value*, not "only ever call lookup once" --
    different codes across frames (e.g. a misread on one frame) should each
    still get tried until one resolves or frames run out."""
    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.95, "banana": 0.05})
    seen = []
    call_counter = [0]

    def detect(frame):
        # Give each frame a distinct code so every one is a fresh candidate
        # (numpy frames aren't usable as dict/set keys or with `in`, so this
        # counts calls rather than identifying frames by content).
        idx = call_counter[0]
        call_counter[0] += 1
        return [{"type": "EAN13", "data": f"code-{idx}"}]

    def lookup(barcode):
        seen.append(barcode)
        return None

    resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=detect,
        lookup_barcode_fn=lookup,
    )

    assert len(seen) == len(fake_frames)
    assert len(set(seen)) == len(fake_frames)


def test_no_barcode_falls_through_to_vision(fake_frames, fake_classifier):
    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.9, "banana": 0.1})

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=_no_barcodes,
        lookup_barcode_fn=lambda b: None,
    )

    assert result.resolution_source == "vision"
    assert result.barcode_product is None
    assert result.vision_result.top_class == "apple"
    assert result.confidence == result.vision_result.confidence


def test_neither_barcode_nor_vision_resolves_returns_none(fake_frames, fake_classifier):
    classifier = fake_classifier(
        classes=["apple", "banana", "carrot"],
        fixed_probs={"apple": 1 / 3, "banana": 1 / 3, "carrot": 1 / 3},
    )

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=_no_barcodes,
        lookup_barcode_fn=lambda b: None,
    )

    assert result.resolution_source == "none"
    assert result.barcode_product is None
    assert result.vision_result.decision == "UNKNOWN"


def test_empty_frame_list_returns_none_without_calling_classifier(fake_classifier):
    classifier = fake_classifier(classes=["apple", "banana"])

    result = resolve_parallel([], classifier, profiles={})

    assert result.resolution_source == "none"
    assert result.vision_result is None


def test_barcode_still_wins_even_when_ocr_also_matches(fake_frames, fake_classifier):
    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.95, "banana": 0.05})

    def detect(frame):
        return [{"type": "EAN13", "data": "0000111122223"}]

    def lookup(barcode):
        return {"barcode": barcode, "name": "Canned Green Beans", "category": "canned_green_beans"}

    def extract(frame):
        return ["CANNED GREEN BEANS"]

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=detect,
        lookup_barcode_fn=lookup,
        extract_ocr_fn=extract,
        category_list=["canned_green_beans", "apple", "banana"],
    )

    assert result.resolution_source == "barcode"
    # OCR still ran concurrently and is carried on the result even though
    # barcode won the tie-break.
    assert result.ocr_lines == ["CANNED GREEN BEANS"]
    assert result.ocr_match is not None
    assert result.ocr_match[0] == "canned_green_beans"
    assert result.ocr_match[1] >= 0.6


def test_ocr_lines_and_match_carried_through_when_falling_through_to_vision(fake_frames, fake_classifier):
    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.95, "banana": 0.05})

    def extract(frame):
        return ["some", "packaging", "text"]

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=_no_barcodes,
        lookup_barcode_fn=lambda b: None,
        extract_ocr_fn=extract,
        category_list=["apple", "banana"],
    )

    assert result.resolution_source == "vision"
    assert result.ocr_lines == ["some", "packaging", "text"]
    # No category_list entry matches this nonsense text well enough.
    assert result.ocr_match is None


def test_no_category_list_skips_ocr_matching_but_still_extracts_lines(fake_frames, fake_classifier):
    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.95, "banana": 0.05})

    def extract(frame):
        return ["apple"]

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=_no_barcodes,
        lookup_barcode_fn=lambda b: None,
        extract_ocr_fn=extract,
        category_list=None,
    )

    assert result.ocr_lines == ["apple"]
    assert result.ocr_match is None


def test_frames_are_cropped_before_barcode_vision_and_ocr_see_them(fake_frames, fake_classifier):
    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.9, "banana": 0.1})
    # A distinct bbox per frame, deliberately not covering the whole frame,
    # so a downstream helper receiving the *uncropped* frame would fail
    # this shape check.
    crop_shape = (40, 60, 3)

    def fake_bbox(frame):
        return (10, 10, 70, 50)  # (x0,y0,x1,y1) -> 60x40 region

    seen_shapes = []

    def detect(frame):
        seen_shapes.append(frame.shape)
        return []

    def extract(frame):
        seen_shapes.append(frame.shape)
        return []

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=detect,
        lookup_barcode_fn=lambda b: None,
        extract_ocr_fn=extract,
        category_list=None,
        detect_bbox_fn=fake_bbox,
    )

    assert result.bboxes == [(10, 10, 70, 50)] * len(fake_frames)
    assert all(shape == crop_shape for shape in seen_shapes)


# -- ocr_search: OCR text used as a real product-database search when
# barcode search comes up empty (undecodable, or decoded but unrecognized
# by lookup_barcode()'s four sources) -- see resolve_parallel()'s docstring
# and core.barcode_lookup.search_off_by_text().

def test_ocr_search_resolves_when_barcode_and_vision_both_fail(fake_frames, fake_classifier):
    """Vision lands on UNKNOWN (no confident guess, no barcode at all) --
    previously this fell straight to the local OCR category-fuzzy-match (or
    Gemini); now OCR's text is tried against Open Food Facts first."""
    classifier = fake_classifier(
        classes=["apple", "banana", "carrot"],
        fixed_probs={"apple": 1 / 3, "banana": 1 / 3, "carrot": 1 / 3},
    )

    def extract(frame):
        return ["boulder canyon kettle chips"]

    def search_text(query_text, verify_barcode=None):
        assert query_text == "boulder canyon kettle chips"
        assert verify_barcode is None  # no barcode was ever decoded
        return {"barcode": None, "name": "Boulder Canyon Kettle Chips", "category": "Snacks"}

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=_no_barcodes,
        lookup_barcode_fn=lambda b: None,
        extract_ocr_fn=extract,
        search_text_fn=search_text,
    )

    assert result.resolution_source == "ocr_search"
    assert result.ocr_search_product["name"] == "Boulder Canyon Kettle Chips"
    assert result.barcode_product is None  # unverified -- not treated as an exact barcode match
    assert result.confidence < 1.0


def test_ocr_search_verified_by_detected_barcode_is_treated_as_exact(fake_frames, fake_classifier):
    """A barcode WAS decoded but lookup_barcode() didn't recognize it; OCR's
    text search then turns up a candidate carrying that exact code --
    verify_barcode is passed through and the result is promoted to
    barcode_product, same trust level as a normal barcode hit."""
    classifier = fake_classifier(
        classes=["apple", "banana", "carrot"],
        fixed_probs={"apple": 1 / 3, "banana": 1 / 3, "carrot": 1 / 3},
    )

    def detect(frame):
        return [{"type": "EAN13", "data": "0708163275647"}]

    def extract(frame):
        return ["boulder canyon kettle chips"]

    def search_text(query_text, verify_barcode=None):
        assert verify_barcode == "0708163275647"
        return {
            "barcode": "0708163275647",
            "name": "Boulder Canyon Kettle Chips",
            "category": "Snacks",
            "verified_by_barcode": True,
        }

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=detect,
        lookup_barcode_fn=lambda b: None,  # decoded but not recognized
        extract_ocr_fn=extract,
        search_text_fn=search_text,
    )

    assert result.resolution_source == "ocr_search"
    assert result.confidence == 1.0
    assert result.barcode_product is not None
    assert result.barcode_product["name"] == "Boulder Canyon Kettle Chips"


def test_ocr_search_skipped_when_vision_auto_accepts(fake_frames, fake_classifier):
    """A confident vision AUTO_ACCEPT is a free, instant answer -- spending
    a network round-trip on a fuzzier text search wouldn't improve on it."""
    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.95, "banana": 0.05})

    def extract(frame):
        return ["some packaging text"]

    def search_text(query_text, verify_barcode=None):
        raise AssertionError("search_off_by_text should not be called when vision AUTO_ACCEPTs")

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=_no_barcodes,
        lookup_barcode_fn=lambda b: None,
        extract_ocr_fn=extract,
        search_text_fn=search_text,
    )

    assert result.resolution_source == "vision"


def test_ocr_search_not_attempted_when_no_ocr_text(fake_frames, fake_classifier):
    classifier = fake_classifier(
        classes=["apple", "banana", "carrot"],
        fixed_probs={"apple": 1 / 3, "banana": 1 / 3, "carrot": 1 / 3},
    )

    def search_text(query_text, verify_barcode=None):
        raise AssertionError("search_off_by_text should not be called with no OCR text")

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=_no_barcodes,
        lookup_barcode_fn=lambda b: None,
        extract_ocr_fn=lambda f: [],
        search_text_fn=search_text,
    )

    assert result.resolution_source == "none"


def test_ocr_search_miss_falls_through_to_vision(fake_frames, fake_classifier):
    classifier = fake_classifier(
        classes=["apple", "banana", "carrot"],
        fixed_probs={"apple": 1 / 3, "banana": 1 / 3, "carrot": 1 / 3},
    )

    def extract(frame):
        return ["unrecognizable garbage text"]

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=_no_barcodes,
        lookup_barcode_fn=lambda b: None,
        extract_ocr_fn=extract,
        search_text_fn=lambda query_text, verify_barcode=None: None,
    )

    assert result.resolution_source == "none"  # vision was UNKNOWN too


def test_bboxes_default_to_none_when_detector_finds_nothing(fake_frames, fake_classifier):
    classifier = fake_classifier(classes=["apple", "banana"], fixed_probs={"apple": 0.9, "banana": 0.1})

    result = resolve_parallel(
        fake_frames,
        classifier,
        weight_g=None,
        profiles={},
        detect_barcodes_fn=_no_barcodes,
        lookup_barcode_fn=lambda b: None,
        detect_bbox_fn=lambda frame: None,
    )

    assert result.bboxes == [None] * len(fake_frames)
