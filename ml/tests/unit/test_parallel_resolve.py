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
