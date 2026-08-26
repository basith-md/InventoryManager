"""Concurrent barcode-vs-vision-vs-OCR resolution over a fixed frame window.

Barcode search shouldn't have to "fail first" before vision starts -- all
three signals are run concurrently with a ThreadPoolExecutor (all are
I/O/CPU light enough that real threading is fine; no need for
multiprocessing).

This module has no real streaming socket to race against yet (that's a
later stage), so it operates on a fixed list of frames: given that, "run
all three to completion" is well-defined and fast, which makes the
tie-break rule easy to apply correctly -- see resolve_parallel().

Tie-break rule: if a barcode is found *and OFF recognizes it*, it always
wins over vision or OCR, even if they'd have (or already did) resolve
confidently -- exact identity beats a category-level guess. Rather than
trying to implement a live race with early cancellation (real value only
once there's an actual open-ended stream to cancel against), all three
searches simply run to completion and the tie-break is applied when
combining results.

OCR (core/ocr_lookup.py) never resolves an item by itself here -- text
read off packaging is a much weaker signal than a decoded barcode or a
confident vision classification, so it's carried through as
`ocr_lines`/`ocr_match` for the caller (streaming/resolution_chain.py) to
use as a tie-breaker or a hint to Gemini's fallback prompt, not as a
fourth resolution_source.

Before any of the three run, every frame is cropped to the object's
bounding box (core/object_bbox.py -- a cheap edge-detection localizer, not
core/pseudo_label.py's much slower GrabCut segmentation). This matters for
more than OCR: the vision classifier was trained on tightly-cropped product
photos (Fruits-360's studio shots, this project's own onboarding crops),
so handing it a raw countertop frame -- background, hands, clutter and all
-- is itself a source of the "confidently wrong" guesses a live test can
turn up. A tight crop narrows that gap for barcode and OCR too: both do
better with less background noise to search through. Detection failing on
a given frame (nothing found, or the scene is empty) degrades to using
that frame uncropped, never drops it.
"""
from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass, field
from typing import Any

from core import barcode_lookup as bl
from core import object_bbox as obbox
from core import ocr_lookup as ocr
from core import weight_profile as wp
from core.resolve import Resolution, resolve_product


@dataclass
class ParallelResolveResult:
    resolution_source: str  # "barcode" | "vision" | "none"
    barcode_product: dict | None = None
    vision_result: Resolution | None = None
    confidence: float = 0.0
    trace: list[str] = field(default_factory=list)
    ocr_lines: list[str] = field(default_factory=list)
    ocr_match: tuple[str, float] | None = None
    bboxes: list[tuple[int, int, int, int] | None] = field(default_factory=list)


def _crop_frames_to_object(frames: list, detect_bbox_fn=None) -> tuple[list, list]:
    """Detect + crop every frame to the object's bounding box before any of
    barcode/vision/OCR sees it. Returns (cropped_frames, bboxes) -- bboxes
    (one per input frame, in that frame's own coordinates, or None where
    nothing was found) is carried on the result for callers that want to
    show or log what was detected, not just consumed internally."""
    detect_bbox_fn = detect_bbox_fn or obbox.detect_bbox
    cropped = []
    bboxes = []
    for frame in frames:
        bbox = detect_bbox_fn(frame)
        bboxes.append(bbox)
        cropped.append(obbox.crop_to_bbox(frame, bbox))
    return cropped, bboxes


def _find_barcode_in_frames(frames: list, detect_fn=None, lookup_fn=None) -> dict | None:
    """Scan frames in order for the first barcode Open Food Facts actually
    recognizes. Independent reimplementation of the same frame-by-frame scan
    the old, now-retired scan_pipeline.py's _find_barcode() used to do."""
    detect_fn = detect_fn or bl.detect_barcodes
    lookup_fn = lookup_fn or bl.lookup_barcode
    for frame in frames:
        for code in detect_fn(frame):
            product = lookup_fn(code["data"])
            if product is not None:
                return product
    return None


def _extract_ocr_in_frames(frames: list, extract_fn=None, category_list: list[str] | None = None) -> tuple[list[str], tuple[str, float] | None]:
    """OCR every frame, dedupe the recognized lines, and (if a category
    list was given) fuzzy-match the combined text against it. Runs on all
    frames rather than stopping at the first hit -- unlike a barcode, a
    single OCR read is often partial (motion blur, an angled label), so
    combining lines across frames gives the fuzzy matcher more to work
    with."""
    extract_fn = extract_fn or ocr.extract_text
    lines: list[str] = []
    for frame in frames:
        for line in extract_fn(frame):
            if line not in lines:
                lines.append(line)
    match = ocr.match_category(lines, category_list) if category_list else None
    return lines, match


def _vision_classify_frames(frames: list, weight_g: float | None, classifier, profiles: dict) -> Resolution:
    """Average the vision model's prediction across every frame (one item
    shown over time from multiple angles), then fuse with weight as usual.
    Same per-frame-averaging pattern the old scan_pipeline.py's
    _vision_classify_frames() used, reimplemented independently for the
    same reason as above."""
    per_frame_probs = [classifier.predict_proba(f) for f in frames]
    classes = per_frame_probs[0].keys()
    avg_probs = {c: sum(p[c] for p in per_frame_probs) / len(per_frame_probs) for c in classes}
    return resolve_product(avg_probs, weight_g, profiles)


def resolve_parallel(
    frames: list,
    classifier: Any,
    weight_g: float | None = None,
    profiles: dict | None = None,
    detect_barcodes_fn=None,
    lookup_barcode_fn=None,
    extract_ocr_fn=None,
    category_list: list[str] | None = None,
    detect_bbox_fn=None,
) -> ParallelResolveResult:
    """Crop every frame to the object's bounding box (core/object_bbox.py),
    then run barcode search, vision classification, and OCR text extraction
    concurrently over the crops, then apply the barcode-always-wins
    tie-break. OCR never becomes `resolution_source` itself -- see this
    module's docstring -- it's carried on the result for the caller to use.

    `classifier` is duck-typed like core.infer.ProduceClassifier: needs
    .predict_proba(frame) -> dict[class, prob] (and conventionally exposes
    .classes, though this function doesn't need to read it directly since
    the class set comes from predict_proba's own keys).

    `category_list` is optional -- pass it (streaming/resolution_chain.py
    does, via get_category_list()) to have OCR's extracted text
    fuzzy-matched against known classes; omit it to just get the raw
    `ocr_lines` with no `ocr_match`.
    """
    if not frames:
        return ParallelResolveResult(resolution_source="none", confidence=0.0, trace=["No frames provided."])

    profiles = profiles if profiles is not None else wp.load_profiles()

    cropped_frames, bboxes = _crop_frames_to_object(frames, detect_bbox_fn)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        barcode_future = executor.submit(_find_barcode_in_frames, cropped_frames, detect_barcodes_fn, lookup_barcode_fn)
        vision_future = executor.submit(_vision_classify_frames, cropped_frames, weight_g, classifier, profiles)
        ocr_future = executor.submit(_extract_ocr_in_frames, cropped_frames, extract_ocr_fn, category_list)
        # .result() on each simply waits for that future -- all three were
        # already submitted and are running concurrently on the pool.
        barcode_product = barcode_future.result()
        vision_result = vision_future.result()
        ocr_lines, ocr_match = ocr_future.result()

    found = sum(1 for b in bboxes if b is not None)
    trace: list[str] = [f"Object detected in {found}/{len(frames)} frame(s); cropped before barcode/vision/OCR."]
    if ocr_lines:
        trace.append(f"OCR read {len(ocr_lines)} text line(s)" + (f", matched {ocr_match[0]!r} ({ocr_match[1]:.2f})." if ocr_match else ", no confident category match."))

    if barcode_product is not None:
        trace.append(f"Barcode {barcode_product.get('barcode')!r} recognized -- wins over vision/OCR by policy.")
        return ParallelResolveResult(
            resolution_source="barcode",
            barcode_product=barcode_product,
            vision_result=vision_result,
            confidence=1.0,
            trace=trace,
            ocr_lines=ocr_lines,
            ocr_match=ocr_match,
            bboxes=bboxes,
        )

    if vision_result.decision != "UNKNOWN":
        trace.append(f"No recognized barcode; vision resolved to {vision_result.top_class!r} ({vision_result.decision}).")
        return ParallelResolveResult(
            resolution_source="vision",
            barcode_product=None,
            vision_result=vision_result,
            confidence=vision_result.confidence,
            trace=trace,
            ocr_lines=ocr_lines,
            ocr_match=ocr_match,
            bboxes=bboxes,
        )

    trace.append("Neither barcode nor vision resolved this item.")
    return ParallelResolveResult(
        resolution_source="none",
        barcode_product=None,
        vision_result=vision_result,
        confidence=vision_result.confidence,
        trace=trace,
        ocr_lines=ocr_lines,
        ocr_match=ocr_match,
        bboxes=bboxes,
    )
