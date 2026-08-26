"""Shared "how do we name/identify this item" chain, used by BOTH Online
Mode and Training Mode -- this is the ONE place barcode -> OFF -> vision ->
Gemini fallback logic lives, so modes/online_mode.py and
modes/training_mode.py both call into it rather than each re-implementing
their own version.

The chain:
  1. streaming.parallel_resolve.resolve_parallel() first crops every frame
     to the object's bounding box (core/object_bbox.py), then races
     barcode lookup, the vision classifier, and OCR text extraction
     (core/ocr_lookup.py) concurrently over the crops. Barcode always wins
     if OFF recognizes it -- see that module's docstring for the tie-break
     rationale. OCR never wins outright (packaging text is a weaker signal
     than a decoded barcode or a confident vision result) -- it's carried
     through as `ocr_lines` / `ocr_match` for steps 3 and 4 below to use.
  2. A recognized barcode, or a vision result that crosses AUTO_ACCEPT,
     resolves the item outright (status="resolved") -- a caller-side human
     doesn't need to be consulted at all.
  3. A vision result that reaches CONFIRM needs a human tap before it can
     be trusted (status="needs_confirm", source="vision"). If vision
     instead lands on UNKNOWN but OCR's extracted text fuzzy-matched a
     known category (ocr_match set), that becomes the CONFIRM suggestion
     instead (status="needs_confirm", source="ocr") -- e.g. the barcode is
     unreadable and vision can't tell two canned soups apart, but the
     label text can.
  4. Neither barcode, vision, nor OCR resolved anything -- last resort:
     streaming.gemini_fallback.identify_item(), constrained to the existing
     category list, given whatever OCR text was read as a hint (it costs
     nothing extra -- OCR already ran in step 1). A successful guess still
     needs a human tap (status="needs_confirm", source="gemini") -- it is a
     suggestion, never auto-committed. If Gemini itself isn't
     available/fails (no API key in this environment raises
     GeminiNotConfiguredError -- expected, not a bug), that degrades to
     status="needs_human": no suggestion at all, just wait for a person to
     type a name in.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from core import weight_profile as wp
from core.paths import ML_ROOT
from streaming import gemini_fallback as gf
from streaming.parallel_resolve import ParallelResolveResult, resolve_parallel

CROP_CACHE_DIR = os.path.join(ML_ROOT, "cache", "crops")

STATUS_RESOLVED = "resolved"
STATUS_NEEDS_CONFIRM = "needs_confirm"
STATUS_NEEDS_HUMAN = "needs_human"

_GEMINI_CONFIDENCE_MAP = {"low": 0.3, "medium": 0.6, "high": 0.85}


def slugify(name: str) -> str:
    """Identical to the old, now-retired scan_pipeline.py's _slugify() --
    copied rather than imported since this package was never meant to
    depend on that module."""
    return "".join(c if c.isalnum() else "_" for c in name).strip("_") or "uncategorized"


def get_category_list(profiles: dict | None = None) -> list[str]:
    """The existing category/class taxonomy, for constraining Gemini's
    guess to something that slots into it rather than inventing an
    incompatible new name.

    core.dataset.discover_produce_classes() would also give a class list,
    but it pulls in torch (and a hardcoded raw-photo Dataset directory) just
    to answer this -- overkill for "what categories do we already know
    about". This instead unions two cheaper signals that are already
    exactly what defines "a known category" elsewhere in this codebase:
    every class with saved training crops (core/onboard_new_product.py's
    CROP_CACHE_DIR) and every class with a weight profile entry (some
    barcode/OFF-only classes get a weight sample before they ever get
    crops -- see core/barcode_lookup.py's off-declared-weight path).
    """
    from_crops: list[str] = []
    if os.path.isdir(CROP_CACHE_DIR):
        from_crops = [
            d for d in os.listdir(CROP_CACHE_DIR)
            if os.path.isdir(os.path.join(CROP_CACHE_DIR, d)) and os.listdir(os.path.join(CROP_CACHE_DIR, d))
        ]
    profiles = profiles if profiles is not None else wp.load_profiles()
    return sorted(set(from_crops) | set(profiles.keys()))


@dataclass
class ChainResult:
    status: str  # "resolved" | "needs_confirm" | "needs_human"
    source: str  # "barcode" | "vision" | "gemini" | "none"
    class_name: str | None = None
    confidence: float = 0.0
    barcode: str | None = None
    barcode_product: dict | None = None
    parallel_result: ParallelResolveResult | None = None
    gemini_guess: dict | None = None
    gemini_error: str | None = None


def run_naming_chain(
    frames: list,
    classifier,
    weight_g: float | None = None,
    profiles: dict | None = None,
    category_list: list[str] | None = None,
    gemini_fn=None,
    detect_barcodes_fn=None,
    lookup_barcode_fn=None,
    extract_ocr_fn=None,
    detect_bbox_fn=None,
) -> ChainResult:
    """Run the shared barcode -> vision -> Gemini chain over one item's
    frames. `weight_g` should already be a *per-unit* weight (the same
    convention core.resolve.resolve_product uses) -- a caller juggling a
    multi-item bag should divide by core.quantity.resolve_quantity()'s
    count before calling this, same as core.resolve.resolve_scan() does for
    its own resolve_product() call."""
    profiles = profiles if profiles is not None else wp.load_profiles()
    cats = category_list if category_list is not None else get_category_list(profiles)

    parallel = resolve_parallel(
        frames,
        classifier,
        weight_g=weight_g,
        profiles=profiles,
        detect_barcodes_fn=detect_barcodes_fn,
        lookup_barcode_fn=lookup_barcode_fn,
        extract_ocr_fn=extract_ocr_fn,
        category_list=cats,
        detect_bbox_fn=detect_bbox_fn,
    )

    if parallel.resolution_source == "barcode":
        product = parallel.barcode_product or {}
        class_name = slugify(product.get("category") or product.get("name") or "unknown_item")
        return ChainResult(
            status=STATUS_RESOLVED,
            source="barcode",
            class_name=class_name,
            confidence=1.0,
            barcode=product.get("barcode"),
            barcode_product=product,
            parallel_result=parallel,
        )

    if parallel.resolution_source == "vision" and parallel.vision_result.decision == "AUTO_ACCEPT":
        return ChainResult(
            status=STATUS_RESOLVED,
            source="vision",
            class_name=parallel.vision_result.top_class,
            confidence=parallel.vision_result.confidence,
            parallel_result=parallel,
        )

    if parallel.resolution_source == "vision" and parallel.vision_result.decision == "CONFIRM":
        return ChainResult(
            status=STATUS_NEEDS_CONFIRM,
            source="vision",
            class_name=parallel.vision_result.top_class,
            confidence=parallel.vision_result.confidence,
            parallel_result=parallel,
        )

    # Vision came back UNKNOWN (or found no barcode-recognized item at
    # all), but OCR read text off the packaging that fuzzy-matches a known
    # class -- weaker than a real vision result, so this still needs a
    # human tap, but it's a real suggestion rather than nothing. E.g. the
    # barcode is turned away from camera and two canned soups look
    # identical to the classifier, but their labels don't.
    if parallel.ocr_match is not None:
        ocr_class, ocr_score = parallel.ocr_match
        return ChainResult(
            status=STATUS_NEEDS_CONFIRM,
            source="ocr",
            class_name=ocr_class,
            confidence=ocr_score,
            parallel_result=parallel,
        )

    # Nothing local resolved it -- last resort: Gemini, constrained to the
    # existing category list, with whatever OCR text was read (in step 1
    # above) passed along as a free hint since it cost nothing extra.
    # Never auto-committed.
    if not frames:
        return ChainResult(
            status=STATUS_NEEDS_HUMAN,
            source="none",
            parallel_result=parallel,
            gemini_error="No frames available to attempt identification.",
        )

    gemini_fn = gemini_fn or gf.identify_item

    try:
        guess = gemini_fn(frames, cats, weight_g=weight_g, ocr_text=parallel.ocr_lines or None)
    except gf.GeminiNotConfiguredError as e:
        return ChainResult(status=STATUS_NEEDS_HUMAN, source="none", parallel_result=parallel, gemini_error=str(e))
    except (gf.GeminiRequestError, gf.GeminiResponseError) as e:
        return ChainResult(status=STATUS_NEEDS_HUMAN, source="none", parallel_result=parallel, gemini_error=str(e))

    if not guess:
        return ChainResult(status=STATUS_NEEDS_HUMAN, source="none", parallel_result=parallel)

    confidence = _GEMINI_CONFIDENCE_MAP.get(str(guess.get("confidence") or "").lower(), 0.0)
    return ChainResult(
        status=STATUS_NEEDS_CONFIRM,
        source="gemini",
        class_name=slugify(guess.get("category")) if guess.get("category") else None,
        confidence=confidence,
        parallel_result=parallel,
        gemini_guess=guess,
    )
