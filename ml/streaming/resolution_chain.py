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
from dataclasses import dataclass, field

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
    # Human-readable step log for the whole chain (barcode attempt -> OCR ->
    # vision -> Gemini, whichever steps actually ran) -- starts as a copy of
    # parallel_result.trace, with the Gemini step (if reached) appended.
    # Exists so a UI can show "what did the backend actually do" for this
    # one item without reaching into every sub-result's internals itself.
    trace: list[str] = field(default_factory=list)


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
    search_text_fn=None,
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
        search_text_fn=search_text_fn,
    )

    trace = list(parallel.trace)

    if parallel.resolution_source == "barcode":
        product = parallel.barcode_product or {}
        # A barcode match already IS exact-SKU identity -- unlike the vision
        # fallback path, there's no reason to settle for the deliberately
        # broad `category` (see core.barcode_lookup._simplify_category's
        # docstring: that one exists for vision-training/weight-profile
        # grouping, not for naming the actual item). `name` is the real
        # product name and wins here; `specific_category` (deeper than
        # `category`, e.g. "Potato Crisps" vs "Plant Based Foods" for the
        # same product) is the fallback if a source has no name at all.
        class_name = slugify(product.get("name") or product.get("specific_category") or product.get("category") or "unknown_item")
        return ChainResult(
            status=STATUS_RESOLVED,
            source="barcode",
            class_name=class_name,
            confidence=1.0,
            barcode=product.get("barcode"),
            barcode_product=product,
            parallel_result=parallel,
            trace=trace,
        )

    if parallel.resolution_source == "ocr_search":
        # search_off_by_text() already decided verified vs. not (see its
        # own docstring); a verified hit is exactly as trustworthy as a
        # normal barcode match -- source="barcode" here so it gets the
        # same auto-resolve treatment AND the same onboarding side effects
        # (modes/online_mode.py's _finalize_item gates both on
        # chain_result.source == "barcode"). An unverified hit is a real
        # product-database match but still just a fuzzy text search, so it
        # needs a human tap like any other guess.
        product = parallel.ocr_search_product or {}
        verified = bool(product.get("verified_by_barcode"))
        class_name = slugify(product.get("name") or product.get("specific_category") or product.get("category") or "unknown_item")
        return ChainResult(
            status=STATUS_RESOLVED if verified else STATUS_NEEDS_CONFIRM,
            source="barcode" if verified else "ocr_search",
            class_name=class_name,
            confidence=parallel.confidence,
            barcode=product.get("barcode") if verified else None,
            barcode_product=product if verified else None,
            parallel_result=parallel,
            trace=trace,
        )

    if parallel.resolution_source == "vision" and parallel.vision_result.decision == "AUTO_ACCEPT":
        return ChainResult(
            status=STATUS_RESOLVED,
            source="vision",
            class_name=parallel.vision_result.top_class,
            confidence=parallel.vision_result.confidence,
            parallel_result=parallel,
            trace=trace,
        )

    if parallel.resolution_source == "vision" and parallel.vision_result.decision == "CONFIRM":
        return ChainResult(
            status=STATUS_NEEDS_CONFIRM,
            source="vision",
            class_name=parallel.vision_result.top_class,
            confidence=parallel.vision_result.confidence,
            parallel_result=parallel,
            trace=trace,
        )

    # Vision came back UNKNOWN (or found no barcode-recognized item at
    # all), but OCR read text off the packaging that fuzzy-matches a known
    # class -- weaker than a real vision result, so this still needs a
    # human tap, but it's a real suggestion rather than nothing. E.g. the
    # barcode is turned away from camera and two canned soups look
    # identical to the classifier, but their labels don't.
    if parallel.ocr_match is not None:
        ocr_class, ocr_score = parallel.ocr_match
        trace.append(f"Using OCR text match {ocr_class!r} as a suggestion -- needs a human tap to confirm.")
        return ChainResult(
            status=STATUS_NEEDS_CONFIRM,
            source="ocr",
            class_name=ocr_class,
            confidence=ocr_score,
            parallel_result=parallel,
            trace=trace,
        )

    # Nothing local resolved it -- last resort: Gemini, constrained to the
    # existing category list, with whatever OCR text was read (in step 1
    # above) passed along as a free hint since it cost nothing extra.
    # Never auto-committed.
    if not frames:
        trace.append("No frames available -- cannot even try Gemini.")
        return ChainResult(
            status=STATUS_NEEDS_HUMAN,
            source="none",
            parallel_result=parallel,
            gemini_error="No frames available to attempt identification.",
            trace=trace,
        )

    gemini_fn = gemini_fn or gf.identify_item

    sample_n = min(len(frames), gf.MAX_FRAMES)
    ocr_hint = parallel.ocr_lines or None
    trace.append(
        f"Sending {sample_n} frame(s) to Gemini -- constrained to {len(cats)} known "
        f"categor{'y' if len(cats) == 1 else 'ies'}, weight={weight_g!r}, "
        + (f"OCR hint: {', '.join(ocr_hint[:5])}{', ...' if len(ocr_hint) > 5 else ''}." if ocr_hint else "no OCR hint.")
    )

    try:
        guess = gemini_fn(frames, cats, weight_g=weight_g, ocr_text=ocr_hint)
    except gf.GeminiNotConfiguredError as e:
        trace.append(f"Gemini unavailable: {e}")
        return ChainResult(status=STATUS_NEEDS_HUMAN, source="none", parallel_result=parallel, gemini_error=str(e), trace=trace)
    except (gf.GeminiRequestError, gf.GeminiResponseError) as e:
        trace.append(f"Gemini call failed: {e}")
        return ChainResult(status=STATUS_NEEDS_HUMAN, source="none", parallel_result=parallel, gemini_error=str(e), trace=trace)

    if not guess:
        trace.append("Gemini returned no usable guess.")
        return ChainResult(status=STATUS_NEEDS_HUMAN, source="none", parallel_result=parallel, trace=trace)

    confidence = _GEMINI_CONFIDENCE_MAP.get(str(guess.get("confidence") or "").lower(), 0.0)
    trace.append(
        f"Gemini suggested {guess.get('category')!r} (specific guess: {guess.get('specific_guess')!r}, "
        f"stated confidence: {guess.get('confidence')!r}) -- needs a human tap to confirm."
    )
    # specific_guess ("canned green beans") is Gemini's actual free-text
    # read of the item -- category is deliberately just whichever existing
    # taxonomy entry it was constrained to pick from (see gemini_fallback.py's
    # prompt), which can be much broader than what Gemini actually saw. The
    # pending tray's name field should default to the more useful one, same
    # name-first-then-broader-fallback priority the barcode branch above
    # already uses for exactly this reason.
    suggested_name = guess.get("specific_guess") or guess.get("category")
    return ChainResult(
        status=STATUS_NEEDS_CONFIRM,
        source="gemini",
        class_name=slugify(suggested_name) if suggested_name else None,
        confidence=confidence,
        parallel_result=parallel,
        gemini_guess=guess,
        trace=trace,
    )
