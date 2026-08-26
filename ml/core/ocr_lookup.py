"""Text extraction for SKU-level identification -- a third parallel signal
alongside barcode detection and vision classification (see
streaming/parallel_resolve.py). A barcode identifies an item exactly but
only if it's decodable; vision identifies a *category* but rarely the
specific product. OCR reads whatever text is printed on the packaging
(brand, product name), which is often enough to disambiguate between
visually similar products in the same category -- two different canned
soups look nearly identical to the vision classifier but read completely
differently -- and it still helps even when the barcode is turned away
from the camera or unreadable.

Uses RapidOCR (an ONNX Runtime port of the PaddleOCR models) rather than
full PaddleOCR itself -- same underlying models/accuracy, but no dependency
on the much heavier paddlepaddle framework, which matters for a CPU-only
local deployment (see project notes on local vs cloud compute). Runs
entirely offline once installed; no API key, no per-call cost, so unlike
barcode/Gemini it is deliberately NOT tracked in usage/store.py's
external-API budget ledger -- that ledger is about spend/rate-limit risk,
which a local model doesn't carry.
"""
from __future__ import annotations

import difflib
from typing import Any

_engine = None
_engine_load_failed = False


class OCRNotAvailableError(RuntimeError):
    """rapidocr-onnxruntime isn't installed -- callers should degrade
    gracefully (treat OCR as having found nothing) rather than crash the
    resolution chain over a missing optional dependency."""


def _get_engine():
    global _engine, _engine_load_failed
    if _engine is not None:
        return _engine
    if _engine_load_failed:
        raise OCRNotAvailableError("rapidocr-onnxruntime failed to load earlier; not retrying.")
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as e:
        _engine_load_failed = True
        raise OCRNotAvailableError(
            "The rapidocr-onnxruntime package is not installed -- run `pip install rapidocr-onnxruntime`."
        ) from e
    _engine = RapidOCR()
    return _engine


def extract_text(frame: Any) -> list[str]:
    """Run OCR on one frame, returning recognized text lines (best-guess
    order, positional/box info discarded -- callers only need the words).

    Returns [] if OCR isn't available or finds nothing -- never raises.
    This runs on every frame in the resolution window, so a missing or
    failed OCR engine should just mean "no OCR signal this frame", never
    break the barcode/vision paths running alongside it.
    """
    try:
        engine = _get_engine()
    except OCRNotAvailableError:
        return []
    try:
        result, _elapse = engine(frame)
    except Exception:
        return []
    if not result:
        return []
    return [line[1] for line in result if len(line) >= 2 and line[1]]


def _normalize_tokens(text: str) -> list[str]:
    return "".join(c.lower() if c.isalnum() else " " for c in text).split()


def match_category(
    ocr_lines: list[str],
    category_list: list[str],
    min_ratio: float = 0.6,
) -> tuple[str, float] | None:
    """Fuzzy-match extracted text against the known category/class-name
    list (cheap, local, no network) -- e.g. OCR reads "GREEN BEANS" off a
    label and that's matched against the class name `canned_green_beans`.

    Intentionally coarse (token overlap + difflib ratio, not a real
    product-name database lookup) -- good enough to offer a CONFIRM
    suggestion when vision alone is unsure, or to give Gemini's fallback
    prompt a head start (see streaming/resolution_chain.py). Never used to
    AUTO_ACCEPT on its own -- a fuzzy text match isn't reliable enough for
    that, the same way a plausible vision guess alone isn't either.
    """
    if not ocr_lines or not category_list:
        return None

    joined = " ".join(_normalize_tokens(" ".join(ocr_lines)))
    if not joined:
        return None

    best_class, best_score = None, 0.0
    for cls in category_list:
        cls_tokens = " ".join(_normalize_tokens(cls.replace("_", " ")))
        if not cls_tokens:
            continue
        score = difflib.SequenceMatcher(None, joined, cls_tokens).ratio()
        # Reward a clean substring hit (OCR text contains the class name
        # as a phrase, e.g. brand + product printed together) more than
        # the whole-string ratio alone would.
        if cls_tokens in joined:
            score = max(score, 0.9)
        if score > best_score:
            best_class, best_score = cls, score

    if best_class is not None and best_score >= min_ratio:
        return best_class, best_score
    return None
