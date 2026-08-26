"""Constrained VLM identification -- the last-resort path when neither
barcode lookup nor the vision classifier resolves an item confidently.
Slow and costly relative to the rest of the streaming package, so this is
meant to be called rarely (once per stuck item), not per-frame.

Uses the `google-genai` SDK (the currently-installed/maintained package;
`google-generativeai` is the older, now-deprecated one and was not present
in this environment -- see the module docstring note in the project report
for details).

The prompt is deliberately constrained to `category_list` so the answer
slots into the existing class taxonomy rather than inventing incompatible
new class names -- Gemini is asked to pick the closest entry from that
exact list, plus give a free-text specific guess for a human to read.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from core import paths as _paths  # noqa: F401 -- import-time side effect: loads .env before DEFAULT_MODEL below reads GEMINI_MODEL
from usage.tracking import track_call

try:  # pragma: no cover - exercised implicitly by every test in this file
    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover - only if google-genai isn't installed at all
    genai = None
    genai_errors = None
    genai_types = None

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
MAX_FRAMES = 2  # "1-2 representative frames", per spec -- keep the request small/cheap


class GeminiNotConfiguredError(RuntimeError):
    """No usable Gemini credentials/SDK -- caller should degrade gracefully
    (e.g. fall back to asking a human) instead of treating this as a normal
    identification failure."""


class GeminiRequestError(RuntimeError):
    """The Gemini API call itself failed (network error, rate limit, bad
    request, malformed frame, etc)."""


class GeminiResponseError(RuntimeError):
    """Gemini responded, but the response wasn't the expected JSON shape."""


def _resolve_api_key(api_key: str | None) -> str:
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise GeminiNotConfiguredError(
            "No Gemini API key available -- set the GEMINI_API_KEY environment "
            "variable or pass api_key= explicitly."
        )
    return key


def _encode_frame(frame: Any) -> bytes:
    """BGR ndarray (cv2 convention) -> PNG bytes for Part.from_bytes. Frames
    that are already encoded bytes (a test double, or a caller that already
    has a JPEG/PNG buffer) pass through unchanged."""
    if isinstance(frame, (bytes, bytearray)):
        return bytes(frame)
    import cv2  # local import: keep this module importable without cv2 installed

    ok, buf = cv2.imencode(".png", frame)
    if not ok:
        raise GeminiRequestError("Could not encode a frame as PNG for the Gemini request.")
    return buf.tobytes()


def _build_prompt(category_list: list[str], weight_g: float | None, ocr_text: list[str] | None = None) -> str:
    categories = ", ".join(category_list)
    weight_line = f"\nThe item weighs approximately {weight_g:g}g.\n" if weight_g is not None else ""
    ocr_line = ""
    if ocr_text:
        # Free hint -- OCR already ran locally as part of the parallel
        # resolution chain (core/ocr_lookup.py), so passing it along costs
        # nothing extra and can only help Gemini's guess be more specific
        # (e.g. distinguishing between two visually similar canned goods).
        ocr_line = "\nText our OCR system read off the item's packaging (may be partial or noisy): " + " | ".join(ocr_text) + "\n"
    return (
        "You are helping identify a grocery/pantry item from photo(s) taken by an "
        "automatic food-pantry inventory scanner.\n"
        "Pick the single closest matching category from EXACTLY this list "
        f"(reproduce the spelling exactly as given): [{categories}]\n"
        f"{weight_line}"
        f"{ocr_line}"
        "Respond with ONLY a JSON object and nothing else, in this exact shape:\n"
        '{"category": "<one entry copied verbatim from the list above>", '
        '"specific_guess": "<free-text specific product guess, e.g. \'canned green beans\'>", '
        '"confidence": "<low|medium|high>"}'
    )


def _parse_response(text: str | None, category_list: list[str]) -> dict:
    if not text or not text.strip():
        raise GeminiResponseError("Empty response from Gemini.")

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise GeminiResponseError(f"Could not find a JSON object in Gemini's response: {text!r}")

    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as e:
        raise GeminiResponseError(f"Gemini's response was not valid JSON: {text!r}") from e

    if not isinstance(parsed, dict) or "category" not in parsed or not parsed.get("category"):
        raise GeminiResponseError(f"Gemini's response is missing a 'category' field: {parsed!r}")

    parsed.setdefault("specific_guess", None)
    parsed.setdefault("confidence", None)
    parsed["category_in_list"] = (not category_list) or (parsed["category"] in category_list)
    return parsed


def identify_item(
    frames: list,
    category_list: list[str],
    weight_g: float | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    ocr_text: list[str] | None = None,
) -> dict | None:
    """Ask Gemini to identify an item from 1-2 representative frames,
    constrained to `category_list`. `ocr_text`, if given, is text
    core/ocr_lookup.py already read off the packaging during the parallel
    resolution chain -- passed through as a free hint in the prompt.

    Returns a dict shaped like
    {"category": ..., "specific_guess": ..., "confidence": ..., "category_in_list": bool}.

    Raises GeminiNotConfiguredError if no API key (and no SDK) is available,
    GeminiRequestError if the API call itself fails, and GeminiResponseError
    if Gemini responds but not in the expected shape. Callers should treat
    GeminiNotConfiguredError as "this path isn't available right now" (degrade
    to asking a human) rather than a transient failure worth retrying.

    Every call is recorded to the usage ledger (usage/store.py) via
    usage.tracking.track_call -- this thin wrapper's only job is that
    classification (not_configured / error / hit); all the actual work is
    in _identify_item_impl() below, unchanged. Raising behavior and the
    return shape are identical to before this tracking was added.
    """
    query = f"{len(frames)} frame(s), model={model}"
    with track_call("gemini", "identify_item", query=query) as call:
        try:
            result = _identify_item_impl(frames, category_list, weight_g=weight_g, api_key=api_key, model=model, ocr_text=ocr_text)
        except GeminiNotConfiguredError as e:
            call.mark("not_configured", error_message=str(e))
            raise
        except (GeminiRequestError, GeminiResponseError) as e:
            call.mark("error", error_message=str(e))
            raise
        call.mark("hit")
        return result


def _identify_item_impl(
    frames: list,
    category_list: list[str],
    weight_g: float | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    ocr_text: list[str] | None = None,
) -> dict | None:
    """The actual Gemini call + response parsing -- see identify_item()
    above for the public contract (docstring, exceptions, tracking). Split
    out so identify_item() can wrap this with usage tracking without its
    try/except getting tangled up with Gemini's own error handling below."""
    key = _resolve_api_key(api_key)
    if genai is None:
        raise GeminiNotConfiguredError(
            "The google-genai package is not installed -- run `pip install google-genai`."
        )
    if not frames:
        raise GeminiRequestError("identify_item() needs at least one frame.")

    sample_frames = frames[:MAX_FRAMES]
    prompt = _build_prompt(category_list, weight_g, ocr_text)

    try:
        image_parts = [genai_types.Part.from_bytes(data=_encode_frame(f), mime_type="image/png") for f in sample_frames]
    except GeminiRequestError:
        raise
    except Exception as e:
        raise GeminiRequestError(f"Could not prepare frames for the Gemini request: {e}") from e

    try:
        client = genai.Client(api_key=key)
        response = client.models.generate_content(model=model, contents=[prompt, *image_parts])
    except genai_errors.APIError as e:
        raise GeminiRequestError(f"Gemini API call failed: {e}") from e
    except Exception as e:  # network/transport errors the SDK doesn't wrap in APIError
        raise GeminiRequestError(f"Gemini API call failed: {e}") from e

    try:
        text = response.text
    except Exception as e:
        raise GeminiResponseError(f"Could not read text from Gemini's response: {e}") from e

    return _parse_response(text, category_list)
