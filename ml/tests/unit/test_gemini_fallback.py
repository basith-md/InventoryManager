from __future__ import annotations

import importlib

import pytest

from streaming import gemini_fallback


@pytest.fixture(autouse=True)
def _isolate_usage_db(scratch_ml_root):
    """identify_item() now records one usage.store.ApiCallRecord per call
    (see streaming/gemini_fallback.py's tracking wrapper) -- without this,
    every test below would write a real row to the actual project's
    ml/cache/api_usage.db as a side effect. Reload chain must go
    core.paths -> usage.store -> usage.tracking -> streaming.gemini_fallback,
    in that order: each module imports concrete values (not just the
    module) from the one before it, so reloading out of order would leave a
    later module holding a stale DB_PATH/record_call bound from before
    scratch_ml_root took effect -- same caching hazard test_inventory_store.py's
    module docstring describes for core.paths.ML_ROOT.

    gemini_fallback is reloaded in place (not re-imported), so the
    `gemini_fallback` name already imported at this file's top keeps working
    for every test's `monkeypatch.setattr(gemini_fallback.genai, ...)` calls.
    """
    import core.paths as paths_mod

    importlib.reload(paths_mod)
    import usage.store as usage_store_mod

    importlib.reload(usage_store_mod)
    import usage.tracking as usage_tracking_mod

    importlib.reload(usage_tracking_mod)
    importlib.reload(gemini_fallback)


CATEGORIES = ["canned-vegetables", "fresh-produce", "snacks"]


class _FakeResponse:
    def __init__(self, text):
        self.text = text


def _make_fake_client(response=None, exception=None):
    """Builds a stand-in for google.genai.Client whose .models.generate_content
    either returns `response` or raises `exception` -- lets tests exercise
    identify_item()'s parsing/error-handling without a real API key or
    network access."""

    class _FakeModels:
        def generate_content(self, model, contents):
            if exception is not None:
                raise exception
            return response

    class _FakeClient:
        def __init__(self, api_key=None):
            self.api_key = api_key
            self.models = _FakeModels()

    return _FakeClient


# -- missing configuration ----------------------------------------------------

def test_missing_api_key_raises_specific_exception(monkeypatch, fake_frame):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(gemini_fallback.GeminiNotConfiguredError):
        gemini_fallback.identify_item([fake_frame], CATEGORIES, api_key=None)


def test_env_var_api_key_is_used_when_not_passed_explicitly(monkeypatch, fake_frame):
    monkeypatch.setenv("GEMINI_API_KEY", "env-key-123")
    monkeypatch.setattr(
        gemini_fallback.genai,
        "Client",
        _make_fake_client(response=_FakeResponse('{"category": "snacks", "specific_guess": "chips", "confidence": "low"}')),
    )
    result = gemini_fallback.identify_item([fake_frame], CATEGORIES)
    assert result["category"] == "snacks"


def test_no_frames_raises_request_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    with pytest.raises(gemini_fallback.GeminiRequestError):
        gemini_fallback.identify_item([], CATEGORIES)


# -- successful mocked response -----------------------------------------------

def test_mocked_successful_response_parses_correctly(monkeypatch, fake_frame):
    fake_client = _make_fake_client(
        response=_FakeResponse(
            '{"category": "canned-vegetables", "specific_guess": "canned green beans", "confidence": "high"}'
        )
    )
    monkeypatch.setattr(gemini_fallback.genai, "Client", fake_client)

    result = gemini_fallback.identify_item([fake_frame], CATEGORIES, weight_g=411.0, api_key="test-key")

    assert result["category"] == "canned-vegetables"
    assert result["specific_guess"] == "canned green beans"
    assert result["confidence"] == "high"
    assert result["category_in_list"] is True


def test_response_with_surrounding_prose_still_parses(monkeypatch, fake_frame):
    # Real LLMs sometimes wrap JSON in commentary despite instructions --
    # the parser should still find and use the embedded object.
    text = 'Sure, here you go:\n{"category": "fresh-produce", "specific_guess": "banana", "confidence": "medium"}\nHope that helps!'
    monkeypatch.setattr(gemini_fallback.genai, "Client", _make_fake_client(response=_FakeResponse(text)))

    result = gemini_fallback.identify_item([fake_frame], CATEGORIES, api_key="test-key")
    assert result["category"] == "fresh-produce"


def test_category_outside_list_is_flagged_not_raised(monkeypatch, fake_frame):
    text = '{"category": "electronics", "specific_guess": "usb cable", "confidence": "low"}'
    monkeypatch.setattr(gemini_fallback.genai, "Client", _make_fake_client(response=_FakeResponse(text)))

    result = gemini_fallback.identify_item([fake_frame], CATEGORIES, api_key="test-key")
    assert result["category"] == "electronics"
    assert result["category_in_list"] is False


# -- malformed response ---------------------------------------------------

def test_malformed_response_raises_clearly(monkeypatch, fake_frame):
    monkeypatch.setattr(
        gemini_fallback.genai, "Client", _make_fake_client(response=_FakeResponse("Sorry, I can't help with that."))
    )
    with pytest.raises(gemini_fallback.GeminiResponseError):
        gemini_fallback.identify_item([fake_frame], CATEGORIES, api_key="test-key")


def test_response_missing_category_field_raises(monkeypatch, fake_frame):
    text = '{"specific_guess": "canned green beans", "confidence": "high"}'
    monkeypatch.setattr(gemini_fallback.genai, "Client", _make_fake_client(response=_FakeResponse(text)))
    with pytest.raises(gemini_fallback.GeminiResponseError):
        gemini_fallback.identify_item([fake_frame], CATEGORIES, api_key="test-key")


def test_empty_response_raises(monkeypatch, fake_frame):
    monkeypatch.setattr(gemini_fallback.genai, "Client", _make_fake_client(response=_FakeResponse("")))
    with pytest.raises(gemini_fallback.GeminiResponseError):
        gemini_fallback.identify_item([fake_frame], CATEGORIES, api_key="test-key")


# -- API-level failures ---------------------------------------------------

def test_sdk_api_error_raises_request_error(monkeypatch, fake_frame):
    api_error = gemini_fallback.genai_errors.APIError(429, {"error": {"message": "rate limited"}})
    monkeypatch.setattr(gemini_fallback.genai, "Client", _make_fake_client(exception=api_error))
    with pytest.raises(gemini_fallback.GeminiRequestError):
        gemini_fallback.identify_item([fake_frame], CATEGORIES, api_key="test-key")


def test_network_failure_raises_request_error(monkeypatch, fake_frame):
    monkeypatch.setattr(gemini_fallback.genai, "Client", _make_fake_client(exception=ConnectionError("no network")))
    with pytest.raises(gemini_fallback.GeminiRequestError):
        gemini_fallback.identify_item([fake_frame], CATEGORIES, api_key="test-key")


# -- prompt construction (no API involved) ------------------------------------

def test_prompt_includes_category_list_and_weight():
    prompt = gemini_fallback._build_prompt(CATEGORIES, weight_g=250.0)
    for category in CATEGORIES:
        assert category in prompt
    assert "250" in prompt
    assert "JSON" in prompt


def test_prompt_omits_weight_line_when_not_provided():
    prompt = gemini_fallback._build_prompt(CATEGORIES, weight_g=None)
    assert "weighs approximately" not in prompt


def test_prompt_includes_ocr_text_when_provided():
    prompt = gemini_fallback._build_prompt(CATEGORIES, weight_g=None, ocr_text=["Great Value", "Green Beans"])
    assert "Great Value" in prompt
    assert "Green Beans" in prompt


def test_prompt_omits_ocr_line_when_not_provided():
    prompt = gemini_fallback._build_prompt(CATEGORIES, weight_g=None, ocr_text=None)
    assert "OCR" not in prompt

    prompt_empty = gemini_fallback._build_prompt(CATEGORIES, weight_g=None, ocr_text=[])
    assert "OCR" not in prompt_empty
