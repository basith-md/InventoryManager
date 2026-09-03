"""Unit tests for the weight-plausibility fusion in core.weight_profile
(weight_likelihood/fuse) and core.resolve: the range/median-based
plausibility check that replaced the mean/std z-score, and a regression
test for the historical "profiled class structurally loses to an unprofiled
one" bug referenced in weight_likelihood()'s docstring.

Imports happen inside each test function, after requesting scratch_ml_root,
per repo convention (core.paths.ML_ROOT is read at import time).
"""
from __future__ import annotations

import pytest


def _soup_can_profile(wp):
    profiles = {}
    # n=6 (>= RANGE_FLOOR_CUTOVER_N), raw range = 101 - 99 = 2g -- real
    # signal, not floored. median lands at 100.1.
    wp.add_samples(profiles, "soup_can", [99, 100, 101, 100.5, 99.5, 100.2], source=wp.SOURCE_ONBOARDING)
    return profiles


def test_weight_at_median_scores_exactly_one(scratch_ml_root):
    from core import weight_profile as wp

    profiles = _soup_can_profile(wp)
    stats = wp.class_stats(profiles, "soup_can")

    score = wp.weight_likelihood(stats.median, profiles, "soup_can")
    assert score == pytest.approx(1.0, abs=1e-9)


def test_weight_well_inside_range_scores_near_one(scratch_ml_root):
    from core import weight_profile as wp

    profiles = _soup_can_profile(wp)

    score = wp.weight_likelihood(100.0, profiles, "soup_can")
    assert score == pytest.approx(1.0, abs=0.05)


def test_weight_far_outside_range_scores_low_but_nonzero(scratch_ml_root):
    """A reading far past [LL, UL] should be heavily discounted -- but the
    relative-plausibility design never hard-cuts to exactly 0, so a small
    positive score should remain (unlike a hard bounds check)."""
    from core import weight_profile as wp

    profiles = _soup_can_profile(wp)

    score = wp.weight_likelihood(150.0, profiles, "soup_can")  # ~50g off median
    assert 0.0 < score < 0.1


def test_unprofiled_class_returns_neutral_score(scratch_ml_root):
    from core import weight_profile as wp

    profiles = {}
    score = wp.weight_likelihood(123.4, profiles, "never_seen_class")
    assert score == 1.0


def test_unprofiled_class_does_not_structurally_lose_to_well_matched_profile(scratch_ml_root):
    """A profiled class whose weight matches well must score ~1.0, the same
    ceiling an unprofiled class gets by default -- not worse. This is the
    historical bug: a raw Gaussian PDF peaks at 1/(std*sqrt(2*pi)), often
    << 1, which would make a *correctly matched* profiled class look less
    plausible than a class with no weight data at all."""
    from core import weight_profile as wp

    profiles = _soup_can_profile(wp)
    vision_probs = {"soup_can": 0.5, "mystery_item": 0.5}  # mystery_item: no profile

    fused = wp.fuse(vision_probs, 100.0, profiles)  # matches soup_can well

    # Tied on vision, and soup_can's weight matches -- it must not come out
    # meaningfully behind the unprofiled class it was tied with.
    assert fused["soup_can"] >= fused["mystery_item"] * 0.95


def test_unprofiled_class_wins_over_badly_matched_profiled_class(scratch_ml_root):
    """The flip side of the same guarantee: when a profiled class's weight
    is a bad match, it should lose ground to an unprofiled (neutral-scored)
    class it was tied with on vision -- discounted, but this is about the
    ordering being sane, not about being zeroed out."""
    from core import weight_profile as wp

    profiles = _soup_can_profile(wp)
    vision_probs = {"soup_can": 0.5, "mystery_item": 0.5}

    fused = wp.fuse(vision_probs, 150.0, profiles)  # far from soup_can's range

    assert fused["mystery_item"] > fused["soup_can"]


def test_resolve_product_prefers_class_with_plausible_weight(scratch_ml_root):
    """End-to-end through resolve_product(): given ambiguous vision output,
    a weight reading that falls inside one class's range and not the
    other's should tip the fused decision towards the matching class."""
    from core import weight_profile as wp
    from core.resolve import resolve_product

    profiles = {}
    wp.add_samples(profiles, "apple", [150, 152, 148, 151, 149], source=wp.SOURCE_ONBOARDING)
    wp.add_samples(profiles, "orange", [300, 305, 295, 298, 302], source=wp.SOURCE_ONBOARDING)

    vision_probs = {"apple": 0.5, "orange": 0.5}
    result = resolve_product(vision_probs, grams=150.0, profiles=profiles)

    assert result.top_class == "apple"


def test_confident_unknown_other_never_auto_accepts(scratch_ml_root):
    """A live test showed the vision model confidently (0.95+) landing on
    "unknown_other" for an actual held item -- without this guard that's a
    normal AUTO_ACCEPT, and streaming/resolution_chain.py commits it
    straight to the ledger as a class that means "I don't recognize this".
    Must degrade to UNKNOWN so the chain falls through to barcode/OCR/
    Gemini/a human instead."""
    from core.resolve import resolve_product

    vision_probs = {"unknown_other": 0.97, "apple": 0.02, "banana": 0.01}
    result = resolve_product(vision_probs, grams=None, profiles={})

    assert result.decision == "UNKNOWN"
    assert result.top_class == "unknown_other"  # still reported -- just never auto-committed


def test_confident_background_never_auto_accepts(scratch_ml_root):
    from core.resolve import resolve_product

    vision_probs = {"background": 0.99, "apple": 0.01}
    result = resolve_product(vision_probs, grams=None, profiles={})

    assert result.decision == "UNKNOWN"


def test_moderately_confident_unknown_other_also_stays_unknown_not_confirm(scratch_ml_root):
    """Below AUTO_ACCEPT but above CONFIRM_THRESHOLD -- a real product at
    this confidence would get CONFIRM (show it, let a human tap yes); the
    negative class must still degrade all the way to UNKNOWN, not CONFIRM
    "is this unknown_other?" at a human."""
    from core.resolve import resolve_product

    vision_probs = {"unknown_other": 0.65, "apple": 0.35}
    result = resolve_product(vision_probs, grams=None, profiles={})

    assert result.decision == "UNKNOWN"


def test_class_stats_return_type_has_named_fields(scratch_ml_root):
    """Guard against a silent regression in the WeightStats shape that every
    caller (api/server.py, onboard_new_product.py, seed scripts) relies on
    via attribute access rather than positional unpacking."""
    from core import weight_profile as wp

    profiles = {}
    wp.add_samples(profiles, "widget", [10, 12, 11], source=wp.SOURCE_ONBOARDING)
    stats = wp.class_stats(profiles, "widget")

    for field in ("mean", "std", "n", "median", "ll", "ul", "range_g"):
        assert hasattr(stats, field)
