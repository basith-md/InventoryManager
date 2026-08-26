"""Unit tests for core.quantity.resolve_quantity(): cross-validating
vision's per-instance object count against a weight-derived count for
multi-item scans (a bag of loose apples placed on the scale together).

Most tests mock find_instances()'s output by passing pre-built instance
dicts straight to resolve_quantity()'s `instances` kwarg -- this keeps the
branch-coverage tests fast and focused on the counting logic rather than on
GrabCut segmentation. One smoke test at the bottom exercises the real
find_instances() path end-to-end for extra confidence that the wiring holds
together against a real (if trivial) frame.

Imports happen inside each test function, after requesting scratch_ml_root,
per repo convention (core.paths.ML_ROOT is read at import time by
core.weight_profile, which core.quantity imports).
"""
from __future__ import annotations

import numpy as np
import pytest


def _fake_instance() -> dict:
    """A minimal stand-in for one find_instances() candidate -- resolve_quantity
    only reads `crop_bgr` off each instance dict, so the rest can be omitted."""
    return {"crop_bgr": np.zeros((8, 8, 3), dtype=np.uint8)}


class _SequenceClassifier:
    """Returns one predetermined predict_proba() result per call, in the
    order predict_proba() is invoked -- lets a test control exactly which
    class each detected instance crop classifies as, unlike the shared
    FakeClassifier fixture (which returns the same fixed_probs for every
    frame it's given, so it can't simulate a bag with per-instance
    disagreement)."""

    def __init__(self, responses: list[dict[str, float]]):
        self._responses = list(responses)
        self._i = 0

    def predict_proba(self, frame) -> dict[str, float]:
        r = self._responses[self._i]
        self._i += 1
        return r


def _probs(top_class: str, other: str = "other") -> dict[str, float]:
    return {top_class: 0.9, other: 0.1}


# ---------------------------------------------------------------------------
# Trivial single-item path
# ---------------------------------------------------------------------------


def test_no_instances_no_weight_is_trivial_single_item(scratch_ml_root):
    from core.quantity import resolve_quantity

    classifier = _SequenceClassifier([])
    result = resolve_quantity(None, None, classifier, profiles={}, instances=[])

    assert result.quantity == 1
    assert result.count_source == "single_item"
    assert result.vision_instance_count == 1
    assert result.derived_unit_weight_g is None


def test_one_instance_with_weight_is_still_trivial(scratch_ml_root):
    """Only one object detected -- even with a weight reading available,
    this should take the fast single-item path, not the cross-validation
    machinery."""
    from core.quantity import resolve_quantity

    classifier = _SequenceClassifier([])
    result = resolve_quantity(None, 150.0, classifier, profiles={}, instances=[_fake_instance()])

    assert result.quantity == 1
    assert result.count_source == "single_item"
    assert result.per_instance_classes == []


def test_multiple_instances_but_no_weight_reading_is_trivial(scratch_ml_root):
    """No scale reading available -- nothing to cross-validate against, so
    fall back to the simple single-item behavior rather than crashing on a
    None total_weight_g."""
    from core.quantity import resolve_quantity

    classifier = _SequenceClassifier([])
    instances = [_fake_instance(), _fake_instance(), _fake_instance()]
    result = resolve_quantity(None, None, classifier, profiles={}, instances=instances)

    assert result.quantity == 1
    assert result.count_source == "single_item"


# ---------------------------------------------------------------------------
# Same-class bag: agreement
# ---------------------------------------------------------------------------


def test_same_class_bag_vision_and_weight_agree(scratch_ml_root):
    from core import weight_profile as wp
    from core.quantity import resolve_quantity

    profiles = {}
    wp.add_samples(profiles, "apple", [148, 150, 152, 149, 151], source=wp.SOURCE_ONBOARDING)  # median 150

    instances = [_fake_instance() for _ in range(5)]
    classifier = _SequenceClassifier([_probs("apple") for _ in range(5)])

    total_weight_g = 750.0  # 5 * 150 -- exact agreement
    result = resolve_quantity(None, total_weight_g, classifier, profiles, instances=instances)

    assert result.count_source == "vision_weight_agreement"
    assert result.quantity == 5
    assert result.vision_instance_count == 5
    assert result.weight_derived_count == 5
    assert result.per_instance_classes == ["apple"] * 5
    assert result.derived_unit_weight_g == pytest.approx(total_weight_g / 5)


def test_same_class_bag_agrees_within_tolerance(scratch_ml_root):
    """Counts don't need to match exactly -- off by one (the documented
    tolerance) still counts as agreement."""
    from core import weight_profile as wp
    from core.quantity import resolve_quantity

    profiles = {}
    wp.add_samples(profiles, "apple", [148, 150, 152, 149, 151], source=wp.SOURCE_ONBOARDING)  # median 150

    instances = [_fake_instance() for _ in range(5)]
    classifier = _SequenceClassifier([_probs("apple") for _ in range(5)])

    # weight/median = 900/150 = 6, one off from vision's count of 5.
    total_weight_g = 900.0
    result = resolve_quantity(None, total_weight_g, classifier, profiles, instances=instances)

    assert result.count_source == "vision_weight_agreement"
    assert result.quantity == 5
    assert result.weight_derived_count == 6
    assert result.derived_unit_weight_g == pytest.approx(900.0 / 5)


# ---------------------------------------------------------------------------
# Same-class bag: disagreement
# ---------------------------------------------------------------------------


def test_same_class_bag_disagreement_trusts_vision_and_flags_it(scratch_ml_root):
    from core import weight_profile as wp
    from core.quantity import resolve_quantity

    profiles = {}
    wp.add_samples(profiles, "apple", [48, 50, 52, 49, 51], source=wp.SOURCE_ONBOARDING)  # median 50

    instances = [_fake_instance() for _ in range(5)]
    classifier = _SequenceClassifier([_probs("apple") for _ in range(5)])

    # weight/median = 750/50 = 15, wildly off from vision's count of 5.
    total_weight_g = 750.0
    result = resolve_quantity(None, total_weight_g, classifier, profiles, instances=instances)

    assert result.count_source == "vision_only_disagreement"
    assert result.quantity == 5  # vision wins
    assert result.weight_derived_count == 15
    assert result.derived_unit_weight_g is None  # not safe to feed back


# ---------------------------------------------------------------------------
# Mixed-class bag
# ---------------------------------------------------------------------------


def test_mixed_class_bag_no_derived_sample_plausible_total(scratch_ml_root):
    from core import weight_profile as wp
    from core.quantity import resolve_quantity

    profiles = {}
    wp.add_samples(profiles, "apple", [148, 150, 152, 149, 151], source=wp.SOURCE_ONBOARDING)  # median 150
    wp.add_samples(profiles, "banana", [118, 120, 122, 119, 121], source=wp.SOURCE_ONBOARDING)  # median 120

    # 2 apples + 3 bananas -- majority frac 3/5 = 0.6, below the 0.8
    # same-class threshold, so this counts as mixed.
    instances = [_fake_instance() for _ in range(5)]
    classifier = _SequenceClassifier(
        [_probs("apple"), _probs("apple"), _probs("banana"), _probs("banana"), _probs("banana")]
    )

    expected_total = 2 * 150 + 3 * 120  # 660
    total_weight_g = expected_total * 1.05  # close, within tolerance
    result = resolve_quantity(None, total_weight_g, classifier, profiles, instances=instances)

    assert result.count_source == "mixed_class_no_profile_update"
    assert result.quantity == 5
    assert result.derived_unit_weight_g is None
    assert result.mixed_bag_plausible is True


def test_mixed_class_bag_no_derived_sample_implausible_total(scratch_ml_root):
    from core import weight_profile as wp
    from core.quantity import resolve_quantity

    profiles = {}
    wp.add_samples(profiles, "apple", [148, 150, 152, 149, 151], source=wp.SOURCE_ONBOARDING)
    wp.add_samples(profiles, "banana", [118, 120, 122, 119, 121], source=wp.SOURCE_ONBOARDING)

    instances = [_fake_instance() for _ in range(5)]
    classifier = _SequenceClassifier(
        [_probs("apple"), _probs("apple"), _probs("banana"), _probs("banana"), _probs("banana")]
    )

    expected_total = 2 * 150 + 3 * 120  # 660
    total_weight_g = expected_total * 3  # way off
    result = resolve_quantity(None, total_weight_g, classifier, profiles, instances=instances)

    assert result.count_source == "mixed_class_no_profile_update"
    assert result.derived_unit_weight_g is None
    assert result.mixed_bag_plausible is False


def test_mixed_class_bag_with_no_profiles_at_all_returns_none_plausibility(scratch_ml_root):
    """No detected class has any weight data yet -- nothing to check the
    total against, so the plausibility flag should be None, not a
    misleading hard False."""
    from core.quantity import resolve_quantity

    instances = [_fake_instance() for _ in range(4)]
    classifier = _SequenceClassifier([_probs("apple"), _probs("apple"), _probs("banana"), _probs("banana")])

    result = resolve_quantity(None, 500.0, classifier, profiles={}, instances=instances)

    assert result.count_source == "mixed_class_no_profile_update"
    assert result.mixed_bag_plausible is None


# ---------------------------------------------------------------------------
# Cold start
# ---------------------------------------------------------------------------


def test_cold_start_no_profile_falls_back_to_vision_only(scratch_ml_root):
    """Brand-new class, zero samples at all -- class_stats() returns None,
    so there's nothing to cross-validate against. Must not crash, and must
    trust vision's count."""
    from core.quantity import resolve_quantity

    instances = [_fake_instance() for _ in range(3)]
    classifier = _SequenceClassifier([_probs("mystery_fruit") for _ in range(3)])

    result = resolve_quantity(None, 300.0, classifier, profiles={}, instances=instances)

    assert result.count_source == "cold_start_vision_only"
    assert result.quantity == 3
    assert result.derived_unit_weight_g is None


def test_cold_start_literature_only_profile_also_falls_back(scratch_ml_root):
    """A class that has literature-estimate placeholder samples but no real
    measurements yet is still a cold start -- class_stats() returns a
    WeightStats (not None) here, but it's not a real measurement, so it
    must not be trusted for cross-validation either."""
    from core import weight_profile as wp
    from core.quantity import resolve_quantity

    profiles = {}
    wp.add_samples(profiles, "mystery_fruit", [140, 145, 150], source=wp.SOURCE_LITERATURE)
    assert wp.class_stats(profiles, "mystery_fruit") is not None  # sanity: stats exist
    assert wp.is_estimated(profiles, "mystery_fruit") is True  # but they're placeholders

    instances = [_fake_instance() for _ in range(3)]
    classifier = _SequenceClassifier([_probs("mystery_fruit") for _ in range(3)])

    result = resolve_quantity(None, 300.0, classifier, profiles, instances=instances)

    assert result.count_source == "cold_start_vision_only"
    assert result.quantity == 3
    assert result.derived_unit_weight_g is None


# ---------------------------------------------------------------------------
# Real find_instances() smoke test
# ---------------------------------------------------------------------------


def test_real_find_instances_smoke(scratch_ml_root, fake_frame):
    """End-to-end through the real find_instances() segmentation (not
    mocked) against the shared plain-gray synthetic frame -- confirms the
    wiring holds together and nothing crashes when resolve_quantity computes
    instances itself instead of receiving them via the `instances` kwarg.
    No weight reading is supplied, so regardless of how many (if any)
    blobs find_instances() finds in a uniform frame, this must land on the
    trivial single-item path."""
    from core.quantity import resolve_quantity

    classifier = _SequenceClassifier([_probs("apple")] * 10)  # plenty of slack if any instances are found
    result = resolve_quantity(fake_frame, None, classifier, profiles={})

    assert result.quantity == 1
    assert result.count_source == "single_item"
