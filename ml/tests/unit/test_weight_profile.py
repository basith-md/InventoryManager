"""Unit tests for core.weight_profile: the median/LL/UL/range stats added
alongside mean/std, the low-n floor-margin safeguard, and confirmation that
literature-only classes (and the "real samples supersede literature"
behavior already established for mean/std) are unaffected by this change.

Tests operate on in-memory `profiles` dicts directly (add_samples/
class_stats never touch disk on their own) but still request
scratch_ml_root and import core.weight_profile inside each test function,
per repo convention, since the module reads core.paths.ML_ROOT at import
time and must never be allowed to resolve against the real ml/cache.
"""
from __future__ import annotations

import pytest


def test_soup_can_floor_applies_below_cutover(scratch_ml_root):
    """Worked example from the spec: four real samples (101, 101.5, 99.3,
    99.7) give a raw ~2.2g spread. n=4 is below RANGE_FLOOR_CUTOVER_N (5),
    so the floor-margin safeguard should widen the range to >= 5g,
    symmetric around the median, rather than trusting the raw spread yet."""
    from core import weight_profile as wp

    profiles = {}
    wp.add_samples(profiles, "soup_can", [101, 101.5, 99.3, 99.7], source=wp.SOURCE_ONBOARDING)

    stats = wp.class_stats(profiles, "soup_can")

    assert stats.n == 4
    assert stats.median == pytest.approx(100.35, abs=0.01)  # avg of middle two: 99.7, 101
    assert stats.range_g >= wp.MIN_RANGE_G
    assert stats.range_g == pytest.approx(5.0, abs=0.01)
    assert stats.ll == pytest.approx(stats.median - 2.5, abs=0.01)
    assert stats.ul == pytest.approx(stats.median + 2.5, abs=0.01)


def test_range_floor_lifts_at_cutover(scratch_ml_root):
    """Once n reaches RANGE_FLOOR_CUTOVER_N (5), a real -- even if still
    narrow -- spread is trusted as-is instead of being forced open to the
    floor."""
    from core import weight_profile as wp

    profiles = {}
    # Raw range = 101.5 - 99.3 = 2.2g, narrower than MIN_RANGE_G, but n=5.
    wp.add_samples(profiles, "soup_can", [101, 101.5, 99.3, 99.7, 100.0], source=wp.SOURCE_ONBOARDING)

    stats = wp.class_stats(profiles, "soup_can")

    assert stats.n == 5
    assert stats.ll == pytest.approx(99.3, abs=0.01)
    assert stats.ul == pytest.approx(101.5, abs=0.01)
    assert stats.range_g == pytest.approx(2.2, abs=0.01)
    assert stats.range_g < wp.MIN_RANGE_G  # real signal now trusted, not floored


def test_incremental_recompute_on_each_add_samples_call(scratch_ml_root):
    """median/LL/UL/range must reflect newly added samples immediately after
    each add_samples() call -- not a one-off snapshot computed once and left
    stale."""
    from core import weight_profile as wp

    profiles = {}
    wp.add_samples(profiles, "apple", [150], source=wp.SOURCE_ONBOARDING)
    stats1 = wp.class_stats(profiles, "apple")
    assert stats1.n == 1
    assert stats1.median == pytest.approx(150)

    wp.add_samples(profiles, "apple", [160], source=wp.SOURCE_ONBOARDING)
    stats2 = wp.class_stats(profiles, "apple")
    assert stats2.n == 2
    assert stats2.median == pytest.approx(155)
    assert stats2.ll == pytest.approx(150)
    assert stats2.ul == pytest.approx(160)

    wp.add_samples(profiles, "apple", [140, 170, 155], source=wp.SOURCE_ONBOARDING)
    stats3 = wp.class_stats(profiles, "apple")
    assert stats3.n == 5
    assert stats3.ll == pytest.approx(140)
    assert stats3.ul == pytest.approx(170)
    assert stats3.median == pytest.approx(155)


def test_literature_only_class_unaffected(scratch_ml_root):
    """A class with only literature-estimate samples behaves exactly as
    before this change: mean/std/n unaffected, and median/LL/UL/range are
    simply the literature spread's own stats (n=8 from the usual seed
    scripts is already >= the cutover, so no floor override kicks in)."""
    from core import weight_profile as wp

    profiles = {}
    literature_samples = [10, 20, 30, 40, 50, 60, 70, 80]
    wp.add_samples(profiles, "mystery_fruit", literature_samples, source=wp.SOURCE_LITERATURE)

    stats = wp.class_stats(profiles, "mystery_fruit")

    assert stats.n == 8
    assert stats.mean == pytest.approx(45)
    assert stats.ll == pytest.approx(10)
    assert stats.ul == pytest.approx(80)
    assert stats.range_g == pytest.approx(70)
    assert wp.is_estimated(profiles, "mystery_fruit") is True


def test_real_samples_supersede_literature_for_all_stats(scratch_ml_root):
    """Once real samples exist, median/LL/UL/range switch fully to the real
    samples and ignore literature placeholders entirely -- the same
    supersede-not-blend behavior mean/std already had."""
    from core import weight_profile as wp

    profiles = {}
    wp.add_samples(profiles, "banana", [80, 90, 100, 110, 120, 130, 140, 150], source=wp.SOURCE_LITERATURE)
    wp.add_samples(profiles, "banana", [118, 122, 120, 119, 121], source=wp.SOURCE_ONBOARDING)

    stats = wp.class_stats(profiles, "banana")

    assert stats.n == 5  # only the 5 real samples count, literature ignored
    assert stats.ll == pytest.approx(118)
    assert stats.ul == pytest.approx(122)
    assert stats.median == pytest.approx(120)
    assert wp.is_estimated(profiles, "banana") is False


def test_no_samples_returns_none(scratch_ml_root):
    from core import weight_profile as wp

    profiles = {}
    assert wp.class_stats(profiles, "never_seen") is None
