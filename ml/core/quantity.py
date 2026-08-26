"""Quantity cross-validation for multi-item scans: how many units of
(possibly one, possibly several) classes are actually sitting on the scale.

This formalizes the two-pass "blob count refinement" that used to live
inline in core.resolve.resolve_scan(): find_instances() gives a vision-based
instance count, which used to be blindly refined against total_weight_g /
the tentative class's *mean* weight and silently swapped in whenever it
differed. That silently trusted the refinement even when the two signals
actively disagreed, and it collapsed to a single number with no indication
of *how* the number was produced.

This module generalizes that into a single QuantityResult carrying an
explicit provenance tag (count_source) plus enough detail (per-instance
class guesses, both raw counts, whether a weight sample is safe to feed
back into the profile) for a caller to decide whether to auto-trust the
result or surface a "please confirm" step.

Put in its own module rather than folded further into core/resolve.py:
resolve.py already owns the vision/weight *fusion* decision (AUTO_ACCEPT /
CONFIRM / UNKNOWN) via resolve_product()/resolve_scan(); *counting* how many
physical units are on the scale is a distinct concern with its own set of
branches (same-class agreement/disagreement, mixed-class plausibility,
cold start) that would otherwise bloat resolve_scan() well past what it
needs to know about. core.resolve imports resolve_quantity() and uses its
`.quantity` to drive the per-unit weight it hands to resolve_product().
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from core import weight_profile as wp
from core.pseudo_label import find_instances

# Tolerance (in whole units) for treating vision's instance count and the
# weight-derived count as "agreeing". Scale noise plus ordinary size
# variance within a class (a bag of 5 apples isn't 5 identical apples)
# means an exact match shouldn't be required for a confident resolution.
COUNT_AGREEMENT_TOLERANCE = 1

# A bag counts as "same-class" when at least this fraction of detected
# instances share the plurality (most common) predicted class. Not 100%:
# a single misclassified instance crop (occlusion, glare, an odd angle) in
# an otherwise-uniform bag shouldn't demote the whole scan to "mixed" and
# throw away a per-unit weight sample that's actually trustworthy. Spec'd
# behavior calls this "all/most detected instances are the same class" --
# this constant is where "most" is made concrete.
SAME_CLASS_MAJORITY_FRAC = 0.8

# Generous tolerance for the mixed-class-bag total-plausibility check: how
# far total_weight_g may differ (as a fraction of the expected total) from
# sum(count_per_class * that class's median) before being flagged
# implausible. Generous on purpose -- per-class median is itself a rough
# per-unit estimate, and a mixed bag compounds multiple classes' variance
# together, so a tight tolerance here would flag ordinary bags as bad.
MIXED_BAG_PLAUSIBILITY_TOLERANCE_FRAC = 0.35

# count_source values.
SOURCE_SINGLE_ITEM = "single_item"
SOURCE_VISION_WEIGHT_AGREEMENT = "vision_weight_agreement"
SOURCE_VISION_ONLY_DISAGREEMENT = "vision_only_disagreement"
SOURCE_MIXED_CLASS = "mixed_class_no_profile_update"
SOURCE_COLD_START = "cold_start_vision_only"


@dataclass
class QuantityResult:
    quantity: int
    count_source: str
    per_instance_classes: list[str] = field(default_factory=list)
    vision_instance_count: int = 1
    weight_derived_count: int | None = None
    derived_unit_weight_g: float | None = None
    # None when no plausibility check applies (single-item / same-class
    # paths); True/False only for the mixed-class-bag coarse check.
    mixed_bag_plausible: bool | None = None
    tentative_class: str | None = None


def _top_class(probs: dict) -> str:
    return max(probs.items(), key=lambda kv: kv[1])[0]


def _usable_stats(profiles: dict, class_name: str) -> wp.WeightStats | None:
    """Stats worth cross-validating weight against, or None if this class
    has nothing but literature-estimate placeholders (or nothing at all).

    Cold-start dependency (accepted property, not a bug): a brand-new class
    starts with zero real weight samples -- class_stats() then returns
    either None (no data whatsoever) or a WeightStats built entirely from
    literature-estimate placeholders (see weight_profile.is_estimated()).
    Neither is a real per-unit weight measurement, so neither is safe to
    cross-validate vision's instance count against -- trusting a rough
    literature guess enough to gate/derive a "real" sample from it would
    let a bad guess quietly reinforce itself. This resolves itself over
    time: trivial single-item scans (the common case, no cross-validation
    needed) accumulate real onboarding/transaction samples for the class,
    at which point class_stats() naturally starts returning real stats and
    this cold-start fallback stops firing for it.
    """
    stats = wp.class_stats(profiles, class_name)
    if stats is None:
        return None
    if wp.is_estimated(profiles, class_name):
        return None
    return stats


def _mixed_bag_plausible(class_counts: Counter, total_weight_g: float, profiles: dict) -> bool | None:
    """Coarse plausibility check for a mixed-class bag: does total_weight_g
    roughly match sum(count_per_class * that class's median weight)?

    Returns None (not True/False) if none of the detected classes has a
    usable weight profile yet -- there is nothing to check against, and a
    hard False would misleadingly read as "implausible" rather than
    "unknown".
    """
    expected_total = 0.0
    any_stats = False
    for cls, count in class_counts.items():
        stats = _usable_stats(profiles, cls)
        if stats is None:
            continue
        any_stats = True
        expected_total += stats.median * count
    if not any_stats or expected_total <= 0:
        return None
    diff_frac = abs(total_weight_g - expected_total) / expected_total
    return diff_frac <= MIXED_BAG_PLAUSIBILITY_TOLERANCE_FRAC


def resolve_quantity(
    image_bgr,
    total_weight_g: float | None,
    classifier,
    profiles: dict | None = None,
    instances: list[dict] | None = None,
) -> QuantityResult:
    """Reconcile vision's per-instance object count against a weight-derived
    count for a (possibly) multi-item scan.

    `instances` can be passed in directly (already-computed find_instances()
    output) to avoid re-running segmentation when a caller already has it;
    otherwise it's computed here from image_bgr.
    """
    profiles = profiles if profiles is not None else wp.load_profiles()
    if instances is None:
        instances = find_instances(image_bgr)

    # --- Trivial single item: the common case. No weight reading, or only
    # one (or zero) object detected -- skip the cross-validation machinery
    # entirely and treat it like today's existing single-item behavior.
    if total_weight_g is None or len(instances) <= 1:
        return QuantityResult(
            quantity=1,
            count_source=SOURCE_SINGLE_ITEM,
            vision_instance_count=max(len(instances), 1),
        )

    vision_instance_count = len(instances)
    per_instance_classes = [_top_class(classifier.predict_proba(inst["crop_bgr"])) for inst in instances]

    class_counts = Counter(per_instance_classes)
    tentative_class, majority_count = class_counts.most_common(1)[0]
    is_same_class = (majority_count / vision_instance_count) >= SAME_CLASS_MAJORITY_FRAC

    if not is_same_class:
        # --- Mixed-class bag: no single class can safely claim a per-unit
        # weight sample from the shared total. Weight is only useful here
        # as a coarse total-plausibility signal.
        plausible = _mixed_bag_plausible(class_counts, total_weight_g, profiles)
        return QuantityResult(
            quantity=vision_instance_count,
            count_source=SOURCE_MIXED_CLASS,
            per_instance_classes=per_instance_classes,
            vision_instance_count=vision_instance_count,
            mixed_bag_plausible=plausible,
        )

    stats = _usable_stats(profiles, tentative_class)
    if stats is None:
        # Cold start (see _usable_stats docstring) -- no usable per-unit
        # weight to cross-validate against, so trust vision's count alone.
        return QuantityResult(
            quantity=vision_instance_count,
            count_source=SOURCE_COLD_START,
            per_instance_classes=per_instance_classes,
            vision_instance_count=vision_instance_count,
            tentative_class=tentative_class,
        )

    weight_derived_count = max(1, round(total_weight_g / stats.median))

    if abs(weight_derived_count - vision_instance_count) <= COUNT_AGREEMENT_TOLERANCE:
        # --- Same-class bag, agreement: confident resolution. The two
        # independent signals corroborate each other, so total/count is a
        # safe real per-unit weight sample to feed back into the profile.
        agreed_count = vision_instance_count
        return QuantityResult(
            quantity=agreed_count,
            count_source=SOURCE_VISION_WEIGHT_AGREEMENT,
            per_instance_classes=per_instance_classes,
            vision_instance_count=vision_instance_count,
            weight_derived_count=weight_derived_count,
            derived_unit_weight_g=total_weight_g / agreed_count,
            tentative_class=tentative_class,
        )

    # --- Same-class bag, disagreement: individual item size variance makes
    # weight/known-unit-weight a rougher count estimate than vision's direct
    # object count, so vision wins -- but this is flagged lower-confidence
    # rather than silently trusted, and no per-unit sample is derived since
    # the division (total / a count we don't fully trust) isn't safe to
    # commit back into the profile.
    return QuantityResult(
        quantity=vision_instance_count,
        count_source=SOURCE_VISION_ONLY_DISAGREEMENT,
        per_instance_classes=per_instance_classes,
        vision_instance_count=vision_instance_count,
        weight_derived_count=weight_derived_count,
        tentative_class=tentative_class,
    )
