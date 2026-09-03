"""Fuse the vision model's prediction with the current scale weight into one
decision -- this is where the ESP32's weight reading actually pays off at
checkout time, not just at onboarding.

Three outcomes, same shape as the original resolveProduct() spec:
  - AUTO_ACCEPT:  confident enough to skip any confirmation step (the "speed
                   up" -- e.g. vision and weight agree, or vision alone is
                   already very confident)
  - CONFIRM:      plausible but not certain -- show the user top candidates
  - UNKNOWN:      neither signal is confident -- treat as a new/unrecognized
                   item, fall back to the onboarding flow
"""
from __future__ import annotations

from dataclasses import dataclass, field

from core import weight_profile as wp
from core.pseudo_label import find_instances
from core.quantity import QuantityResult, resolve_quantity

AUTO_ACCEPT_THRESHOLD = 0.85
CONFIRM_THRESHOLD = 0.50

# The vision model's own "I don't recognize this" classes -- confidently
# predicting one of these is not the same as confidently recognizing a real
# product, and must never AUTO_ACCEPT or even CONFIRM. A live test showed
# the model repeatedly, confidently (0.95+) landing on "unknown_other" for
# an actual held item; without this guard that reads as a normal AUTO_ACCEPT
# and streaming/resolution_chain.py commits it straight to the inventory
# ledger as a class literally named "I don't know what this is" -- silently
# polluting stock counts instead of falling through to barcode/OCR/Gemini or
# asking a human, exactly the cases these classes exist to hand off to.
# Not importing core.dataset.BACKGROUND_CLASS here: that module pulls in
# torch/training-only dependencies this live-serving hot path shouldn't need.
NEGATIVE_CLASSES = frozenset({"unknown_other", "background"})


@dataclass
class Resolution:
    decision: str  # "AUTO_ACCEPT" | "CONFIRM" | "UNKNOWN"
    top_class: str | None
    confidence: float
    candidates: list[tuple[str, float]] = field(default_factory=list)
    vision_only_top: tuple[str, float] | None = None
    quantity: int = 1
    unit_weight_g: float | None = None
    total_weight_g: float | None = None
    # Full quantity cross-validation detail (count_source, per-instance
    # class guesses, whether a weight sample is safe to feed back, mixed-bag
    # plausibility) -- see core.quantity.resolve_quantity(). None when
    # resolve_product() was called directly rather than via resolve_scan().
    quantity_detail: QuantityResult | None = None


def resolve_product(vision_probs: dict, grams: float | None, profiles: dict | None = None, topk: int = 3) -> Resolution:
    """Fuse one vision distribution with one weight reading. `grams` should
    already be a *per-unit* weight (see resolve_scan for the multi-item case)."""
    profiles = profiles if profiles is not None else wp.load_profiles()

    vision_ranked = sorted(vision_probs.items(), key=lambda kv: kv[1], reverse=True)
    vision_top = vision_ranked[0] if vision_ranked else (None, 0.0)

    fused = wp.fuse(vision_probs, grams, profiles)
    ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    top_class, top_conf = ranked[0] if ranked else (None, 0.0)

    if top_class in NEGATIVE_CLASSES:
        decision = "UNKNOWN"
    elif top_conf >= AUTO_ACCEPT_THRESHOLD:
        decision = "AUTO_ACCEPT"
    elif top_conf >= CONFIRM_THRESHOLD:
        decision = "CONFIRM"
    else:
        decision = "UNKNOWN"

    return Resolution(
        decision=decision,
        top_class=top_class,
        confidence=top_conf,
        candidates=ranked[:topk],
        vision_only_top=vision_top,
        unit_weight_g=grams,
    )


def resolve_scan(image_bgr, total_weight_g: float | None, classifier, profiles: dict | None = None, topk: int = 3) -> Resolution:
    """Full checkout-time resolution: the customer may have placed several
    units of the same product on the scale at once (a small pile of apples,
    say), so this handles quantity explicitly rather than assuming one item.

    Quantity comes from vision (how many distinct objects find_instances()
    sees in the photo), not from weight -- weight alone can't tell you "3
    small apples" from "2 large ones". Given that count, total_weight_g is
    divided down to a *per-unit* weight before it's compared against a
    class's (per-unit) weight profile, so a pile of 3 doesn't look like one
    huge outlier item.

    Note on pricing: real produce billing charges total_weight_g x price-per-kg
    for whatever class is resolved -- it does NOT multiply a per-unit price by
    quantity. Quantity here is for classification/consistency and for showing
    the customer "x3 Orlik apple, 143g avg" -- not for computing the charge.

    Blob count from find_instances() undercounts touching/clustered items (a
    pile of 5 apples might show as 2 blobs) -- fed naively into total/count,
    that produces a wildly wrong per-unit weight and can make every real class
    look implausible. So quantity is cross-validated against weight via
    core.quantity.resolve_quantity(): once a tentative class is known from
    per-instance classification, vision's blob count is checked against
    total_weight_g divided by *that class's own* known typical unit weight,
    and the two signals' agreement/disagreement determines which one to
    trust (see resolve_quantity()'s docstring for the full branch list --
    same-class agreement, same-class disagreement, mixed-class bag, and the
    cold-start fallback for a class with no real weight samples yet).
    """
    profiles = profiles if profiles is not None else wp.load_profiles()

    instances = find_instances(image_bgr)

    if instances:
        per_instance_probs = [classifier.predict_proba(inst["crop_bgr"]) for inst in instances]
        classes = per_instance_probs[0].keys()
        vision_probs = {c: sum(p[c] for p in per_instance_probs) / len(per_instance_probs) for c in classes}
    else:
        vision_probs = classifier.predict_proba(image_bgr)

    quantity_detail = resolve_quantity(image_bgr, total_weight_g, classifier, profiles, instances=instances)

    unit_weight = total_weight_g / quantity_detail.quantity if total_weight_g is not None else None
    result = resolve_product(vision_probs, unit_weight, profiles, topk)
    result.quantity = quantity_detail.quantity
    result.total_weight_g = total_weight_g
    result.quantity_detail = quantity_detail
    return result


if __name__ == "__main__":
    import sys

    import cv2

    from core.infer import ProduceClassifier

    if len(sys.argv) < 2:
        print("usage: python resolve.py <image_path> [total_grams]")
        sys.exit(1)

    image_path = sys.argv[1]
    total_grams = float(sys.argv[2]) if len(sys.argv) > 2 else None

    clf = ProduceClassifier()
    img = cv2.imread(image_path)

    result = resolve_scan(img, total_grams, clf)
    print(f"vision-only top (avg over detected instances): {result.vision_only_top}")
    print(f"quantity detected: {result.quantity}  total_weight_g: {result.total_weight_g}  unit_weight_g: {result.unit_weight_g}")
    print(f"decision: {result.decision}  top_class={result.top_class}  confidence={result.confidence:.3f}")
    print(f"candidates: {result.candidates}")
