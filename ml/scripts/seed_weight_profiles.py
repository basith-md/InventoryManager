"""Seed weight_profiles.json with literature reference weights for the 5
known classes, so resolve.py's fusion is usable before real ESP32 hardware
exists. These are NOT measured samples -- they're rough per-variety ranges
found via web research (horticultural sources, not Open Food Facts, which
turned out to only have packaging weights for barcoded goods, not per-fruit
weight for raw produce). Replace with real onboard_new_product.py scans once
a scale is available; running onboarding for a class later will just append
real samples alongside these.

Sources (see conversation): Orlik and Zhigulevskoe are both apple cultivars
with documented average fruit weight; Golden Jubilee is a documented peach
cultivar; Dyushes (Duchesse) is a documented pear cultivar. No cultivar-
specific data was found for "Vladimir" peach, so it uses a generic peach
range instead -- flagged explicitly as the weakest estimate of the five.
"""
from __future__ import annotations

from core import weight_profile as wp

# name -> (low_g, high_g) from horticultural reference sources
REFERENCE_RANGES = {
    "Orlik": (130, 150),               # Orlik apple cultivar, documented
    "Zhigulevskoe": (120, 200),        # Zhigulevskoe apple cultivar, documented
    "Golden Jubilee": (120, 140),      # Golden Jubilee peach cultivar, documented
    "Dyushes": (150, 190),             # Duchesse/Williams-type summer pear
    "Vladimir": (150, 200),            # no cultivar-specific data found -- generic peach range
    # An empty scale reads ~0g (plus sensor noise) -- this MUST have a real
    # profile too, otherwise "background" is structurally unpenalizable by
    # weight and can win fusion by default whenever every real class looks
    # implausible (e.g. a bad quantity estimate), regardless of what vision saw.
    "background": (0, 8),
}


def synthetic_samples(low: float, high: float, n: int = 8) -> list[float]:
    """A handful of evenly-spread points across the reference range, standing
    in for real measurements until they exist. Deliberately not random noise
    -- keeps this reproducible and easy to reason about."""
    if n == 1:
        return [(low + high) / 2]
    step = (high - low) / (n - 1)
    return [round(low + i * step, 1) for i in range(n)]


def main():
    profiles = wp.load_profiles()
    for class_name, (low, high) in REFERENCE_RANGES.items():
        samples = synthetic_samples(low, high)
        wp.add_samples(profiles, class_name, samples, source=wp.SOURCE_LITERATURE)
        stats = wp.class_stats(profiles, class_name)
        print(f"{class_name}: range=({low},{high}) -> mean={stats.mean:.1f}g std={stats.std:.1f}g n={stats.n}")
    wp.save_profiles(profiles)
    print(f"\nSaved to {wp.PROFILE_PATH}")


if __name__ == "__main__":
    main()
