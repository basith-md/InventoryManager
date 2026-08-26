"""Per-class weight statistics: learned during onboarding, used at inference
time to fuse with the vision model's prediction (the FAIM-style piece).

Each class's profile is its observed per-instance weight samples (grams),
each tagged with where it came from. Storing raw tagged samples rather than a
running mean/std keeps things transparent at this scale (tens of samples per
class) and lets real measurements properly *supersede* rough estimates rather
than just diluting them forever: once a class has any real sample (from an
onboarding scan or a confirmed checkout), class_stats() computes its mean/std
from real samples only, ignoring literature-estimate placeholders. So a class
that starts out with 8 made-up reference-weight points and then gets 3 real
onboarding measurements is fully governed by those 3 real points, not a mix.

class_stats() reports both a mean/std summary and a median/LL/UL/range
summary (see WeightStats) -- the latter is what weight_likelihood() uses for
its plausibility check, since it's more robust to the skew real onboarding
samples tend to have than a symmetric Gaussian assumption would be.
"""
from __future__ import annotations

import json
import math
import os
from typing import NamedTuple

from core.paths import ML_ROOT

PROFILE_PATH = os.path.join(ML_ROOT, "cache", "weight_profiles.json")
MIN_STD_G = 5.0  # floor so a class with 1 sample doesn't get zero variance

# Same ~5g floor precedent as MIN_STD_G, applied to the range-based stats
# (median/LL/UL/range) instead of std. At n=1 the raw range is 0 and at n=2
# it's whatever gap happens to exist between two points -- neither is a
# trustworthy statement of "this is the only plausible range", so it gets
# widened up to this floor. The same constant doubles as the soft margin
# weight_likelihood() adds outside [LL, UL] (sensor noise means a reading
# just past the historically observed bounds isn't necessarily implausible)
# -- one constant, one magnitude, two related uses.
MIN_RANGE_G = 5.0

# Below this many real samples, the range floor is force-applied even if the
# raw observed spread is narrower (see _range_stats). At or above it, the
# real observed LL/UL take over untouched. Chosen as a hard cutover rather
# than an interpolation for simplicity and predictability: 5 is enough
# points that a genuinely tight real spread (e.g. a mass-manufactured can)
# starts to look like a real signal rather than onboarding-scan noise, while
# 2-4 samples -- the range onboarding typically produces on a first scan --
# still gets the protective floor. Same order of magnitude as the sample-size
# intuition behind MIN_STD_G's n<2 special case.
RANGE_FLOOR_CUTOVER_N = 5

SOURCE_LITERATURE = "literature_estimate"
SOURCE_ONBOARDING = "onboarding_scan"
SOURCE_TRANSACTION = "confirmed_transaction"


def load_profiles(path: str = PROFILE_PATH) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def save_profiles(profiles: dict, path: str = PROFILE_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(profiles, f, indent=2)


def add_samples(profiles: dict, class_name: str, unit_weights_g: list[float], source: str) -> dict:
    """Append new per-instance weight samples for a class, return updated profiles."""
    existing = profiles.get(class_name, {"samples": []})
    existing["samples"] = existing["samples"] + [{"grams": g, "source": source} for g in unit_weights_g]
    profiles[class_name] = existing
    return profiles


def _effective_samples(profiles: dict, class_name: str) -> list[float]:
    """Grams for the samples that should actually govern this class's stats:
    real measurements if any exist, otherwise whatever placeholder data
    (literature estimates) is available."""
    samples = profiles.get(class_name, {}).get("samples", [])
    if not samples:
        return []
    real = [s["grams"] for s in samples if s["source"] != SOURCE_LITERATURE]
    if real:
        return real
    return [s["grams"] for s in samples]


def _mean_std(samples: list[float]) -> tuple[float, float]:
    n = len(samples)
    mean = sum(samples) / n
    if n < 2:
        return mean, MIN_STD_G
    var = sum((x - mean) ** 2 for x in samples) / (n - 1)
    return mean, max(var**0.5, MIN_STD_G)


def _median(sorted_samples: list[float]) -> float:
    n = len(sorted_samples)
    mid = n // 2
    if n % 2 == 1:
        return sorted_samples[mid]
    return (sorted_samples[mid - 1] + sorted_samples[mid]) / 2


def _range_stats(samples: list[float]) -> tuple[float, float, float, float]:
    """Return (median, LL, UL, range_g) for a class's effective samples.

    LL/UL are just min/max of the samples -- simple and transparent, matching
    this module's general preference for raw/derived-on-demand stats over
    hidden running state (see module docstring). Recomputed fresh from
    whatever samples are currently stored, so this always reflects the
    latest add_samples() call; there's no separately-cached value that could
    go stale.

    Floor-margin safeguard: at low n the raw range is not a trustworthy
    bound (n=1 gives range=0, n=2 gives whatever gap those two points
    happen to have) -- trusting it directly would make the plausibility
    check falsely bulletproof, e.g. a single 100g reading implying "only
    100g+-0g is ever plausible" for that class. So below
    RANGE_FLOOR_CUTOVER_N real samples, the range is widened up to
    MIN_RANGE_G, symmetrically around the median, whenever the raw spread is
    narrower than that floor. Once n reaches the cutover, the real observed
    LL/UL are used untouched even if narrower than the floor -- at that
    point a tight spread is a real signal, not noise.
    """
    s = sorted(samples)
    n = len(s)
    median = _median(s)
    ll, ul = s[0], s[-1]
    if n < RANGE_FLOOR_CUTOVER_N and (ul - ll) < MIN_RANGE_G:
        half = MIN_RANGE_G / 2
        ll, ul = median - half, median + half
    return median, ll, ul, ul - ll


class WeightStats(NamedTuple):
    """mean/std remain the original Gaussian-style summary (kept for any
    other consumers). median/ll/ul/range_g are the skew-robust view
    weight_likelihood() now uses -- see _range_stats() for how they're
    derived, including the low-n floor-margin safeguard."""

    mean: float
    std: float
    n: int
    median: float
    ll: float
    ul: float
    range_g: float


def class_stats(profiles: dict, class_name: str) -> WeightStats | None:
    """Return a WeightStats for a class, or None if it has no samples yet.
    n counts only the samples actually used (real ones, if any exist).
    Every field is recomputed from the currently-stored samples, so calling
    this right after add_samples() always reflects the newly added ones --
    there's no running/cached stat that could lag behind."""
    samples = _effective_samples(profiles, class_name)
    if not samples:
        return None
    mean, std = _mean_std(samples)
    median, ll, ul, range_g = _range_stats(samples)
    return WeightStats(mean, std, len(samples), median, ll, ul, range_g)


def is_estimated(profiles: dict, class_name: str) -> bool:
    """True if this class's stats currently come from literature placeholders
    rather than any real measurement -- worth surfacing in a UI/API so nobody
    mistakes a guess for calibrated data."""
    samples = profiles.get(class_name, {}).get("samples", [])
    if not samples:
        return True
    return not any(s["source"] != SOURCE_LITERATURE for s in samples)


def weight_likelihood(grams: float, profiles: dict, class_name: str) -> float:
    """Relative plausibility (not a raw density) of observing `grams` for this
    class: 1.0 exactly at the profile's median, decaying the further off it
    is, scaled by the class's observed [LL, UL] range (widened by
    MIN_RANGE_G as a soft margin, since real scale readings carry sensor
    noise -- a reading just past the historically observed bounds isn't
    necessarily implausible).

    Range/median-based rather than a mean/std z-score: LL/UL/median describe
    a skewed real-world weight distribution (e.g. onboarding scans, which
    tend to have a few high outliers from partial occlusion) more robustly
    than a symmetric Gaussian would. class_stats()'s _range_stats() already
    applies its own floor at low n, so the "spread" used here is never
    untrustworthily tight.

    Deliberately *not* the normalized Gaussian PDF (which peaks at
    1/(std*sqrt(2*pi)), often << 1) -- that would make a tight, well-matched
    profile score *worse* than a class with no profile at all (neutral score
    1.0), which is backwards. This is a real bug that was already fixed once;
    the formula below is built to keep the same guarantee: it peaks at
    *exactly* 1.0 at the median (same ceiling as the neutral no-profile
    score) and only ever decays from there, so a well-matched profiled class
    never structurally loses to an unprofiled one, and a badly-matched one
    decays towards (but never hits) 0 rather than being hard-cut to
    implausible. Returns 1.0 (neutral -- doesn't discount the class) if we
    have no weight data for it yet, e.g. a brand new class or "background"."""
    stats = class_stats(profiles, class_name)
    if stats is None:
        return 1.0
    # Half the observed range, plus the soft margin, is this profile's
    # "spread" -- analogous to std in the old z-score, but derived from
    # LL/UL/median instead of mean/std.
    scale = stats.range_g / 2 + MIN_RANGE_G
    z = (grams - stats.median) / scale
    return math.exp(-0.5 * z * z)


def fuse(vision_probs: dict, grams: float | None, profiles: dict) -> dict:
    """Combine the vision model's class probabilities with weight evidence.

    posterior(class) proportional-to vision_prob(class) * weight_likelihood(class)
    Classes with no weight profile yet are neither helped nor hurt (likelihood=1).
    If grams is None (no scale reading available), returns vision_probs unchanged.
    """
    if grams is None:
        return dict(vision_probs)

    scored = {cls: p * weight_likelihood(grams, profiles, cls) for cls, p in vision_probs.items()}
    total = sum(scored.values())
    if total <= 0:
        return dict(vision_probs)
    return {cls: v / total for cls, v in scored.items()}
