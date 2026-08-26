"""Seed weight_profiles.json with literature reference weights for the 113
Fruits-360-derived classes, the same way seed_weight_profiles.py did for the
original 5 -- these are rough per-item ranges from horticultural/nutrition
sources (see conversation for the web searches backing the less-common ones:
starfruit, mangosteen, salak, granadilla/maracuja, kohlrabi, coconut,
physalis, rambutan, pepino, tamarillo, pomelo/sweetie, corn with/without
husk). NOT measured samples -- replace with real onboard_new_product.py scans
once items are actually scaled; running onboarding for a class later just
appends real samples alongside these (class_stats() prefers real samples over
literature ones entirely, once any exist).

Grouped by base fruit/vegetable where cultivar doesn't meaningfully change
weight (e.g. all apple varieties share one range); kept separate where it
does (cherry tomato vs. regular tomato is an order of magnitude different).

Two caveats worth flagging rather than silently guessing past:

1. Tiny berries (grape, blueberry, raspberry, redcurrant, huckleberry,
   mulberry) have single-unit weights of a few grams -- too small for a
   typical scale's noise floor to resolve reliably, and pantries almost
   certainly scan these as a bunch/punnet, not one berry at a time. The
   ranges below are per-single-berry (for consistency with everything else)
   but this class of item is the one most likely to need real onboarding
   scans (of an actual bunch/punnet) before its weight profile is useful,
   rather than trusting the literature number as-is.
2. Oversized whole produce (watermelon, whole pineapple, melon, cauliflower,
   large papaya) weigh kilograms, not grams -- plausible if a pantry scans
   whole produce on a bigger scale, but likely wrong if they scan a cut
   piece/slice instead. Flagged inline; same fix (real onboarding scan)
   applies if the literature range turns out to not match actual usage.
"""
from __future__ import annotations

from core import weight_profile as wp

# base name (no "F360_" prefix) -> (low_g, high_g)
BASE_RANGES: dict[str, tuple[float, float]] = {
    # apples -- cultivar variation in weight is minor, one shared range
    "Apple_Braeburn": (150, 220),
    "Apple_Crimson_Snow": (150, 220),
    "Apple_Golden": (140, 200),
    "Apple_Granny_Smith": (150, 220),
    "Apple_Pink_Lady": (140, 200),
    "Apple_Red": (140, 220),
    "Apple_Red_Delicious": (150, 220),
    "Apple_Red_Yellow": (140, 200),

    "Apricot": (35, 65),
    "Avocado": (140, 300),
    "Avocado_ripe": (140, 300),

    "Banana": (100, 150),
    "Banana_Lady_Finger": (50, 90),          # smaller cultivar
    "Banana_Red": (90, 140),

    "Beetroot": (80, 200),
    "Blueberry": (1, 3),                      # tiny -- see caveat 1
    "Cactus_fruit": (80, 150),                # prickly pear
    "Cantaloupe": (1200, 2500),               # whole melon -- see caveat 2
    "Carambula": (90, 150),                   # starfruit
    "Cauliflower": (500, 1000),               # whole head -- see caveat 2

    "Cherry": (6, 10),
    "Cherry_Rainier": (7, 11),
    "Cherry_Wax_Black": (6, 10),
    "Cherry_Wax_Red": (6, 10),
    "Cherry_Wax_Yellow": (6, 10),

    "Chestnut": (8, 15),
    "Clementine": (70, 100),
    "Cocos": (400, 700),                      # husked coconut, as typically sold

    "Corn": (170, 280),                       # shucked ear
    "Corn_Husk": (280, 450),                  # with husk

    "Cucumber_Ripe": (200, 350),
    "Dates": (7, 12),
    "Eggplant": (200, 350),
    "Fig": (40, 60),
    "Ginger_Root": (50, 150),                 # highly variable piece size
    "Granadilla": (60, 120),                  # sweet granadilla, larger than maracuja

    "Grape_Blue": (3, 6),                     # tiny -- see caveat 1
    "Grape_Pink": (3, 6),
    "Grape_White": (3, 6),

    "Grapefruit_Pink": (300, 400),
    "Grapefruit_White": (300, 400),

    "Guava": (120, 180),
    "Hazelnut": (1.5, 3),
    "Huckleberry": (1, 2),                    # tiny -- see caveat 1
    "Kaki": (150, 200),                       # persimmon
    "Kiwi": (70, 100),
    "Kohlrabi": (120, 180),
    "Kumquats": (10, 20),
    "Lemon": (80, 120),
    "Lemon_Meyer": (80, 120),
    "Limes": (50, 80),
    "Lychee": (10, 20),
    "Mandarine": (70, 100),
    "Mango": (200, 350),
    "Mango_Red": (200, 350),
    "Mangostan": (80, 150),                   # mangosteen
    "Maracuja": (30, 45),                     # purple passion fruit -- smaller than granadilla
    "Melon_Piel_de_Sapo": (1500, 2500),       # whole melon -- see caveat 2
    "Mulberry": (1, 3),                       # tiny -- see caveat 1
    "Nectarine": (120, 180),
    "Nectarine_Flat": (100, 160),

    "Nut_Forest": (5, 15),                    # mixed forest nuts, uncertain grouping
    "Nut_Pecan": (5, 8),

    "Onion_Red": (110, 180),
    "Onion_Red_Peeled": (110, 180),
    "Onion_White": (110, 180),

    "Orange": (130, 200),
    "Papaya": (500, 1200),
    "Passion_Fruit": (35, 50),

    "Peach": (130, 200),
    "Peach_Flat": (100, 170),                 # donut peach, slightly smaller

    "Pear": (150, 230),
    "Pear_Abate": (150, 230),
    "Pear_Forelle": (150, 230),
    "Pear_Kaiser": (150, 230),
    "Pear_Monster": (150, 230),
    "Pear_Red": (150, 230),
    "Pear_Stone": (150, 230),
    "Pear_Williams": (150, 230),

    "Pepino": (300, 500),

    "Pepper_Green": (120, 200),
    "Pepper_Orange": (120, 200),
    "Pepper_Red": (120, 200),
    "Pepper_Yellow": (120, 200),

    "Physalis": (5, 15),
    "Physalis_with_Husk": (5, 15),

    "Pineapple": (1000, 2000),                # whole -- see caveat 2
    "Pineapple_Mini": (400, 600),

    "Pitahaya_Red": (300, 500),               # dragon fruit
    "Plum": (50, 80),
    "Pomegranate": (200, 300),
    "Pomelo_Sweetie": (300, 500),             # sweetie/oroblanco hybrid, smaller than full pomelo

    "Potato_Red": (150, 250),
    "Potato_Red_Washed": (150, 250),
    "Potato_Sweet": (130, 250),
    "Potato_White": (150, 250),

    "Quince": (200, 280),
    "Rambutan": (22, 35),
    "Raspberry": (3, 5),                      # tiny -- see caveat 1
    "Redcurrant": (3, 10),                    # per strig cluster, not per berry -- see caveat 1
    "Salak": (70, 110),

    "Strawberry": (12, 25),
    "Strawberry_Wedge": (12, 25),

    "Tamarillo": (80, 120),
    "Tangelo": (120, 180),

    "Tomato": (100, 180),
    "Tomato_Cherry_Red": (10, 20),            # cherry tomato -- much smaller
    "Tomato_Heart": (100, 180),
    "Tomato_Maroon": (100, 180),
    "Tomato_Yellow": (100, 180),
    "Tomato_not_Ripened": (100, 180),

    "Walnut": (10, 15),                       # in-shell
    "Watermelon": (4000, 8000),               # whole -- see caveat 2
}


def synthetic_samples(low: float, high: float, n: int = 8) -> list[float]:
    if n == 1:
        return [(low + high) / 2]
    step = (high - low) / (n - 1)
    return [round(low + i * step, 2) for i in range(n)]


def main():
    from core import dataset

    f360_classes = [c for c in dataset.PRODUCE_CLASSES if c.startswith("F360_")]
    expected = {f"F360_{k}" for k in BASE_RANGES}
    missing = set(f360_classes) - expected
    extra = expected - set(f360_classes)
    if missing:
        raise SystemExit(f"BASE_RANGES is missing entries for: {sorted(missing)}")
    if extra:
        print(f"warning: BASE_RANGES has entries not in the crop cache (harmless): {sorted(extra)}")

    profiles = wp.load_profiles()
    for base_name, (low, high) in BASE_RANGES.items():
        class_name = f"F360_{base_name}"
        samples = synthetic_samples(low, high)
        wp.add_samples(profiles, class_name, samples, source=wp.SOURCE_LITERATURE)
        stats = wp.class_stats(profiles, class_name)
        print(f"{class_name}: range=({low},{high}) -> mean={stats.mean:.1f}g std={stats.std:.1f}g n={stats.n}")
    wp.save_profiles(profiles)
    print(f"\nSaved {len(BASE_RANGES)} class weight profiles to {wp.PROFILE_PATH}")


if __name__ == "__main__":
    main()
