"""Populate real, separately-named pantry category classes from Open Food
Facts, instead of dumping every category into one shared negative bucket the
way build_unknown_class.py does for its "unknown_other" negative class.

Each OFF category tag pulled here becomes its OWN trainable class folder
under cache/crops/<slug>/ -- e.g. "canned-vegetables" -> cache/crops/
canned_vegetables/ -- so discover_produce_classes() (core/dataset.py) picks
each one up as a real class the next time a full retrain runs, instead of
everything being lumped into an undifferentiated "not one of my known
items" bucket. Complements, not replaces, build_unknown_class.py: that
script is still useful if a genuinely diverse "none of the above" negative
class is wanted alongside these real ones.

Reuses core.barcode_lookup's HEADERS/fetch_product_image rather than
duplicating them -- Open Food Facts' edge/CDN 403s the default
python-requests User-Agent, a real bug already fixed once in this project
(see core/barcode_lookup.py's HEADERS comment).

Same ~15 pantry-staple category list as build_unknown_class.py.

Deliberately NOT run at full scale by anything automated: pulling all ~15
categories at the default 25-images-per-category is a slow, external-API
call that should be a deliberate human action. Use --categories/--limit for
a small smoke-test run; omit both for the full pull. See the module-level
CLI help (`py -3 scripts/seed_category_classes.py --help`) for details.
"""
from __future__ import annotations

import argparse
import os
import time

import cv2
import requests

from core import barcode_lookup as bl
from core.paths import ML_ROOT

SEARCH_URL = "https://search.openfoodfacts.org/search"
CROP_CACHE_DIR = os.path.join(ML_ROOT, "cache", "crops")
IMAGES_PER_CATEGORY = 25

# Same ~15 pantry-staple categories build_unknown_class.py pulls -- kept
# identical so the two scripts stay easy to compare/reconcile. Each one now
# becomes its own class instead of being merged into a single negative bucket.
CATEGORIES = [
    "canned-vegetables", "canned-fish", "pastas", "breakfast-cereals",
    "snacks", "sodas", "cheeses", "breads", "condiments", "rices",
    "canned-soups", "chocolates", "cookies", "yogurts", "jams",
]


def _slugify(name: str) -> str:
    """Same convention as streaming.resolution_chain.slugify() (and the old,
    now-retired scan_pipeline.py's _slugify() before it) -- duplicated
    rather than imported so this scripts/ one-off doesn't pull in a
    dependency on the ml-root streaming package for a single 3-line
    helper."""
    return "".join(c if c.isalnum() else "_" for c in name).strip("_") or "uncategorized"


def search_category(category_tag: str, page_size: int) -> list[dict]:
    resp = requests.get(
        SEARCH_URL,
        params={"q": f'categories_tags:"en:{category_tag}"', "page_size": page_size, "fields": "code,image_url"},
        headers=bl.HEADERS,
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json().get("hits", [])


def seed_category(category_tag: str, limit: int) -> tuple[int, int]:
    """Pull up to `limit` product photos for one OFF category tag into its
    own class folder (never a shared bucket). Returns (saved, skipped_dupes)."""
    out_dir = os.path.join(CROP_CACHE_DIR, _slugify(category_tag))
    os.makedirs(out_dir, exist_ok=True)

    try:
        hits = search_category(category_tag, limit)
    except requests.RequestException as e:
        print(f"{category_tag}: search failed ({e})", flush=True)
        return 0, 0

    saved, skipped = 0, 0
    for hit in hits:
        code, image_url = hit.get("code"), hit.get("image_url")
        if not code or not image_url:
            continue
        out_path = os.path.join(out_dir, f"{code}.png")
        if os.path.exists(out_path):
            skipped += 1
            continue

        img = bl.fetch_product_image(image_url)
        if img is None:
            continue
        rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = 255
        cv2.imwrite(out_path, rgba)
        saved += 1
        time.sleep(0.15)  # considerate rate limiting -- OFF is a free community resource

    print(f"{category_tag}: saved {saved}/{len(hits)} -> {out_dir}", flush=True)
    return saved, skipped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--categories", type=str, default=None,
        help="Comma-separated subset of CATEGORIES to pull (default: all ~15). "
             "Use this for a small smoke-test run, e.g. --categories jams,rices",
    )
    ap.add_argument(
        "--limit", type=int, default=IMAGES_PER_CATEGORY,
        help=f"Max images to pull per category (default: {IMAGES_PER_CATEGORY}). "
             "Use a small value like 3-5 for a smoke test.",
    )
    args = ap.parse_args()

    categories = CATEGORIES
    if args.categories:
        requested = [c.strip() for c in args.categories.split(",") if c.strip()]
        unknown = [c for c in requested if c not in CATEGORIES]
        if unknown:
            print(f"warning: not in the known CATEGORIES list, pulling anyway: {unknown}", flush=True)
        categories = requested

    total_saved, total_skipped = 0, 0
    for category in categories:
        saved, skipped = seed_category(category, args.limit)
        total_saved += saved
        total_skipped += skipped

    print(f"TOTAL saved={total_saved} skipped_dupes={total_skipped} classes={len(categories)}", flush=True)


if __name__ == "__main__":
    main()
