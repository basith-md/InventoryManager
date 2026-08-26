"""Populate a real 'unknown_other' negative class from Open Food Facts, so the
classifier has an actual notion of "food, but not one of my known classes"
instead of always forcing novel inputs into its existing 6 classes (this is
what caused a Nutella jar to be called "Orlik apple" at 94.7% confidence --
a closed-set softmax has no "none of the above" option unless it's trained
with real negative examples).

Deliberately spans visually diverse food categories -- canned goods, boxed
goods, dairy, snacks, beverages, condiments -- rather than one category, so
the model learns a broad boundary rather than just "not this one other food".
"""
from __future__ import annotations

import os
import time

import cv2
import requests

from core import barcode_lookup as bl
from core.paths import ML_ROOT

SEARCH_URL = "https://search.openfoodfacts.org/search"
OUT_DIR = os.path.join(ML_ROOT, "cache", "crops", "unknown_other")
IMAGES_PER_CATEGORY = 25

CATEGORIES = [
    "canned-vegetables", "canned-fish", "pastas", "breakfast-cereals",
    "snacks", "sodas", "cheeses", "breads", "condiments", "rices",
    "canned-soups", "chocolates", "cookies", "yogurts", "jams",
]


def search_category(category_tag: str, page_size: int = IMAGES_PER_CATEGORY) -> list[dict]:
    resp = requests.get(
        SEARCH_URL,
        params={"q": f'categories_tags:"en:{category_tag}"', "page_size": page_size, "fields": "code,image_url"},
        headers=bl.HEADERS,
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json().get("hits", [])


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    total_saved, total_skipped = 0, 0

    for category in CATEGORIES:
        try:
            hits = search_category(category)
        except requests.RequestException as e:
            print(f"{category}: search failed ({e})", flush=True)
            continue

        saved_this_cat = 0
        for hit in hits:
            code, image_url = hit.get("code"), hit.get("image_url")
            if not code or not image_url:
                continue
            out_path = os.path.join(OUT_DIR, f"{code}.png")
            if os.path.exists(out_path):
                total_skipped += 1
                continue

            img = bl.fetch_product_image(image_url)
            if img is None:
                continue
            rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            rgba[:, :, 3] = 255
            cv2.imwrite(out_path, rgba)
            saved_this_cat += 1
            total_saved += 1
            time.sleep(0.15)  # considerate rate limiting -- OFF is a free community resource

        print(f"{category}: saved {saved_this_cat}/{len(hits)}", flush=True)

    print(f"TOTAL saved={total_saved} skipped_dupes={total_skipped}", flush=True)


if __name__ == "__main__":
    main()
