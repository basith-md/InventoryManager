"""Unit tests for scripts.seed_category_classes: verifies each OFF category
becomes its OWN class folder (unlike scripts/build_unknown_class.py, which
dumps every category into one shared "unknown_other" negative bucket), that
folder names follow the expected slugification convention, and that no
network call ever actually reaches Open Food Facts -- both the search
endpoint and the image fetch are mocked.

Import note: core.paths.ML_ROOT (and scripts.seed_category_classes'
CROP_CACHE_DIR, derived from it) is a plain module-level constant computed
once at first import in the whole pytest session -- if some *other* test
file already imported core.paths before this test's scratch_ml_root fixture
set SCANNER_ML_ROOT (collection imports every test file before any test body
runs, so this is not hypothetical), a bare `from scripts import
seed_category_classes as sc` would silently get back the module cached
against whatever ML_ROOT was live at that first import -- i.e. the REAL
ml/cache/crops, not this test's tmp_path. _fresh_seed_category_classes()
below explicitly reloads core.paths then scripts.seed_category_classes after
scratch_ml_root has set this test's own SCANNER_ML_ROOT, matching the
pattern in tests/unit/test_inventory_store.py.
"""
from __future__ import annotations

import importlib

import numpy as np
import pytest


def _fresh_seed_category_classes():
    import core.paths as paths_mod

    importlib.reload(paths_mod)
    import scripts.seed_category_classes as sc_mod

    importlib.reload(sc_mod)
    return sc_mod


def test_slugify_matches_shared_slugify_convention(scratch_ml_root):
    """Duplicated from streaming.resolution_chain.slugify() (itself
    duplicated from the old, now-retired scan_pipeline.py's _slugify())
    per this module's docstring's stated rationale -- same behavior
    expected, including hyphen -> underscore and the "uncategorized"
    fallback for a name with no alphanumeric characters at all."""
    sc = _fresh_seed_category_classes()

    assert sc._slugify("canned-vegetables") == "canned_vegetables"
    assert sc._slugify("breakfast-cereals") == "breakfast_cereals"
    assert sc._slugify("pastas") == "pastas"
    assert sc._slugify("---") == "uncategorized"


def test_seed_category_writes_to_its_own_folder_not_a_shared_bucket(scratch_ml_root, monkeypatch):
    import os

    sc = _fresh_seed_category_classes()
    from core.paths import ML_ROOT

    fake_hits = [
        {"code": "111", "image_url": "https://example.test/111.jpg"},
        {"code": "222", "image_url": "https://example.test/222.jpg"},
    ]

    def fake_search_category(category_tag, page_size):
        return fake_hits

    def fake_fetch_product_image(image_url):
        return np.full((32, 32, 3), 200, dtype=np.uint8)

    monkeypatch.setattr(sc, "search_category", fake_search_category)
    monkeypatch.setattr(sc.bl, "fetch_product_image", fake_fetch_product_image)

    saved, skipped = sc.seed_category("canned-vegetables", limit=5)

    assert saved == 2
    assert skipped == 0

    expected_dir = os.path.join(ML_ROOT, "cache", "crops", "canned_vegetables")
    assert os.path.isdir(expected_dir)
    assert sorted(os.listdir(expected_dir)) == ["111.png", "222.png"]

    # No shared negative-dump bucket anywhere -- each category gets its own
    # real class folder instead of everything landing in one place.
    unknown_other_dir = os.path.join(ML_ROOT, "cache", "crops", "unknown_other")
    assert not os.path.isdir(unknown_other_dir)


def test_two_categories_land_in_two_separate_class_folders(scratch_ml_root, monkeypatch):
    import os

    sc = _fresh_seed_category_classes()
    from core.paths import ML_ROOT

    def fake_search_category(category_tag, page_size):
        return [{"code": f"{category_tag}-code", "image_url": "https://example.test/x.jpg"}]

    def fake_fetch_product_image(image_url):
        return np.full((32, 32, 3), 200, dtype=np.uint8)

    monkeypatch.setattr(sc, "search_category", fake_search_category)
    monkeypatch.setattr(sc.bl, "fetch_product_image", fake_fetch_product_image)

    sc.seed_category("canned-fish", limit=1)
    sc.seed_category("breakfast-cereals", limit=1)

    fish_dir = os.path.join(ML_ROOT, "cache", "crops", "canned_fish")
    cereal_dir = os.path.join(ML_ROOT, "cache", "crops", "breakfast_cereals")
    assert os.path.isdir(fish_dir)
    assert os.path.isdir(cereal_dir)
    # Each category's product landed only in its own folder.
    assert os.listdir(fish_dir) == ["canned-fish-code.png"]
    assert os.listdir(cereal_dir) == ["breakfast-cereals-code.png"]


def test_search_category_sends_off_required_headers(scratch_ml_root, monkeypatch):
    """OFF's edge/CDN 403s the default python-requests User-Agent -- confirm
    this script reuses core.barcode_lookup.HEADERS (not a fresh, header-less
    requests.get call) for the search request too."""
    from core import barcode_lookup as bl

    sc = _fresh_seed_category_classes()

    captured = {}

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"hits": []}

    def fake_get(url, params=None, headers=None, timeout=None):
        captured["headers"] = headers
        captured["url"] = url
        return FakeResp()

    monkeypatch.setattr(sc.requests, "get", fake_get)

    sc.search_category("jams", page_size=5)

    assert captured["headers"] == bl.HEADERS
    assert captured["url"] == sc.SEARCH_URL


def test_categories_list_is_own_object_not_aliased_to_build_unknown_class():
    """Sanity check that the category list itself is the expected pantry
    staples set, not accidentally emptied or aliased to build_unknown_class's
    module-level list object (independent lists, even if same contents).
    Plain (non-reloaded) import is fine here -- CATEGORIES doesn't depend on
    ML_ROOT."""
    from scripts import build_unknown_class
    from scripts import seed_category_classes as sc

    assert sc.CATEGORIES == build_unknown_class.CATEGORIES
    assert sc.CATEGORIES is not build_unknown_class.CATEGORIES
    assert len(sc.CATEGORIES) >= 13
