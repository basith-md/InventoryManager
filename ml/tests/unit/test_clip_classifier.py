"""Unit tests for core.clip_classifier: prototype building (caching,
per-class image caps) and the predict_proba cosine-similarity/softmax math.
A fake `embed_fn` stands in for the real CLIP model throughout -- these
tests never download or load actual weights.

Isolation note: PROTOTYPE_CACHE_PATH is derived from core.paths.ML_ROOT at
import time, same hazard as every other ML_ROOT-derived module in this
suite -- _fresh_clip_classifier() reloads core.paths then
core.onboard_new_product (CROP_CACHE_DIR) then core.clip_classifier, in
that dependency order, after scratch_ml_root has set SCANNER_ML_ROOT.
"""
from __future__ import annotations

import importlib
import os

import numpy as np
import pytest


def _fresh_clip_classifier():
    import core.paths as paths_mod

    importlib.reload(paths_mod)
    import core.onboard_new_product as onboard_mod

    importlib.reload(onboard_mod)
    import core.clip_classifier as clip_mod

    importlib.reload(clip_mod)
    return clip_mod, onboard_mod


def _write_fake_crop(path, value=100):
    import cv2

    img = np.full((20, 20, 4), value, dtype=np.uint8)
    cv2.imwrite(path, img)


def _make_fake_embed_fn(dim=8):
    """Deterministic fake embedder: every image's "embedding" is derived
    from its mean pixel value, so images with similar content land near
    each other in embedding space -- enough structure for the
    similarity/softmax math to be meaningfully testable without a real
    model."""
    def embed_fn(images):
        vecs = []
        for img in images:
            v = np.zeros(dim)
            v[0] = float(np.mean(img[:, :, :3])) / 255.0
            v[1] = 1.0 - v[0]
            norm = np.linalg.norm(v)
            vecs.append(v / norm if norm > 0 else v)
        return np.array(vecs)
    return embed_fn


def test_build_prototypes_one_centroid_per_class(scratch_ml_root):
    clip_mod, onboard_mod = _fresh_clip_classifier()
    class_a = os.path.join(onboard_mod.CROP_CACHE_DIR, "apple")
    class_b = os.path.join(onboard_mod.CROP_CACHE_DIR, "banana")
    os.makedirs(class_a, exist_ok=True)
    os.makedirs(class_b, exist_ok=True)
    _write_fake_crop(os.path.join(class_a, "1.png"), value=200)
    _write_fake_crop(os.path.join(class_a, "2.png"), value=210)
    _write_fake_crop(os.path.join(class_b, "1.png"), value=20)

    prototypes = clip_mod.build_prototypes(embed_fn=_make_fake_embed_fn())

    assert set(prototypes.keys()) == {"apple", "banana"}
    for centroid in prototypes.values():
        assert abs(np.linalg.norm(centroid) - 1.0) < 1e-6  # L2-normalized


def test_build_prototypes_caps_images_per_class(scratch_ml_root):
    clip_mod, onboard_mod = _fresh_clip_classifier()
    class_dir = os.path.join(onboard_mod.CROP_CACHE_DIR, "apple")
    os.makedirs(class_dir, exist_ok=True)
    for i in range(10):
        _write_fake_crop(os.path.join(class_dir, f"{i}.png"), value=100 + i)

    seen_counts = []

    def counting_embed_fn(images):
        seen_counts.append(len(images))
        return _make_fake_embed_fn()(images)

    clip_mod.build_prototypes(embed_fn=counting_embed_fn, max_images_per_class=3)

    assert sum(seen_counts) == 3  # capped, not all 10


def test_build_prototypes_reuses_cache_when_class_unchanged(scratch_ml_root):
    clip_mod, onboard_mod = _fresh_clip_classifier()
    class_dir = os.path.join(onboard_mod.CROP_CACHE_DIR, "apple")
    os.makedirs(class_dir, exist_ok=True)
    _write_fake_crop(os.path.join(class_dir, "1.png"))

    call_count = [0]

    def counting_embed_fn(images):
        call_count[0] += 1
        return _make_fake_embed_fn()(images)

    first = clip_mod.build_prototypes(embed_fn=counting_embed_fn)
    calls_after_first = call_count[0]
    second = clip_mod.build_prototypes(embed_fn=counting_embed_fn)

    assert calls_after_first > 0
    assert call_count[0] == calls_after_first  # no new embedding calls -- reused cache
    assert first == second


def test_build_prototypes_rebuilds_when_new_crop_added(scratch_ml_root):
    clip_mod, onboard_mod = _fresh_clip_classifier()
    class_dir = os.path.join(onboard_mod.CROP_CACHE_DIR, "apple")
    os.makedirs(class_dir, exist_ok=True)
    _write_fake_crop(os.path.join(class_dir, "1.png"), value=50)

    embed_fn = _make_fake_embed_fn()
    clip_mod.build_prototypes(embed_fn=embed_fn)

    _write_fake_crop(os.path.join(class_dir, "2.png"), value=250)  # count changed: 1 -> 2

    call_count = [0]

    def counting_embed_fn(images):
        call_count[0] += 1
        return embed_fn(images)

    clip_mod.build_prototypes(embed_fn=counting_embed_fn)

    assert call_count[0] > 0  # rebuilt, didn't just reuse the stale cache


def test_build_prototypes_force_ignores_cache(scratch_ml_root):
    clip_mod, onboard_mod = _fresh_clip_classifier()
    class_dir = os.path.join(onboard_mod.CROP_CACHE_DIR, "apple")
    os.makedirs(class_dir, exist_ok=True)
    _write_fake_crop(os.path.join(class_dir, "1.png"))

    embed_fn = _make_fake_embed_fn()
    clip_mod.build_prototypes(embed_fn=embed_fn)

    call_count = [0]

    def counting_embed_fn(images):
        call_count[0] += 1
        return embed_fn(images)

    clip_mod.build_prototypes(embed_fn=counting_embed_fn, force=True)

    assert call_count[0] > 0


def test_build_prototypes_empty_crop_dir_returns_empty(scratch_ml_root):
    clip_mod, _ = _fresh_clip_classifier()

    assert clip_mod.build_prototypes(embed_fn=_make_fake_embed_fn()) == {}


# --- ClipFewShotClassifier -----------------------------------------------

def test_classifier_predict_proba_sums_to_one_and_favors_closer_class(scratch_ml_root):
    clip_mod, onboard_mod = _fresh_clip_classifier()
    class_light = os.path.join(onboard_mod.CROP_CACHE_DIR, "light_item")
    class_dark = os.path.join(onboard_mod.CROP_CACHE_DIR, "dark_item")
    os.makedirs(class_light, exist_ok=True)
    os.makedirs(class_dark, exist_ok=True)
    _write_fake_crop(os.path.join(class_light, "1.png"), value=240)
    _write_fake_crop(os.path.join(class_dark, "1.png"), value=15)

    clf = clip_mod.ClipFewShotClassifier(embed_fn=_make_fake_embed_fn(), temperature=0.1)
    probs = clf.predict_proba(np.full((20, 20, 3), 230, dtype=np.uint8))  # closer to "light_item"

    assert abs(sum(probs.values()) - 1.0) < 1e-6
    assert probs["light_item"] > probs["dark_item"]


def test_classifier_exposes_sorted_classes_attribute(scratch_ml_root):
    clip_mod, onboard_mod = _fresh_clip_classifier()
    for name in ["zebra_fruit", "apple", "mango"]:
        d = os.path.join(onboard_mod.CROP_CACHE_DIR, name)
        os.makedirs(d, exist_ok=True)
        _write_fake_crop(os.path.join(d, "1.png"))

    clf = clip_mod.ClipFewShotClassifier(embed_fn=_make_fake_embed_fn())

    assert clf.classes == ["apple", "mango", "zebra_fruit"]


def test_classifier_with_no_prototypes_returns_empty_dict(scratch_ml_root):
    clip_mod, _ = _fresh_clip_classifier()

    clf = clip_mod.ClipFewShotClassifier(embed_fn=_make_fake_embed_fn())

    assert clf.classes == []
    assert clf.predict_proba(np.zeros((20, 20, 3), dtype=np.uint8)) == {}


def test_classifier_accepts_prebuilt_prototypes_without_touching_disk(scratch_ml_root):
    clip_mod, _ = _fresh_clip_classifier()
    prototypes = {"apple": [1.0, 0.0], "banana": [0.0, 1.0]}

    def embed_fn(images):
        return np.array([[1.0, 0.0]])

    clf = clip_mod.ClipFewShotClassifier(prototypes=prototypes, embed_fn=embed_fn, temperature=0.1)
    probs = clf.predict_proba(np.zeros((5, 5, 3), dtype=np.uint8))

    assert probs["apple"] > 0.99
    assert probs["banana"] < 0.01


# --- RGBA flattening -------------------------------------------------------

def test_flatten_rgba_blends_transparent_pixels_toward_white():
    import core.clip_classifier as clip_mod

    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[:, :, 3] = 0  # fully transparent
    flat = clip_mod._flatten_to_rgb(rgba)

    assert (flat == 255).all()


def test_flatten_rgba_keeps_opaque_pixels_as_is():
    import core.clip_classifier as clip_mod

    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[:, :, 0] = 10  # B
    rgba[:, :, 1] = 20  # G
    rgba[:, :, 2] = 30  # R
    rgba[:, :, 3] = 255  # fully opaque
    flat = clip_mod._flatten_to_rgb(rgba)

    assert flat[0, 0].tolist() == [30, 20, 10]  # BGR -> RGB


def test_flatten_plain_bgr_passes_through_as_rgb():
    import core.clip_classifier as clip_mod

    bgr = np.zeros((4, 4, 3), dtype=np.uint8)
    bgr[:, :, 0] = 10
    bgr[:, :, 2] = 30
    flat = clip_mod._flatten_to_rgb(bgr)

    assert flat[0, 0].tolist() == [30, 0, 10]
