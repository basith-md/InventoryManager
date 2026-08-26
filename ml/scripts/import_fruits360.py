"""Import Fruits-360 into the crop cache, using the same "object photo
becomes training crop" idea as PseudoAugment's object-based augmentation --
just skipping GrabCut, since these images are already tightly cropped with a
near-white background (confirmed by inspection), unlike our own dataset's
natural photos with real background margin to trim.

Two curation decisions worth calling out:
  - Sparse sampling: Fruits-360's per-class image counts (400-1000) are
    almost entirely rotation-angle frames of just 1-3 physical specimens (it
    was built by filming a fruit rotating on a motor), not distinct fruit
    instances. Using all of them would overfit to those few specimens'
    individual blemishes rather than the variety in general -- so this
    samples sparsely instead, leaning on our existing object-based
    augmentation (random background/scale/rotation) for training diversity.
  - Class merging: many folders are numbered duplicates of the same generic
    item from different photo sessions (Tomato 1/2/3/4, Cherry 1/2, Apple
    Golden 1/2/3) rather than real distinct varieties -- merged by stripping
    a trailing " <number>". Genuinely distinct named cultivars (Granny
    Smith, Pink Lady, Red Delicious) have no trailing number and stay
    separate.
"""
from __future__ import annotations

import os
import re

import cv2

from core.paths import ML_ROOT

SRC_DIR = os.path.join(ML_ROOT, "..", "external_datasets", "fruits-360", "Training")
CROP_CACHE_DIR = os.path.join(ML_ROOT, "cache", "crops")
SAMPLE_STRIDE = 15  # take every Nth image per source folder
NAME_PREFIX = "F360_"  # keeps these visually distinguishable from your own real-photo classes in the crop cache


def merged_class_name(folder_name: str) -> str:
    base = re.sub(r"\s+\d+$", "", folder_name).strip()
    slug = "".join(c if c.isalnum() else "_" for c in base).strip("_")
    return NAME_PREFIX + slug


def main() -> None:
    if not os.path.isdir(SRC_DIR):
        raise SystemExit(f"Fruits-360 Training dir not found at {SRC_DIR}")

    folders = sorted(os.listdir(SRC_DIR))
    total_saved = 0
    class_counts: dict[str, int] = {}

    for folder in folders:
        src = os.path.join(SRC_DIR, folder)
        if not os.path.isdir(src):
            continue
        dst_class = merged_class_name(folder)
        dst_dir = os.path.join(CROP_CACHE_DIR, dst_class)
        os.makedirs(dst_dir, exist_ok=True)

        files = sorted(f for f in os.listdir(src) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        sampled = files[::SAMPLE_STRIDE]

        saved_here = 0
        for fname in sampled:
            out_name = f"{re.sub(r'[^A-Za-z0-9]', '_', folder)}_{fname}.png"
            out_path = os.path.join(dst_dir, out_name)
            if os.path.exists(out_path):
                saved_here += 1
                continue
            img = cv2.imread(os.path.join(src, fname))
            if img is None:
                continue
            rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            rgba[:, :, 3] = 255
            cv2.imwrite(out_path, rgba)
            saved_here += 1

        class_counts[dst_class] = class_counts.get(dst_class, 0) + saved_here
        total_saved += saved_here
        print(f"{folder} -> {dst_class}: +{saved_here} (from {len(files)} available)", flush=True)

    print(f"\nTOTAL images saved: {total_saved}", flush=True)
    print(f"TOTAL merged classes: {len(class_counts)}", flush=True)


if __name__ == "__main__":
    main()
