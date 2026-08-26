"""One-time (resumable) batch job: pseudo-label every image in each product
class folder and cache the tight object crop + alpha mask as an RGBA PNG.

This is the expensive step (GrabCut per image) so it's cached to disk once;
augment.py's compositing step then reads these crops cheaply at training time.
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np

from core.paths import ML_ROOT
from core.pseudo_label import segment_object, crop_to_mask

DATA_DIR = r"C:\Users\basit\Desktop\Project\InventoryManager\Dataset"
CACHE_DIR = os.path.join(ML_ROOT, "cache", "crops")
CLASSES = ["Orlik", "Dyushes", "Golden Jubilee", "Vladimir", "Zhigulevskoe"]


def build_class(cls: str) -> None:
    src_dir = os.path.join(DATA_DIR, cls)
    dst_dir = os.path.join(CACHE_DIR, cls)
    os.makedirs(dst_dir, exist_ok=True)

    files = sorted(f for f in os.listdir(src_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    done = {os.path.splitext(f)[0] for f in os.listdir(dst_dir)}

    ok, empty, failed = 0, 0, 0
    t0 = time.time()
    for i, fname in enumerate(files):
        stem = os.path.splitext(fname)[0]
        if stem in done:
            ok += 1
            continue
        out_path = os.path.join(dst_dir, stem + ".png")
        try:
            img = cv2.imread(os.path.join(src_dir, fname))
            if img is None:
                failed += 1
                print(f"  [{cls}] UNREADABLE: {fname}", flush=True)
                continue
            mask = segment_object(img)
            result = crop_to_mask(img, mask)
            if result is None:
                empty += 1
                print(f"  [{cls}] EMPTY MASK: {fname}", flush=True)
                continue
            crop_bgr, crop_mask = result
            rgba = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
            rgba[:, :, 3] = crop_mask * 255
            cv2.imwrite(out_path, rgba)
            ok += 1
        except Exception as e:
            failed += 1
            print(f"  [{cls}] FAILED {fname}: {e}", flush=True)

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            print(f"  [{cls}] {i+1}/{len(files)} elapsed={elapsed:.0f}s", flush=True)

    print(f"[{cls}] done: ok={ok} empty={empty} failed={failed} total={len(files)}", flush=True)


def main() -> None:
    for cls in CLASSES:
        build_class(cls)
    print("ALL CLASSES DONE", flush=True)


if __name__ == "__main__":
    main()
