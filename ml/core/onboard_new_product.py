"""Onboard a new product from a top-view "video scan" (a handful of frames,
per the PseudoAugment few-shot result) plus one total weight reading for
everything visible in the scan (from the scale).

Weight does two jobs here that the original paper's manual/learned shape
classifier did with pure geometry:
  1. Turns "pixel area" into physically meaningful grams, so we know what a
     single real item's silhouette should look like.
  2. Filters out bad segmentation candidates -- a blob whose implied weight
     is way off the single-item estimate is either a partial/occluded object
     (too light) or multiple touching items merged into one blob (too heavy)
     -- reject it rather than feed it to training as if it were one clean item.

Expected usage: spread the new product's units out on the tray (not piled
together) and slowly move the camera/tray so each frame is a different top-
view angle of the same, unchanged set of items -- the total weight reading
stays constant across the whole scan.
"""
from __future__ import annotations

import argparse
import os
import statistics
from collections import Counter

import cv2

from core import weight_profile as wp
from core.paths import ML_ROOT
from core.pseudo_label import find_instances

CROP_CACHE_DIR = os.path.join(ML_ROOT, "cache", "crops")


def estimate_unit_weight_and_filter(
    frames_instances: list[list[dict]], total_weight_g: float | None, tolerance: float = 0.35
):
    """Return (avg_unit_weight_g, accepted_instances, rejected_count).

    Each accepted instance dict gets an "implied_weight_g" key (None if no
    weight reading was available).

    total_weight_g is optional: count-based inventory (canned/packaged goods)
    doesn't naturally come with a weight the way loose produce does. Without
    it, this falls back to a geometry-only filter -- keep instances from
    frames whose object count matches the majority ("clean") frames, drop
    instances from frames where the count is off (a likely merge/occlusion in
    that particular frame) -- weaker than weight-based filtering, but still a
    real consistency check, and no weight profile samples get added.
    """
    counts = [len(insts) for insts in frames_instances]
    nonzero_counts = [c for c in counts if c > 0]
    if not nonzero_counts:
        return None, [], 0

    mode_count = Counter(nonzero_counts).most_common(1)[0][0]

    if total_weight_g is None:
        accepted, rejected = [], 0
        for insts in frames_instances:
            if len(insts) == mode_count:
                for inst in insts:
                    inst["implied_weight_g"] = None
                    accepted.append(inst)
            else:
                rejected += len(insts)
        return 0.0, accepted, rejected

    avg_unit_weight = total_weight_g / mode_count

    clean_areas = [inst["area_px"] for insts in frames_instances if len(insts) == mode_count for inst in insts]
    if not clean_areas:
        clean_areas = [inst["area_px"] for insts in frames_instances for inst in insts]
    median_area = statistics.median(clean_areas)

    accepted, rejected = [], 0
    for insts in frames_instances:
        for inst in insts:
            implied = (inst["area_px"] / median_area) * avg_unit_weight if median_area > 0 else 0
            ratio = implied / avg_unit_weight if avg_unit_weight > 0 else 0
            if (1 - tolerance) <= ratio <= (1 + tolerance):
                inst["implied_weight_g"] = implied
                accepted.append(inst)
            else:
                rejected += 1

    return avg_unit_weight, accepted, rejected


def onboard(frames_dir: str, class_name: str, total_weight_g: float | None, tolerance: float = 0.35) -> dict:
    frame_files = sorted(
        f for f in os.listdir(frames_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if not frame_files:
        raise ValueError(f"No image frames found in {frames_dir}")

    frames_instances = []
    for fname in frame_files:
        img = cv2.imread(os.path.join(frames_dir, fname))
        if img is None:
            continue
        frames_instances.append(find_instances(img))

    avg_unit_weight, accepted, rejected = estimate_unit_weight_and_filter(
        frames_instances, total_weight_g, tolerance
    )
    if avg_unit_weight is None:
        raise ValueError("No object candidates found in any frame")

    out_dir = os.path.join(CROP_CACHE_DIR, class_name)
    os.makedirs(out_dir, exist_ok=True)
    for i, inst in enumerate(accepted):
        rgba = cv2.cvtColor(inst["crop_bgr"], cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = inst["crop_alpha"] * 255
        cv2.imwrite(os.path.join(out_dir, f"onboard_{i:03d}.png"), rgba)

    weight_samples = [inst["implied_weight_g"] for inst in accepted if inst.get("implied_weight_g") is not None]
    stats = None
    if weight_samples:
        profiles = wp.load_profiles()
        wp.add_samples(profiles, class_name, weight_samples, source=wp.SOURCE_ONBOARDING)
        wp.save_profiles(profiles)
        stats = wp.class_stats(profiles, class_name)

    return {
        "class_name": class_name,
        "frames_scanned": len(frames_instances),
        "raw_candidates": sum(len(f) for f in frames_instances),
        "accepted": len(accepted),
        "rejected": rejected,
        "avg_unit_weight_g": avg_unit_weight if total_weight_g is not None else None,
        "weight_profile_mean_g": stats.mean if stats else None,
        "weight_profile_std_g": stats.std if stats else None,
        "weight_profile_median_g": stats.median if stats else None,
        "weight_profile_ll_g": stats.ll if stats else None,
        "weight_profile_ul_g": stats.ul if stats else None,
        "crops_saved_to": out_dir,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir", help="Folder of top-view scan frames for the new product")
    ap.add_argument("class_name", help="Name for the new product class")
    ap.add_argument(
        "total_weight_g", type=float, nargs="?", default=None,
        help="Total weight reading for everything visible in the scan (omit for count-based/unweighed items)",
    )
    ap.add_argument("--tolerance", type=float, default=0.35)
    args = ap.parse_args()

    result = onboard(args.frames_dir, args.class_name, args.total_weight_g, args.tolerance)
    for k, v in result.items():
        print(f"{k}: {v}")
