"""PyTorch datasets for the produce classifier.

Two sources of labeled data, mixed together:
  - SyntheticComposite: cached object crops pasted onto random backgrounds
    on the fly (unlimited augmentation diversity, the core PseudoAugment idea).
  - RealWhole: original un-segmented photos (or, for the "background" class,
    genuine empty-scene photos) used as-is, so the model also sees real
    camera captures rather than only synthetic composites.

A fixed train/val split is made at the *source file* level so no single
physical photo contributes to both a training composite and a validation
image.
"""
from __future__ import annotations

import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from core.augment import composite
from core.paths import ML_ROOT
from core.pseudo_label import crop_to_mask, segment_object

DATA_DIR = r"C:\Users\basit\Desktop\Project\InventoryManager\Dataset"
CROP_CACHE_DIR = os.path.join(ML_ROOT, "cache", "crops")

BACKGROUND_CLASS = "background"
BACKGROUND_FOLDER = "backgrounds"  # actual on-disk folder name (plural)
CKPT_CLASSES_PATH = os.path.join(ML_ROOT, "checkpoints", "classes.json")


def discover_produce_classes() -> list[str]:
    """Every class we have training crops for -- the original 5 (cached by
    build_crop_cache.py from their Dataset/<class> photo folders) plus any
    classes added later purely through onboard_new_product.py or bulk imports,
    which have crops but no Dataset/<class> raw-photo folder at all.

    Order is stable, not a fresh alphabetical sort every time: classes already
    present in the last deployed checkpoint keep their existing index, and
    only newly-discovered classes (sorted among themselves) get appended at
    the end. This matters for incremental fine-tuning (training/finetune.py)
    -- it reuses the old model's learned weights by class *name*, but only
    because a stable prefix means "index N used to mean class X" doesn't
    silently change out from under it when new classes are added. A plain
    re-sort of everything would reshuffle every existing class's index the
    moment any new class sorts earlier in the alphabet.
    """
    if not os.path.isdir(CROP_CACHE_DIR):
        return []
    available = sorted(
        d for d in os.listdir(CROP_CACHE_DIR)
        if os.path.isdir(os.path.join(CROP_CACHE_DIR, d)) and os.listdir(os.path.join(CROP_CACHE_DIR, d))
    )

    if not os.path.exists(CKPT_CLASSES_PATH):
        return available

    import json

    with open(CKPT_CLASSES_PATH) as f:
        prior_classes = [c for c in json.load(f)["classes"] if c != BACKGROUND_CLASS]

    available_set = set(available)
    stable_prefix = [c for c in prior_classes if c in available_set]  # drop any class whose crops vanished
    new_suffix = sorted(available_set - set(stable_prefix))
    return stable_prefix + new_suffix


def has_raw_folder(cls: str) -> bool:
    return os.path.isdir(os.path.join(DATA_DIR, cls))


PRODUCE_CLASSES = discover_produce_classes()
CLASSES = PRODUCE_CLASSES + [BACKGROUND_CLASS]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _to_tensor(bgr: np.ndarray, size: int) -> torch.Tensor:
    img = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(rgb.transpose(2, 0, 1)).float()


def split_files(val_frac: float = 0.15, seed: int = 0):
    """Return {class_name: {"train": [...], "val": [...], "kind": ...}} of
    filenames, plus the same split for the backgrounds pool.

    "kind" is "raw_photo" for classes with a Dataset/<class> folder of real
    natural photos (the original 5), or "crop" for classes that only exist
    through onboarding -- there, the *crop cache files themselves* are what
    gets split train/val, since there's no separate pool of real whole photos
    to validate against for a brand new product.
    """
    rng = random.Random(seed)
    splits = {}
    for cls in PRODUCE_CLASSES:
        if has_raw_folder(cls):
            files = sorted(os.listdir(os.path.join(DATA_DIR, cls)))
            kind = "raw_photo"
        else:
            files = sorted(os.listdir(os.path.join(CROP_CACHE_DIR, cls)))
            kind = "crop"
        rng.shuffle(files)
        n_val = max(1, int(len(files) * val_frac))
        splits[cls] = {"val": files[:n_val], "train": files[n_val:], "kind": kind}

    bg_files = sorted(os.listdir(os.path.join(DATA_DIR, BACKGROUND_FOLDER)))
    rng.shuffle(bg_files)
    n_val = max(1, int(len(bg_files) * val_frac))
    splits[BACKGROUND_CLASS] = {"val": bg_files[:n_val], "train": bg_files[n_val:], "kind": "raw_photo"}
    return splits


class SyntheticComposite(Dataset):
    """Infinite-style synthetic dataset: each __getitem__ re-samples a random
    class, crop, background, and augmentation, so epoch_len just controls how
    many synthetic samples make up one training epoch."""

    def __init__(self, splits: dict, epoch_len: int = 4000, img_size: int = 192, class_weights: dict | None = None):
        self.splits = splits
        self.epoch_len = epoch_len
        self.img_size = img_size
        self.class_weights = class_weights or {c: (2.0 if c == BACKGROUND_CLASS else 1.0) for c in CLASSES}

        self.bg_dir = os.path.join(DATA_DIR, BACKGROUND_FOLDER)
        self.bg_train_files = splits[BACKGROUND_CLASS]["train"]

        # Only crops whose *source photo* is in the train split are eligible,
        # so validation photos never leak into training composites.
        self.crops_by_class = {}
        for cls in PRODUCE_CLASSES:
            train_stems = {os.path.splitext(f)[0] for f in splits[cls]["train"]}
            cache_dir = os.path.join(CROP_CACHE_DIR, cls)
            available = []
            if os.path.isdir(cache_dir):
                available = [f for f in os.listdir(cache_dir) if os.path.splitext(f)[0] in train_stems]
            self.crops_by_class[cls] = available

        self.classes_present = [c for c in PRODUCE_CLASSES if self.crops_by_class[c]]

    def __len__(self):
        return self.epoch_len

    def _random_background(self) -> np.ndarray:
        fname = random.choice(self.bg_train_files)
        return cv2.imread(os.path.join(self.bg_dir, fname))

    def __getitem__(self, idx):
        classes = self.classes_present + [BACKGROUND_CLASS]
        weights = [self.class_weights.get(c, 1.0) for c in classes]
        cls = random.choices(classes, weights=weights, k=1)[0]

        bg = self._random_background()
        if bg is None:
            bg = np.full((300, 400, 3), 180, dtype=np.uint8)

        if cls == BACKGROUND_CLASS:
            img = cv2.resize(bg, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        else:
            crop_fname = random.choice(self.crops_by_class[cls])
            rgba = cv2.imread(os.path.join(CROP_CACHE_DIR, cls, crop_fname), cv2.IMREAD_UNCHANGED)
            crop_bgr, crop_alpha = rgba[:, :, :3], (rgba[:, :, 3] > 127).astype(np.uint8)
            img, _ = composite(crop_bgr, crop_alpha, bg, out_size=(self.img_size, self.img_size))

        label = CLASS_TO_IDX[cls]
        return _to_tensor(img, self.img_size), label


class RealWhole(Dataset):
    """Validation set. For classes with real natural photos (the original 5),
    those photos are used as-is. For onboarding-only classes with no such
    photos, held-out *crops* stand in instead -- composited onto a random
    background first, since a bare transparent-cornered crop looks nothing
    like what the model sees in real use (matches SyntheticComposite's
    distribution rather than testing on an out-of-distribution input)."""

    def __init__(self, splits: dict, split_name: str = "val", img_size: int = 192):
        self.img_size = img_size
        self.items = []  # (path, label, kind)
        for cls in PRODUCE_CLASSES:
            kind = splits[cls]["kind"]
            base_dir = os.path.join(DATA_DIR, cls) if kind == "raw_photo" else os.path.join(CROP_CACHE_DIR, cls)
            for fname in splits[cls][split_name]:
                self.items.append((os.path.join(base_dir, fname), CLASS_TO_IDX[cls], kind))
        for fname in splits[BACKGROUND_CLASS][split_name]:
            self.items.append(
                (os.path.join(DATA_DIR, BACKGROUND_FOLDER, fname), CLASS_TO_IDX[BACKGROUND_CLASS], "raw_photo")
            )

        self.bg_dir = os.path.join(DATA_DIR, BACKGROUND_FOLDER)
        self.bg_files = os.listdir(self.bg_dir) if os.path.isdir(self.bg_dir) else []

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label, kind = self.items[idx]
        if kind == "raw_photo":
            img = cv2.imread(path)
            if img is None:
                img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        else:
            rgba = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if rgba is None:
                img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            else:
                crop_bgr, crop_alpha = rgba[:, :, :3], (rgba[:, :, 3] > 127).astype(np.uint8)
                bg = cv2.imread(os.path.join(self.bg_dir, random.choice(self.bg_files))) if self.bg_files else None
                if bg is None:
                    bg = np.full((300, 400, 3), 180, dtype=np.uint8)
                img, _ = composite(crop_bgr, crop_alpha, bg, out_size=(self.img_size, self.img_size))
        return _to_tensor(img, self.img_size), label
