"""A drop-in alternative to core/infer.py's ProduceClassifier -- same
`.classes` / `.predict_proba(frame) -> dict[class, prob]` contract, so
anything already calling a classifier (parallel_resolve.py, resolve.py,
api/server.py) works unmodified with either one.

Why this exists: the trained-from-scratch MobileNetV3 classifier's weakest
classes are ones trained on Fruits-360's white-background studio photos,
which generalize poorly to a real countertop's lighting/background/angle --
a live test surfaced this directly (banana, avocado). Rather than collect
thousands more real photos per class, this uses a CLIP image encoder
(pretrained on ~400M web images, so it already "knows" what a banana looks
like under ordinary real-world conditions) and classifies by nearest
prototype: embed a handful of each class's existing onboarding crops
(core/onboard_new_product.py's crop cache -- already on disk, no new data
collection needed), average them into one centroid per class, then compare
a new frame's embedding against every centroid by cosine similarity.

"Lightweight" here means RN50 (the smallest widely-used CLIP variant,
~100MB, no GPU needed) rather than the much larger ViT-L/14 models -- a
few hundred ms per image on CPU, fine for once-per-item resolution, not
meant to run per live-stream frame the way core/object_bbox.py's detector
does.

Calibration note: this has NOT been tuned against core/resolve.py's
AUTO_ACCEPT (0.85) / CONFIRM (0.50) thresholds, which were set for a
trained softmax classifier's confidence distribution. Cosine similarities
between CLIP embeddings cluster much more tightly than that, so `TEMPERATURE`
below controls how sharply softmax spreads them into a comparable [0,1]
range -- treat the default as a starting point to test against, not a
calibrated value.
"""
from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np

from core.onboard_new_product import CROP_CACHE_DIR
from core.paths import ML_ROOT

MODEL_NAME = "RN50-quickgelu"
PRETRAINED = "openai"
PROTOTYPE_CACHE_PATH = os.path.join(ML_ROOT, "cache", "clip_prototypes.json")
MAX_IMAGES_PER_CLASS = 24   # caps one-time prototype-build time; averaging this many real crops is plenty for a stable centroid
EMBED_BATCH_SIZE = 16
DEFAULT_TEMPERATURE = 0.05  # see module docstring's calibration note

_model = None
_preprocess = None


class ClipNotAvailableError(RuntimeError):
    """open-clip-torch isn't installed, or the pretrained weights couldn't
    be loaded -- callers should treat this the same as any other
    "this backend isn't available right now" case."""


def _get_model():
    global _model, _preprocess
    if _model is not None:
        return _model, _preprocess
    try:
        import open_clip  # pulls in torch itself -- a missing torch install fails here too
    except ImportError as e:
        raise ClipNotAvailableError(
            "open-clip-torch is not installed -- run `pip install open-clip-torch`."
        ) from e
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
        model.eval()
    except Exception as e:
        raise ClipNotAvailableError(f"Could not load CLIP model {MODEL_NAME!r}/{PRETRAINED!r}: {e}") from e
    _model, _preprocess = model, preprocess
    return _model, _preprocess


def _flatten_to_rgb(image) -> "np.ndarray":
    """RGBA crop (core/onboard_new_product.py's stored format) -> flat RGB
    on a plain white background; a plain BGR frame passes through as RGB.
    White, not black, to roughly match a lit countertop/paper background
    rather than an artificially dark one."""
    if image.ndim == 3 and image.shape[2] == 4:
        bgr = image[:, :, :3].astype(np.float32)
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        white = np.full_like(bgr, 255.0)
        flat = bgr * alpha + white * (1.0 - alpha)
        bgr = flat.astype(np.uint8)
    else:
        bgr = image
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _embed_batch(images: list, model=None, preprocess=None) -> "np.ndarray":
    """Embed a batch of BGR/BGRA numpy images -> L2-normalized (N, D) array."""
    import torch
    from PIL import Image

    model, preprocess = (model, preprocess) if model is not None else _get_model()
    tensors = [preprocess(Image.fromarray(_flatten_to_rgb(img))) for img in images]
    batch = torch.stack(tensors)
    with torch.no_grad():
        feats = model.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.numpy()


def _load_prototype_cache() -> dict:
    if not os.path.exists(PROTOTYPE_CACHE_PATH):
        return {}
    try:
        with open(PROTOTYPE_CACHE_PATH) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_prototype_cache(cache: dict) -> None:
    os.makedirs(os.path.dirname(PROTOTYPE_CACHE_PATH), exist_ok=True)
    with open(PROTOTYPE_CACHE_PATH, "w") as f:
        json.dump(cache, f)


def build_prototypes(
    crop_cache_dir: str | None = None,
    force: bool = False,
    embed_fn=None,
    max_images_per_class: int = MAX_IMAGES_PER_CLASS,
) -> dict[str, list[float]]:
    """One centroid embedding per class, built from up to
    `max_images_per_class` of that class's existing onboarding crops.

    Cached to disk (PROTOTYPE_CACHE_PATH), keyed by class name with the
    image count it was built from -- a class whose crop count hasn't
    changed since the last build reuses its cached centroid rather than
    re-embedding, so restarting the server doesn't re-pay the full build
    cost every time (only newly-onboarded classes/crops do). `force=True`
    ignores the cache entirely.

    `embed_fn` is injectable (list[image] -> (N, D) ndarray) so tests don't
    need the real CLIP model.
    """
    crop_cache_dir = crop_cache_dir or CROP_CACHE_DIR
    embed_fn = embed_fn or _embed_batch
    cache = {} if force else _load_prototype_cache()
    changed = False

    if not os.path.isdir(crop_cache_dir):
        return {}

    result: dict[str, list[float]] = {}
    for class_name in sorted(os.listdir(crop_cache_dir)):
        class_dir = os.path.join(crop_cache_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        files = sorted(os.listdir(class_dir))
        if not files:
            continue

        cached = cache.get(class_name)
        if cached is not None and cached.get("count") == len(files):
            result[class_name] = cached["centroid"]
            continue

        sample = files[:max_images_per_class]
        images = []
        for fname in sample:
            img = cv2.imread(os.path.join(class_dir, fname), cv2.IMREAD_UNCHANGED)
            if img is not None:
                images.append(img)
        if not images:
            continue

        embeddings = np.empty((0, 0))
        for i in range(0, len(images), EMBED_BATCH_SIZE):
            batch_emb = embed_fn(images[i:i + EMBED_BATCH_SIZE])
            embeddings = batch_emb if embeddings.size == 0 else np.vstack([embeddings, batch_emb])

        centroid = embeddings.mean(axis=0)
        centroid = centroid / max(np.linalg.norm(centroid), 1e-8)
        result[class_name] = centroid.tolist()
        cache[class_name] = {"centroid": result[class_name], "count": len(files), "built_at": time.time()}
        changed = True

    if changed:
        _save_prototype_cache(cache)
    return result


class ClipFewShotClassifier:
    """predict_proba(frame) -> dict[class, prob], matching
    core.infer.ProduceClassifier's contract exactly."""

    def __init__(
        self,
        crop_cache_dir: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        embed_fn=None,
        prototypes: dict[str, list[float]] | None = None,
    ):
        self.temperature = temperature
        self._embed_fn = embed_fn or _embed_batch
        self.prototypes = prototypes if prototypes is not None else build_prototypes(
            crop_cache_dir=crop_cache_dir, embed_fn=self._embed_fn
        )
        self.classes = sorted(self.prototypes.keys())
        if self.classes:
            self._centroid_matrix = np.array([self.prototypes[c] for c in self.classes])
        else:
            self._centroid_matrix = np.empty((0, 0))

    def predict_proba(self, image_bgr) -> dict:
        if not self.classes:
            return {}
        embedding = self._embed_fn([image_bgr])[0]
        similarities = self._centroid_matrix @ embedding
        scaled = similarities / self.temperature
        scaled = scaled - scaled.max()  # numerically stable softmax
        exp = np.exp(scaled)
        probs = exp / exp.sum()
        return {cls: float(p) for cls, p in zip(self.classes, probs)}
