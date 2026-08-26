"""Load the trained checkpoint and classify a single image (or camera-frame
array) -- this is the piece a cloud API endpoint or a quick CLI check would
call directly."""
from __future__ import annotations

import json
import os
import sys

import cv2
import torch
import torch.nn.functional as F

from core.dataset import _to_tensor
from core.model import build_model
from core.paths import ML_ROOT

CKPT_DIR = os.path.join(ML_ROOT, "checkpoints")


class ProduceClassifier:
    def __init__(self, ckpt_dir: str = CKPT_DIR, device: str | None = None):
        with open(os.path.join(ckpt_dir, "classes.json")) as f:
            meta = json.load(f)
        self.classes = meta["classes"]
        self.img_size = meta["img_size"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.model = build_model(len(self.classes))
        self.model.load_state_dict(torch.load(os.path.join(ckpt_dir, "best.pt"), map_location=self.device))
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict_proba(self, image_bgr) -> dict:
        """Full softmax distribution over every class, keyed by class name."""
        x = _to_tensor(image_bgr, self.img_size).unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)[0]
        return {cls: float(p) for cls, p in zip(self.classes, probs.tolist())}

    def predict(self, image_bgr, topk: int = 3):
        probs = self.predict_proba(image_bgr)
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:topk]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python infer.py <image_path> [image_path ...]")
        sys.exit(1)

    clf = ProduceClassifier()
    for path in sys.argv[1:]:
        img = cv2.imread(path)
        if img is None:
            print(f"{path}: could not read image")
            continue
        results = clf.predict(img)
        pretty = ", ".join(f"{cls}={p:.3f}" for cls, p in results)
        print(f"{os.path.basename(path)}: {pretty}")
