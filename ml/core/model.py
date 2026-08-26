"""Model architecture (build_model) and validation-set evaluation (evaluate),
shared by inference and training code.

Split out of train.py (where these used to live) because infer.py -- a pure
inference module -- needs build_model() too, and having it import from a
training script was a backwards dependency.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from core.dataset import CLASSES


def build_model(num_classes: int) -> nn.Module:
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    per_class_correct = {c: 0 for c in CLASSES}
    per_class_total = {c: 0 for c in CLASSES}
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            for yi, pi in zip(y.tolist(), pred.tolist()):
                cls = CLASSES[yi]
                per_class_total[cls] += 1
                if yi == pi:
                    per_class_correct[cls] += 1
    per_class_acc = {c: (per_class_correct[c] / per_class_total[c] if per_class_total[c] else None) for c in CLASSES}
    return correct / max(total, 1), per_class_acc
