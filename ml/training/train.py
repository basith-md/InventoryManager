"""Fine-tune a small ImageNet-pretrained classifier on the PseudoAugment
synthetic composites, validating against real held-out photos.
"""
from __future__ import annotations

import json
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from core.dataset import CLASSES, RealWhole, SyntheticComposite, split_files
from core.model import build_model, evaluate
from core.paths import ML_ROOT

CKPT_DIR = os.environ.get("SCANNER_CKPT_DIR") or os.path.join(ML_ROOT, "checkpoints")
IMG_SIZE = 192
EPOCHS = 8
STEPS_PER_EPOCH = 3000
BATCH_SIZE = 32
LR = 3e-4


def main():
    os.makedirs(CKPT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)

    splits = split_files(val_frac=0.15, seed=0)

    train_ds = SyntheticComposite(splits, epoch_len=STEPS_PER_EPOCH, img_size=IMG_SIZE)
    val_ds = RealWhole(splits, split_name="val", img_size=IMG_SIZE)
    print(f"train synthetic pool: {[ (c, len(v)) for c, v in train_ds.crops_by_class.items() ]}", flush=True)
    print(f"val real images: {len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = build_model(len(CLASSES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if (i + 1) % 20 == 0:
                print(f"  epoch {epoch} step {i+1}/{len(train_loader)} loss={running_loss/(i+1):.4f}", flush=True)

        val_acc, per_class_acc = evaluate(model, val_loader, device)
        elapsed = time.time() - t0
        print(f"epoch {epoch}/{EPOCHS} train_loss={running_loss/len(train_loader):.4f} "
              f"val_acc={val_acc:.4f} elapsed={elapsed:.0f}s", flush=True)
        print(f"  per-class val acc: {per_class_acc}", flush=True)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, "best.pt"))
            with open(os.path.join(CKPT_DIR, "classes.json"), "w") as f:
                json.dump({"classes": CLASSES, "img_size": IMG_SIZE}, f, indent=2)
            print(f"  saved new best (val_acc={val_acc:.4f})", flush=True)

    print(f"TRAINING DONE best_val_acc={best_acc:.4f}", flush=True)


if __name__ == "__main__":
    main()
