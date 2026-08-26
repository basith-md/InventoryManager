"""Fine-tune a classifier to include newly onboarded classes, matching the
original paper's "Naive Continual Learning" approach (Section V.C): freeze
the backbone, reuse what the model already learned, and fine-tune only the
final classification layer -- weighted mostly towards the new classes'
images -- rather than retraining everything on the full combined dataset
from scratch. Their paper reports this converging in under 20 minutes on a
Jetson Xavier; with a frozen backbone and a real GPU here it should be
considerably faster.

Two modes, selected by --resume:

  Default (no --resume): the FIRST fine-tuning pass after new classes are
  added to the crop cache. Loads the OLD checkpoint (the one that predates
  the new classes), builds a larger model, and copies the old model's
  learned weights into it -- backbone entirely, and each old class's
  classifier row into its (possibly different, but stably-prefixed) index
  in the new model, matched by class name. Relies on dataset.py's *stable*
  class ordering (discover_produce_classes): classes already in the
  deployed checkpoint keep their exact index, new ones are appended after --
  that's what makes this weight-copy well-defined by class name rather than
  guesswork.

  --resume: continue frozen-backbone training on the CURRENT checkpoint for
  more epochs, when a previous default (or --resume) run already got
  meaningful new-class accuracy and isn't done improving yet (still
  climbing every epoch, loss still dropping). No remapping needed here --
  the checkpoint already contains all target classes at the right indices,
  so this just loads it directly and keeps training.

One deliberate deviation from the paper's literal "new images only": old
classes get a meaningful sampling weight too (not zero), not because their
images are needed to relearn them (the backbone + their existing classifier
weights are frozen/preserved), but because softmax couples every output
logit together -- a new-class training example still pushes old classes'
logits down a little even though they're never the target. Old-class
exposure counteracts that.

IMPORTANT: this has to be an AGGREGATE fraction, not a flat per-class weight.
An earlier version gave every old class weight 0.12 and every new class
weight 1.0 -- with 113 new classes that meant old classes collectively got
0.12*7 / (0.12*7 + 1.0*113) =~ 0.7% of all sampling, not the "small trickle"
intended, and old-class accuracy collapsed within a single epoch (measured:
77%->37%) despite the nonzero weight existing. Splitting a fixed OLD_FRACTION
of total probability mass evenly across however many old classes exist (and
likewise for new) keeps the split stable regardless of how lopsided the
old:new class *counts* are.

In --resume mode, "old" classes can no longer be derived from a separate old
checkpoint's classes.json (there isn't one -- the current checkpoint already
contains everything), so ORIGINAL_OLD_PRODUCE below hardcodes the original,
pre-incremental-training produce classes for the old/new sampling split. This
must match whatever old_produce a prior default run actually used for this
lineage of checkpoints -- a known limitation carried over unchanged from the
original continue_finetune.py, not something fixed here.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from core import dataset
from core.dataset import CLASSES, RealWhole, SyntheticComposite, split_files
from core.model import build_model, evaluate
from core.paths import ML_ROOT

CKPT_DIR = os.environ.get("SCANNER_CKPT_DIR") or os.path.join(ML_ROOT, "checkpoints")
IMG_SIZE = 192
STEPS_PER_EPOCH = 2000
BATCH_SIZE = 32
LR = 3e-4
OLD_FRACTION = 0.4  # aggregate sampling share for all old classes combined -- see module docstring

EPOCHS_DEFAULT = 6  # matches the original finetune_new_classes.py first-pass run
EPOCHS_RESUME = 14  # matches the original continue_finetune.py continuation run

# The original, pre-F360 produce classes -- used as the old/new sampling
# split in --resume mode, since the checkpoint no longer distinguishes "old"
# from "new" on disk (both are just "the current N classes" now). Must match
# whatever old_produce a prior default run used for this lineage of checkpoints.
ORIGINAL_OLD_PRODUCE = ["Dyushes", "Golden Jubilee", "Orlik", "Vladimir", "Zhigulevskoe", "unknown_other"]


def load_old_model_and_classes():
    with open(os.path.join(CKPT_DIR, "classes.json")) as f:
        meta = json.load(f)
    old_classes = meta["classes"]
    old_model = build_model(len(old_classes))
    old_model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "best.pt"), map_location="cpu"))
    return old_model, old_classes


def build_incremental_model(old_model: nn.Module, old_classes: list[str], new_classes: list[str]) -> nn.Module:
    new_model = build_model(len(new_classes))

    # Reuse the old model's learned backbone entirely -- everything except
    # the final classifier layer, which is a different shape now.
    old_sd = old_model.state_dict()
    new_sd = new_model.state_dict()
    for key in new_sd:
        if key in old_sd and old_sd[key].shape == new_sd[key].shape:
            new_sd[key] = old_sd[key]
    new_model.load_state_dict(new_sd)

    # Copy each old class's classifier row into its (possibly different,
    # but stably-prefixed) index in the new model, matched by class name.
    old_idx = {c: i for i, c in enumerate(old_classes)}
    new_idx = {c: i for i, c in enumerate(new_classes)}
    old_head = old_model.classifier[-1]
    new_head = new_model.classifier[-1]
    with torch.no_grad():
        for cls, oi in old_idx.items():
            if cls in new_idx:
                new_head.weight[new_idx[cls]] = old_head.weight[oi]
                new_head.bias[new_idx[cls]] = old_head.bias[oi]

    return new_model


def freeze_backbone(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier[-1].parameters():
        param.requires_grad = True


def main(resume: bool = False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)

    if resume:
        with open(os.path.join(CKPT_DIR, "classes.json")) as f:
            meta = json.load(f)
        ckpt_classes = meta["classes"]
        assert ckpt_classes == CLASSES, (
            f"checkpoint classes don't match dataset.CLASSES -- crop cache changed since last run?\n"
            f"ckpt: {ckpt_classes}\ncurrent: {CLASSES}"
        )

        model = build_model(len(CLASSES)).to(device)
        model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "best.pt"), map_location=device))
        old_produce = ORIGINAL_OLD_PRODUCE
        epochs = EPOCHS_RESUME
        save_classes_json = False
    else:
        old_model, old_classes = load_old_model_and_classes()
        old_produce = [c for c in old_classes if c != dataset.BACKGROUND_CLASS]
        new_produce = dataset.PRODUCE_CLASSES  # stable-ordered: old prefix + new suffix
        added_classes = [c for c in new_produce if c not in old_produce]

        if not added_classes:
            print("No new classes found in the crop cache -- nothing to fine-tune. Exiting.", flush=True)
            return

        print(f"old classes ({len(old_classes)}): {old_classes}", flush=True)
        print(f"newly added ({len(added_classes)}): {added_classes}", flush=True)

        model = build_incremental_model(old_model, old_classes, CLASSES).to(device)
        epochs = EPOCHS_DEFAULT
        save_classes_json = True

    freeze_backbone(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)", flush=True)

    # old_produce excludes background (it's a separate CLASSES entry), so
    # "old" for weighting purposes is old_produce + background.
    old_group = set(old_produce) | {dataset.BACKGROUND_CLASS}
    new_group = [c for c in CLASSES if c not in old_group]
    old_per_class = OLD_FRACTION / len(old_group)
    new_per_class = (1 - OLD_FRACTION) / len(new_group)
    class_weights = {c: (old_per_class if c in old_group else new_per_class) for c in CLASSES}
    print(f"sampling weights: old_group n={len(old_group)} w={old_per_class:.4f} each "
          f"(total {old_per_class*len(old_group):.2f}) | new_group n={len(new_group)} w={new_per_class:.4f} each "
          f"(total {new_per_class*len(new_group):.2f})", flush=True)

    splits = split_files(val_frac=0.15, seed=0)
    train_ds = SyntheticComposite(splits, epoch_len=STEPS_PER_EPOCH, img_size=IMG_SIZE, class_weights=class_weights)
    val_ds = RealWhole(splits, split_name="val", img_size=IMG_SIZE)
    print(f"val real images: {len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    criterion = nn.CrossEntropyLoss()

    # Baseline before any (further) fine-tuning -- lets the log show whether
    # old classes actually held up (the real test of catastrophic forgetting)
    # versus just trusting that freezing the backbone worked.
    baseline_acc, baseline_per_class = evaluate(model, val_loader, device)
    if resume:
        print(f"baseline (pre-continue) val_acc={baseline_acc:.4f}", flush=True)
        best_acc = baseline_acc
    else:
        print(f"baseline (pre-finetune) val_acc={baseline_acc:.4f}", flush=True)
        print(f"  baseline per-class: {baseline_per_class}", flush=True)
        best_acc = 0.0

    for epoch in range(1, epochs + 1):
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
        print(f"epoch {epoch}/{epochs} train_loss={running_loss/len(train_loader):.4f} "
              f"val_acc={val_acc:.4f} elapsed={elapsed:.0f}s", flush=True)

        old_accs = [v for c, v in per_class_acc.items() if c in old_produce and v is not None]
        new_accs = [v for c, v in per_class_acc.items() if c in new_group and v is not None]
        print(f"  old-class avg acc: {sum(old_accs)/len(old_accs):.4f} (n={len(old_accs)}) | "
              f"new-class avg acc: {sum(new_accs)/len(new_accs):.4f} (n={len(new_accs)})", flush=True)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, "best.pt"))
            if save_classes_json:
                with open(os.path.join(CKPT_DIR, "classes.json"), "w") as f:
                    json.dump({"classes": CLASSES, "img_size": IMG_SIZE}, f, indent=2)
            print(f"  saved new best (val_acc={val_acc:.4f})", flush=True)

    print(f"TRAINING DONE best_val_acc={best_acc:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--resume", action="store_true",
        help="Continue training the CURRENT checkpoint instead of building a fresh incremental "
             "model from an older one (use once a first --resume-less pass already ran and new-"
             "class accuracy is still improving)",
    )
    args = ap.parse_args()
    main(resume=args.resume)
