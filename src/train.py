"""Training protocol (v2.0).

Two stages, identical for every backbone:

  stage 1  train the classification head on cached frozen-backbone features
           (100 epochs, early stopping on validation ROC-AUC)
  stage 2  fine-tune only the last backbone block together with the head
           (<=10 epochs, patience 4; backbone BN statistics stay frozen)

Validation is **subject-grouped** (Reviewer 2: a stratified image-level split
lets drawings of one subject appear in both the training and the validation
part).  PDRAW is trained on subject-wise folds, HandPD on its subject-wise
training partition.

Two arms are supported:
  base  the protocol above
  aug   the same protocol with training-time augmentation (rotation +-25 deg,
        translation 5%, shear 10 deg, scale 0.9-1.1, blur, brightness and
        contrast jitter) - the augmentation control requested by Reviewer 2.
        Augmentation invalidates feature caching, so this arm is trained
        end-to-end.

Usage
-----
    python train.py --dtype pdraw_spiral --model resnet50 --fold 0
    python train.py --dtype handpd_spiral --model resnet50 --seed 43
    python train.py --dtype handpd_spiral --model resnet50 --arm aug
"""
from __future__ import annotations

import argparse
import csv
import time

import numpy as np
import torch
import torch.nn as nn

from config import (CKPT_DIR, SEED, HEAD_LR, FT_EPOCHS, FT_PATIENCE,
                    FT_BACKBONE_LR, FT_HEAD_LR, PDRAW_FOLDS, MODELS)
from data import (list_items, grouped_val_split, subject_folds, make_loader)
from models import (build_feature_extractor, build_head, PDClassifier,
                    last_stage_module, ckpt_name)
from metrics import best_threshold

FEATURE_EPOCHS = 100
PATIENCE = 15
AUG_HEAD_EPOCHS = 12        # on-the-fly head training (augmentation arm)


def set_seed(seed: int = SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)


def is_pdraw(dtype: str) -> bool:
    return dtype.startswith("pdraw")


def get_split(dtype: str, fold: int | None, seed: int = SEED):
    """Return (train_items, val_items, test_items, fold_used).

    PDRAW: subject-wise fold of the pooled images (released split is leaky).
    HandPD: released subject-wise train/test + grouped validation carve-out.
    """
    if is_pdraw(dtype):
        pooled = list_items(dtype, "train") + list_items(dtype, "test")
        folds = subject_folds(pooled, k=PDRAW_FOLDS, seed=SEED)
        f = 0 if fold is None else fold
        tr_all, te = folds[f]
        tr, va = grouped_val_split(tr_all, seed=SEED)
        return tr, va, te, f
    tr_all = list_items(dtype, "train")
    te = list_items(dtype, "test")
    tr, va = grouped_val_split(tr_all, seed=SEED)
    return tr, va, te, None


@torch.no_grad()
def extract_features(backbone, items, device, batch_size=16):
    feats, labels = [], []
    for x, y, _ in make_loader(items, shuffle=False, batch_size=batch_size):
        feats.append(backbone(x.to(device)).flatten(1).cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def _val_probs(model, items, device):
    ys, ps = [], []
    with torch.no_grad():
        for x, y, _ in make_loader(items, shuffle=False, batch_size=32):
            ps.append(torch.sigmoid(model(x.to(device))).squeeze(1).cpu().numpy())
            ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ps)


def _val_auc(model, items, device):
    from sklearn.metrics import roc_auc_score
    y, p = _val_probs(model, items, device)
    try:
        return roc_auc_score(y.astype(int), p)
    except ValueError:
        return 0.5


def _pos_weight(labels, device):
    y = np.asarray(labels, dtype=float)
    return torch.tensor([(len(y) - y.sum()) / max(y.sum(), 1.0)], device=device)


def train_head_on_features(feats, labels, val_feats, val_labels, device,
                           seed=SEED, epochs=FEATURE_EPOCHS, patience=PATIENCE):
    torch.manual_seed(seed)
    head = build_head(feats.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(labels, device))
    opt = torch.optim.Adam(head.parameters(), lr=HEAD_LR)
    feats, labels = feats.to(device), labels.float().to(device)
    val_feats, val_labels = val_feats.to(device), val_labels.float().to(device)

    best_auc, best_state, bad, ep = -1.0, None, 0, 0
    for ep in range(epochs):
        head.train()
        opt.zero_grad()
        loss = criterion(head(feats).squeeze(1), labels)
        loss.backward()
        opt.step()
        head.eval()
        with torch.no_grad():
            vp = torch.sigmoid(head(val_feats).squeeze(1)).cpu().numpy()
        from sklearn.metrics import roc_auc_score
        try:
            auc = roc_auc_score(val_labels.cpu().numpy().astype(int), vp)
        except ValueError:
            auc = 0.5
        if auc > best_auc + 1e-4:
            best_auc, bad = auc, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    return best_state, best_auc, ep + 1


def _fine_tune(model, train_items, val_items, device, augment=False,
               epochs=FT_EPOCHS, patience=FT_PATIENCE, seed=SEED):
    stage = last_stage_module(model)
    for p in stage.parameters():
        p.requires_grad_(True)
    y = np.array([it[1] for it in train_items], dtype=float)
    criterion = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(y, device))
    opt = torch.optim.Adam([
        {"params": stage.parameters(), "lr": FT_BACKBONE_LR},
        {"params": model.head.parameters(), "lr": FT_HEAD_LR},
    ], weight_decay=1e-4)

    best = {"val_auc": -1.0, "state": None, "ep": -1}
    bad = 0
    for ep in range(epochs):
        model.train()
        model.backbone.eval()
        for x, t, _ in make_loader(train_items, shuffle=True, augment=augment,
                                   seed=seed + ep):
            opt.zero_grad()
            loss = criterion(model(x.to(device)).squeeze(1), t.float().to(device))
            loss.backward()
            opt.step()
        v = _val_auc(model, val_items, device)
        if v > best["val_auc"] + 1e-4:
            best = {"val_auc": v, "ep": ep,
                    "state": {k: t.detach().cpu().clone()
                              for k, t in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best["state"])
    return best


def train_one(dtype: str, model_name: str, device, seed: int = SEED,
              fold: int | None = None, arm: str = "base") -> dict:
    augment = (arm == "aug")
    train_items, val_items, test_items, fold_used = get_split(dtype, fold, seed)
    t0 = time.time()
    set_seed(seed)

    if augment:
        # end-to-end (augmentation invalidates cached features)
        model = PDClassifier(model_name).to(device)
        head_auc, epochs = _aug_head_stage(model, train_items, val_items,
                                           device, seed)
        best = _fine_tune(model, train_items, val_items, device, augment=True,
                          seed=seed)
    else:
        backbone, _ = build_feature_extractor(model_name)
        backbone.to(device).eval()
        f_tr, y_tr = extract_features(backbone, train_items, device)
        f_va, y_va = extract_features(backbone, val_items, device)
        head_state, head_auc, epochs = train_head_on_features(
            f_tr, y_tr, f_va, y_va, device, seed=seed)
        del backbone
        model = PDClassifier(model_name, head_state=head_state).to(device)
        best = _fine_tune(model, train_items, val_items, device, seed=seed)

    y_v, p_v = _val_probs(model, val_items, device)
    thr = best_threshold(y_v, p_v)

    stage = last_stage_module(model)
    path = CKPT_DIR / ckpt_name(dtype, model_name, seed, fold_used, arm)
    torch.save({"model": model_name, "dtype": dtype, "seed": seed,
                "fold": fold_used, "arm": arm,
                "head": model.head.state_dict(),
                "last_stage": {k: v.detach().cpu()
                               for k, v in stage.state_dict().items()},
                "threshold": thr,
                "val_auc_head": head_auc, "val_auc_ft": best["val_auc"],
                "ft_epoch": best["ep"], "head_epochs": epochs,
                "n_train": len(train_items), "n_val": len(val_items),
                "n_test": len(test_items)}, path)
    return {"dtype": dtype, "model": model_name, "seed": seed, "arm": arm,
            "fold": fold_used if fold_used is not None else -1,
            "val_auc_head": round(float(head_auc), 4),
            "val_auc_ft": round(float(best["val_auc"]), 4),
            "threshold": round(float(thr), 3),
            "n_train": len(train_items), "n_val": len(val_items),
            "n_test": len(test_items),
            "seconds": round(time.time() - t0, 1)}


def _aug_head_stage(model, train_items, val_items, device, seed):
    """Head-only training with augmentation on a frozen backbone."""
    torch.manual_seed(seed)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.head.parameters():
        p.requires_grad_(True)
    y = np.array([it[1] for it in train_items], dtype=float)
    criterion = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(y, device))
    opt = torch.optim.Adam(model.head.parameters(), lr=HEAD_LR)
    best_auc, bad, best_state = -1.0, 0, None
    for ep in range(AUG_HEAD_EPOCHS):
        model.train()
        model.backbone.eval()
        for x, t, _ in make_loader(train_items, shuffle=True, augment=True,
                                   seed=seed + ep):
            opt.zero_grad()
            loss = criterion(model(x.to(device)).squeeze(1), t.float().to(device))
            loss.backward()
            opt.step()
        v = _val_auc(model, val_items, device)
        if v > best_auc + 1e-4:
            best_auc, bad = v, 0
            best_state = {k: t.detach().cpu().clone()
                          for k, t in model.head.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    model.head.load_state_dict(best_state)
    for p in model.parameters():
        p.requires_grad_(True)
    return best_auc, ep + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--arm", default="base", choices=["base", "aug"])
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    r = train_one(args.dtype, args.model, device, seed=args.seed,
                  fold=args.fold, arm=args.arm)
    print(f"[train] {r['dtype']} {r['model']} seed={r['seed']} arm={r['arm']} "
          f"fold={r['fold']} val_auc_head={r['val_auc_head']:.3f} "
          f"val_auc_ft={r['val_auc_ft']:.3f} thr={r['threshold']:.2f} "
          f"({r['seconds']}s)")
    out = CKPT_DIR / "training_log.csv"
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r))
        if new:
            w.writeheader()
        w.writerow(r)


if __name__ == "__main__":
    main()
