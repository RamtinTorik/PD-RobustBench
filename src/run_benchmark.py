"""Main corruption benchmark sweep (v2.0).

For every dataset x backbone x seed it evaluates the clean test set and all
17 corruption families at 5 severities (85 conditions) plus the two single-level
probes (mirror, opposite rotation), and stores the **per-image probabilities**
for every condition.

Storing per-image probabilities is what makes the statistical analysis possible:
all confidence intervals, paired tests, score variants and rank-stability
analyses are computed afterwards from these arrays, so the expensive part
(forward passes) runs exactly once.

Outputs
-------
results/predictions/<dtype>__<model>__s<seed>__<arm>.npz
    y, subj, fold, paths, conditions, probs (n_conditions x n_images)
results/bench/<dtype>__<model>__s<seed>__<arm>.csv
    one row per condition with all metrics at the validation threshold

Usage
-----
    python run_benchmark.py --dtype pdraw_spiral --model resnet50
    python run_benchmark.py --dtype handpd_spiral --model resnet50 --seed 43
    python run_benchmark.py --dtype handpd_spiral --model resnet50 --suite core
"""
from __future__ import annotations

import argparse
import csv
import time

import numpy as np
import torch

from config import (BENCH_DIR, PRED_DIR, CKPT_DIR, SEED, PDRAW_FOLDS, MODELS,
                    IMG_SIZE, CORE_FAMILIES, PROBES)
from corruptions import apply_corruption, apply_probe, condition_list
from data import list_items, subject_folds, grouped_val_split, load_resized
from metrics import compute_metrics, metrics_from_pred
from models import load_model, load_threshold, ckpt_name
from train import is_pdraw

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_tensor(arrs):
    x = np.stack(arrs).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x).permute(0, 3, 1, 2)


@torch.inference_mode()
def predict_arrays(model, arrs, device, batch_size=16):
    out = []
    for i in range(0, len(arrs), batch_size):
        x = to_tensor(arrs[i:i + batch_size]).to(device)
        out.append(torch.sigmoid(model(x)).squeeze(1).cpu().numpy())
    return np.concatenate(out)


def eval_units(dtype: str, model_name: str, seed: int, arm: str):
    """Return [(fold, test_items, ckpt_path)] covering every test image once."""
    units = []
    if is_pdraw(dtype):
        pooled = list_items(dtype, "train") + list_items(dtype, "test")
        for f, (_tr, te) in enumerate(subject_folds(pooled, k=PDRAW_FOLDS, seed=SEED)):
            ck = CKPT_DIR / ckpt_name(dtype, model_name, seed, f, arm)
            if ck.exists():
                units.append((f, te, ck))
    else:
        te = list_items(dtype, "test")
        ck = CKPT_DIR / ckpt_name(dtype, model_name, seed, None, arm)
        if ck.exists():
            units.append((-1, te, ck))
    return units


def build_conditions(suite: str, probes: bool):
    fams = CORE_FAMILIES if suite == "core" else None
    conds = [("clean", 0, None)] + condition_list(fams)
    if probes:
        conds += [(p, 1, PROBES[p]["unit"]) for p in PROBES]
    return conds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--arm", default="base")
    ap.add_argument("--suite", default="full", choices=["full", "core"])
    ap.add_argument("--probes", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    units = eval_units(args.dtype, args.model, args.seed, args.arm)
    if not units:
        raise SystemExit(f"no checkpoints for {args.dtype}/{args.model}/s{args.seed}/{args.arm}")

    conds = build_conditions(args.suite, args.probes)
    n_img = sum(len(u[1]) for u in units)
    probs = np.full((len(conds), n_img), np.nan, dtype=np.float32)
    y = np.zeros(n_img, dtype=np.int64)
    subj = np.empty(n_img, dtype=object)
    fold = np.full(n_img, -1, dtype=np.int64)
    paths = np.empty(n_img, dtype=object)

    t0 = time.time()
    col = 0
    for f, items, ck in units:
        model = load_model(args.model, ck, device)
        arrs = [load_resized(p, IMG_SIZE) for p, _, _ in items]
        n = len(items)
        for i, (p, lab, sj) in enumerate(items):
            y[col + i] = lab
            subj[col + i] = sj
            fold[col + i] = f
            paths[col + i] = p
        for ci, (fam, lvl, _param) in enumerate(conds):
            if fam == "clean":
                batch = arrs
            elif fam in PROBES:
                batch = [apply_probe(a, fam)[0] for a in arrs]
            else:
                batch = [apply_corruption(a, fam, lvl, key=p)[0]
                         for a, (p, _, _) in zip(arrs, items)]
            probs[ci, col:col + n] = predict_arrays(model, batch, device)
        col += n
        del model

    out_npz = PRED_DIR / f"{args.dtype}__{args.model}__s{args.seed}__{args.arm}.npz"
    fold_ids = np.array([u[0] for u in units], dtype=np.int64)
    fold_thr = np.array([load_threshold(u[2]) for u in units], dtype=np.float32)
    np.savez_compressed(out_npz, y=y, subj=subj.astype(str), fold=fold,
                        paths=paths.astype(str),
                        conditions=np.array([f"{c[0]}|{c[1]}" for c in conds]),
                        probs=probs, fold_ids=fold_ids, fold_thr=fold_thr)

    # per-condition metrics: every image uses the threshold of its own fold model
    thr_of_image = np.zeros(n_img, dtype=np.float32)
    for fid, thr in zip(fold_ids, fold_thr):
        thr_of_image[fold == fid] = thr
    rows = []
    for ci, (fam, lvl, param) in enumerate(conds):
        y_pred = (probs[ci] >= thr_of_image).astype(int)
        met = metrics_from_pred(y, probs[ci], y_pred)
        met05 = compute_metrics(y, probs[ci], threshold=0.5)
        rows.append({"dataset": args.dtype, "model": args.model, "seed": args.seed,
                     "arm": args.arm, "family": fam, "level": lvl,
                     "param": "" if param is None else param,
                     **{k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in met.items()},
                     "bacc_at_050": round(met05["balanced_accuracy"], 6),
                     "f1_at_050": round(met05["f1"], 6),
                     "acc_at_050": round(met05["accuracy"], 6)})

    out_csv = BENCH_DIR / f"{args.dtype}__{args.model}__s{args.seed}__{args.arm}.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[bench] {args.dtype} {args.model} s{args.seed} {args.arm}: "
          f"{len(conds)} conditions x {n_img} images in "
          f"{(time.time() - t0) / 60:.1f} min -> {out_csv}")


if __name__ == "__main__":
    main()
