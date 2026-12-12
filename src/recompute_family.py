"""Recompute a single corruption family in every stored prediction file.

Used when the implementation of one family changes after the main benchmark has
been run: instead of re-running all 90 conditions for all 44 configurations, the
affected columns of each ``results/predictions/*.npz`` are recomputed with the
corrected function, and the matching rows of ``results/bench/*.csv`` are
refreshed. Everything else is left untouched.

    python recompute_family.py binarization_shift --threads 2
"""
from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

import numpy as np
import torch

from config import PRED_DIR, BENCH_DIR, IMG_SIZE, CORRUPTIONS
from corruptions import apply_corruption
from data import load_resized
from models import load_model, load_threshold
from run_benchmark import eval_units, predict_arrays

from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = "cpu"
    fam = args.family

    files = sorted(glob.glob(str(PRED_DIR / "*.npz")))
    print(f"[recompute] {fam}: {len(files)} prediction files")
    for path in files:
        path = Path(path)
        stem = path.stem
        parts = stem.split("__")
        dtype, model_name, seed_s, arm = parts[0], parts[1], parts[2], parts[3]
        seed = int(seed_s.lstrip("s"))

        d = dict(np.load(path, allow_pickle=True))
        conds = [str(c) for c in d["conditions"]]
        idx = [i for i, c in enumerate(conds) if c.split("|")[0] == fam]
        if not idx:
            print(f"  {stem}: no {fam} conditions, skipped")
            continue

        units = eval_units(dtype, model_name, seed, arm)
        probs = d["probs"].copy()
        col = 0
        for f, items, ck in units:
            model = load_model(model_name, ck, device)
            arrs = [load_resized(p, IMG_SIZE) for p, _, _ in items]
            n = len(items)
            for ci in idx:
                lvl = int(conds[ci].split("|")[1])
                batch = [apply_corruption(a, fam, lvl, key=p)[0]
                         for a, (p, _, _) in zip(arrs, items)]
                probs[ci, col:col + n] = predict_arrays(model, batch, device)
            col += n
            del model
        d["probs"] = probs
        np.savez_compressed(path, **d)

        # refresh the per-condition rows of the bench CSV
        csv_path = BENCH_DIR / (stem + ".csv")
        if csv_path.exists():
            fold_ids = list(d["fold_ids"])
            fold_thr = list(d["fold_thr"])
            thr_img = np.zeros(probs.shape[1], dtype=np.float32)
            for fid, thr in zip(fold_ids, fold_thr):
                thr_img[d["fold"] == fid] = thr
            y = d["y"].astype(int)
            rows = list(csv.DictReader(open(csv_path, newline="")))
            keep = [r for r in rows if r["family"] != fam]
            for ci in idx:
                yp = (probs[ci] >= thr_img).astype(int)
                keep.append({
                    "dataset": dtype, "model": model_name, "seed": seed,
                    "arm": arm, "family": fam,
                    "level": conds[ci].split("|")[1], "n": len(y),
                    "accuracy": round(accuracy_score(y, yp), 4),
                    "balanced_accuracy": round(balanced_accuracy_score(y, yp), 4),
                    "precision": round(precision_score(y, yp, zero_division=0), 4),
                    "sensitivity": round(recall_score(y, yp, zero_division=0), 4),
                    "specificity": round(recall_score(1 - y, 1 - yp, zero_division=0), 4),
                    "f1": round(f1_score(y, yp, zero_division=0), 4),
                    "auc": round(roc_auc_score(y, probs[ci]), 4),
                    "ap": round(average_precision_score(y, probs[ci]), 4),
                })
            fields = list(keep[0].keys())
            with open(csv_path, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=fields)
                wr.writeheader()
                wr.writerows(keep)
        print(f"  {stem}: {len(idx)} conditions recomputed")


if __name__ == "__main__":
    main()
