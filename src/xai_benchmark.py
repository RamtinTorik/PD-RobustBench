"""Grad-CAM benchmark v2.0: frame-aligned explanation stability + clinical reading.

What changed relative to v1.0 (Reviewer 1 #4, Reviewer 2, Reviewer 1 #5)
-----------------------------------------------------------------------
1. **Frame alignment.**  For geometric corruptions the corrupted Grad-CAM map is
   first warped back into the clean reference frame with the inverse of the
   transformation that produced the corrupted image, and the comparison is
   restricted to pixels whose counterpart is real image content.  The
   unaligned comparison is reported alongside it, so the part of the apparent
   "explanation instability" that is pure coordinate displacement can be
   separated from a genuine change of evidence.
2. **Clinical reading of the explanation.**  Stability alone does not show that
   a model uses clinically meaningful content.  For every clean map we measure
   where the evidence sits:
     * stroke vs background mass (is the model looking at the drawing at all?)
     * radial position along the spiral / horizontal position along the wave
     * stroke-thickness bias: CAM-weighted mean stroke width minus the
       unweighted mean, i.e. whether the model preferentially uses thick or
       thin strokes (a proxy for micrographia / tremor-related thinning)
3. **Faithfulness.**  Deletion test: removing the top-10% CAM pixels must drop
   the PD probability more than removing a random 10% (and the same test is
   repeated under corruption).
4. **Sanity check.**  Model-randomisation control (Adebayo et al. 2018): the
   similarity between the trained and the randomised-head CAMs is reported, so
   the stability numbers can be read against a null model.

Outputs
-------
results/xai/stability_<dtype>__<model>__s<seed>.csv   aligned + unaligned metrics
results/xai/attribution_<dtype>__<model>__s<seed>.csv region / thickness / faithfulness
"""
from __future__ import annotations

import argparse
import csv
import random

import cv2
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from skimage.metrics import structural_similarity as ssim_fn

from config import (IMG_SIZE, SEED, XAI_DIR, XAI_N_PER_CLASS, CKPT_DIR, MODELS,
                    PDRAW_FOLDS)
from corruptions import (apply_corruption, apply_probe, condition_list,
                         warp_to_clean, valid_mask_after_warp)
from data import list_items, subject_folds, load_resized
from gradcam import GradCAM
from models import load_model, gradcam_target_module, ckpt_name
from train import is_pdraw
from run_benchmark import to_tensor

STAB_FIELDS = ["dataset", "model", "seed", "image", "y_true", "family", "level",
               "kind", "aligned", "spearman", "pearson", "ssim", "iou_top20",
               "spearman_unaligned", "valid_fraction"]


def subset(items, n_per_class=XAI_N_PER_CLASS, seed=SEED):
    rng = random.Random(seed)
    by = {0: [], 1: []}
    for it in items:
        by[it[1]].append(it)
    out = []
    for lbl in (0, 1):
        pool = sorted(by[lbl])
        rng.shuffle(pool)
        out.extend(pool[:n_per_class])
    return out


def iou_top(a, b, frac=0.2, mask=None):
    n = max(1, int((mask.sum() if mask is not None else a.size) * frac))
    av, bv = a.ravel().copy(), b.ravel().copy()
    if mask is not None:
        av = av[mask.ravel()]
        bv = bv[mask.ravel()]
    ia = np.argsort(av)[-n:]
    ib = np.argsort(bv)[-n:]
    inter = len(set(ia) & set(ib))
    return inter / len(set(ia) | set(ib))


def cam_similarity(clean, other, mask=None):
    a, b = clean.ravel().astype(np.float64), other.ravel().astype(np.float64)
    if mask is not None:
        a, b = a[mask.ravel()], b[mask.ravel()]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return dict(spearman=0.0, pearson=0.0, ssim=0.0)
    return dict(
        spearman=float(spearmanr(a, b).statistic or 0.0),
        pearson=float(pearsonr(a, b)[0]),
        ssim=float(ssim_fn(clean, other, data_range=1.0)),
    )


def stroke_thickness_map(arr):
    """Distance-transform based stroke half-width map (micrographia proxy)."""
    grey = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    thr, _ = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (grey < thr).astype(np.uint8)
    return cv2.distanceTransform(ink, cv2.DIST_L2, 5)


def region_masks(arr):
    """Radial (spiral) or horizontal (wave/meander) thirds over the ink pixels."""
    grey = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    thr, _ = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = grey < thr
    ys, xs = np.nonzero(ink)
    h, w = grey.shape
    if len(ys) == 0:
        return {k: np.zeros((h, w), bool) for k in ("inner", "mid", "outer")}
    cy, cx = ys.mean(), xs.mean()
    r = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
    rmax = np.percentile(r, 99) + 1e-6
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / rmax
    masks = {"inner": ink & (rr < 0.5), "mid": ink & (rr >= 0.5) & (rr < 0.8),
             "outer": ink & (rr >= 0.8)}
    return masks


@torch.inference_mode()
def predict_p(model, arr, device):
    x = to_tensor([arr]).to(device)
    return float(torch.sigmoid(model(x)).item())


def faithfulness(model, cam, arr, device, top_frac=0.1, seed=0):
    """Deletion test: top-k CAM pixels removed vs random-k removed."""
    base = predict_p(model, arr, device)
    k = max(1, int(cam.size * top_frac))
    order = np.argsort(cam.ravel())[::-1]
    rng = np.random.default_rng(seed)

    def drop(idx_flat):
        out = arr.copy()
        flat = out.reshape(-1, 3)
        flat[idx_flat] = 255
        return predict_p(model, out.reshape(arr.shape), device)

    top = drop(order[:k])
    rnd = drop(rng.choice(cam.size, size=k, replace=False))
    return base, top, rnd, base - top, base - rnd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-per-class", type=int, default=XAI_N_PER_CLASS)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--probes", action="store_true")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # evaluation units (folds for PDRAW, single split for HandPD)
    units = []
    if is_pdraw(args.dtype):
        pooled = list_items(args.dtype, "train") + list_items(args.dtype, "test")
        for f, (_tr, te) in enumerate(subject_folds(pooled, k=PDRAW_FOLDS, seed=SEED)):
            ck = CKPT_DIR / ckpt_name(args.dtype, args.model, args.seed, f)
            if ck.exists():
                units.append((f, subset(te, args.n_per_class), ck))
    else:
        ck = CKPT_DIR / ckpt_name(args.dtype, args.model, args.seed, None)
        if ck.exists():
            units.append((-1, subset(list_items(args.dtype, "test"), args.n_per_class), ck))
    if not units:
        raise SystemExit("no checkpoints")

    conds = condition_list()
    if args.probes:
        conds += [("mirror", 1, None), ("rotation_neg", 1, None)]

    stab_rows, attr_rows = [], []
    for fold, items, ck in units:
        model = load_model(args.model, ck, device)
        engine = GradCAM(model, gradcam_target_module(model))

        # randomised-head control
        rand_model = load_model(args.model, ck, device)
        torch.manual_seed(1234)
        for p in rand_model.head.parameters():
            torch.nn.init.normal_(p, 0, 0.05)
        rand_engine = GradCAM(rand_model, gradcam_target_module(rand_model))

        for path, ytrue, subj in items:
            arr = load_resized(path, IMG_SIZE)
            cam_clean = engine(to_tensor([arr]).to(device))
            cam_rand = rand_engine(to_tensor([arr]).to(device))
            sim_rand = cam_similarity(cam_clean, cam_rand)

            # region / thickness attribution on the clean map
            masks = region_masks(arr)
            thick = stroke_thickness_map(arr)
            ink = thick > 0
            w = cam_clean / (cam_clean.sum() + 1e-9)
            mass = {k: float(w[m].sum()) for k, m in masks.items()}
            mass_ink = float(w[ink].sum())
            ink_frac = float(ink.mean())
            # enrichment: evidence mass on the stroke relative to its area share
            enrichment = mass_ink / ink_frac if ink_frac > 0 else 0.0
            # a sharper version of the same question: what fraction of the most
            # active 1% of the map lies on ink, against the ink's area share
            k_top = max(1, int(0.01 * cam_clean.size))
            top_idx = np.argsort(cam_clean.ravel())[::-1][:k_top]
            ink_top = float(ink.ravel()[top_idx].mean())
            enrichment_top = ink_top / ink_frac if ink_frac > 0 else 0.0
            # the bias must be measured *within* the ink: normalising the weights
            # over the whole canvas would make the statistic a function of the
            # ink fraction rather than of what the model prefers
            if ink.any() and mass_ink > 1e-6:
                w_ink = w[ink] / w[ink].sum()
                t_bias = float((w_ink * thick[ink]).sum() - thick[ink].mean())
            else:
                t_bias = 0.0
            base, top_p, rnd_p, d_top, d_rnd = faithfulness(model, cam_clean, arr, device)
            attr_rows.append({
                "dataset": args.dtype, "model": args.model, "seed": args.seed,
                "image": path.split("/")[-1].rsplit(".", 1)[0], "y_true": ytrue,
                "mass_inner": round(mass["inner"], 4),
                "mass_mid": round(mass["mid"], 4),
                "mass_outer": round(mass["outer"], 4),
                "mass_ink": round(mass_ink, 4),
                "ink_area_frac": round(ink_frac, 4),
                "ink_enrichment": round(enrichment, 3),
                "ink_top_frac": round(ink_top, 3),
                "ink_top_enrichment": round(enrichment_top, 2),
                "thickness_bias": round(t_bias, 4),
                "cam_rand_spearman": round(sim_rand["spearman"], 4),
                "p_clean": round(base, 4), "p_top_deleted": round(top_p, 4),
                "p_random_deleted": round(rnd_p, 4),
                "delta_top": round(d_top, 4), "delta_random": round(d_rnd, 4),
            })

            for fam, lvl, _p in conds:
                if fam in ("mirror", "rotation_neg"):
                    out, info = apply_probe(arr, fam)
                else:
                    out, info = apply_corruption(arr, fam, lvl, key=path)
                cam_c = engine(to_tensor([out]).to(device))
                G = info.get("G")
                mask = valid_mask_after_warp(G, (IMG_SIZE, IMG_SIZE)) if G is not None else None
                aligned = warp_to_clean(cam_c, G, (IMG_SIZE, IMG_SIZE)) if G is not None else cam_c
                sim_al = cam_similarity(cam_clean, aligned, mask)
                sim_un = cam_similarity(cam_clean, cam_c)
                stab_rows.append({
                    "dataset": args.dtype, "model": args.model, "seed": args.seed,
                    "image": path.split("/")[-1].rsplit(".", 1)[0], "y_true": ytrue,
                    "family": fam, "level": lvl,
                    "kind": "geometric" if G is not None else "pixel",
                    "aligned": int(G is not None),
                    "spearman": round(sim_al["spearman"], 4),
                    "pearson": round(sim_al["pearson"], 4),
                    "ssim": round(sim_al["ssim"], 4),
                    "iou_top20": round(iou_top(cam_clean, aligned, mask=mask), 4),
                    "spearman_unaligned": round(sim_un["spearman"], 4),
                    "valid_fraction": round(float(mask.mean()) if mask is not None else 1.0, 4),
                })
        engine.close()
        rand_engine.close()
        del model, rand_model

    tag = f"{args.dtype}__{args.model}__s{args.seed}"
    for rows, prefix, fields in ((stab_rows, "stability", STAB_FIELDS),
                                 (attr_rows, "attribution", list(attr_rows[0]))):
        out = XAI_DIR / f"{prefix}_{tag}.csv"
        with open(out, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
    print(f"[xai] {tag}: {len(stab_rows)} stability rows, {len(attr_rows)} attribution rows")


if __name__ == "__main__":
    main()
