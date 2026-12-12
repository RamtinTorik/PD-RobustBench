"""Statistical analysis of the v2.0 benchmark -> every table in the manuscript.

All quantities are computed from the stored per-image probabilities
(results/predictions/*.npz), so nothing has to be re-run to change a statistic.

Inference
---------
Confidence intervals come from a **subject-level cluster bootstrap**
(2000 resamples of subjects, not images): drawings of one participant are not
independent, and resampling images would understate the uncertainty.  Pairwise
model comparisons use the same resampled subjects for both models (paired
bootstrap) with Holm correction.

Outputs (results/tables/):
  table1_datasets.csv        dataset and split characteristics (+ leakage audit)
  table3_clean.csv           clean performance with 95% CI
  table4_seeds.csv           seed variability
  table5_families.csv        per-family degradation, absolute and relative
  table6_scores.csv          predictive robustness, explanation stability, ranks
  table7_xai.csv             Grad-CAM stability, aligned vs unaligned
  table8_attribution.csv     region / thickness / faithfulness summary
  table9_augmentation.csv    augmentation control arm
  table10_probes.csv         mirror and rotation-direction probes
  table11_paired.csv         pairwise paired-bootstrap tests
  table12_dirichlet.csv      rank stability under Dirichlet weights
  digest.txt                 plain-text digest used when writing the manuscript
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import (RESULTS_DIR, TABLES_DIR, PRED_DIR, XAI_DIR, BENCH_DIR,
                    MODELS, DATASETS, DATASET_LABEL, MODEL_LABEL, N_BOOT,
                    PRS_WEIGHTS, CORE_FAMILIES, CORRUPTIONS)
from metrics import holm
from prs import (predictive_score, composite_score, rank_stability, kendall_tau,
                 relative_drop)

TAB = TABLES_DIR
DIGEST = []


def say(*parts):
    line = " ".join(str(p) for p in parts)
    print(line)
    DIGEST.append(line)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_npz(dtype, model, seed, arm="base"):
    p = PRED_DIR / f"{dtype}__{model}__s{seed}__{arm}.npz"
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=True)
    probs = d["probs"]
    fold = d["fold"]
    fold_ids = list(d["fold_ids"])
    fold_thr = list(d["fold_thr"])
    thr_img = np.zeros(probs.shape[1], dtype=np.float32)
    for fid, thr in zip(fold_ids, fold_thr):
        thr_img[fold == fid] = thr
    conds = [tuple(str(c).split("|")) for c in d["conditions"]]
    conds = [(c[0], int(c[1])) for c in conds]
    paths = d["paths"].astype(str) if "paths" in d else None
    return {"y": d["y"].astype(int), "subj": d["subj"].astype(str),
            "fold": fold, "probs": probs, "conds": conds, "thr": thr_img,
            "paths": paths,
            "y_pred": (probs >= thr_img[None, :]).astype(int)}


def bench_frames(arm="base"):
    files = sorted(glob.glob(str(BENCH_DIR / f"*__{arm}.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()


# --------------------------------------------------------------------------
# cluster bootstrap machinery
# --------------------------------------------------------------------------
def subject_counts(y, y_pred, subj):
    """Per-subject (tp, fp, n_pos, n_neg) for one condition."""
    uniq = np.unique(subj)
    idx = {s: i for i, s in enumerate(uniq)}
    tp = np.zeros(len(uniq)); fp = np.zeros(len(uniq))
    pos = np.zeros(len(uniq)); neg = np.zeros(len(uniq))
    for i in range(len(y)):
        j = idx[subj[i]]
        if y[i] == 1:
            pos[j] += 1
            tp[j] += y_pred[i] == 1
        else:
            neg[j] += 1
            fp[j] += y_pred[i] == 1
    return uniq, tp, fp, pos, neg


def boot_bacc_matrix(y, y_preds, subj, n_boot=N_BOOT, seed=42):
    """(n_cond, n_boot) balanced accuracy under subject resampling."""
    uniq, tp, fp, pos, neg = subject_counts(y, y_preds[0], subj)
    TP = np.zeros((len(y_preds), len(uniq)))
    FP = np.zeros_like(TP)
    for c, yp in enumerate(y_preds):
        _, t, f, _, _ = subject_counts(y, yp, subj)
        TP[c], FP[c] = t, f
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(uniq), np.ones(len(uniq)) / len(uniq),
                        size=n_boot).T          # (n_subj, n_boot)
    TPb = TP @ W
    FPb = FP @ W
    POSb = pos @ W
    NEGb = neg @ W
    with np.errstate(divide="ignore", invalid="ignore"):
        b = 0.5 * (TPb / np.maximum(POSb, 1) + (NEGb - FPb) / np.maximum(NEGb, 1))
    return b


def ci(vals, lo=2.5, hi=97.5):
    v = np.asarray(vals, float)
    return float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def table_datasets():
    from data import audit_splits, dataset_summary
    rows = audit_splits()
    pd.DataFrame(rows).to_csv(TAB / "table1_datasets.csv", index=False)
    say("\n== Table 1. Dataset and split characteristics")
    for r in rows:
        say(f"  {DATASET_LABEL[r['dataset']]:16s} train {r['n_train_images']:4d} "
            f"({r['n_train_groups']} groups) | test {r['n_test_images']:4d} "
            f"({r['n_test_groups']} groups) | shared groups "
            f"{r['n_shared_groups']} ({100 * r['shared_fraction_of_test']:.0f}% of test)")
    say(dataset_summary())


def table_clean():
    rows = []
    for dtype in DATASETS:
        for model in MODELS:
            d = load_npz(dtype, model, 42)
            if d is None:
                continue
            ci_idx = d["conds"].index(("clean", 0))
            y, yp, pr = d["y"], d["y_pred"][ci_idx], d["probs"][ci_idx]
            bmat = boot_bacc_matrix(y, [yp], d["subj"])
            # point estimate is the plug-in balanced accuracy; the bootstrap is
            # used only for the interval, because the bootstrap mean of a ratio
            # of ratios is slightly biased and would disagree with the value
            # reported in the score table for the same predictions
            from sklearn.metrics import balanced_accuracy_score
            point = float(balanced_accuracy_score(y, yp))
            lo, hi = ci(bmat)
            from sklearn.metrics import roc_auc_score
            auc = float(roc_auc_score(y, pr))
            rows.append({"dataset": dtype, "model": model,
                         "balanced_accuracy": round(point, 3),
                         "bacc_lo": round(lo, 3), "bacc_hi": round(hi, 3),
                         "auc": round(auc, 3), "n": len(y),
                         "n_subjects": len(np.unique(d["subj"]))})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "table3_clean.csv", index=False)
    say("\n== Table 3. Clean performance (subject-level cluster bootstrap CI)")
    for _, r in df.iterrows():
        say(f"  {DATASET_LABEL[r.dataset]:16s} {MODEL_LABEL[r.model]:18s} "
            f"BalAcc {r.balanced_accuracy:.3f} [{r.bacc_lo:.3f}, {r.bacc_hi:.3f}] "
            f"AUC {r.auc:.3f} (n={r.n}, {r.n_subjects} subjects)")
    return df


def table_families():
    """Per-family absolute retention and relative degradation (canonical seed)."""
    rows = []
    for dtype in DATASETS:
        for model in MODELS:
            d = load_npz(dtype, model, 42)
            if d is None:
                continue
            clean = d["conds"].index(("clean", 0))
            clean_bacc = d["y_pred"][clean]
            bmat = boot_bacc_matrix(d["y"], d["y_pred"], d["subj"])
            per_cond = bmat.mean(axis=1)
            # threshold-free companion to the fixed-threshold balanced accuracy:
            # ROC-AUC uses the probabilities directly, so it cannot be moved by
            # the probability shift that corruption induces (Reviewer 1, #6)
            from sklearn.metrics import roc_auc_score
            auc_clean = float(roc_auc_score(d["y"], d["probs"][clean]))
            for fam, spec in CORRUPTIONS.items():
                idx = [i for i, (f, _l) in enumerate(d["conds"]) if f == fam]
                if not idx:
                    continue
                abs_bacc = float(np.mean(per_cond[idx]))
                auc_fam = float(np.mean([roc_auc_score(d["y"], d["probs"][i])
                                         for i in idx]))
                from sklearn.metrics import balanced_accuracy_score
                base = balanced_accuracy_score(d["y"], clean_bacc)
                rel = float(np.mean([relative_drop(base, per_cond[i]) for i in idx]))
                # absolute mean balanced accuracy under the family, and the ratio
                # to this model's own clean accuracy. The ratio is the quantity
                # that makes corruptions comparable across models of different
                # strength; the absolute value is kept because it is what a
                # reader compares with the clean column of Table 3.
                ratio = abs_bacc / base if base > 1e-6 else float("nan")
                rows.append({"dataset": dtype, "model": model, "family": fam,
                             "kind": spec["kind"],
                             "content_altering": spec["content_altering"],
                             "bacc_clean": round(base, 4),
                             "bacc_family": round(abs_bacc, 4),
                             "retention": round(ratio, 4),
                             "auc_clean": round(auc_clean, 4),
                             "auc_family": round(auc_fam, 4),
                             "auc_retention": round(auc_fam / auc_clean, 4),
                             "bacc_retained": round(abs_bacc, 4),
                             "rel_degradation": round(rel, 4)})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "table5_families.csv", index=False)
    say("\n== Table 5. Absolute balanced accuracy retained, per family (seed 42)")
    piv = df.pivot_table(index="family", columns="dataset", values="bacc_retained")
    say(piv.round(3).to_string())
    return df


def load_xai(dtype, model, seed=42):
    p = XAI_DIR / f"stability_{dtype}__{model}__s{seed}.csv"
    return pd.read_csv(p) if p.exists() else None


def table_xai():
    rows = []
    for dtype in DATASETS:
        for model in MODELS:
            x = load_xai(dtype, model)
            if x is None:
                continue
            g = x.groupby(["family", "kind"]).agg(
                spearman=("spearman", "mean"),
                spearman_unaligned=("spearman_unaligned", "mean"),
                ssim=("ssim", "mean"),
                iou=("iou_top20", "mean")).reset_index()
            for _, r in g.iterrows():
                rows.append({"dataset": dtype, "model": model, "family": r.family,
                             "kind": r.kind,
                             "spearman_aligned": round(r.spearman, 3),
                             "spearman_unaligned": round(r.spearman_unaligned, 3),
                             "ssim": round(r.ssim, 3), "iou_top20": round(r.iou, 3)})
    df = pd.DataFrame(rows)
    if df.empty:
        say("\n== Table 7. XAI: not available yet")
        return df
    df.to_csv(TAB / "table7_xai.csv", index=False)
    say("\n== Table 7. Grad-CAM stability, aligned vs unaligned (mean Spearman)")
    piv = df.groupby(["family", "kind"])[["spearman_aligned", "spearman_unaligned"]].mean()
    say(piv.round(3).to_string())
    geo = df[df.kind == "geometric"]
    if len(geo):
        say(f"  geometric families: aligned {geo.spearman_aligned.mean():.3f} vs "
            f"unaligned {geo.spearman_unaligned.mean():.3f}")
    return df


def table_scores():
    xai = table_xai_cache
    rows = []
    for dtype in DATASETS:
        for model in MODELS:
            d = load_npz(dtype, model, 42)
            if d is None:
                continue
            corrupted = [i for i, (f, _l) in enumerate(d["conds"])
                         if f in CORRUPTIONS]
            clean_idx = d["conds"].index(("clean", 0))
            bmat = boot_bacc_matrix(d["y"], d["y_pred"], d["subj"])
            prs_p = float(100 * bmat[corrupted].mean())
            lo, hi = ci(bmat[corrupted].mean(axis=0))
            lo, hi = 100 * lo, 100 * hi

            x = load_xai(dtype, model)
            es = np.nan
            es_by_cond = np.full(len(corrupted), np.nan)
            if x is not None:
                m = x.groupby(["family", "level"]).spearman.mean()
                es_by_cond = np.array([m.get((d["conds"][i][0], d["conds"][i][1]), np.nan)
                                       for i in corrupted])
                es = float(np.nanmean(es_by_cond))

            from sklearn.metrics import f1_score, balanced_accuracy_score
            from sklearn.metrics import roc_auc_score
            f1s = np.array([f1_score(d["y"], d["y_pred"][i], zero_division=0)
                            for i in corrupted])
            baccs = np.array([balanced_accuracy_score(d["y"], d["y_pred"][i])
                              for i in corrupted])
            # threshold-free: the same conclusions must hold when the operating
            # point is not fixed, because corruption shifts the score
            # distribution and a fixed validation threshold may no longer be
            # optimal
            auc_clean = float(roc_auc_score(d["y"], d["probs"][clean_idx]))
            auc_corr = float(np.mean([roc_auc_score(d["y"], d["probs"][i])
                                      for i in corrupted]))
            comp = composite_score(baccs, f1s, es_by_cond)
            clean_bacc = float(balanced_accuracy_score(d["y"], d["y_pred"][clean_idx]))
            rows.append({"dataset": dtype, "model": model,
                         "clean_bacc": round(clean_bacc, 3),
                         "auc_clean": round(auc_clean, 3),
                         "auc_corrupted": round(auc_corr, 3),
                         "auc_retention": round(auc_corr / auc_clean, 3),
                         "PRS_P": round(prs_p, 1), "PRS_P_lo": round(lo, 1),
                         "PRS_P_hi": round(hi, 1),
                         "expl_stability": None if np.isnan(es) else round(es, 3),
                         "PRS_C": None if np.isnan(es) else round(comp, 1)})
    df = pd.DataFrame(rows)
    df["rank_PRSP"] = df.groupby("dataset").PRS_P.rank(ascending=False, method="min")
    df.to_csv(TAB / "table6_scores.csv", index=False)
    say("\n== Table 6. Predictive robustness (PRS-P), explanation stability, composite")
    say(df.round(2).to_string(index=False))
    return df


def table_seeds():
    rows = []
    for dtype in DATASETS:
        if dtype.startswith("pdraw"):
            continue
        for model in MODELS:
            runs = {seed: load_npz(dtype, model, seed) for seed in (42, 43, 44)}
            runs = {s: d for s, d in runs.items() if d is not None}
            if len(runs) < 2:
                continue
            # the seeds must be scored on exactly the same conditions, otherwise
            # the spread measures the size of the corruption suite, not the seed
            shared = set.intersection(*[set(d["conds"]) for d in runs.values()])
            shared = [c for c in next(iter(runs.values()))["conds"]
                      if c in shared and c[0] in CORRUPTIONS]
            vals = []
            for seed, d in runs.items():
                bmat = boot_bacc_matrix(d["y"], d["y_pred"], d["subj"])
                idx = [d["conds"].index(c) for c in shared]
                vals.append({"seed": seed,
                             "PRS_P": float(100 * bmat[idx].mean()),
                             "clean": float(bmat[d["conds"].index(("clean", 0))].mean())})
            v = pd.DataFrame(vals)
            rows.append({"dataset": dtype, "model": model,
                         "PRS_P_mean": round(v.PRS_P.mean(), 1),
                         "PRS_P_sd": round(v.PRS_P.std(ddof=1), 1),
                         "clean_mean": round(v.clean.mean(), 3),
                         "clean_sd": round(v.clean.std(ddof=1), 3),
                         "n_seeds": len(v),
                         "n_conditions": len(shared)})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "table4_seeds.csv", index=False)
    say("\n== Table 4. Seed variability (HandPD, 3 seeds)")
    say(df.round(2).to_string(index=False))
    return df


def table_paired():
    rows = []
    for dtype in DATASETS:
        data = {m: load_npz(dtype, m, 42) for m in MODELS}
        data = {m: d for m, d in data.items() if d is not None}
        if len(data) < 2:
            continue
        models = sorted(data)
        base = data[models[0]]
        corrupted = [i for i, (f, _l) in enumerate(base["conds"]) if f in CORRUPTIONS]
        for i, m1 in enumerate(models):
            for m2 in models[i + 1:]:
                d1, d2 = data[m1], data[m2]
                b1 = boot_bacc_matrix(d1["y"], d1["y_pred"], d1["subj"], n_boot=1000)
                b2 = boot_bacc_matrix(d2["y"], d2["y_pred"], d2["subj"], n_boot=1000)
                delta = float(b1[corrupted].mean() - b2[corrupted].mean())
                diff = (b1[corrupted].mean(axis=0) - b2[corrupted].mean(axis=0))
                lo, hi = ci(diff)
                p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
                rows.append({"dataset": dtype, "model_a": m1, "model_b": m2,
                             "delta_PRSP": round(100 * delta, 1),
                             "lo": round(100 * lo, 1), "hi": round(100 * hi, 1),
                             "p_raw": round(float(min(1, p)), 3)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for ds, g in df.groupby("dataset"):
        df.loc[g.index, "p_holm"] = np.round(holm(g.p_raw.values), 3)
    df.to_csv(TAB / "table11_paired.csv", index=False)
    say("\n== Table 11. Paired subject-bootstrap comparisons of PRS-P (Holm-corrected)")
    sig = df[df.p_holm < 0.05]
    say(f"  {len(df)} pairs, {len(sig)} significant at 0.05 after Holm")
    say(df.sort_values(["dataset", "p_raw"]).head(12).to_string(index=False))
    return df


def table_dirichlet():
    rows = []
    for dtype in DATASETS:
        names, bacc, f1, es = [], [], [], []
        for model in MODELS:
            d = load_npz(dtype, model, 42)
            x = load_xai(dtype, model)
            if d is None or x is None:
                continue
            corrupted = [i for i, (f, _l) in enumerate(d["conds"]) if f in CORRUPTIONS]
            from sklearn.metrics import f1_score, balanced_accuracy_score
            bacc.append([balanced_accuracy_score(d["y"], d["y_pred"][i]) for i in corrupted])
            f1.append([f1_score(d["y"], d["y_pred"][i], zero_division=0) for i in corrupted])
            m = x.groupby(["family", "level"]).spearman.mean()
            es.append([m.get((d["conds"][i][0], d["conds"][i][1]), 0.0) for i in corrupted])
            names.append(model)
        if len(names) < 3:
            continue
        res = rank_stability(np.array(bacc), np.array(f1), np.array(es))
        ref = np.array([composite_score(bacc[i], f1[i], es[i]) for i in range(len(names))])
        order = np.argsort(-ref)
        for i, m in enumerate(names):
            # rank_stability() returns 0-based ranks; the reference rank is
            # 1-based, so shift the sampled ranks to match it
            rows.append({"dataset": dtype, "model": m,
                         "PRS_C_ref": round(ref[i], 1),
                         "rank_ref": int(list(order).index(i) + 1),
                         "prob_top1": round(float(res["prob_top1"][i]), 3),
                         "mean_rank": round(float(res["mean_rank"][i]) + 1, 2),
                         "rank_p05": int(res["rank_p05"][i]) + 1,
                         "rank_p95": int(res["rank_p95"][i]) + 1,
                         "tau_mean": round(float(res["tau_mean"]), 3),
                         "tau_p05": round(float(res["tau_p05"]), 3),
                         "tau_p95": round(float(res["tau_p95"]), 3)})
        say(f"  {DATASET_LABEL[dtype]:16s} Kendall tau over 2000 Dirichlet weights: "
            f"{res['tau_mean']:.2f} [{res['tau_p05']:.2f}, {res['tau_p95']:.2f}]")
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "table12_dirichlet.csv", index=False)
    say("\n== Table 12. Rank stability under Dirichlet-sampled weights")
    say(df.round(2).to_string(index=False))
    return df


def table_attribution():
    rows = []
    for dtype in DATASETS:
        for model in MODELS:
            p = XAI_DIR / f"attribution_{dtype}__{model}__s42.csv"
            if not p.exists():
                continue
            a = pd.read_csv(p)
            rows.append({"dataset": dtype, "model": model,
                         "mass_inner": round(a.mass_inner.mean(), 3),
                         "mass_mid": round(a.mass_mid.mean(), 3),
                         "mass_outer": round(a.mass_outer.mean(), 3),
                         "mass_ink": round(a.mass_ink.mean(), 3),
                         "ink_area_frac": round(a.ink_area_frac.mean(), 3),
                         "ink_enrichment": round(a.ink_enrichment.mean(), 2),
                         "ink_top_frac": round(a.ink_top_frac.mean(), 3),
                         "ink_top_enrichment": round(a.ink_top_enrichment.mean(), 2),
                         "thickness_bias": round(a.thickness_bias.mean(), 3),
                         "cam_rand_spearman": round(a.cam_rand_spearman.mean(), 3),
                         "delta_top": round(a.delta_top.mean(), 3),
                         "delta_random": round(a.delta_random.mean(), 3),
                         "faithfulness_gap": round((a.delta_top - a.delta_random).mean(), 3)})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "table8_attribution.csv", index=False)
    say("\n== Table 8. Where the evidence sits (clean Grad-CAM)")
    say(df.round(3).to_string(index=False))
    return df


def table_arms():
    rows = []
    for dtype in ("pdraw_spiral", "handpd_spiral"):
        for model in MODELS:
            base = load_npz(dtype, model, 42)
            aug = load_npz(dtype, model, 42, arm="aug")
            if base is None or aug is None:
                continue
            # PDRAW: the augmentation arm is trained on fold 0 only, so the
            # comparison must use the same images for both arms.
            keep = np.isin(base["paths"], aug["paths"])
            if keep.sum() == 0:
                continue
            for fam in ("rotation", "shear", "perspective", "jpeg", "gaussian_blur"):
                for tag, d, mask in (("base", base, keep), ("aug", aug, None)):
                    idx = [i for i, (f, _l) in enumerate(d["conds"]) if f == fam]
                    if not idx:
                        continue
                    from sklearn.metrics import balanced_accuracy_score
                    if mask is not None:
                        y, yp = d["y"][mask], d["y_pred"][idx][:, mask]
                    else:
                        y, yp = d["y"], d["y_pred"][idx]
                    rows.append({"dataset": dtype, "model": model, "arm": tag,
                                 "family": fam, "n": int(len(y)),
                                 "bacc": round(float(np.mean(
                                     [balanced_accuracy_score(y, yp[k])
                                      for k in range(len(idx))])), 4)})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "table9_augmentation.csv", index=False)
    if not df.empty:
        say("\n== Table 9. Augmentation control (mean balanced accuracy)")
        say(df.pivot_table(index=["dataset", "family"], columns="arm",
                           values="bacc").round(3).to_string())
    return df


def table_probes():
    rows = []
    for dtype in DATASETS:
        for model in MODELS:
            d = load_npz(dtype, model, 42)
            if d is None:
                continue
            from sklearn.metrics import balanced_accuracy_score
            clean = balanced_accuracy_score(d["y"], d["y_pred"][d["conds"].index(("clean", 0))])
            for probe in ("mirror", "rotation_neg"):
                idx = [i for i, (f, _l) in enumerate(d["conds"]) if f == probe]
                if not idx:
                    continue
                v = balanced_accuracy_score(d["y"], d["y_pred"][idx[0]])
                rows.append({"dataset": dtype, "model": model, "probe": probe,
                             "clean_bacc": round(clean, 3), "probe_bacc": round(v, 3),
                             "delta": round(v - clean, 3)})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "table10_probes.csv", index=False)
    if not df.empty:
        say("\n== Table 10. Invariance probes")
        say(df.groupby(["probe"]).delta.agg(["mean", "min", "max"]).round(3).to_string())
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-clean", action="store_true")
    args = ap.parse_args()

    global table_xai_cache
    table_datasets()
    table_clean()
    table_families()
    table_xai_cache = table_xai()
    table_scores()
    table_seeds()
    table_paired()
    table_dirichlet()
    table_attribution()
    table_arms()
    table_probes()

    (TAB / "digest.txt").write_text("\n".join(DIGEST), encoding="utf-8")
    print(f"\n[analyze] digest -> {TAB / 'digest.txt'}")


table_xai_cache = pd.DataFrame()

if __name__ == "__main__":
    main()
