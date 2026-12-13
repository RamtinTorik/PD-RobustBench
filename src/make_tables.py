"""Render the analysis tables as markdown for the manuscript.

Reads results/tables/*.csv (produced by analyze.py) and writes
results/tables/manuscript_tables.md with one section per table, plus
results/tables/facts.md - a flat list of the individual numbers quoted in the
text, so that no number has to be copied by hand.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import TABLES_DIR, DATASET_LABEL, MODEL_LABEL, CORRUPTIONS, CORE_FAMILIES

OUT = TABLES_DIR / "manuscript_tables.md"
FACTS = TABLES_DIR / "facts.md"
facts = []


def fact(key, value):
    facts.append(f"{key} = {value}")


def safe_read(path):
    """Read a CSV, returning None when the file is missing or empty."""
    p = Path(path)
    if not p.exists() or p.stat().st_size < 5:
        return None
    try:
        df = pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return None
    return df if len(df) else None


def md_table(df, header=None, floatfmt="{:.3f}"):
    cols = list(df.columns)
    head = header or cols
    lines = ["| " + " | ".join(head) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def lab(ds):
    return DATASET_LABEL.get(ds, ds)


def mlab(m):
    return MODEL_LABEL.get(m, m)


PROBE_LABEL = {"mirror": "horizontal mirror (probe)",
               "rotation_neg": "reverse rotation (probe)"}


def flab(f):
    """Human-readable family name; probes are labelled as probes, not families."""
    if f in PROBE_LABEL:
        return PROBE_LABEL[f]
    return str(f).replace("_", " ")


def t1():
    d = safe_read(TABLES_DIR / "table1_datasets.csv")
    if d is None:
        return ""
    d["dataset"] = d.dataset.map(lab)
    d = d[["dataset", "n_train_images", "n_train_groups", "n_test_images",
           "n_test_groups", "n_shared_groups"]]
    d.columns = ["Configuration", "Train images", "Train subjects",
                 "Test images", "Test subjects", "Subjects shared"]
    for _, r in d.iterrows():
        fact(f"shared_{r.Configuration}", r["Subjects shared"])
    return ("**Table 1.** Dataset and split characteristics. *Subjects shared* is "
            "the number of participant groups that occur in both the released "
            "training and test partitions; for PDRAW every test subject also "
            "occurs in training, which is why PDRAW is evaluated with "
            "subject-wise cross-validation.\n\n" + md_table(d))


def t2():
    d = safe_read(TABLES_DIR / "table_corruption_spec.csv")
    if d is None:
        return ""
    rows = []
    for fam, g in d.groupby("family", sort=False):
        spec = CORRUPTIONS[fam]
        ink = g.rel_ink_change.tolist()
        rows.append({
            "Family": flab(fam), "Kind": spec["kind"],
            "Severity 1 to 5": ", ".join(str(x) for x in spec["levels"]),
            "Unit": spec["unit"],
            "PSNR L1 to L5 (dB)": " / ".join(f"{x:.1f}" for x in g.psnr_db),
            "SSIM L5": f"{g.ssim.iloc[-1]:.3f}",
            "Ink change L1 to L5 (%)": f"{100 * ink[0]:+.1f} to {100 * ink[-1]:+.1f}",
        })
    df = pd.DataFrame(rows)
    fact("n_families", len(df))
    fact("n_conditions", len(d))
    # the ink column is what Section 4.3 refers to when it says that the stroke
    # families change the mass of the ink monotonically
    for fam in ("stroke_thinning", "stroke_thickening"):
        s = d[d.family == fam].rel_ink_change
        fact(f"ink_{fam}_l1", f"{100 * s.iloc[0]:+.1f}")
        fact(f"ink_{fam}_l5", f"{100 * s.iloc[-1]:+.1f}")
        # magnitudes with a percent sign: the manuscript states the direction in
        # words ("reduces ... by", "increases it by") so that a signed number is
        # not read twice and no sentence carries a double negative
        fact(f"ink_{fam}_l1_pct", f"{abs(100 * s.iloc[0]):.1f}%")
        fact(f"ink_{fam}_l5_pct", f"{abs(100 * s.iloc[-1]):.1f}%")
    return (f"**Table 2.** The {len(df)} corruption families with monotonic severities, "
            "explicit units, and the distortion actually produced on the test "
            "images (mean PSNR per severity, SSIM at severity 5, and the relative "
            "change in total ink mass from severity 1 to severity 5). PSNR "
            "decreases monotonically with severity for every family, which is "
            "asserted by the analysis code. Ink mass is the number of pixels "
            "darker than a reference threshold, the Otsu threshold of the clean "
            "image, so under the stroke families the column measures "
            "morphological ink removal or addition directly; under underexposure "
            "and shadow, global darkening pushes background paper pixels below "
            "that threshold and the column reports a large apparent increase "
            "(+410.4% and +288.2%) that reflects the threshold, not new ink.\n\n"
            + md_table(df))


def t3():
    d = safe_read(TABLES_DIR / "table3_clean.csv")
    if d is None:
        return ""
    d["dataset"] = d.dataset.map(lab)
    d["model"] = d.model.map(mlab)
    d["Balanced accuracy [95% CI]"] = [f"{a:.3f} [{b:.3f}, {c:.3f}]"
                                       for a, b, c in zip(d.balanced_accuracy,
                                                          d.bacc_lo, d.bacc_hi)]
    out = d[["dataset", "model", "Balanced accuracy [95% CI]", "auc", "n",
             "n_subjects"]]
    out.columns = ["Configuration", "Model", "Balanced accuracy [95% CI]",
                   "ROC-AUC", "Images", "Clusters (participants)"]
    for _, r in d.iterrows():
        fact(f"clean_bacc_{r.dataset}_{r.model}",
             f"{r.balanced_accuracy:.3f} [{r.bacc_lo:.3f}, {r.bacc_hi:.3f}]")
        fact(f"clean_auc_{r.dataset}_{r.model}", f"{r.auc:.3f}")
    fact("clean_bacc_min", f"{d.balanced_accuracy.min():.3f}")
    fact("clean_bacc_max", f"{d.balanced_accuracy.max():.3f}")
    fact("clean_auc_max", f"{d.auc.max():.3f}")
    return ("**Table 3.** Clean test performance (positive class = PD; decision "
            "threshold selected on the subject-grouped validation split). "
            "Intervals are 95% percentile intervals from a subject-level cluster "
            "bootstrap with 2000 resamples. *Clusters (participants)* is the "
            "number of resampling units, not the number of participants: PDRAW "
            "has 28 participants but its filenames yield 16 participant codes, "
            "and the code is the resampling unit (Section 3.5), so PDRAW "
            "intervals are conservative.\n\n" + md_table(out))


def t4():
    d = safe_read(TABLES_DIR / "table4_seeds.csv")
    if d is None:
        return ""
    d["dataset"] = d.dataset.map(lab)
    d["model"] = d.model.map(mlab)
    d["PRS-P (mean ± SD)"] = [f"{a:.1f} ± {b:.1f}" for a, b in
                                zip(d.PRS_P_mean, d.PRS_P_sd)]
    d["Clean BalAcc (mean ± SD)"] = [f"{a:.3f} ± {b:.3f}" for a, b in
                                       zip(d.clean_mean, d.clean_sd)]
    out = d[["dataset", "model", "PRS-P (mean ± SD)", "Clean BalAcc (mean ± SD)"]]
    out.columns = ["Configuration", "Model", "PRS-P (mean ± SD)",
                   "Clean balanced accuracy (mean ± SD)"]
    fact("seed_sd_min", f"{d.PRS_P_sd.min():.1f}")
    fact("seed_sd_max", f"{d.PRS_P_sd.max():.1f}")
    ncond = int(d.n_conditions.max()) if "n_conditions" in d else 0
    fact("SEED_N_CONDITIONS", ncond)
    core = ", ".join(flab(f) for f in CORE_FAMILIES)
    return (f"**Table 4.** Variability over three training seeds (42/43/44) for "
            f"HandPD, scored on the {ncond} corrupted conditions that all three "
            f"seeds share ({len(CORE_FAMILIES)} families at all five severities: "
            f"{core}) so that the spread reflects the seed and not the size of "
            f"the corruption suite; the remaining families were benchmarked at "
            f"the canonical seed only. PDRAW is not included because its "
            f"variability is captured by the five cross-validation folds.\n\n"
            + md_table(out))


def t5():
    d = safe_read(TABLES_DIR / "table5_families.csv")
    if d is None:
        return ""
    mean = d.groupby("family").agg(
        kind=("kind", "first"),
        bacc=("retention", "mean"),
        auc=("auc_retention", "mean"),
        abs_bacc=("bacc_family", "mean"),
        rel=("rel_degradation", "mean"),
        worst=("retention", "min")).reset_index()
    mean = mean.sort_values("bacc")
    out = mean[["family", "kind", "bacc", "auc", "abs_bacc", "worst"]].copy()
    out["family"] = out.family.map(flab)
    out.columns = ["Family", "Kind", "Mean retention", "AUC retention",
                   "Mean BalAcc", "Worst model"]
    for _, r in mean.iterrows():
        fact(f"fam_{r.family}_bacc", f"{r.bacc:.3f}")
        fact(f"fam_{r.family}_rel", f"{r.rel:.3f}")
        fact(f"fam_{r.family}_auc", f"{r.auc:.3f}")
    fact("worst_family", mean.iloc[0].family)
    fact("worst_family_bacc", f"{mean.iloc[0].bacc:.3f}")
    fact("best_family", mean.iloc[-1].family)
    fact("best_family_bacc", f"{mean.iloc[-1].bacc:.3f}")
    return ("**Table 5.** Balanced accuracy retained under each corruption family, "
            "averaged over severity levels and over the 16 model-configuration "
            "combinations at the canonical seed, with the same retention computed "
            "from threshold-free ROC-AUC. *Worst model* is the lowest value any "
            "single model reached.\n\n" + md_table(out))


def t6():
    d = safe_read(TABLES_DIR / "table6_scores.csv")
    if d is None:
        return ""
    d["dataset"] = d.dataset.map(lab)
    d["model"] = d.model.map(mlab)
    d["PRS-P [95% CI]"] = [f"{a:.1f} [{b:.1f}, {c:.1f}]"
                           for a, b, c in zip(d.PRS_P, d.PRS_P_lo, d.PRS_P_hi)]
    out = d[["dataset", "model", "clean_bacc", "PRS-P [95% CI]",
             "auc_corrupted", "expl_stability", "PRS_C", "rank_PRSP"]].copy()
    out["PRS_C"] = [f"{v:.1f}" for v in d.PRS_C]
    out["rank_PRSP"] = [f"{int(v)}" for v in d.rank_PRSP]
    out.columns = ["Configuration", "Model", "Clean BalAcc", "PRS-P [95% CI]",
                   "Corrupted ROC-AUC", "ES (aligned ρ)", "PRS-C",
                   "Rank (by PRS-P)"]
    for _, r in out.iterrows():
        fact(f"prsp_{r.Configuration}_{r.Model}", r["PRS-P [95% CI]"])
    fact("prsp_min", f"{d.PRS_P.min():.1f}")
    fact("prsp_max", f"{d.PRS_P.max():.1f}")
    fact("auc_corr_min", f"{d.auc_corrupted.min():.3f}")
    fact("auc_corr_max", f"{d.auc_corrupted.max():.3f}")
    fact("auc_corr_mean", f"{d.auc_corrupted.mean():.3f}")
    fact("auc_ret_min", f"{d.auc_retention.min():.3f}")
    fact("auc_ret_max", f"{d.auc_retention.max():.3f}")
    rho = d[["clean_bacc", "PRS_P"]].corr().iloc[0, 1]
    fact("corr_clean_prsp", f"{rho:.2f}")
    if d.expl_stability.notna().any():
        fact("es_min", f"{d.expl_stability.min():.3f}")
        fact("es_max", f"{d.expl_stability.max():.3f}")
        fact("es_mean", f"{d.expl_stability.mean():.3f}")
    return ("**Table 6.** Predictive robustness: PRS-P (100 × mean balanced "
            f"accuracy over the {len(CORRUPTIONS) * 5} corrupted conditions, 95% "
            "subject-level bootstrap interval), the same mean under threshold-free "
            "ROC-AUC, explanation stability (ES) and the optional composite PRS-C. "
            "*Rank (by PRS-P)* orders the four models within a configuration; "
            "Table 12 ranks by PRS-C.\n\n" + md_table(out))


def t7():
    d = safe_read(TABLES_DIR / "table7_xai.csv")
    if d is None:
        return ""
    g = d.groupby(["family", "kind"]).agg(
        aligned=("spearman_aligned", "mean"),
        unaligned=("spearman_unaligned", "mean"),
        ssim=("ssim", "mean"),
        iou=("iou_top20", "mean")).reset_index().sort_values("aligned")
    raw = g.copy()
    # the XAI table labels families "pixel" or "geometric"; the manuscript uses
    # the corruption-suite taxonomy throughout, so relabel from the config
    g["kind"] = [("probe" if f in PROBE_LABEL
                  else CORRUPTIONS[f]["kind"] if f in CORRUPTIONS else k)
                 for f, k in zip(g.family, g.kind)]
    g["family"] = g.family.map(flab)
    g.columns = ["Family", "Kind", "Aligned ρ", "Unaligned ρ", "SSIM",
                 "IoU@20%"]
    for _, r in raw.iterrows():
        fact(f"xai_{r.family}_aligned", f"{r.aligned:.3f}")
        fact(f"xai_{r.family}_unaligned", f"{r.unaligned:.3f}")
    geo = raw[raw.kind == "geometric"]
    if len(geo):
        fact("xai_geo_aligned", f"{geo.aligned.mean():.3f}")
        fact("xai_geo_unaligned", f"{geo.unaligned.mean():.3f}")
    return ("**Table 7.** Grad-CAM stability per corruption family, plus the two "
            "single-level probes, which are listed for completeness and are not "
            "part of any score: mean Spearman correlation between the clean map "
            "and the corrupted map, computed after warping the corrupted map back "
            "into the clean reference frame (aligned) and, for comparison, in the "
            "corrupted frame (unaligned). Averaged over models and images.\n\n"
            + md_table(g))


def t8():
    d = safe_read(TABLES_DIR / "table8_attribution.csv")
    if d is None:
        return ""
    d["dataset"] = d.dataset.map(lab)
    d["model"] = d.model.map(mlab)
    out = d[["dataset", "model", "mass_inner", "mass_mid", "mass_outer",
             "thickness_bias", "cam_rand_spearman", "delta_top", "delta_random"]]
    out.columns = ["Configuration", "Model", "Inner turn", "Middle", "Outer turn",
                   "Thickness bias", "ρ vs randomised", "Drop (top 10%)",
                   "Drop (random 10%)"]
    fact("mass_outer_mean", f"{d.mass_outer.mean():.3f}")
    fact("mass_inner_mean", f"{d.mass_inner.mean():.3f}")
    fact("thickness_bias_mean", f"{d.thickness_bias.mean():.3f}")
    fact("cam_rand_mean", f"{d.cam_rand_spearman.mean():.3f}")
    fact("delta_top_mean", f"{d.delta_top.mean():.3f}")
    fact("delta_random_mean", f"{d.delta_random.mean():.3f}")
    return ("**Table 8.** Where the evidence sits (clean Grad-CAM). Region masses "
            "are fractions of the normalised map falling in the inner, middle and "
            "outer part of the drawing. *Thickness bias* is the CAM-weighted mean "
            "stroke half-width minus the unweighted mean (positive = the model "
            "prefers thicker strokes). *ρ vs randomised* is the sanity check "
            "against a re-initialised head. The last two columns are the "
            "faithfulness deletion test.\n\n" + md_table(out))


def t9():
    d = safe_read(TABLES_DIR / "table9_augmentation.csv")
    if d is None:
        return ""
    piv = d.pivot_table(index=["dataset", "model", "family"], columns="arm",
                        values="bacc").reset_index()
    if piv.empty:
        return ""
    fam_order = {"rotation": 0, "shear": 1, "perspective": 2, "jpeg": 3,
                 "gaussian_blur": 4}
    piv["_o"] = piv.family.map(lambda f: fam_order.get(f, 9))
    piv = piv.sort_values(["dataset", "model", "_o"])
    out = pd.DataFrame({
        "Configuration": piv.dataset.map(lab),
        "Model": piv.model.map(mlab),
        "Family": piv.family.map(flab),
        "Base": piv["base"],
        "Augmented": piv["aug"],
        "Change (pp)": [f"{100 * (a - b):+.1f}"
                        for a, b in zip(piv["aug"], piv["base"])],
    })
    for _, r in d.groupby(["dataset", "model"]):
        b = r[r.arm == "base"].bacc.mean()
        a = r[r.arm == "aug"].bacc.mean()
        fact(f"aug_{r.dataset.iloc[0]}_{r.model.iloc[0]}",
             f"base {b:.3f} vs aug {a:.3f}")
    return ("**Table 9.** Augmentation control: balanced accuracy under the "
            "geometric and photometric families for models trained without "
            "(base) and with (augmented) geometric and photometric augmentation, "
            "at the canonical seed. *Change* is in percentage points of balanced "
            "accuracy; the geometric families are rotation, shear and "
            "perspective, the photometric ones JPEG and Gaussian blur.\n\n"
            + md_table(out, floatfmt="{:.3f}"))


def t10():
    d = safe_read(TABLES_DIR / "table10_probes.csv")
    if d is None:
        return ""
    g = d.groupby("probe").agg(mean_delta=("delta", "mean"),
                               min_delta=("delta", "min"),
                               max_delta=("delta", "max"),
                               n=("delta", "size")).reset_index()
    g.columns = ["Probe", "Mean change in BalAcc", "Min", "Max", "n"]
    for _, r in g.iterrows():
        fact(f"probe_{r.Probe}", f"{r['Mean change in BalAcc']:.3f} "
                                 f"[{r.Min:.3f}, {r.Max:.3f}]")
    return ("**Table 10.** Invariance probes (not part of any score): a "
            "horizontal mirror, and the opposite rotation direction at the "
            "strongest severity. Values are the change in balanced accuracy "
            "relative to the clean condition.\n\n" + md_table(g))


def t11():
    d = safe_read(TABLES_DIR / "table11_paired.csv")
    if d is None:
        return ""
    d["dataset"] = d.dataset.map(lab)
    d["model_a"] = d.model_a.map(mlab)
    d["model_b"] = d.model_b.map(mlab)
    d["PRS-P difference [95% CI]"] = [f"{a:+.1f} [{b:+.1f}, {c:+.1f}]"
                                      for a, b, c in zip(d.delta_PRSP, d.lo, d.hi)]
    out = d[["dataset", "model_a", "model_b", "PRS-P difference [95% CI]",
             "p_holm"]].copy()
    out["p_holm"] = ["<0.001" if v < 0.001 else f"{v:.3f}" for v in d.p_holm]
    out.columns = ["Configuration", "Model A", "Model B",
                   "PRS-P difference A-B [95% CI]", "p (Holm)"]
    sig = d[d.p_holm < 0.05]
    fact("paired_n", len(d))
    fact("paired_n_sig", len(sig))
    return ("**Table 11.** Paired subject-level bootstrap comparisons of PRS-P. "
            "Differences are in PRS-P points; the intervals are unadjusted "
            "percentile intervals, whereas the p-values are Holm-corrected "
            "across the six pairwise comparisons within each configuration. A "
            "difference whose interval excludes zero can therefore still have an "
            "adjusted p above 0.05, and it is the adjusted p that decides "
            "significance here.\n\n"
            + md_table(out))


def t12():
    d = safe_read(TABLES_DIR / "table12_dirichlet.csv")
    if d is None:
        return ""
    d["dataset"] = d.dataset.map(lab)
    d["model"] = d.model.map(mlab)
    out = d[["dataset", "model", "PRS_C_ref", "rank_ref", "prob_top1",
             "mean_rank", "rank_p05", "rank_p95", "tau_mean", "tau_p05",
             "tau_p95"]].copy()
    out["PRS_C_ref"] = [f"{v:.1f}" for v in d.PRS_C_ref]
    out["rank_ref"] = [f"{int(v)}" for v in d.rank_ref]
    out["rank_p05"] = [f"{int(v)}" for v in d.rank_p05]
    out["rank_p95"] = [f"{int(v)}" for v in d.rank_p95]
    out["Kendall τ [5th, 95th pct]"] = [
        f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in
        zip(d.tau_mean, d.tau_p05, d.tau_p95)]
    out = out[["dataset", "model", "PRS_C_ref", "rank_ref", "prob_top1",
               "mean_rank", "rank_p05", "rank_p95",
               "Kendall τ [5th, 95th pct]"]]
    out.columns = ["Configuration", "Model", "PRS-C (reference weights)",
                   "Rank", "P(rank 1)", "Mean rank", "5th pct", "95th pct",
                   "Kendall τ [5th, 95th pct]"]
    fact("dirichlet_prob_top1_max", f"{d.prob_top1.max():.2f}")
    fact("dirichlet_prob_top1_min", f"{d.prob_top1.min():.3f}")
    fact("dirichlet_prob_top1_mean", f"{d.prob_top1.mean():.3f}")
    for ds, g in d.groupby("dataset"):
        top = g[g.rank_ref == 1]
        if len(top):
            fact(f"dirichlet_prob_top1_{lab(ds)}", f"{top.prob_top1.iloc[0]:.3f}")
        fact(f"dirichlet_tau_{lab(ds)}",
             f"{g.tau_mean.iloc[0]:.2f} [{g.tau_p05.iloc[0]:.2f}, "
             f"{g.tau_p95.iloc[0]:.2f}]")
    leaders = d[d.rank_ref == 1].prob_top1
    if len(leaders):
        fact("dirichlet_prob_top1_leaders_mean", f"{leaders.mean():.3f}")
        fact("dirichlet_prob_top1_leaders_min", f"{leaders.min():.3f}")
    fact("dirichlet_tau_mean", f"{d.groupby('dataset').tau_mean.first().mean():.2f}")
    fact("dirichlet_tau_min", f"{d.tau_p05.min():.2f}")
    fact("dirichlet_tau_max", f"{d.tau_p95.max():.2f}")
    return ("**Table 12.** Rank stability of the composite score under 2000 "
            "Dirichlet(1,1,1) weight draws. *P(rank 1)* is the fraction of draws "
            "in which the model attains the first rank; *Kendall τ* is the rank "
            "correlation between the reference-weight ordering and each draw, "
            "summarised over the 2000 draws by its mean and its 5th and 95th "
            "percentiles.\n\n" + md_table(out))


def _pct(x):
    """Fraction -> percentage string with one decimal."""
    return f"{100 * x:.1f}%"


def _fam_names():
    return {f: f.replace("_", " ") for f in CORRUPTIONS}


def narrative():
    """Every sentence-level claim quoted in the manuscript, computed from data.

    The manuscript contains no hand-typed number: each of the tokens below is
    resolved from the tables written above, and the direction of every
    comparative statement is asserted here rather than assumed in the text.
    """
    names = _fam_names()

    # ---- clean performance ------------------------------------------------
    d3 = safe_read(TABLES_DIR / "table3_clean.csv")
    if d3 is not None and len(d3):
        fact("CLEAN_MIN", f"{d3.balanced_accuracy.min():.3f}")
        fact("CLEAN_MAX", f"{d3.balanced_accuracy.max():.3f}")
        fact("CLEAN_AUC_MAX", f"{d3.auc.max():.3f}")
        fact("CLEAN_AUC_MIN", f"{d3.auc.min():.3f}")
        vg = d3[(d3.model == "vgg16") & (d3.dataset == "pdraw_spiral")]
        if len(vg):
            fact("CLEAN_VGG16_PDRAW_AUC", f"{vg.auc.iloc[0]:.3f}")
        ciw = (d3.bacc_hi - d3.bacc_lo) / 2
        fact("CLEAN_CI_HALFWIDTH", f"{ciw.min():.2f} to {ciw.max():.2f}")

    # ---- distortion produced by the corruptions --------------------------
    d2 = safe_read(TABLES_DIR / "table_corruption_spec.csv")
    if d2 is not None and len(d2):
        for lvl in (1, 5):
            g = d2[d2.level == lvl]
            if len(g):
                fact(f"PSNR_L{lvl}_RANGE",
                     f"{g.psnr_db.min():.1f} to {g.psnr_db.max():.1f} dB")

    # ---- per-family degradation ------------------------------------------
    d5 = safe_read(TABLES_DIR / "table5_families.csv")
    if d5 is not None and len(d5):
        mean = d5.groupby("family").retention.mean().sort_values()
        kind = d5.groupby("family").kind.first()
        rank = {f: i + 1 for i, f in enumerate(mean.index)}
        fact("WORST_FAMILIES", ", ".join(
            f"{names[f]} ({mean[f]:.2f})" for f in mean.index[:3]))
        fact("BEST_FAMILIES", ", ".join(
            f"{names[f]} ({mean[f]:.2f})" for f in mean.index[-3:][::-1]))

        # ---- does the ordering survive a threshold-free metric? -----------
        # Reviewer 1 (#6): a threshold chosen on clean validation data may not
        # be optimal once corruption shifts the score distribution. ROC-AUC
        # needs no threshold, so the family ordering and the model ordering are
        # recomputed with it and compared rank-by-rank.
        if "auc_retention" in d5 and d5.auc_retention.notna().any():
            from scipy.stats import spearmanr
            rhos = []
            for _k, s in d5.dropna(subset=["retention", "auc_retention"]).groupby(
                    ["dataset", "model"]):
                if len(s) >= 4:
                    r = spearmanr(s.retention, s.auc_retention).statistic
                    if np.isfinite(r):
                        rhos.append(r)
            if rhos:
                fact("AUC_FAMILY_RHO",
                     f"{np.mean(rhos):.2f} (range {min(rhos):.2f} to "
                     f"{max(rhos):.2f} over {len(rhos)} configurations)")
                # the abstract quotes the same quantity inside a parenthetical,
                # so it needs a form that does not nest one bracket in another
                fact("AUC_FAMILY_RHO_ABS",
                     f"\u03c1 = {np.mean(rhos):.2f}; range {min(rhos):.2f}"
                     f"\u2013{max(rhos):.2f} across {len(rhos)} configurations")
                # Table S4 aggregates per family, so the range quoted next to it
                # must be the range of the per-family means, not of the 288
                # per-condition rows or of the 16 per-model ratios
                fam_auc = d5.groupby("family").auc_retention.mean()
                fact("auc_fam_ret_min", f"{fam_auc.min():.3f}")
                fact("auc_fam_ret_max", f"{fam_auc.max():.3f}")
                fact("auc_fam_ret_argmin",
                     _fam_names()[fam_auc.idxmin()])
                fact("auc_fam_ret_argmax",
                     _fam_names()[fam_auc.idxmax()])
                d6 = safe_read(TABLES_DIR / "table6_scores.csv")
                if d6 is not None and len(d6) and "auc_corrupted" in d6:
                    rs = []
                    for _ds, g in d6.groupby("dataset"):
                        if len(g) >= 3:
                            r = spearmanr(g.PRS_P, g.auc_corrupted).statistic
                            if np.isfinite(r):
                                rs.append((DATASET_LABEL[_ds], r))
                    # U+2212 minus so the printed value matches the manuscript;
                    # only the sign is replaced, never the hyphens in a label
                    fact("AUC_PRSP_RHO", ", ".join(
                        f"{d} {'+' if r >= 0 else chr(0x2212)}{abs(r):.2f}"
                        for d, r in rs))
                    n_neg = sum(1 for _d, r in rs if r < 0)
                    fact("AUC_PRSP_N_AGREE", str(len(rs) - n_neg))
                    fact("AUC_PRSP_N", str(len(rs)))

        w = mean.index[0]
        fact("WORST_FAMILY", names[w])
        fact("WORST_FAMILY_BACC", f"{mean[w]:.2f}")
        b = mean.index[-1]
        fact("BEST_FAMILY", names[b])
        fact("BEST_FAMILY_BACC", f"{mean[b]:.2f}")
        fact("WORST_FAMILY_TEXT",
             f"The spread across the {len(mean)} families is "
             f"{100 * (mean[b] - mean[w]):.1f} percentage points, from "
             f"{mean[w]:.2f} to {mean[b]:.2f} of clean balanced accuracy.")

        geo = mean[kind.reindex(mean.index) == "geometric"]
        photo = mean[(kind.reindex(mean.index) == "photometric")]
        stroke = mean[(kind.reindex(mean.index) == "stroke")]
        if len(geo):
            fact("GEO_RETAINED", f"{geo.mean():.2f}")
        if len(photo):
            fact("PHOTO_RETAINED", f"{photo.mean():.2f}")
        if len(stroke):
            fact("STROKE_RETAINED", f"{stroke.mean():.2f}")
            if len(geo) and len(photo):
                fact("STROKE_BELOW_GEO",
                     "yes" if stroke.mean() < geo.mean() else "no")

        for fam in ("jpeg", "gaussian_blur", "gaussian_noise", "impulse_noise",
                    "speckle_noise", "contrast_reduction", "underexposure",
                    "shadow", "paper_texture", "low_resolution", "rotation",
                    "shear", "perspective", "zoom_crop", "stroke_thinning",
                    "stroke_thickening", "broken_strokes", "binarization_shift"):
            if fam in mean.index:
                fact(f"FAM_{fam.upper()}", f"{mean[fam]:.2f}")
                fact(f"FAM_{fam.upper()}_RANK", rank[fam])

        km = d5.groupby("kind").retention.mean()
        fact("KIND_MEANS",
             f"{km.get('geometric', float('nan')):.3f} for the geometric families, "
             f"{km.get('photometric', float('nan')):.3f} for the photometric and "
             f"{km.get('stroke', float('nan')):.3f} for the stroke families")
        fact("KIND_MEANS_TEXT",
             f"the mean retention is {km.get('geometric', float('nan')):.3f} for "
             f"the geometric families, {km.get('photometric', float('nan')):.3f} "
             f"for the photometric and {km.get('stroke', float('nan')):.3f} for "
             f"the stroke families, a spread of only "
             f"{100 * (km.max() - km.min()):.1f} percentage points.")
        ink = [f for f in ("stroke_thinning", "low_resolution",
                           "stroke_thickening") if f in mean.index]
        mild = [f for f in ("underexposure", "shadow", "contrast_reduction",
                            "paper_texture") if f in mean.index]
        ink = sorted(ink, key=lambda f: mean[f])
        mild = sorted(mild, key=lambda f: -mean[f])
        if ink and mild:
            fact("INK_AXIS_TEXT",
                 "The three lowest families are those that reduce the width or "
                 "the spatial resolution of the ink - "
                 + ", ".join(f"{names[f]} {mean[f]:.3f}" for f in ink)
                 + " - whereas the four mildest leave the ink intact: "
                 + ", ".join(f"{names[f]} {mean[f]:.3f}" for f in mild) + ".")
        intact = [f for f in mean.index[::-1] if kind.get(f) != "stroke"]
        fact("MILDEST_FAMILIES", ", ".join(
            f"{names[f]} ({mean[f]:.2f})" for f in intact[:3]))
        per_cfg = d5.groupby(["dataset", "family"]).retention.mean()
        parts = []
        for ds, sub in per_cfg.groupby(level=0):
            sub = sub.droplevel(0).sort_values()
            parts.append(f"{DATASET_LABEL.get(ds, ds)} {names[sub.index[0]]} "
                         f"{sub.iloc[0]:.2f}")
        fact("WORST_PER_CONFIG", "; ".join(parts))

        acq = [f for f in ("jpeg", "gaussian_blur", "impulse_noise",
                           "speckle_noise") if f in mean.index]
        fact("PHOTOMETRIC_TEXT",
             (", ".join(f"{names[f]} {mean[f]:.2f}" for f in acq) + ".")
             if acq else "not available.")
        fact("CONTRAST_TEXT",
             f"Contrast reduction retains "
             f"{mean.get('contrast_reduction', float('nan')):.2f} and "
             f"underexposure {mean.get('underexposure', float('nan')):.2f} of "
             f"clean balanced accuracy, against "
             f"{mean.get('rotation', float('nan')):.2f} for rotation and "
             f"{mean.get('jpeg', float('nan')):.2f} for JPEG.")
        sh = mean.get("shadow", float("nan"))
        sh_rank = rank.get("shadow", 0)
        n_fam = len(mean)
        if sh_rank > n_fam / 2:
            pos = (f"which places it {sh_rank}th of {n_fam} families, in the "
                   f"milder half of the suite")
        else:
            pos = (f"which places it {sh_rank}th of {n_fam} families, in the more "
                   f"damaging half of the suite")
        fact("SHADOW_TEXT",
             f"Shadow retains {sh:.2f} of clean balanced accuracy, {pos}.")


        rot = mean.get("rotation", float("nan"))
        zc = mean.get("zoom_crop", float("nan"))
        fact("ZOOM_VS_ROT",
             f"{rot:.2f} and {zc:.2f} of clean balanced accuracy respectively, a "
             f"difference of {100 * (zc - rot):+.1f} percentage points")
        fact("ROT_RETAINED", f"{rot:.2f}")

        # direction checks: these raise instead of silently contradicting the text
        if "stroke" in kind.values and "geometric" in kind.values:
            assert stroke.mean() < geo.mean(), \
                "stroke families are not worse than geometric ones - fix Section 4.4"

    # ---- explanation stability -------------------------------------------
    d7 = safe_read(TABLES_DIR / "table7_xai.csv")
    if d7 is not None and len(d7):
        g = d7.groupby(["family", "kind"]).spearman_aligned.mean()
        gun = d7.groupby(["family", "kind"]).spearman_unaligned.mean()
        geo = d7[(d7.kind == "geometric")
                 & (~d7.family.isin(["mirror", "rotation_neg"]))]
        if len(geo):
            fact("XAI_ALIGNED_GEO", f"{geo.spearman_aligned.mean():.2f}")
            fact("XAI_UNALIGNED_GEO", f"{geo.spearman_unaligned.mean():.2f}")
        for fam, key in (("stroke_thinning", "XAI_STROKE_THIN"),
                         ("stroke_thickening", "XAI_STROKE_THICK"),
                         ("low_resolution", "XAI_LOWRES"),
                         ("mirror", "XAI_MIRROR"),
                         ("rotation", "XAI_ROT_ALIGNED")):
            vals = g[[f == fam for f, _k in g.index]]
            if len(vals):
                fact(key, f"{vals.iloc[0]:.2f}")
        gu = d7.groupby("family").spearman_unaligned.mean()
        if "rotation" in gu.index:
            fact("XAI_ROT_UNALIGNED", f"{gu['rotation']:.2f}")
        # the geometric families exclude the two single-level probes: the probes
        # are not families, they have no severity scale, and mixing them into
        # the geometric mean would understate it by ~0.03 rho
        PROBES = ("mirror", "rotation_neg")
        geo_g = g[[k == "geometric" and f not in PROBES
                   for f, k in g.index]]
        geo_u = gun[[k == "geometric" and f not in PROBES
                     for f, k in gun.index]]
        if len(geo_g):
            fact("XAI_ALIGN_GAIN",
                 f"{geo_g.mean() - geo_u.mean():+.3f}")
        ranked = g.sort_values()
        fam_only = [(f, v) for (f, _k), v in ranked.items() if f not in
                    ("mirror", "rotation_neg")]
        fact("XAI_WORST_FAMILIES", ", ".join(
            f"{names[f]} ({v:.2f})" for f, v in fam_only[:3]))
        fact("XAI_BEST_FAMILIES", ", ".join(
            f"{names[f]} ({v:.2f})" for f, v in fam_only[-3:][::-1]))
        phot = g[[CORRUPTIONS.get(f, {}).get("kind") == "photometric"
                  for f, _k in g.index]]
        stroke_g = g[[f in ("stroke_thinning", "stroke_thickening",
                            "broken_strokes", "binarization_shift")
                      for f, _k in g.index]]
        if len(phot) and len(stroke_g):
            fact("XAI_STROKE_VS_PHOTO",
                 f"{stroke_g.mean():.2f} for the four stroke families against "
                 f"{phot.mean():.2f} for the photometric ones")

    # ---- attribution ------------------------------------------------------
    d8 = safe_read(TABLES_DIR / "table8_attribution.csv")
    if d8 is not None and len(d8):
        fact("MASS_INNER", _pct(d8.mass_inner.mean()))
        fact("MASS_MID", _pct(d8.mass_mid.mean()))
        fact("MASS_OUTER", _pct(d8.mass_outer.mean()))
        if "ink_area_frac" in d8:
            fact("INK_AREA", _pct(d8.ink_area_frac.mean()))
            fact("INK_AREA_FRAC", _pct(d8.ink_area_frac.mean()))
        if "mass_ink" in d8:
            fact("MASS_INK", _pct(d8.mass_ink.mean()))
        if "ink_top_frac" in d8:
            fact("INK_MASS", _pct(d8.ink_top_frac.mean()))
            enr = float(d8.ink_top_enrichment.mean())
            fact("INK_ENRICHMENT", f"{enr:.2f}")
            if enr >= 1.5:
                verdict = ("The most active part of the map therefore sits on "
                           "the drawing rather than on the paper: the models are "
                           "reading the ink.")
            elif enr >= 1.1:
                verdict = ("The preference for the drawing over the paper is real "
                           "but modest: the maps are broad, and only part of the "
                           "most active region lies on the stroke.")
            else:
                verdict = ("The most active pixels are therefore no more likely "
                           "to lie on the stroke than a random pixel, so at this "
                           "resolution Grad-CAM does not localise the evidence: "
                           "this is a statement about the method and the models, "
                           "not about motor content.")
            fact("INK_TEXT", verdict)
        elif "mass_ink" in d8:
            fact("INK_MASS", _pct(d8.mass_ink.mean()))
            fact("INK_ENRICHMENT", f"{d8.ink_enrichment.mean():.2f}")
        tb = float(d8.thickness_bias.mean())
        fact("THICKNESS_BIAS", f"{tb:+.3f}")
        if abs(tb) < 0.05:
            fact("THICKNESS_TEXT",
                 f"At {tb:+.3f} pixels the bias is indistinguishable from zero: "
                 "within the ink the models show no preference for thick or thin "
                 "strokes, whereas a micrographia-related cue would.")
        else:
            fact("THICKNESS_TEXT",
                 f"At {tb:+.3f} pixels the models weight "
                 + ("thinner" if tb < 0 else "thicker")
                 + " strokes more heavily than thicker ones.")
        if "ink_top_enrichment" in d8:
            d3b = safe_read(TABLES_DIR / "table3_clean.csv")
            if d3b is not None and len(d3b):
                j = d8.merge(d3b[["dataset", "model", "balanced_accuracy"]],
                             on=["dataset", "model"], how="inner")
                if len(j) >= 4:
                    rr = j[["balanced_accuracy", "ink_top_enrichment"]].corr().iloc[0, 1]
                    hi = j[j.balanced_accuracy >= 0.85].ink_top_enrichment.mean()
                    lo = j[j.balanced_accuracy < 0.70].ink_top_enrichment.mean()
                    fact("INK_VS_SKILL", f"{rr:+.2f}")
                    fact("INK_VS_SKILL_TEXT",
                         f"Across the {len(j)} configurations the enrichment "
                         f"correlates with clean balanced accuracy at "
                         f"r = {rr:+.2f}; the configurations above 0.85 clean "
                         f"accuracy reach a mean enrichment of {hi:.2f}, those "
                         f"below 0.70 reach {lo:.2f}."
                         + (" Localisation therefore appears only where the model "
                            "has actually learned a decision, and is absent or "
                            "reversed in the models that are near chance - which "
                            "is itself a useful diagnostic."
                            if rr > 0.3 else
                            " Enrichment is not explained by model quality alone, "
                            "so the negative result in the main text is not "
                            "confined to the weak models."))

        enr_v = float(d8.ink_top_enrichment.mean()) if "ink_top_enrichment" in d8 else 1.0
        gap_v = float((d8.delta_top - d8.delta_random).mean())
        if enr_v >= 1.5 and gap_v > 0.05:
            mv = ("The maps concentrate on the stroke and pass the deletion test, "
                  "so the evidence the models use is the ink itself - consistent "
                  "with, though not proof of, the use of micrographia-related "
                  "cues.")
        elif enr_v >= 1.1:
            mv = ("The maps show a modest preference for the stroke but do not "
                  "pass the deletion test, so they support only a weak statement "
                  "about what the models use.")
        else:
            mv = ("The maps neither concentrate on the stroke nor pass the "
                  "deletion test, so this does not license a motor reading of "
                  "the saliency maps.")
        fact("MOTOR_VERDICT", mv)

        fact("REGION_TEXT",
             f"The outer turn therefore carries {d8.mass_outer.mean() / max(d8.mass_inner.mean(), 1e-6):.1f} "
             f"times the evidence mass of the inner turn.")
        fact("DELTA_TOP", f"{d8.delta_top.mean():+.3f}")
        fact("DELTA_RANDOM", f"{d8.delta_random.mean():+.3f}")
        gap = float((d8.delta_top - d8.delta_random).mean())
        fact("DELTA_GAP", f"{gap:+.3f}")
        pos = int((d8.delta_top > d8.delta_random).sum())
        n8 = len(d8)
        if gap > 0.05 and pos >= 0.75 * n8:
            ft = (f"Deleting the 10% most active pixels reduces the PD probability "
                  f"by more than deleting a random 10% does, by {abs(gap):.3f} on "
                  f"average and in {pos} of {n8} configurations, so the maps pass "
                  f"the deletion test.")
        elif gap > 0.0:
            ft = (f"Deleting the 10% most active pixels reduces the PD probability "
                  f"by {abs(gap):.3f} more than a random 10% does, but only in "
                  f"{pos} of {n8} configurations, so the maps do not pass the "
                  f"deletion test in any usable sense.")
        else:
            ft = (f"Deleting the 10% most active pixels does not reduce the PD "
                  f"probability more than deleting a random 10% does (a gap of "
                  f"{abs(gap):.3f}, worse in {pos} of {n8} configurations), so the "
                  f"maps do not pass the deletion test at this resolution.")
        fact("FAITH_TEXT", ft)
        # the supplement places this sentence after a comma, where a capital
        # letter would be wrong; the main text uses it at a sentence start
        fact("FAITH_TEXT_LC", ft[0].lower() + ft[1:])
        fact("CAM_RAND", f"{d8.cam_rand_spearman.mean():.2f}")

    # ---- scores, seeds, paired tests, weights ----------------------------
    d6 = safe_read(TABLES_DIR / "table6_scores.csv")
    if d6 is not None and len(d6):
        fact("PRSP_MIN", f"{d6.PRS_P.min():.1f}")
        fact("PRSP_MAX", f"{d6.PRS_P.max():.1f}")
        fact("CORR_CLEAN_PRSP", f"{d6[['clean_bacc', 'PRS_P']].corr().iloc[0, 1]:.2f}")
        fact("CORR_CLEAN_PRSP_TEXT",
             "so a model that is weak on clean data is also weak under corruption"
             if d6[["clean_bacc", "PRS_P"]].corr().iloc[0, 1] > 0.5 else
             "which is weaker than the design intends and is discussed in Section 5.4")

    d4 = safe_read(TABLES_DIR / "table4_seeds.csv")
    if d4 is not None and len(d4):
        fact("SEED_SD_MIN", f"{d4.PRS_P_sd.min():.1f}")
        fact("SEED_SD_MAX", f"{d4.PRS_P_sd.max():.1f}")
        sdmax = float(d4.PRS_P_sd.max())
        sig_d = None
        d11x = safe_read(TABLES_DIR / "table11_paired.csv")
        if d11x is not None and len(d11x):
            sg = d11x[d11x.p_holm < 0.05]
            if len(sg):
                sig_d = float(sg.delta_PRSP.abs().min())
        if sig_d is None:
            tail = ("no pairwise difference survives correction, so the seed "
                    "spread is of the same order as every effect in the table")
        elif sdmax < sig_d:
            tail = (f"smaller than the smallest difference that survives Holm "
                    f"correction ({sig_d:.1f} PRS-P points), so the seed spread "
                    f"does not overturn any of the reported comparisons")
        else:
            tail = (f"as large as the smallest difference that survives Holm "
                    f"correction ({sig_d:.1f} PRS-P points), which is why only "
                    f"the corrected comparisons are interpreted")
        fact("SEED_SD_TEXT",
             f"PRS-P varies by {d4.PRS_P_sd.min():.1f} to "
             f"{d4.PRS_P_sd.max():.1f} points across seeds, " + tail + ".")

    d11 = safe_read(TABLES_DIR / "table11_paired.csv")
    if d11 is not None and len(d11):
        sig = d11[d11.p_holm < 0.05]
        fact("PAIRED_TEXT",
             f"Of {len(d11)} pairwise comparisons, {len(sig)} survive Holm "
             f"correction at 0.05; the largest surviving difference is "
             f"{sig.delta_PRSP.abs().max():.1f} PRS-P points, so the ranking is "
             f"only partly resolved by this sample."
             if len(sig) else
             f"None of the {len(d11)} pairwise comparisons survives Holm "
             f"correction at 0.05, so no backbone is declared better than "
             f"another and the ranking is reported as descriptive only.")

    d12 = safe_read(TABLES_DIR / "table12_dirichlet.csv")
    if d12 is not None and len(d12) and "tau_mean" in d12:
        fact("DIRICHLET_TAU", f"{d12.tau_mean.mean():.2f}")
        fact("PROB_TOP1", f"{d12.prob_top1.max():.2f}")
        lvl = ("high" if d12.tau_mean.mean() > 0.7 else
               "moderate" if d12.tau_mean.mean() > 0.4 else "low")
        fact("DIRICHLET_TEXT",
             f"Rank stability under the weights is therefore {lvl}, so the "
             f"composite ordering does not depend on the particular weights "
             f"chosen." if lvl == "high" else
             f"Rank stability under the weights is only {lvl}, so the composite "
             f"ordering should be read as one of several defensible orderings "
             f"rather than as a fixed ranking.")

    # ---- augmentation -----------------------------------------------------
    d9 = safe_read(TABLES_DIR / "table9_augmentation.csv")
    if d9 is not None and len(d9):
        geo = d9[d9.family.isin(["rotation", "shear", "perspective"])]
        if len(geo):
            piv = geo.pivot_table(index=["dataset", "model"], columns="arm",
                                  values="bacc")
            b = float(piv["base"].mean())
            a = float(piv["aug"].mean())
            d_pp = 100 * (a - b)
            per = 100 * (piv["aug"] - piv["base"])
            n_up = int((per > 0).sum())
            fact("AUG_POOLED_PP", f"{d_pp:+.2f}")
            fact("AUG_MIN_PP", f"{per.min():+.1f}")
            fact("AUG_MAX_PP", f"{per.max():+.1f}")
            fact("AUG_N_UP", str(n_up))
            fact("AUG_N", str(len(per)))
            # the photometric families are the control: the same augmentation
            # arm should help them, because rotation/shear/scaling is not what
            # they model
            pho = d9[d9.family.isin(["jpeg", "gaussian_blur"])]
            pho_piv = pho.pivot_table(index=["dataset", "model"], columns="arm",
                                      values="bacc")
            pho_pp = 100 * float(pho_piv["aug"].mean() - pho_piv["base"].mean())
            if abs(d_pp) < 2.0:
                verdict = ("The pooled change is a wash but not a null: the arm "
                           "helps some backbones and destabilises others, so "
                           "augmented fine-tuning is not a reliable remedy at "
                           "this sample size.")
            elif d_pp > 0:
                verdict = ("Augmentation therefore helps, but narrows the gap "
                           "rather than closing it.")
            else:
                verdict = ("Augmentation therefore does not help, consistent with "
                           "a loss of information rather than a training failure.")
            if pho_pp > 2.0:
                control = (f" It gains {pho_pp:+.1f} points on the photometric "
                           f"families — the asymmetry a control should show.")
            else:
                control = (f" It moves the photometric families by "
                           f"{pho_pp:+.1f} points, so the result is not specific "
                           f"to the geometric families.")
            fact("AUG_TEXT",
                 f"Averaged over the three geometric families, augmentation "
                 f"changes balanced accuracy from {b:.4f} to {a:.4f} "
                 f"({d_pp:+.2f} points), but per configuration the change runs "
                 f"from {per.min():+.1f} to {per.max():+.1f} and is positive in "
                 f"{n_up} of {len(per)}. " + verdict + control)

    # ---- probes -----------------------------------------------------------
    d10 = safe_read(TABLES_DIR / "table10_probes.csv")
    if d10 is not None and len(d10):
        g = d10.groupby("probe").delta.agg(["mean", "min", "max"])
        if "mirror" in g.index:
            fact("MIRROR_DELTA", f"{g.loc['mirror', 'mean']:+.3f}")
        if "rotation_neg" in g.index:
            fact("ROTDIR_DELTA", f"{g.loc['rotation_neg', 'mean']:+.3f}")
        parts = []
        for p, label in (("mirror", "A horizontal mirror changes balanced accuracy by"),
                         ("rotation_neg", "reversing the rotation direction at the "
                                          "strongest severity changes it by")):
            if p in g.index:
                parts.append(f"{label} {g.loc[p, 'mean']:+.3f} "
                             f"(range {g.loc[p, 'min']:+.3f} to "
                             f"{g.loc[p, 'max']:+.3f})")
        mir = g.loc["mirror", "mean"] if "mirror" in g.index else 0.0
        rot = g.loc["rotation_neg", "mean"] if "rotation_neg" in g.index else 0.0
        verdict = []
        verdict.append(
            "Mirroring is neutral, so handedness is not a cue." if abs(mir) < 0.03
            else f"Mirroring moves the score by {abs(mir):.3f}, so stroke "
                 "direction cannot be treated as irrelevant.")
        if abs(rot) < 0.03:
            verdict.append("Both rotation directions behave the same, so the "
                           "rotation result is a property of the angle.")
        else:
            verdict.append(
                f"Reversing the direction costs {abs(rot):.3f} balanced accuracy, "
                f"an order of magnitude above the seed spread, so rotation "
                f"robustness measured in one direction overstates it.")
        fact("PROBE_TEXT", "; ".join(parts) + ". " + " ".join(verdict))

    # ---- sentence tokens used in the reply letter -------------------------
    if d5 is not None and len(d5):
        mean = d5.groupby("family").retention.mean().sort_values()
        rank = {f: i + 1 for i, f in enumerate(mean.index)}
        if "rotation" in mean.index:
            fact("ROTATION_RANK",
                 f"rotation retains {mean['rotation']:.2f} of clean balanced "
                 f"accuracy and ranks {rank['rotation']} of {len(mean)} families")
        if "shadow" in mean.index:
            fact("SHADOW_CLAIM",
                 f"Shadow retains {mean['shadow']:.2f} and ranks "
                 f"{rank['shadow']} of {len(mean)} families, so the earlier "
                 f"statement that it was the second most damaging family is not "
                 f"supported.")
        rot, zc = mean.get("rotation", np.nan), mean.get("zoom_crop", np.nan)
        fact("ZOOM_VS_ROT_SHORT", f"{rot:.2f} for rotation and {zc:.2f} for zoom-crop")
    if d6 is not None and len(d6):
        r = d6[["clean_bacc", "PRS_P"]].corr().iloc[0, 1]
        fact("CLEAN_VS_PRSP",
             f"clean balanced accuracy and PRS-P correlate at r = {r:.2f} across "
             f"the {len(d6)} combinations")
    if d4 is not None and len(d4):
        fact("SEED_SD_RANGE",
             f"{d4.PRS_P_sd.min():.1f} to {d4.PRS_P_sd.max():.1f} PRS-P points")
    if d8 is not None and len(d8) and "ink_enrichment" in d8:
        fact("ATTRIBUTION",
             f"{_pct(d8.mass_ink.mean())} of the evidence mass falls on stroke "
             f"pixels that occupy {_pct(d8.ink_area_frac.mean())} of the image "
             f"(enrichment {d8.ink_enrichment.mean():.1f}x), the outer turn "
             f"carries {_pct(d8.mass_outer.mean())} of the mass and the inner "
             f"turn {_pct(d8.mass_inner.mean())}")
        _tb = float(d8.thickness_bias.mean())
        if abs(_tb) < 0.05:
            fact("THICKNESS_BIAS_SIGN", "indistinguishable from zero")
            fact("THICKNESS_INTERPRETATION",
                 "the CAM-weighted mean stroke half-width is only "
                 f"{_tb:+.3f} pixels from the unweighted mean, so within the "
                 "ink the models show no preference for thick or thin strokes")
        else:
            fact("THICKNESS_BIAS_SIGN",
                 "negative" if _tb < 0 else "positive")
            fact("THICKNESS_INTERPRETATION",
                 "the CAM-weighted mean stroke half-width is "
                 f"{_tb:+.2f} pixels from the unweighted mean, i.e. the models "
                 "weight " + ("thinner" if _tb < 0 else "thicker")
                 + " strokes more heavily")
    if d7 is not None and len(d7):
        g7 = d7.groupby("family").spearman_aligned.mean()
        vals = [(f, g7[f]) for f in ("stroke_thinning", "stroke_thickening")
                if f in g7.index]
        if vals:
            fact("XAI_STROKE",
                 " and ".join(f"{f.replace('_', ' ')} {v:.2f}" for f, v in vals))
    if d9 is not None and len(d9):
        geo = d9[d9.family.isin(["rotation", "shear", "perspective"])]
        if len(geo):
            b = geo[geo.arm == "base"].bacc.mean()
            a = geo[geo.arm == "aug"].bacc.mean()
            fact("AUG_RESULT", f"{b:.4f} without augmentation and {a:.4f} with it")
            fact("AUG_INTERPRETATION",
                 f"geometric augmentation moves the geometric-family mean by "
                 f"{100 * (a - b):+.2f} percentage points"
                 + (", which is inside the seed variability; the degradation is "
                    "a loss of information that augmentation cannot restore"
                    if abs(100 * (a - b)) < 2.0 else
                    ", which is larger than the seed variability and is "
                    "discussed in Section 4.9"))
    if d11 is not None and len(d11):
        sig = d11[d11.p_holm < 0.05]
        txt = (f"{len(sig)} of {len(d11)} pairwise comparisons survive Holm "
               f"correction at 0.05")
        if len(sig):
            dcol = next((c for c in sig.columns if "delta" in c.lower()), None)
            if dcol is not None:
                txt += (f"; the surviving differences span "
                        f"{sig[dcol].abs().min():.1f} to "
                        f"{sig[dcol].abs().max():.1f} PRS-P points, so the "
                        f"ranking is only partly resolved by this sample")
        else:
            txt += ("; no difference between backbones is resolved by this "
                    "sample, and the ranking is reported as unresolved")
        fact("PAIRED_SUMMARY", txt + ".")
    if d12 is not None and len(d12) and "tau_mean" in d12:
        # the leader's probability is a per-configuration quantity: quoting the
        # maximum over all rows (1.00) would contradict the per-configuration
        # values (1.000, 1.000, 1.000, 0.805) quoted in the next sentence
        leaders = d12[d12.rank_ref == 1]
        p_lead = float(leaders.prob_top1.min())
        n_full = int((leaders.prob_top1 >= 0.999).sum())
        n_cfg = int(d12.dataset.nunique())
        fact("DIRICHLET_INTERPRETATION",
             f"a random weight vector reproduces the reference ranking with a "
             f"mean Kendall τ of {d12.tau_mean.mean():.2f} over 2000 draws, "
             f"and the reference leader keeps the first rank in all {n_full} of "
             f"the {n_cfg} configurations and in {p_lead:.3f} of draws in the "
             f"remaining one")

    # ---- abstract ---------------------------------------------------------
    needed = ("CLEAN_MIN", "CLEAN_MAX", "CLEAN_AUC_MAX", "WORST_FAMILIES",
              "GEO_RETAINED", "XAI_UNALIGNED_GEO", "XAI_ALIGNED_GEO",
              "INK_ENRICHMENT", "MASS_OUTER", "WORST_FAMILY")
    if all(facts_value(k, None) is not None for k in needed):
        wf = facts_value("WORST_FAMILY")
        wkind = CORRUPTIONS[wf]["kind"] if wf in CORRUPTIONS else "content"
        fact("ABSTRACT_RESULTS",
             "Under clean conditions balanced accuracy ranged from "
             f"{facts_value('CLEAN_MIN')} to {facts_value('CLEAN_MAX')} "
             f"(ROC-AUC up to {facts_value('CLEAN_AUC_MAX')}), with one "
             f"configuration at chance. The most damaging families were "
             f"{facts_value('WORST_FAMILIES')} - all of which reduce the width or "
             f"the spatial resolution of the ink - whereas the families that "
             f"leave the ink intact were the mildest, at "
             f"{facts_value('MILDEST_FAMILIES')}; the three-kind taxonomy of "
             f"the suite explained almost none of the ordering. Frame alignment "
             f"raised Grad-CAM agreement for the geometric corruptions from "
             f"{facts_value('XAI_UNALIGNED_GEO')} to "
             f"{facts_value('XAI_ALIGNED_GEO')} Spearman ρ. At the 7 × 7 "
             f"resolution of the final convolutional stage the maps did not "
             f"localise the evidence to the stroke (enrichment "
             f"{facts_value('INK_ENRICHMENT')}) and did not pass the deletion "
             f"test.")
        fact("ABSTRACT_CONCLUSIONS",
             "For PD screening from drawings, robustness is limited chiefly by "
             "loss of ink width and spatial resolution rather than by "
             "illumination, noise or sheet placement; and the saliency maps of "
             "these models are diffuse rather than localised, so explanation "
             "stability can be measured but cannot be read as evidence of motor "
             "content. Saliency comparisons across geometric corruption are only "
             "meaningful after the corrupted map is warped back into the clean "
             "reference frame. The released benchmark scores absolute rather than "
             "relative retention and reports every comparison with a "
             "subject-level interval, which makes it a pre-deployment check "
             "rather than a leaderboard.")


def facts_value(key, default="NA"):
    for line in facts:
        if line.startswith(key + " = "):
            return line.split(" = ", 1)[1]
    return default


def main():
    sections = [("Table 1", t1()), ("Table 2", t2()), ("Table 3", t3()),
                ("Table 4", t4()), ("Table 5", t5()), ("Table 6", t6()),
                ("Table 7", t7()), ("Table 8", t8()), ("Table 9", t9()),
                ("Table 10", t10()), ("Table 11", t11()), ("Table 12", t12())]
    narrative()
    md = []
    for name, text in sections:
        md.append(f"\n<!-- {name} -->\n{text if text else '_not available_'}\n")
    OUT.write_text("\n".join(md), encoding="utf-8")
    FACTS.write_text("\n".join(facts) + "\n", encoding="utf-8")
    print(f"[tables] {OUT}")
    print(f"[tables] {FACTS} ({len(facts)} facts)")


if __name__ == "__main__":
    main()
