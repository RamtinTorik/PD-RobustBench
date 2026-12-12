"""Figures for the revised manuscript (v2.0).

Produces the seven figures referenced in the text:
  fig1_dataset_samples     one drawing per dataset and class
  fig2_corruption_grid     every family at severity 3 on the same drawing
  fig3_severity_curves     balanced accuracy vs severity, per dataset
  fig4_degradation_heatmap model x family degradation matrix
  fig5_robustness_scores   PRS-P with 95% CI
  fig6_gradcam_frames      clean vs corrupted Grad-CAM, aligned vs unaligned
  fig7_attribution         where the evidence sits (regions, thickness, deletion)
"""
from __future__ import annotations

import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (FIGURES_DIR, TABLES_DIR, BENCH_DIR, DATASETS,
                    DATASET_LABEL, MODELS, MODEL_LABEL, CORRUPTIONS, IMG_SIZE)
from corruptions import apply_corruption
from data import list_items, load_resized

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "figure.dpi": 300, "savefig.bbox": "tight", "axes.spines.top": False,
    "axes.spines.right": False,
})
COLORS = {"resnet50": "#1f77b4", "vgg16": "#d62728",
          "efficientnet_b0": "#2ca02c", "mobilenet_v3_large": "#ff7f0e"}


def save(fig, name):
    path = FIGURES_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"[fig] {path}")


def fig_samples():
    picks = []
    for dtype in ("pdraw_spiral", "pdraw_wave", "handpd_spiral", "handpd_meander"):
        for label in (1, 0):
            items = [it for it in list_items(dtype, "test") if it[1] == label]
            if items:
                picks.append((dtype, label, items[0][0]))
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.6))
    for ax, (dtype, label, path) in zip(axes.ravel(), picks):
        ax.imshow(load_resized(path, IMG_SIZE))
        ax.set_title(f"{DATASET_LABEL[dtype]} - {'PD' if label else 'Healthy'}",
                     fontsize=7)
        ax.axis("off")
    fig.tight_layout()
    save(fig, "fig1_dataset_samples.png")


def fig_corruption_grid():
    items = list_items("handpd_spiral", "test")
    path = [it for it in items if it[1] == 1][0][0]
    base = load_resized(path, IMG_SIZE)
    fams = list(CORRUPTIONS)
    ncol = 6
    nrow = int(np.ceil((len(fams) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 1.25 * nrow))
    axes = axes.ravel()
    axes[0].imshow(base)
    axes[0].set_title("clean", fontsize=7)
    axes[0].axis("off")
    for ax, fam in zip(axes[1:], fams):
        out, _ = apply_corruption(base, fam, 3, key=path)
        ax.imshow(out)
        ax.set_title(f"{fam} L3", fontsize=5.5)
        ax.axis("off")
    for ax in axes[len(fams) + 1:]:
        ax.axis("off")
    fig.tight_layout()
    save(fig, "fig2_corruption_grid.png")


def fig_severity_curves():
    files = sorted(glob.glob(str(BENCH_DIR / "*__base.csv")))
    if not files:
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[(df.seed == 42) & (df.arm == "base")]
    fams = [f for f in CORRUPTIONS if f in set(df.family)]
    ncol = 6
    nrow = int(np.ceil(len(fams) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 1.45 * nrow), sharey=True)
    axes = axes.ravel()
    for ax, fam in zip(axes, fams):
        sub = df[df.family == fam]
        for dtype in ("pdraw_spiral", "handpd_spiral"):
            s = sub[sub.dataset == dtype]
            if s.empty:
                continue
            for model in MODELS:
                m = s[s.model == model].sort_values("level")
                if m.empty:
                    continue
                ax.plot(m.level, m.balanced_accuracy, marker="o", ms=2, lw=1,
                        color=COLORS[model],
                        ls="-" if dtype.startswith("pdraw") else "--")
        ax.set_title(fam, fontsize=6)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_ylim(0.3, 1.0)
        ax.grid(alpha=0.25, lw=0.4)
    for ax in axes[len(fams):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color=COLORS[m], lw=1, label=MODEL_LABEL[m])
               for m in MODELS]
    handles += [plt.Line2D([], [], color="k", lw=1, ls="-", label="PDRAW-spiral"),
                plt.Line2D([], [], color="k", lw=1, ls="--", label="HandPD-spiral")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    fig.supxlabel("severity level", fontsize=7, y=0.055)
    fig.supylabel("balanced accuracy", fontsize=7)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    save(fig, "fig3_severity_curves.png")


def fig_heatmap():
    p = TABLES_DIR / "table5_families.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 3.0))
    im = None
    for ax, dtype in zip(axes, DATASETS):
        sub = df[df.dataset == dtype]
        if sub.empty:
            ax.axis("off")
            continue
        piv = sub.pivot_table(index="model", columns="family",
                              values="rel_degradation")
        piv = piv.reindex([m for m in MODELS if m in piv.index])
        im = ax.imshow(piv.values, cmap="Reds", vmin=-0.1, vmax=0.6, aspect="auto")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns, rotation=90, fontsize=5)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([MODEL_LABEL[m] for m in piv.index], fontsize=5)
        ax.set_title(DATASET_LABEL[dtype], fontsize=7)
    if im is not None:
        fig.colorbar(im, ax=axes, fraction=0.015, label="relative degradation")
    save(fig, "fig4_degradation_heatmap.png")


def fig_scores():
    p = TABLES_DIR / "table6_scores.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2), sharey=True)
    for ax, dtype in zip(axes, DATASETS):
        sub = df[df.dataset == dtype].sort_values("PRS_P")
        if sub.empty:
            ax.axis("off")
            continue
        y = np.arange(len(sub))
        ax.errorbar(sub.PRS_P, y,
                    xerr=[sub.PRS_P - sub.PRS_P_lo, sub.PRS_P_hi - sub.PRS_P],
                    fmt="o", ms=3, lw=0.8, capsize=2, color="#333333")
        ax.set_yticks(y)
        ax.set_yticklabels([MODEL_LABEL[m] for m in sub.model], fontsize=6)
        ax.set_title(DATASET_LABEL[dtype], fontsize=7)
        ax.set_xlim(30, 100)
        ax.grid(axis="x", alpha=0.25, lw=0.4)
    axes[0].set_xlabel("PRS-P  (mean corrupted balanced accuracy x 100)")
    fig.tight_layout()
    save(fig, "fig5_robustness_scores.png")


def fig_gradcam():
    from corruptions import warp_to_clean
    from gradcam import GradCAM, overlay_heatmap
    from models import load_model, gradcam_target_module, ckpt_name
    from run_benchmark import to_tensor
    from config import CKPT_DIR

    ck = CKPT_DIR / ckpt_name("handpd_spiral", "resnet50", 42)
    if not ck.exists():
        print("[fig] skip gradcam: checkpoint missing")
        return
    model = load_model("resnet50", ck, "cpu")
    engine = GradCAM(model, gradcam_target_module(model))
    items = [it for it in list_items("handpd_spiral", "test") if it[1] == 1][:1]
    path = items[0][0]
    base = load_resized(path, IMG_SIZE)
    cam_clean = engine(to_tensor([base]))

    cases = [("rotation", 5), ("perspective", 5), ("stroke_thinning", 3), ("jpeg", 5)]
    fig, axes = plt.subplots(3, len(cases) + 1, figsize=(7.2, 4.4))
    axes[0, 0].imshow(base)
    axes[0, 0].set_title("clean", fontsize=7)
    axes[1, 0].imshow(overlay_heatmap(base, cam_clean))
    axes[1, 0].set_title("clean Grad-CAM", fontsize=7)
    for j, (fam, lvl) in enumerate(cases, start=1):
        out, info = apply_corruption(base, fam, lvl, key=path)
        cam_c = engine(to_tensor([out]))
        aligned = warp_to_clean(cam_c, info.get("G"), (IMG_SIZE, IMG_SIZE))
        axes[0, j].imshow(out)
        axes[0, j].set_title(f"{fam} L{lvl}", fontsize=6.5)
        axes[1, j].imshow(overlay_heatmap(out, cam_c))
        axes[1, j].set_title("as computed", fontsize=6.5)
        axes[2, j].imshow(overlay_heatmap(base, aligned))
        axes[2, j].set_title("warped to clean frame", fontsize=6.5)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    save(fig, "fig6_gradcam_frames.png")
    engine.close()


def fig_attribution():
    p = TABLES_DIR / "table8_attribution.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2))
    width = 0.25
    labels_done = False
    for i, dtype in enumerate(("pdraw_spiral", "handpd_spiral")):
        sub = df[df.dataset == dtype]
        if sub.empty:
            continue
        x = np.arange(len(sub))
        for k, (col, lab) in enumerate([("mass_inner", "inner turn"),
                                        ("mass_mid", "middle"),
                                        ("mass_outer", "outer turn")]):
            axes[0].bar(x + (k - 1) * width, sub[col], width, label=lab)
        axes[1].bar(x + (i - 0.5) * 0.35, sub.thickness_bias, 0.35,
                    label=DATASET_LABEL[dtype])
        axes[2].bar(x + (i - 0.5) * 0.35, sub.faithfulness_gap, 0.35,
                    label=DATASET_LABEL[dtype])
        if not labels_done:
            axes[1].set_xticks(range(len(sub)))
            axes[1].set_xticklabels([MODEL_LABEL[m] for m in sub.model],
                                    rotation=45, ha="right", fontsize=5)
            labels_done = True
    axes[0].set_title("evidence mass by region", fontsize=7)
    axes[0].legend(frameon=False, fontsize=5)
    axes[1].set_title("stroke-thickness bias", fontsize=7)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[2].set_title("deletion gap (top - random)", fontsize=7)
    axes[2].axhline(0, color="k", lw=0.5)
    fig.tight_layout()
    save(fig, "fig7_attribution.png")


def main():
    fig_samples()
    fig_corruption_grid()
    fig_severity_curves()
    fig_heatmap()
    fig_scores()
    fig_gradcam()
    fig_attribution()


if __name__ == "__main__":
    main()
