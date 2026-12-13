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
import cv2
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
        ax.set_title(f"{fam.replace('_', ' ')} L3", fontsize=5.5)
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
        ax.set_title(fam.replace("_", " "), fontsize=6)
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
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 3.1), sharey=True)
    im = None
    for j, (ax, dtype) in enumerate(zip(axes, DATASETS)):
        sub = df[df.dataset == dtype]
        if sub.empty:
            ax.axis("off")
            continue
        piv = sub.pivot_table(index="model", columns="family",
                              values="rel_degradation")
        piv = piv.reindex([m for m in MODELS if m in piv.index])
        im = ax.imshow(piv.values, cmap="Reds", vmin=-0.1, vmax=0.6, aspect="auto")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([c.replace("_", " ") for c in piv.columns],
                           rotation=90, fontsize=5)
        # the model axis is shared, so it is labelled once, on the left panel,
        # where it cannot collide with the neighbouring heatmap
        ax.set_yticks(range(len(piv.index)))
        if j == 0:
            ax.set_yticklabels([MODEL_LABEL[m] for m in piv.index], fontsize=6)
        ax.set_title(DATASET_LABEL[dtype], fontsize=7)
        ax.tick_params(axis="y", length=0)
    # The colourbar gets its own axis outside the gridspec.  Attaching it to
    # ``ax=axes`` made matplotlib steal width from the last panel, which put
    # the bar on top of the rightmost family column (zoom crop) of
    # HandPD-meander; an explicit cax with a reserved right margin cannot.
    fig.subplots_adjust(left=0.105, right=0.845, top=0.90, bottom=0.30,
                        wspace=0.12)
    if im is not None:
        cax = fig.add_axes([0.872, 0.30, 0.011, 0.60])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("relative degradation", fontsize=6)
        cb.ax.tick_params(labelsize=5.5, length=2, width=0.4)
        cb.outline.set_linewidth(0.4)
    save(fig, "fig4_degradation_heatmap.png")


def fig_scores():
    p = TABLES_DIR / "table6_scores.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    # a fixed model order on the y axis for every panel: sorting each panel
    # independently while sharing the axis would print one panel's labels on
    # all four, which is what made the previous version wrong
    order = [m for m in MODELS]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
    for j, (ax, dtype) in enumerate(zip(axes, DATASETS)):
        sub = df[df.dataset == dtype].set_index("model").reindex(order).dropna(
            subset=["PRS_P"]).reset_index()
        if sub.empty:
            ax.axis("off")
            continue
        y = np.arange(len(sub))
        ax.errorbar(sub.PRS_P, y,
                    xerr=[sub.PRS_P - sub.PRS_P_lo, sub.PRS_P_hi - sub.PRS_P],
                    fmt="o", ms=3.5, lw=0.8, capsize=2, color="#333333")
        ax.set_yticks(y)
        if j == 0:
            ax.set_yticklabels([MODEL_LABEL[m] for m in sub.model], fontsize=6.5)
        ax.set_title(DATASET_LABEL[dtype], fontsize=7)
        ax.set_xlim(30, 100)
        ax.set_ylim(-0.6, len(sub) - 0.4)
        ax.grid(axis="x", alpha=0.25, lw=0.4)
    fig.supxlabel("PRS-P  (mean corrupted balanced accuracy \u00d7 100)",
                  fontsize=7, y=0.02)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig5_robustness_scores.png")


def _ink_canvas(img):
    """White canvas with the drawing's ink in dark grey.

    The two map rows of Figure 6 are drawn on this identical canvas, so the only
    thing that can differ between them is the reference frame of the map.  Drawn
    over the photographs instead, the paper tint and the amount of remaining ink
    change the apparent colour of a zero-valued map pixel and look like a
    warping artefact that is not there.
    """
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    thr, _ = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    canvas = np.full_like(img, 255)
    canvas[grey < thr] = 60
    return canvas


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
    canvas = _ink_canvas(base)
    cam_clean = engine(to_tensor([base]))

    cases = [("rotation", 5), ("perspective", 5), ("stroke_thinning", 3), ("jpeg", 5)]
    fig, axes = plt.subplots(3, len(cases) + 1, figsize=(7.2, 4.4))
    axes[0, 0].imshow(base)
    axes[0, 0].set_title("clean input", fontsize=7)
    axes[1, 0].imshow(overlay_heatmap(canvas, cam_clean, alpha=0.55))
    axes[1, 0].set_title("clean Grad-CAM", fontsize=7)
    axes[2, 0].axis("off")
    for j, (fam, lvl) in enumerate(cases, start=1):
        out, info = apply_corruption(base, fam, lvl, key=path)
        cam_c = engine(to_tensor([out]))
        G = info.get("G")
        aligned = warp_to_clean(cam_c, G, (IMG_SIZE, IMG_SIZE))
        if G is None:
            # no geometric transform: the aligned map must be bit-identical, and
            # the figure asserts it instead of leaving the reader to guess
            assert np.abs(aligned - cam_c).max() < 1e-6, fam
        axes[0, j].imshow(out)
        axes[0, j].set_title(f"{fam.replace('_', ' ')} L{lvl}", fontsize=6.5)
        axes[1, j].imshow(overlay_heatmap(canvas, cam_c, alpha=0.55))
        axes[1, j].set_title("as computed", fontsize=6.5)
        axes[2, j].imshow(overlay_heatmap(canvas, aligned, alpha=0.55))
        axes[2, j].set_title("warped to clean frame" if G is not None
                             else "identity: no warp needed", fontsize=6.5)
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
    # one column per configuration, one row per metric: every configuration is
    # shown, no panel overlaps another, and each axis carries its own model
    # labels so no shared-axis mislabelling is possible
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.4), sharey="row",
                             gridspec_kw={"height_ratios": [1.15, 1, 1]})
    short = {m: MODEL_LABEL[m].replace("EfficientNet-B0", "EffNet-B0")
             .replace("MobileNetV3-Large", "MobileNetV3") for m in MODELS}
    for j, dtype in enumerate(DATASETS):
        sub = df[df.dataset == dtype].set_index("model").reindex(
            [m for m in MODELS if m in set(df[df.dataset == dtype].model)])
        sub = sub.dropna(subset=["mass_inner"])
        if sub.empty:
            for i in range(3):
                axes[i, j].axis("off")
            continue
        x = np.arange(len(sub))
        bottom = np.zeros(len(sub))
        for col, lab, colr in (("mass_inner", "inner third", "#c6dbef"),
                               ("mass_mid", "middle third", "#6baed6"),
                               ("mass_outer", "outer third", "#2171b5")):
            axes[0, j].bar(x, sub[col].values, 0.7, bottom=bottom, label=lab,
                           color=colr, edgecolor="white", lw=0.4)
            bottom += sub[col].values
        axes[0, j].set_title(DATASET_LABEL[dtype], fontsize=7)
        if j == 0:
            axes[0, j].set_ylabel("map mass on ink", fontsize=7)
        axes[1, j].bar(x, sub.thickness_bias.values, 0.6, color="#333333")
        axes[1, j].axhline(0, color="k", lw=0.6)
        if j == 0:
            axes[1, j].set_ylabel("thickness bias (px)", fontsize=7)
        axes[2, j].bar(x, sub.faithfulness_gap.values, 0.6, color="#807dba")
        axes[2, j].axhline(0, color="k", lw=0.6)
        if j == 0:
            axes[2, j].set_ylabel("deletion gap", fontsize=7)
        for i in range(3):
            axes[i, j].set_xticks(x)
            axes[i, j].set_xticklabels([short[m] for m in sub.index],
                                       rotation=45, ha="right", fontsize=5.5)
            axes[i, j].tick_params(axis="x", length=2)
    # row scales are shared, so they are set once from the full data range:
    # a per-panel autoscale would make a 0.006 px thickness bias look as large
    # as a 0.03 px one, and clipping the shared axis would hide a bar
    tot = (df.mass_inner + df.mass_mid + df.mass_outer)
    axes[0, 0].set_ylim(0, float(tot.max()) * 1.12)
    tb = df.thickness_bias
    axes[1, 0].set_ylim(float(tb.min()) - 0.005, float(tb.max()) + 0.005)
    fg = df.faithfulness_gap
    axes[2, 0].set_ylim(float(fg.min()) - 0.03, float(fg.max()) + 0.03)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               fontsize=6.5, bbox_to_anchor=(0.5, 1.005))
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.6, w_pad=0.4)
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
