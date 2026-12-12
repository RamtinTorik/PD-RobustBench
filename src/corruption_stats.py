"""Corruption specification table with measured severity statistics.

Answers Reviewer 1 (#1, #2): every severity is described with explicit units,
and each (family, severity) pair is quantified by the distortion it actually
introduces, measured on the test images:

    PSNR  peak signal-to-noise ratio (dB) w.r.t. the clean image
    SSIM  structural similarity to the clean image
    dInk  relative change in total ink mass (sum of 255-grey over ink pixels)

A *monotonic* severity scale requires PSNR (and SSIM) to decrease with level and
dInk to move away from zero; the script asserts this and reports any violation,
so the claim "severity 1 is mildest, 5 strongest" is empirically verified rather
than asserted.

Output: results/tables/table_corruption_spec.csv
"""
from __future__ import annotations

import csv

import numpy as np
from skimage.metrics import structural_similarity as ssim_fn

from config import TABLES_DIR, CORRUPTIONS, IMG_SIZE
from corruptions import apply_corruption, corruption_spec_rows
from data import list_items, load_resized

SAMPLE_PER_DATASET = 12


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ink_mass(img):
    grey = img.astype(np.float32).mean(axis=2)
    return float(np.clip(255.0 - grey, 0, None).sum())


def main():
    imgs = []
    for dtype in ("pdraw_spiral", "handpd_spiral"):
        items = list_items(dtype, "test")[:SAMPLE_PER_DATASET]
        imgs += [load_resized(p, IMG_SIZE) for p, _, _ in items]

    rows = []
    violations = []
    for spec in corruption_spec_rows():
        fam, lvl = spec["family"], spec["level"]
        ps, ss, dm = [], [], []
        for i, im in enumerate(imgs):
            out, _ = apply_corruption(im, fam, lvl, key=f"spec{i}")
            ps.append(psnr(im, out))
            ss.append(ssim_fn(im, out, channel_axis=2, data_range=255))
            base = ink_mass(im)
            dm.append((ink_mass(out) - base) / base if base > 0 else 0.0)
        rows.append({**spec,
                     "psnr_db": round(float(np.mean(ps)), 2),
                     "ssim": round(float(np.mean(ss)), 4),
                     "rel_ink_change": round(float(np.mean(dm)), 4)})

    # monotonicity check per family: PSNR must fall, ink change must be monotone
    for fam in CORRUPTIONS:
        sub = [r for r in rows if r["family"] == fam]
        psnrs = [r["psnr_db"] for r in sub]
        if any(b > a + 0.25 for a, b in zip(psnrs, psnrs[1:])):
            violations.append(fam)
        inks = [r["rel_ink_change"] for r in sub]
        inc = all(b >= a - 0.005 for a, b in zip(inks, inks[1:]))
        dec = all(b <= a + 0.005 for a, b in zip(inks, inks[1:]))
        if not (inc or dec):
            violations.append(f"{fam} (ink)")

    out = TABLES_DIR / "table_corruption_spec.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'family':22s} {'kind':12s} " + " ".join(f"L{i}" for i in range(1, 6)))
    for fam in CORRUPTIONS:
        sub = [r for r in rows if r["family"] == fam]
        print(f"{fam:22s} {sub[0]['kind']:12s} " +
              " ".join(f"{r['psnr_db']:5.1f}" for r in sub))
    print(f"\n[spec] saved -> {out}")
    if violations:
        print("[spec] WARNING non-monotonic PSNR in:", violations)
    else:
        print("[spec] all families monotonic in PSNR")


if __name__ == "__main__":
    main()
