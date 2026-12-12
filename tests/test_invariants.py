"""Smoke tests for the benchmark invariants that the manuscript relies on.

Run with:  python -m pytest tests/ -q      (or: python tests/test_invariants.py)

These are the properties that, if they silently broke, would invalidate a
reported number: deterministic corruption, monotonic severity, subject-disjoint
splits, and a correct Grad-CAM frame warp.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import CORRUPTIONS, IMG_SIZE          # noqa: E402
from corruptions import (apply_corruption, warp_to_clean,          # noqa: E402
                         valid_mask_after_warp, corruption_spec_rows)
from data import subject_of, grouped_val_split, subject_folds, group_key  # noqa: E402
from prs import composite_score, kendall_tau                      # noqa: E402


def _img(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((IMG_SIZE, IMG_SIZE, 3), 250, np.uint8)
    # a dark spiral-like arc
    for t in np.linspace(0, 6 * np.pi, 4000):
        r = 10 + 8 * t
        y = int(110 + r * np.cos(t) / 3.0)
        x = int(110 + r * np.sin(t) / 3.0)
        if 1 <= y < IMG_SIZE - 1 and 1 <= x < IMG_SIZE - 1:
            img[y - 1:y + 2, x - 1:x + 2] = 30
    return img


def test_deterministic():
    a = _img()
    for fam in CORRUPTIONS:
        x1, _ = apply_corruption(a, fam, 3, key="img1")
        x2, _ = apply_corruption(a, fam, 3, key="img1")
        assert np.array_equal(x1, x2), f"{fam} is not deterministic"
        y, _ = apply_corruption(a, fam, 3, key="img2")
        # different image key may differ (noise families) but must not crash
        assert y.shape == a.shape


def test_monotone_psnr():
    a = _img(1).astype(np.float64)
    for fam in CORRUPTIONS:
        psnrs = []
        for lvl in range(1, 6):
            out, _ = apply_corruption(a.astype(np.uint8), fam, lvl, key="m")
            mse = np.mean((a - out.astype(np.float64)) ** 2)
            psnrs.append(10 * np.log10(255.0 ** 2 / max(mse, 1e-9)))
        # allow a small tolerance for quantisation at the mild end
        assert all(b <= a_ + 0.5 for a_, b in zip(psnrs, psnrs[1:])), \
            f"{fam} PSNR not monotone: {np.round(psnrs, 2)}"


def test_geometric_maps():
    a = _img(2)
    for fam in ("rotation", "perspective", "shear", "zoom_crop"):
        out, info = apply_corruption(a, fam, 3, key="g")
        assert info["G"] is not None, f"{fam} must return a coordinate map"
        mask = valid_mask_after_warp(info["G"], (IMG_SIZE, IMG_SIZE))
        assert 0.0 < mask.mean() <= 1.0
    # warping a map with G = identity must be a no-op
    cam = np.random.default_rng(0).random((IMG_SIZE, IMG_SIZE))
    same = warp_to_clean(cam, np.eye(3))
    assert np.allclose(cam, same, atol=1e-5)


def test_subject_parsing():
    assert subject_of("0002-1.jpg") == "0002"
    assert subject_of("V01PE02.png") == "V01"
    assert group_key("V01PE02.png", 1) != group_key("V01HE02.png", 0)


def test_grouped_split_disjoint():
    items = [(f"p{i}.png", i % 2, f"s{i}") for i in range(40)]
    tr, va = grouped_val_split(items, 0.25, seed=1)
    assert not ({group_key(p, y) for p, y, _ in tr} &
                {group_key(p, y) for p, y, _ in va})
    folds = subject_folds(items, k=4, seed=1)
    seen = [group_key(p, y) for _, te in folds for p, y, _ in te]
    assert len(seen) == len(set(seen)) == len(items)


def test_scores():
    bacc = np.array([[0.8, 0.7], [0.5, 0.4]])
    f1 = np.array([[0.8, 0.7], [0.5, 0.4]])
    es = np.array([[0.6, 0.5], [0.4, 0.3]])
    hi = composite_score(bacc[0], f1[0], es[0])
    lo = composite_score(bacc[1], f1[1], es[1])
    assert hi > lo, "the composite must prefer the better model"
    assert kendall_tau([1, 2, 3], [1, 2, 3]) == 1.0
    assert kendall_tau([1, 2, 3], [3, 2, 1]) == -1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
