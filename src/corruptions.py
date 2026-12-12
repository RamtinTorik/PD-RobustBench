"""Corruption functions for PD-RobustBench v2.0.

Seventeen corruption families, each with five *monotonic* severity levels
(severity 1 = mildest ... severity 5 = strongest), adapted to near-binary
black-ink-on-white hand-drawing images.

Families are grouped into three kinds:

  photometric  - acquisition/appearance variation (JPEG, blur, noise,
                 contrast, exposure, shadow, paper texture, resolution)
  geometric    - sheet placement (perspective, rotation, shear) and a
                 zoom-crop control that produces the *same* corner loss as
                 rotation without any rotation
  stroke       - corruption of the drawn content itself (thinning,
                 thickening, broken strokes, binarisation threshold shift)

Every function takes a uint8 HxWx3 RGB array and returns a uint8 array.
Reproducibility: random corruptions are seeded from a stable MD5 hash of
(family, severity, image key) - unlike Python's built-in ``hash()``, which is
salted per process and was therefore *not* reproducible across runs in v1.0.

Geometric corruptions additionally return the 3x3 forward coordinate map ``G``
(``corrupted(x) = clean(G^-1 x)``) so that Grad-CAM maps can be brought back
into the clean reference frame before they are compared (see ``warp_to_clean``).
"""
from __future__ import annotations

import hashlib
import io

import cv2
import numpy as np
from PIL import Image

from config import CORRUPTIONS, IMG_SIZE

__all__ = [
    "apply_corruption", "apply_probe", "corruption_names", "corruption_levels",
    "corruption_spec_rows", "warp_to_clean", "valid_mask_after_warp",
    "estimate_background", "condition_list", "describe_condition",
]

_ELLIPSE3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _rng(*parts) -> np.random.Generator:
    """Deterministic, process-independent RNG for a (family, level, key) triple."""
    key = "|".join(str(p) for p in parts).encode("utf-8")
    seed = int.from_bytes(hashlib.md5(key).digest()[:8], "little")
    return np.random.default_rng(seed)


def estimate_background(img: np.ndarray) -> int:
    """Median grey level of the 5-pixel image border = the paper background.

    Geometric corruptions fill newly exposed areas with this value instead of
    pure white, so the fill matches the actual scanned paper and does not
    introduce an artificial white-border distribution shift (Reviewer 1, #3).
    """
    band = 5
    border = np.concatenate([
        img[:band].reshape(-1, 3), img[-band:].reshape(-1, 3),
        img[:, :band].reshape(-1, 3), img[:, -band:].reshape(-1, 3),
    ])
    return int(np.median(border))


def _ink_mask(img: np.ndarray) -> np.ndarray:
    """Boolean mask of ink (dark) pixels via Otsu on the grey image."""
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    thr, _ = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return grey < thr


# --------------------------------------------------------------------------
# photometric corruptions
# --------------------------------------------------------------------------
def jpeg(img, q, **_):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(q))
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


def gaussian_blur(img, sigma, **_):
    return cv2.GaussianBlur(img, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma),
                            borderType=cv2.BORDER_REFLECT)


def gaussian_noise(img, sigma_grey, key=None, **_):
    rng = _rng("gaussian_noise", sigma_grey, key)
    noise = rng.normal(0.0, float(sigma_grey), size=img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def impulse_noise(img, p, key=None, **_):
    """Salt-and-pepper noise: a fraction ``p`` of pixels is set to 0 or 255."""
    rng = _rng("impulse_noise", p, key)
    out = img.copy()
    u = rng.random(img.shape[:2])
    salt = u < p / 2.0
    pepper = (u >= p / 2.0) & (u < p)
    out[salt] = 255
    out[pepper] = 0
    return out


def speckle_noise(img, sigma, key=None, **_):
    rng = _rng("speckle_noise", sigma, key)
    n = rng.normal(0.0, float(sigma), size=img.shape)
    return np.clip(img.astype(np.float32) * (1.0 + n), 0, 255).astype(np.uint8)


def contrast_reduction(img, factor, **_):
    out = img.astype(np.float32)
    mean = out.mean()
    out = (out - mean) * float(factor) + mean
    return np.clip(out, 0, 255).astype(np.uint8)


def underexposure(img, factor, **_):
    return np.clip(img.astype(np.float32) * float(factor), 0, 255).astype(np.uint8)


def shadow(img, min_factor, **_):
    """Diagonal illumination gradient, 1.0 at the lit corner -> min_factor."""
    h, w = img.shape[:2]
    gx = np.linspace(0.0, 1.0, w, dtype=np.float32)
    gy = np.linspace(0.0, 1.0, h, dtype=np.float32)
    grad = (gx[None, :] + gy[:, None]) / 2.0
    factor = 1.0 - grad * (1.0 - float(min_factor))
    return np.clip(img.astype(np.float32) * factor[..., None], 0, 255).astype(np.uint8)


def paper_texture(img, amplitude, key=None, **_):
    """Low-frequency multiplicative texture field (paper fibre / uneven stock)."""
    rng = _rng("paper_texture", amplitude, key)
    h, w = img.shape[:2]
    field = rng.normal(0.0, 1.0, size=(h // 8, w // 8)).astype(np.float32)
    field = cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC)
    field = cv2.GaussianBlur(field, (0, 0), sigmaX=w / 16.0)
    field /= (np.abs(field).max() + 1e-6)
    return np.clip(img.astype(np.float32) * (1.0 + float(amplitude) * field[..., None]),
                   0, 255).astype(np.uint8)


def low_resolution(img, target, **_):
    """Down-sample to ``target`` px and up-sample back (resolution loss)."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(target), int(target)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


# --------------------------------------------------------------------------
# geometric corruptions  (all return the forward map G)
# --------------------------------------------------------------------------
def _warp_affine(img, M, fill):
    h, w = img.shape[:2]
    G = np.eye(3, dtype=np.float64)
    G[:2] = M
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(fill,) * 3)
    return out, G


def perspective(img, frac, **_):
    h, w = img.shape[:2]
    d = float(frac) * min(h, w)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[0.15 * d, 0.90 * d],
                      [w - 0.60 * d, 0.25 * d],
                      [w - 0.10 * d, h - 0.50 * d],
                      [0.70 * d, h - 0.15 * d]])
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(estimate_background(img),) * 3)
    return out, M


def rotation(img, angle, **_):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle), 1.0)
    return _warp_affine(img, M, estimate_background(img))


def shear(img, angle_deg, **_):
    h, w = img.shape[:2]
    t = np.tan(np.deg2rad(float(angle_deg)))
    M = np.float32([[1, t, -t * h / 2.0], [0, 1, 0]])
    return _warp_affine(img, M, estimate_background(img))


def zoom_crop(img, factor, **_):
    """Centre zoom by ``factor`` (crop then resize): same corner loss as an
    equivalent rotation, with no rotation - the information-loss control."""
    h, w = img.shape[:2]
    s = float(factor)
    cx, cy = w / 2.0, h / 2.0
    M = np.float32([[s, 0, cx * (1 - s)], [0, s, cy * (1 - s)]])
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    G = np.eye(3, dtype=np.float64)
    G[:2] = M
    return out, G


# --------------------------------------------------------------------------
# stroke-level corruptions (content altering)
# --------------------------------------------------------------------------
def stroke_thinning(img, iterations, **_):
    """Thinning of dark strokes = max-filter (dilate) on the white-on-black sense."""
    return cv2.dilate(img, _ELLIPSE3, iterations=int(iterations))


def stroke_thickening(img, iterations, **_):
    return cv2.erode(img, _ELLIPSE3, iterations=int(iterations))


def broken_strokes(img, frac, key=None, **_):
    """Erase small discs over the strokes (tremor-like discontinuities)."""
    # the RNG is keyed on the image only, not on the severity, and the disc
    # positions are drawn from one fixed permutation.  Severity therefore adds
    # discs to the set already erased at the previous level, which makes the
    # distortion strictly monotone instead of merely monotone on average.
    rng = _rng("broken_strokes", 0, key)
    ink = _ink_mask(img)
    ys, xs = np.nonzero(ink)
    if len(ys) == 0:
        return img.copy()
    out = img.copy()
    fill = estimate_background(img)
    n_ink = len(ys)
    target = max(1, int(round(frac * n_ink)))
    radius = max(2, int(round(0.02 * img.shape[0])))
    area = np.pi * radius ** 2
    n_discs = max(1, int(round(target / area)))
    idx = rng.permutation(n_ink)[:min(n_discs, n_ink)]
    for i in idx:
        cv2.circle(out, (int(xs[i]), int(ys[i])), radius, (fill,) * 3, -1)
    return out


def binarization_shift(img, delta, **_):
    """Scanner binarisation with the threshold raised by ``delta`` grey levels.

    Pixels that are ink at the Otsu threshold but fall above the shifted
    threshold are reset to the paper level, so progressively more of the faint
    stroke outline is lost as severity grows.  The rest of the image is
    untouched, which keeps the distortion monotonic in PSNR.
    """
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    thr, _ = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink0 = grey < thr
    # a threshold set *too high* means a pixel must be darker to be called ink,
    # so the threshold used by the scanner is LOWER than the Otsu one and the
    # faint outer edge of the stroke drops out
    ink_now = grey < (thr - float(delta))
    removed = ink0 & ~ink_now
    bg_level = float(np.median(grey[~ink0])) if (~ink0).any() else 255.0
    out = img.copy()
    out[removed] = np.uint8(bg_level)
    return out


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------
_FUNCS = {
    "jpeg": jpeg, "gaussian_blur": gaussian_blur, "gaussian_noise": gaussian_noise,
    "impulse_noise": impulse_noise, "speckle_noise": speckle_noise,
    "contrast_reduction": contrast_reduction, "underexposure": underexposure,
    "shadow": shadow, "paper_texture": paper_texture,
    "low_resolution": low_resolution, "perspective": perspective,
    "rotation": rotation, "shear": shear, "zoom_crop": zoom_crop,
    "stroke_thinning": stroke_thinning, "stroke_thickening": stroke_thickening,
    "broken_strokes": broken_strokes, "binarization_shift": binarization_shift,
}

_GEOMETRIC = {"perspective", "rotation", "shear", "zoom_crop"}

_ARG = {
    "jpeg": "q", "gaussian_blur": "sigma", "gaussian_noise": "sigma_grey",
    "impulse_noise": "p", "speckle_noise": "sigma",
    "contrast_reduction": "factor", "underexposure": "factor",
    "shadow": "min_factor", "paper_texture": "amplitude",
    "low_resolution": "target", "perspective": "frac", "rotation": "angle",
    "shear": "angle_deg", "zoom_crop": "factor",
    "stroke_thinning": "iterations", "stroke_thickening": "iterations",
    "broken_strokes": "frac", "binarization_shift": "delta",
}


def corruption_names():
    return list(CORRUPTIONS)


def corruption_levels(name):
    return CORRUPTIONS[name]["levels"]


def apply_corruption(img: np.ndarray, name: str, level: int, key=None):
    """Apply ``name`` at severity ``level`` (1..5).

    Returns
    -------
    out : uint8 HxWx3
    info : dict with ``G`` (3x3 forward coordinate map or None), ``fill``
           (background fill used), ``family``, ``level``, ``param``.
    """
    if name not in CORRUPTIONS:
        raise ValueError(f"unknown corruption family: {name}")
    levels = CORRUPTIONS[name]["levels"]
    if not 1 <= int(level) <= len(levels):
        raise ValueError(f"level {level} out of range 1..{len(levels)} for {name}")
    param = levels[int(level) - 1]
    kwargs = {_ARG[name]: param, "key": key}
    res = _FUNCS[name](img, **kwargs)
    G = None
    if isinstance(res, tuple):
        out, G = res
    else:
        out = res
    info = {"family": name, "level": int(level), "param": param, "G": G,
            "fill": estimate_background(img),
            "kind": CORRUPTIONS[name]["kind"],
            "content_altering": CORRUPTIONS[name]["content_altering"]}
    return out, info


def apply_probe(img: np.ndarray, name: str):
    """Single-level probes (mirror, opposite rotation direction)."""
    if name == "mirror":
        return np.ascontiguousarray(img[:, ::-1]), {"G": None, "family": name,
                                                    "level": 1, "param": 1}
    if name == "rotation_neg":
        out, G = rotation(img, -25)
        return out, {"G": G, "family": name, "level": 1, "param": -25}
    raise ValueError(f"unknown probe: {name}")


# --------------------------------------------------------------------------
# Grad-CAM frame alignment
# --------------------------------------------------------------------------
def warp_to_clean(cam: np.ndarray, G, size=None, fill_value=np.nan) -> np.ndarray:
    """Bring a map computed on the corrupted canvas back to the clean frame.

    ``G`` is the forward coordinate map returned by ``apply_corruption``:
    corrupted(x) = clean(G^-1 x).  The corrupted map value at G x belongs to
    clean location x, so the aligned map is sampled with G and the inverse warp
    flag.
    """
    if G is None:
        return cam.copy()
    size = size or cam.shape[::-1]
    M = np.asarray(G, dtype=np.float64)[:2]
    aligned = cv2.warpAffine(cam.astype(np.float32), M, size,
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return aligned


def valid_mask_after_warp(G, size) -> np.ndarray:
    """Boolean mask (clean frame) of pixels whose corrupted counterpart is real
    image content, i.e. not filled-in border introduced by the warp."""
    if G is None:
        return np.ones(size[::-1], dtype=bool)
    M = np.asarray(G, dtype=np.float64)[:2]
    ones = np.ones((size[1], size[0]), dtype=np.float32)
    in_frame = cv2.warpAffine(ones, M, size, flags=cv2.INTER_NEAREST)
    real = in_frame > 0.999
    back = cv2.warpAffine(real.astype(np.float32), M, size,
                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    return back > 0.5


# --------------------------------------------------------------------------
# condition enumeration / spec table
# --------------------------------------------------------------------------
def condition_list(families=None):
    """[(family, level, param)] - the clean reference is handled separately."""
    fams = families or corruption_names()
    out = []
    for fam in fams:
        for lvl, param in enumerate(corruption_levels(fam), start=1):
            out.append((fam, lvl, param))
    return out


def describe_condition(family, level):
    if family == "clean":
        return "clean"
    spec = CORRUPTIONS[family]
    return f"{family} L{level} ({spec['levels'][level - 1]} {spec['unit']})"


def corruption_spec_rows():
    for fam, spec in CORRUPTIONS.items():
        for lvl, param in enumerate(spec["levels"], start=1):
            yield {
                "family": fam, "kind": spec["kind"],
                "content_altering": spec["content_altering"],
                "level": lvl, "parameter": param, "unit": spec["unit"],
                "description": spec["desc"],
            }
