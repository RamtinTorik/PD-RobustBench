"""Central configuration for PD-RobustBench (v2.0).

This module is the single source of truth for paths, seeds, the corruption
benchmark specification, and the scoring definitions used in the revised
manuscript (manuscript ID 175823, major revision).

Design notes that answer specific reviewer requests
---------------------------------------------------
* Every corruption family is *monotonic* in severity: severity 1 is always the
  mildest and severity 5 the strongest.  Families that previously mixed two
  directions (contrast/brightness factors 0.5 ... 1.5, rotation angles
  -5 ... +25 deg) are replaced by one-directional families, and the opposite
  direction is reported as a separate *probe* instead of being folded into the
  severity scale.
* All parameters are given with explicit units, and the pipeline order is fixed
  (see ``PIPELINE_ORDER``), so severities are reproducible across studies.
* Three corruption *kinds* are distinguished: photometric, geometric and
  stroke-level.  Stroke-level families change the drawn content itself and are
  therefore analysed separately from nuisance (acquisition) variation.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
BENCH_DIR = RESULTS_DIR / "bench"          # per-config metric tables
PRED_DIR = RESULTS_DIR / "predictions"     # per-config per-image probabilities
XAI_DIR = RESULTS_DIR / "xai"              # Grad-CAM stability tables
CKPT_DIR = PROJECT_ROOT / "checkpoints"

# --------------------------------------------------------------------------
# Reproducibility / training
# --------------------------------------------------------------------------
SEED = 42
SEEDS = (42, 43, 44)          # seeds for the seed-variability analysis
IMG_SIZE = 224
BATCH_SIZE = 16
HEAD_EPOCHS = 100             # stage 1: head on cached frozen features
HEAD_PATIENCE = 15
HEAD_LR = 1e-3
FT_EPOCHS = 10                # stage 2: light fine-tune of the last block
FT_PATIENCE = 4
FT_BACKBONE_LR = 1e-5
FT_HEAD_LR = 1e-4
VAL_FRACTION = 0.2

# PDRAW is evaluated with subject-wise 5-fold cross-validation, because the
# released Kaggle split is *not* subject-disjoint (see data.py).  HandPD keeps
# the subject-wise 70/30 split with a subject-wise validation carve-out.
PDRAW_FOLDS = 5
HANDPD_VAL_FRACTION = 0.2

MODELS = ["resnet50", "vgg16", "efficientnet_b0", "mobilenet_v3_large"]
MODEL_LABEL = {
    "resnet50": "ResNet50",
    "vgg16": "VGG16",
    "efficientnet_b0": "EfficientNet-B0",
    "mobilenet_v3_large": "MobileNetV3-Large",
}
DATASET_LABEL = {
    "pdraw_spiral": "PDRAW-spiral",
    "pdraw_wave": "PDRAW-wave",
    "handpd_spiral": "HandPD-spiral",
    "handpd_meander": "HandPD-meander",
}
DATASETS = list(DATASET_LABEL)

# --------------------------------------------------------------------------
# Corruption benchmark (17 families x 5 monotonic severities)
# --------------------------------------------------------------------------
# kind: "photometric" | "geometric" | "stroke"
# content_altering: True when the corruption changes the drawn content itself
#   (stroke geometry) rather than only the acquisition appearance.  These are
#   analysed separately because a performance drop under them is *expected*
#   and reflects information loss, not only sensitivity to nuisance variation.
CORRUPTIONS = {
    "jpeg": dict(
        levels=[90, 70, 50, 30, 10], unit="JPEG quality factor",
        kind="photometric", content_altering=False,
        desc="JPEG re-encoding at decreasing quality"),
    "gaussian_blur": dict(
        levels=[0.5, 1.0, 1.5, 2.0, 2.5], unit="Gaussian sigma (px)",
        kind="photometric", content_altering=False,
        desc="Isotropic Gaussian blur (sigma in pixels, 0.8% of the 224 px canvas per step)"),
    "gaussian_noise": dict(
        levels=[4.0, 8.0, 12.0, 16.0, 20.0], unit="sigma (grey levels, 0-255)",
        kind="photometric", content_altering=False,
        desc="Additive white Gaussian noise in grey levels"),
    "impulse_noise": dict(
        levels=[0.002, 0.005, 0.01, 0.02, 0.05], unit="corrupted-pixel fraction",
        kind="photometric", content_altering=False,
        desc="Salt-and-pepper (impulse) noise"),
    "speckle_noise": dict(
        levels=[0.02, 0.05, 0.08, 0.12, 0.16], unit="multiplicative sigma",
        kind="photometric", content_altering=False,
        desc="Multiplicative speckle noise, x*(1+n), n~N(0,sigma^2)"),
    "contrast_reduction": dict(
        levels=[0.85, 0.70, 0.55, 0.40, 0.25], unit="contrast factor",
        kind="photometric", content_altering=False,
        desc="Mean-centred contrast reduction (factor<1 in every level)"),
    "underexposure": dict(
        levels=[0.90, 0.80, 0.70, 0.60, 0.50], unit="brightness factor",
        kind="photometric", content_altering=False,
        desc="Uniform underexposure (factor<1 in every level)"),
    "shadow": dict(
        levels=[0.85, 0.70, 0.55, 0.42, 0.30],
        unit="brightness at the darkest corner",
        kind="photometric", content_altering=False,
        desc="Diagonal illumination gradient across the sheet"),
    "perspective": dict(
        levels=[0.02, 0.04, 0.06, 0.08, 0.10], unit="corner displacement (fraction of min(h,w))",
        kind="geometric", content_altering=False,
        desc="Projective warp of the sheet (same canvas, background fill)"),
    "rotation": dict(
        levels=[5, 10, 15, 20, 25], unit="rotation angle (deg, counter-clockwise)",
        kind="geometric", content_altering=False,
        desc="In-plane rotation about the image centre, same canvas"),
    "shear": dict(
        levels=[3, 6, 9, 12, 15], unit="shear angle (deg, horizontal)",
        kind="geometric", content_altering=False,
        desc="Horizontal shear, i.e. an angle-changing transform"),
    "zoom_crop": dict(
        levels=[1.05, 1.10, 1.15, 1.20, 1.25], unit="linear zoom factor",
        kind="geometric", content_altering=True,
        desc="Centre zoom-crop control: same corner loss as rotation, no rotation"),
    "stroke_thinning": dict(
        levels=[1, 2, 3, 4, 5], unit="morphological erosion iterations",
        kind="stroke", content_altering=True,
        desc="Stroke thinning (erosion with a 3x3 ellipse)"),
    "stroke_thickening": dict(
        levels=[1, 2, 3, 4, 5], unit="morphological dilation iterations",
        kind="stroke", content_altering=True,
        desc="Stroke thickening (dilation with a 3x3 ellipse)"),
    "broken_strokes": dict(
        levels=[0.01, 0.02, 0.035, 0.06, 0.10], unit="fraction of ink pixels erased",
        kind="stroke", content_altering=True,
        desc="Random stroke discontinuities (disc erasure, tremor-like breaks)"),
    "binarization_shift": dict(
        levels=[8, 16, 24, 32, 40], unit="Otsu threshold offset (grey levels)",
        kind="stroke", content_altering=True,
        desc="Global binarization threshold shift (scanner threshold change)"),
    "low_resolution": dict(
        levels=[128, 96, 64, 48, 32], unit="intermediate resolution (px)",
        kind="photometric", content_altering=True,
        desc="Down-sample then up-sample (sensor/scanner resolution loss)"),
    "paper_texture": dict(
        levels=[0.03, 0.06, 0.10, 0.15, 0.20], unit="texture amplitude",
        kind="photometric", content_altering=False,
        desc="Low-frequency multiplicative paper texture / fibre pattern"),
}

# Families used for the *core* protocol (seed-variability analysis and the
# augmentation control) to bound compute: the eight families that were already
# in v1.0, re-parameterised monotonically.
CORE_FAMILIES = ["jpeg", "gaussian_blur", "gaussian_noise", "contrast_reduction",
                 "underexposure", "shadow", "perspective", "rotation"]

# Single-level *probes* (not part of the severity sweep, not part of any score).
PROBES = {
    "mirror": dict(level=1, unit="horizontal flip", kind="geometric",
                   desc="Mirroring probe (handedness / stroke-direction invariance)"),
    "rotation_neg": dict(level=1, unit="-25 deg (clockwise)", kind="geometric",
                         desc="Opposite rotation direction at the strongest severity"),
}

PIPELINE_ORDER = (
    "1. read image as RGB uint8 (original resolution)",
    "2. resize to 224x224, bicubic (identical to training preprocessing)",
    "3. apply ONE corruption in uint8 [0,255] space on the 224x224 canvas",
    "4. convert to float, divide by 255, normalise with ImageNet mean/std",
)
# Background fill for geometric corruptions is the per-image median of the
# 5-pixel image border (not pure white), so the fill matches the actual paper
# background and does not create an artificial white-border distribution shift.

# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
# The composite score is *absolute*, not relative: it averages the performance
# actually achieved under corruption.  A weak model can no longer earn a high
# score by degrading little from a low baseline.
PRS_COMPONENTS = ("balanced_accuracy", "f1", "explanation_stability")
PRS_WEIGHTS = (0.5, 0.3, 0.2)      # reference weights (Dirichlet sensitivity in prs.py)
DIRICHLET_ALPHA = (1.0, 1.0, 1.0)
DIRICHLET_DRAWS = 2000

# XAI subset: balanced sample of test images per dataset (all of them for PDRAW)
XAI_N_PER_CLASS = 5
XAI_TOP_FRACTION = 0.2
N_BOOT = 2000

for _d in (RAW_DIR, RESULTS_DIR, FIGURES_DIR, TABLES_DIR, BENCH_DIR, PRED_DIR,
           XAI_DIR, CKPT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
