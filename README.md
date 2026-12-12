# PD-RobustBench (v2.0)

A reproducible benchmark for how much deep-learning Parkinson's disease (PD)
screening from hand-drawn images degrades under realistic acquisition
corruption, and for how much their Grad-CAM explanations move when the input
changes.

v2.0 is the peer-review revision of the benchmark reported in manuscript
ID 175823 (*Middle East Journal of Rehabilitation and Health Studies*). It
changes the corruption design, the evaluation split, the explanation-stability
measurement and the scoring; everything below reflects the revised protocol.

```
PDRAW (spiral, wave)  +  HandPD (spiral, meander)
        |
        v
4 ImageNet backbones  (ResNet50, VGG16, EfficientNet-B0, MobileNetV3-Large)
   frozen backbone -> light head -> last-block fine-tune
   subject-grouped validation, subject-wise evaluation splits
        |
        v
18 corruption families x 5 monotonic severities (90 conditions)
   + 2 single-level probes (mirror, opposite rotation)
   + frame-aligned Grad-CAM comparison
        |
        +--> balanced accuracy / F1 / ROC-AUC / AP  (clean + every condition)
        +--> explanation stability (Spearman, Pearson, SSIM, IoU@20%)
        +--> subject-level cluster bootstrap CIs, paired tests, Holm correction
        +--> PRS-P (absolute predictive robustness), ES, PRS-C + Dirichlet ranks
```

## What changed relative to v1.0, and why

| Area | v1.0 | v2.0 | Reason |
|---|---|---|---|
| Evaluation split (PDRAW) | released Kaggle train/test | subject-wise 5-fold CV, out-of-fold pooling | the released split shares **every** test subject with training (`results/tables/table1_datasets.csv`) |
| Validation split | image-level stratified | subject-grouped | no subject in both train and validation |
| Severity scale | contrast/brightness 0.5 ... 1.5, rotation -5 ... +25 deg | one-directional, monotonic families | "severity 1 mildest ... 5 strongest" is now literally true and verified in PSNR |
| Corruption set | 8 families | 18 families (impulse, speckle, stroke thinning/thickening, broken strokes, binarisation shift, resolution, paper texture, shear) | near-binary line drawings need stroke-level and non-Gaussian noise models |
| Noise scale | "sigma 0.01-0.12 of 255" | sigma in grey levels, PSNR/SSIM reported per condition | severities are comparable across studies |
| Geometric handling | undocumented, white borders | documented order, background-matched fill, `zoom_crop` information-loss control | separates orientation sensitivity from corner loss |
| Grad-CAM comparison | raw maps | inverse-warped to the clean frame + validity mask; unaligned reported alongside | removes coordinate displacement from the stability measure |
| Score | relative degradation, fixed weights | absolute PRS-P, ES, PRS-C + Dirichlet weight sampling, Kendall tau | the old score rewarded weak models |
| Inference | point estimates | subject-level cluster bootstrap, paired tests, Holm | small, clustered samples |
| Reproduction | `data.py` had a syntax error; RNG seeded with salted `hash()` | imports cleanly, MD5-seeded generators | the published code could not be imported |

## Repository layout

```
src/
  config.py             paths, seeds, the 18-family corruption specification, score definitions
  corruptions.py        corruption functions, forward coordinate maps, CAM re-warping
  data.py               dataset listing, subject parsing, grouped / folded splits, split audit
  models.py             four backbones, Grad-CAM target layers, checkpoint naming
  metrics.py            metrics, subject-level cluster bootstrap, paired tests, Holm
  train.py              two-stage training, subject-grouped validation, augmentation arm
  run_benchmark.py      clean + 90 corrupted conditions + probes -> per-image probabilities
  xai_benchmark.py      frame-aligned Grad-CAM stability, region/thickness attribution, deletion test
  corruption_stats.py   per-severity PSNR / SSIM / ink change + monotonicity assertion
  prs.py                PRS-P, ES, PRS-C, Dirichlet rank stability, Kendall tau
  analyze.py            every manuscript table from the stored probabilities
  make_tables.py        renders the tables as markdown + every number quoted in the text
  make_figures.py       every manuscript figure
  build_queues.py       builds 4 balanced, dependency-safe job queues
  build_aug_queue.py    queues the augmentation-control arm on the full 90-condition suite
  run_queue.py          queue driver (skips finished tasks, so runs are resumable)
  recompute_family.py   recomputes one corruption family in every stored .npz
                        (used when a single corruption implementation changes)
tests/
  test_invariants.py    determinism, PSNR monotonicity, coordinate maps, subject
                        parsing, split disjointness, score bounds
results/
  predictions/          per-configuration .npz with per-image probabilities (all conditions)
  bench/                per-configuration metric tables
  xai/                  stability and attribution tables
  tables/               manuscript tables (CSV) + digest.txt
  figures/              manuscript figures
  queues/, logs/        job queues and per-task logs
  v1_archive/           results of the previous version, kept for traceability
```

## Setup

```bash
python -m pip install -r requirements.txt
```

Python 3.10+ and PyTorch (a CPU build is sufficient: the full benchmark runs on
8 CPU cores).

## Datasets

| Key | Source | Content | Split used |
|---|---|---|---|
| `pdraw_spiral`, `pdraw_wave` | [Kaggle: parkinsons-drawings](https://www.kaggle.com/datasets/kmader/parkinsons-drawings) | 256x256 PNG, 102 images per type | subject-wise 5-fold CV (the released split is not subject-disjoint) |
| `handpd_spiral`, `handpd_meander` | [HandPD, UNESP](https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/) | ~720x708 JPG, 92 subjects | subject-wise 70/30 (260 train / 108 test images) |

Place the data in `data/raw/<dataset>_<dtype>/{train,test}/{healthy,parkinson}/`.
`python -c "from data import audit_splits; print(audit_splits())"` reproduces the
split audit that motivated the subject-wise cross-validation.

## Reproducing the paper

```bash
cd src
python corruption_stats.py         # Table 2 + monotonicity check
python build_queues.py             # 4 dependency-safe queues
python run_queue.py ../results/queues/q1.json --threads 2   # ... q2, q3, q4
python xai_benchmark.py --dtype handpd_spiral --model resnet50 --probes   # per config
python analyze.py                  # all tables + digest.txt
python make_tables.py              # tables as markdown + facts.md (every quoted number)
python make_figures.py             # all figures
```

The four queues can be run in parallel (2 threads each on an 8-core machine).
Every task skips itself when its output already exists, so an interrupted run is
resumed by simply re-running the same command.

The invariants that the manuscript relies on are checked by

```bash
python tests/test_invariants.py
```

which asserts that corruption is bit-for-bit reproducible, that PSNR falls
monotonically with severity in every family, that the forward coordinate maps
round-trip through the CAM re-warp, that subject parsing and the grouped split
are disjoint, and that the scores stay in range.

## Notes on reproducibility

* Corruption randomness is seeded from an MD5 hash of
  `(family, severity, image)`. Python's built-in `hash()` is salted per process
  and was **not** reproducible across runs in v1.0.
* All images are resized to 224x224 (bicubic) *before* the corruption is
  applied, so severity parameters refer to the network's input resolution.
* Geometric corruptions fill newly exposed pixels with the per-image median of
  the 5-pixel border (the paper background), not with pure white.
* The Grad-CAM target layer is the last convolutional stage of each backbone
  (7x7 map at 224 px input).

## License / data

The source code is released for research use. PDRAW and HandPD are third-party
datasets and are **not** redistributed here; please obtain them from the
original repositories and respect their licences (PDRAW: CC BY-NC-ND 4.0).
