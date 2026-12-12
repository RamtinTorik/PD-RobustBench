"""Dataset handling for PD-RobustBench v2.0.

Two public sources, four dataset-drawing configurations:

  PDRAW  ("Parkinson's Drawings", Kaggle release kmader/parkinsons-drawings)
         256x256 PNG, spiral + wave, classes healthy/parkinson.
  HandPD (Pereira et al. 2016) scanned ~720x708 JPG, spiral + meander.

Split policy (revised after peer review)
----------------------------------------
* The released PDRAW split is **not subject-disjoint**: the same subject codes
  (V01 ... V15) occur in the released training *and* test folders.  Evaluating
  on it therefore leaks subject identity and inflates performance.  PDRAW is
  consequently evaluated with **subject-wise 5-fold cross-validation**; the
  out-of-fold predictions of all folds are pooled for the reported metrics, so
  every image is scored exactly once by a model that never saw that subject.
* HandPD is split subject-wise 70/30 (no subject in both partitions) and the
  validation carve-out used for early stopping and threshold selection is
  **grouped by subject**, so no subject appears in both the training and the
  validation part of the training partition.
* Every function that needs randomness takes an explicit seed; the split is
  therefore identical for every model and every seed of the training run.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
from PIL import Image

from config import (RAW_DIR, IMG_SIZE, SEED, PDRAW_FOLDS, HANDPD_VAL_FRACTION)

LABELS = {"healthy": 0, "parkinson": 1, "control": 0, "patients": 1}
IMAGE_EXTS = (".png", ".jpg", ".jpeg")

_PDRAW_RE = re.compile(r"^(V\d{2})")


# --------------------------------------------------------------------------
# listing
# --------------------------------------------------------------------------
def available_datasets() -> list:
    """Keys of the prepared dataset types, e.g. ['handpd_meander', ...]."""
    keys = []
    if not RAW_DIR.exists():
        return keys
    for d in sorted(RAW_DIR.iterdir()):
        if d.is_dir() and (d / "test").exists():
            keys.append(d.name)
    return keys


def subject_of(path: str) -> str:
    """Subject identifier parsed from the file name.

    HandPD  ``0002-1.jpg``  -> ``0002``
    PDRAW   ``V01PE02.png`` -> ``V01``
    """
    stem = Path(path).stem
    m = _PDRAW_RE.match(stem)
    if m:
        return m.group(1)
    if "-" in stem:
        return stem.split("-")[0]
    return stem


def group_key(path: str, label: int) -> str:
    """Grouping key for subject-wise splitting: label + subject code.

    The label is part of the key because PDRAW reuses the same V-codes for the
    two classes (V01PE02 and V01HE02 are different recordings, not one person
    appearing in both classes).
    """
    return f"{label}:{subject_of(path)}"


def list_items(dataset_key: str, split: str) -> list:
    """Sorted [(path, label, subject)] for one split directory."""
    items = []
    root = RAW_DIR / dataset_key / split
    for cls in ("healthy", "parkinson"):
        label = LABELS[cls]
        d = root / cls
        if not d.exists():
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in IMAGE_EXTS:
                items.append((str(f), label, subject_of(str(f))))
    return items


def dataset_summary() -> str:
    lines = []
    for key in available_datasets():
        for split in ("train", "test"):
            items = list_items(key, split)
            n_pd = sum(1 for it in items if it[1] == 1)
            n_subj = len({group_key(p, y) for p, y, _ in items})
            lines.append(f"{key:16s} {split:5s}: {len(items):4d} images, "
                         f"{n_subj:3d} subject-groups ({n_pd} PD / "
                         f"{len(items) - n_pd} healthy)")
    return "\n".join(lines)


def audit_splits() -> list:
    """Check whether the *released* train/test partitions share subjects.

    Returns one row per dataset with the number of subject groups that appear
    in both partitions - the quantity that motivated the subject-wise CV.
    """
    rows = []
    for key in available_datasets():
        tr = {group_key(p, y) for p, y, _ in list_items(key, "train")}
        te = {group_key(p, y) for p, y, _ in list_items(key, "test")}
        rows.append({
            "dataset": key,
            "n_train_images": len(list_items(key, "train")),
            "n_test_images": len(list_items(key, "test")),
            "n_train_groups": len(tr), "n_test_groups": len(te),
            "n_shared_groups": len(tr & te),
            "shared_fraction_of_test": round(len(tr & te) / max(len(te), 1), 3),
        })
    return rows


# --------------------------------------------------------------------------
# splitting
# --------------------------------------------------------------------------
def _shuffled_groups(items, seed):
    """{group_key: [items]} with a deterministic shuffle of the group order."""
    rng = random.Random(seed)
    groups = {}
    for it in items:
        groups.setdefault(group_key(it[0], it[1]), []).append(it)
    keys = sorted(groups)
    rng.shuffle(keys)
    return groups, keys


def grouped_val_split(items, val_fraction: float = HANDPD_VAL_FRACTION,
                      seed: int = SEED):
    """Subject-grouped, label-stratified (train, val) split.

    Every subject (within its class) is assigned entirely to one side, so the
    validation set shares no subject with the training set (Reviewer 2).
    """
    groups, keys = _shuffled_groups(items, seed)
    by_label = {0: [], 1: []}
    for k in keys:
        by_label[groups[k][0][1]].append(k)
    train, val = [], []
    for label, ks in by_label.items():
        ks = ks[:]
        n_val = max(1, int(round(len(ks) * val_fraction)))
        for i, k in enumerate(ks):
            (val if i < n_val else train).extend(groups[k])
    return sorted(train), sorted(val)


def subject_folds(items, k: int = PDRAW_FOLDS, seed: int = SEED):
    """Subject-disjoint, label-stratified k-fold split.

    Returns [(train_items, test_items)] * k.  Used for PDRAW, whose released
    split is not subject-disjoint.
    """
    groups, keys = _shuffled_groups(items, seed)
    by_label = {0: [], 1: []}
    for key in keys:
        by_label[groups[key][0][1]].append(key)
    fold_of = {}
    for label, ks in by_label.items():
        for i, key in enumerate(ks):
            fold_of[key] = i % k
    folds = []
    for f in range(k):
        test = [it for it in items if fold_of[group_key(it[0], it[1])] == f]
        train = [it for it in items if fold_of[group_key(it[0], it[1])] != f]
        folds.append((sorted(train), sorted(test)))
    return folds


# --------------------------------------------------------------------------
# image access
# --------------------------------------------------------------------------
_RESIZE_CACHE: dict[str, np.ndarray] = {}


def load_resized(path: str, size: int = IMG_SIZE) -> np.ndarray:
    """RGB uint8 image resized to ``size`` x ``size`` (bicubic), cached.

    Caching matters: the benchmark re-uses the same test images for every
    corruption condition, and decoding them once removes ~40% of the wall time.
    """
    key = f"{path}|{size}"
    arr = _RESIZE_CACHE.get(key)
    if arr is None:
        with Image.open(path) as im:
            im = im.convert("RGB")
            if im.size != (size, size):
                im = im.resize((size, size), Image.BICUBIC)
            arr = np.array(im)
        _RESIZE_CACHE[key] = arr
    return arr


def clear_cache():
    _RESIZE_CACHE.clear()


def preload(paths, size: int = IMG_SIZE):
    for p in paths:
        load_resized(p, size)


# --------------------------------------------------------------------------
# PyTorch dataset (kept for training with augmentation)
# --------------------------------------------------------------------------
class DrawDataset:
    """Torch dataset over (path, label, subject) items.

    ``corruption`` is None (clean) or a (family, level) tuple; ``augment``
    enables the training-time augmentation used in the augmentation control arm.
    """

    def __init__(self, items, corruption=None, img_size: int = IMG_SIZE,
                 augment: bool = False):
        self.items = items
        self.corruption = corruption
        self.img_size = img_size
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        import torch
        import torchvision.transforms as T
        from corruptions import apply_corruption

        path, label, _subj = self.items[idx]
        arr = load_resized(path, self.img_size)
        if self.corruption is not None:
            arr, _ = apply_corruption(arr, self.corruption[0], self.corruption[1],
                                      key=path)
        img = Image.fromarray(arr)
        if self.augment:
            img = T.Compose([
                T.RandomAffine(degrees=25, translate=(0.05, 0.05), shear=10,
                               scale=(0.9, 1.1), interpolation=T.InterpolationMode.BILINEAR,
                               fill=255),
                T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.5))], p=0.3),
                T.ColorJitter(brightness=0.3, contrast=0.3),
            ])(img)
        x = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])(img)
        return x, label, path


def make_loader(items, corruption=None, shuffle=False, batch_size=16,
                seed: int = SEED, augment: bool = False):
    import torch
    from torch.utils.data import DataLoader
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(DrawDataset(items, corruption=corruption, augment=augment),
                      batch_size=batch_size, shuffle=shuffle, generator=g,
                      num_workers=0, pin_memory=False)
