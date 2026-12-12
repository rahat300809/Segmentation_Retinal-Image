"""Dataset loaders with official / documented splits.

Review items addressed
----------------------
M2  DRIVE is loaded with its official 20 train / 20 test split. The Kaggle
    mirror used in the notebook ("andrewmvd/drive-...") ships the test images
    WITHOUT manual annotations, which is why the notebook fell back to 5-fold CV
    on the training images. Download the official archive from
    https://drive.grand-challenge.org (it contains test/1st_manual) and point
    ``root`` at it. ``split="cv"`` keeps the old 5-fold protocol for the
    supplement.
M6  Every record is returned at its NATIVE resolution. Ground truth is never
    resized. If a network needs smaller inputs, resize the image, predict, and
    upsample the probability map back (see ``vesselrepair.uncertainty``).
    CHASE_DB1 has no FOV masks; ``make_fov_mask`` builds them and the method is
    stated so it can be reported.

Each loader returns a list of :class:`Record`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image
from scipy import ndimage

IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".ppm", ".gif", ".bmp")


@dataclass
class Record:
    """One fundus image with its labels, all at native resolution."""

    name: str
    dataset: str
    rgb: np.ndarray  # (H, W, 3) uint8
    truth: np.ndarray  # (H, W) bool
    valid: np.ndarray  # (H, W) bool, field of view
    meta: Dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.truth.shape


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _read_rgb(path: Path) -> np.ndarray:
    img = Image.open(path)
    img = img.convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _read_binary(path: Path) -> np.ndarray:
    img = Image.open(path)
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[..., :3].max(axis=2)
    return arr > (arr.max() / 2 if arr.max() > 1 else 0)


def make_fov_mask(rgb: np.ndarray, threshold: Optional[float] = None, erode_px: int = 3) -> np.ndarray:
    """Field-of-view mask for datasets that do not ship one (CHASE_DB1, STARE, FIVES).

    Method (report this in the paper): red channel > threshold (default: 10% of
    the 99th percentile, minimum 15 grey levels), hole filling, keep the largest
    connected component, then erode by ``erode_px`` pixels to drop the
    bright rim. Uses OpenCV when available for large images (HRF, FIVES).
    """
    red = rgb[..., 0]
    if threshold is None:
        sample = red[::2, ::2] if min(red.shape) >= 512 else red
        threshold = max(15.0, 0.10 * float(np.percentile(sample, 99)))
    mask = (red > threshold).astype(np.uint8)
    try:
        import cv2

        k5 = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5, iterations=2)
        h, w = mask.shape
        flood = mask.copy()
        ff_mask = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(flood, ff_mask, (0, 0), 2)
        mask = (mask > 0) | (flood == 0)
        mask_u8 = mask.astype(np.uint8)
        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        if n_lab > 2:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            mask_u8 = (labels == largest).astype(np.uint8)
        if erode_px > 0:
            k3 = np.ones((3, 3), np.uint8)
            mask_u8 = cv2.erode(mask_u8, k3, iterations=erode_px)
        return mask_u8.astype(bool)
    except Exception:
        b = mask.astype(bool)
        b = ndimage.binary_closing(b, structure=np.ones((5, 5)), iterations=2)
        b = ndimage.binary_fill_holes(b)
        labels, n = ndimage.label(b)
        if n > 1:
            sizes = ndimage.sum(b, labels, index=np.arange(1, n + 1))
            b = labels == (int(np.argmax(sizes)) + 1)
        if erode_px > 0:
            b = ndimage.binary_erosion(b, structure=np.ones((3, 3)), iterations=erode_px)
        return b


def _files(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def _find_dir(root: Path, *candidates: str) -> Optional[Path]:
    for c in candidates:
        for p in [root / c, *root.rglob(c)]:
            if p.is_dir():
                return p
    return None


# ----------------------------------------------------------------------------
# DRIVE
# ----------------------------------------------------------------------------
def load_drive(root: str | Path, split: str = "test") -> List[Record]:
    """DRIVE, official split. ``split`` in {"train", "test", "all_train"}.

    ``"train"`` and ``"all_train"`` both return the 20 training images (the
    names are kept for symmetry with the other loaders).
    """
    root = Path(root)
    sub = "training" if split in ("train", "all_train") else "test"
    base = _find_dir(root, sub)
    if base is None:
        raise FileNotFoundError(f"DRIVE '{sub}' folder not found under {root}")
    img_dir, gt_dir, mask_dir = base / "images", base / "1st_manual", base / "mask"
    if not gt_dir.exists():
        raise FileNotFoundError(
            f"{gt_dir} is missing. The Kaggle DRIVE mirror has no test labels; download the "
            "official archive from https://drive.grand-challenge.org to evaluate on the "
            "official test split."
        )
    records = []
    for img_path in _files(img_dir):
        idx = img_path.name.split("_")[0]
        gt = next(iter(sorted(gt_dir.glob(f"{idx}_manual1.*"))), None)
        fov = next(iter(sorted(mask_dir.glob(f"{idx}_*mask.*"))), None)
        if gt is None:
            continue
        rgb = _read_rgb(img_path)
        valid = _read_binary(fov) if fov is not None else make_fov_mask(rgb)
        # second observer (test set only) for human-level reference
        second = next(iter(sorted((base / "2nd_manual").glob(f"{idx}_manual2.*"))), None) if (base / "2nd_manual").exists() else None
        meta = {"second_observer": str(second)} if second else {}
        records.append(Record(img_path.name, "DRIVE", rgb, _read_binary(gt), valid, meta))
    if not records:
        raise FileNotFoundError(f"No DRIVE images found in {img_dir}")
    return records


# ----------------------------------------------------------------------------
# CHASE_DB1
# ----------------------------------------------------------------------------
CHASE_SPLITS = {
    # most common protocol in the literature: first 20 train, last 8 test
    "20/8": (20, 8),
    # protocol used in the original report (kept for continuity)
    "14/14": (14, 14),
}


def load_chase(root: str | Path, split: str = "test", protocol: str = "20/8") -> List[Record]:
    """CHASE_DB1 at native 999 x 960. Annotator 1 (``_1stHO``) is the reference."""
    root = Path(root)
    imgs = sorted(p for p in root.rglob("Image_*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                  and "HO" not in p.stem)
    if not imgs:
        raise FileNotFoundError(f"No CHASE_DB1 images under {root}")
    n_train, n_test = CHASE_SPLITS[protocol]
    chosen = imgs[:n_train] if split == "train" else imgs[-n_test:]
    records = []
    for p in chosen:
        gt = next(iter(sorted(p.parent.glob(f"{p.stem}_1stHO.*"))), None) or next(iter(sorted(root.rglob(f"{p.stem}_1stHO.*"))), None)
        if gt is None:
            raise FileNotFoundError(f"Missing annotation for {p.name}")
        rgb = _read_rgb(p)
        records.append(Record(p.name, "CHASE_DB1", rgb, _read_binary(gt), make_fov_mask(rgb),
                              {"fov": "generated", "protocol": protocol}))
    return records


# ----------------------------------------------------------------------------
# STARE
# ----------------------------------------------------------------------------
def load_stare(root: str | Path, split: str = "all") -> List[Record]:
    """STARE (20 labelled images, Hoover 'ah' annotations).

    STARE has no official split: use leave-one-out or k-fold (see
    ``kfold_split``) and state which in the paper.
    """
    root = Path(root)
    imgs = sorted(p for p in root.rglob("im*.ppm") if ".ah" not in p.name and ".vk" not in p.name)
    records = []
    for p in imgs:
        gt = next(iter(sorted(root.rglob(f"{p.stem}.ah.*"))), None)
        if gt is None:
            continue
        rgb = _read_rgb(p)
        records.append(Record(p.name, "STARE", rgb, _read_binary(gt), make_fov_mask(rgb), {"fov": "generated"}))
    if not records:
        raise FileNotFoundError(f"No labelled STARE images under {root}")
    return records


# ----------------------------------------------------------------------------
# HRF
# ----------------------------------------------------------------------------
def load_hrf(root: str | Path, split: str = "test", n_train_per_category: int = 5) -> List[Record]:
    """HRF (45 images, 3504 x 2336; healthy 'h', glaucoma 'g', DR 'dr').

    Default split: the first ``n_train_per_category`` images of each category for
    training, the rest for testing. Several splits exist in the literature;
    report the one used.
    """
    root = Path(root)
    img_dir = _find_dir(root, "images")
    gt_dir = _find_dir(root, "manual1")
    mask_dir = _find_dir(root, "mask")
    if img_dir is None or gt_dir is None:
        raise FileNotFoundError(f"HRF folders not found under {root}")
    by_cat: Dict[str, List[Path]] = {}
    for p in _files(img_dir):
        m = re.match(r"(\d+)_([a-z]+)", p.stem.lower())
        if m:
            by_cat.setdefault(m.group(2), []).append(p)
    chosen: List[Path] = []
    for cat, paths in sorted(by_cat.items()):
        paths = sorted(paths)
        chosen += paths[:n_train_per_category] if split == "train" else paths[n_train_per_category:]
    records = []
    for p in chosen:
        gt = next(iter(sorted(gt_dir.glob(f"{p.stem}.*"))), None)
        fov = next(iter(sorted(mask_dir.glob(f"{p.stem}_mask.*"))), None) if mask_dir else None
        rgb = _read_rgb(p)
        valid = _read_binary(fov) if fov is not None else make_fov_mask(rgb)
        records.append(Record(p.name, "HRF", rgb, _read_binary(gt), valid, {"category": p.stem.split("_")[-1]}))
    return records


# ----------------------------------------------------------------------------
# FIVES
# ----------------------------------------------------------------------------
def load_fives(root: str | Path, split: str = "test", scale: float = 1.0, max_images: int = 0) -> List[Record]:
    """FIVES (800 images, 2048 x 2048), official train/test folders.

    The image name carries the disease label (A = AMD, D = DR, G = glaucoma,
    N = normal), kept in ``meta['disease']`` for the exploratory disease
    separability analysis. Optional ``scale`` resizes image/label on load for
    memory efficiency on 2048x2048 scans.
    """
    root = Path(root)
    base = _find_dir(root, "train" if split == "train" else "test")
    if base is None:
        raise FileNotFoundError(f"FIVES '{split}' folder not found under {root}")
    img_dir = _find_dir(base, "Original")
    gt_dir = _find_dir(base, "Ground truth", "GroundTruth", "Ground Truth")
    paths = _files(img_dir)
    if max_images and max_images > 0:
        paths = paths[:max_images]
    records = []
    for p in paths:
        gt = next(iter(sorted(gt_dir.glob(f"{p.stem}.*"))), None)
        if gt is None:
            continue
        rgb = _read_rgb(p)
        truth = _read_binary(gt)
        if scale != 1.0:
            import cv2

            h, w = truth.shape
            sz = (max(16, int(round(w * scale))), max(16, int(round(h * scale))))
            rgb = cv2.resize(rgb, sz, interpolation=cv2.INTER_AREA)
            truth = cv2.resize(truth.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST) > 0
        disease = p.stem.split("_")[-1][:1].upper() if "_" in p.stem else ""
        records.append(Record(p.name, "FIVES", rgb, truth, make_fov_mask(rgb),
                              {"disease": disease, "fov": "generated"}))
    return records


def load_unified(root: str | Path, split: str = "test", dataset_filter: Optional[Sequence[str]] = None) -> List[Record]:
    """Load standardized Unified_Retinal_V4 dataset (``split`` in {'train', 'val_cal', 'test'})."""
    import csv

    root = Path(root)
    meta_file = root / "metadata.csv"
    if not meta_file.exists():
        raise FileNotFoundError(f"metadata.csv not found under {root}")
    allowed = set(dataset_filter) if dataset_filter else None
    records: List[Record] = []
    with open(meta_file, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            if allowed and row["source_dataset"] not in allowed:
                continue
            img_id = row["image_id"]
            rgb = _read_rgb(root / split / "images" / img_id)
            truth = _read_binary(root / split / "masks" / img_id)
            valid = _read_binary(root / split / "fov" / img_id)
            records.append(Record(
                name=img_id,
                dataset=row["source_dataset"],
                rgb=rgb,
                truth=truth,
                valid=valid,
                meta={
                    "patient_id": row["patient_id"],
                    "disease": row["disease_label"],
                    "orig_filename": row["orig_filename"],
                    "fov_diameter_px": float(row["fov_diameter_px"]),
                    "scale_from_orig": float(row["scale_from_orig"]),
                },
            ))
    return records


DATASET_LOADERS: Dict[str, Callable[..., List[Record]]] = {
    "DRIVE": load_drive,
    "CHASE_DB1": load_chase,
    "STARE": load_stare,
    "HRF": load_hrf,
    "FIVES": load_fives,
    "Unified_V4": load_unified,
}


def load_dataset(name: str, root: str | Path, split: str = "test", **kwargs) -> List[Record]:
    if name not in DATASET_LOADERS:
        raise KeyError(f"Unknown dataset {name}; choose from {sorted(DATASET_LOADERS)}")
    return DATASET_LOADERS[name](root, split=split, **kwargs)


# ----------------------------------------------------------------------------
# splits
# ----------------------------------------------------------------------------
def kfold_split(records: Sequence[Record], k: int = 5, seed: int = 42):
    """Image-level k-fold split, as in the original notebook (for supplements and STARE)."""
    from sklearn.model_selection import KFold

    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    idx = np.arange(len(records))
    return [([records[i] for i in tr], [records[i] for i in te]) for tr, te in kf.split(idx)]


def inner_split(records: Sequence[Record], n_val: int = 4, seed: int = 42):
    """Train / inner-validation split used for early stopping and threshold choice."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))
    val = [records[i] for i in order[:n_val]]
    tr = [records[i] for i in order[n_val:]]
    return tr, val
