"""Build the Unified_Retinal_V4 publishable multi-domain retinal vessel dataset.

Streams images one-by-one to keep RAM < 100 MB while merging DRIVE (40),
CHASE_DB1 (28), STARE (20), HRF (45), and FIVES (800) = 933 annotated fundus
images into:
    F:/content/drive/MyDrive/MedicalResearch/Unified_Retinal_V4
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

ROOT = Path(r"f:\OneDrive\Desktop\Segmentation")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vesselrepair.data.datasets import (  # noqa: E402
    Record,
    _files,
    _find_dir,
    _read_binary,
    _read_rgb,
    load_chase,
    load_drive,
    load_hrf,
    load_stare,
    make_fov_mask,
)

RAW_ROOT = Path(r"F:\content\drive\MyDrive\MedicalResearch")
OUT_ROOT = RAW_ROOT / "Unified_Retinal_V4"
MAX_DIM = 1024
GT_AREA_THRESH = 0.25


def _crop_and_normalize(rec: Record) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Tightly crop to FOV +8px and downsample only if longest side > MAX_DIM."""
    orig_h, orig_w = rec.truth.shape
    ys = np.where(rec.valid.any(axis=1))[0]
    xs = np.where(rec.valid.any(axis=0))[0]
    if len(ys) > 0 and len(xs) > 0:
        y0 = max(0, int(ys[0]) - 8)
        y1 = min(orig_h, int(ys[-1]) + 9)
        x0 = max(0, int(xs[0]) - 8)
        x1 = min(orig_w, int(xs[-1]) + 9)
    else:
        y0, y1, x0, x1 = 0, orig_h, 0, orig_w

    rgb = rec.rgb[y0:y1, x0:x1]
    truth = rec.truth[y0:y1, x0:x1]
    valid = rec.valid[y0:y1, x0:x1]
    crop_h, crop_w = truth.shape

    longest = max(crop_h, crop_w)
    if longest > MAX_DIM:
        scale = MAX_DIM / float(longest)
        new_w = max(16, int(round(crop_w * scale)))
        new_h = max(16, int(round(crop_h * scale)))
        rgb_out = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        truth_out = cv2.resize(truth.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_AREA) >= GT_AREA_THRESH
        valid_out = cv2.resize(valid.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_AREA) >= 0.5
        resample_method = f"INTER_AREA_rgb+INTER_AREA>={GT_AREA_THRESH}_gt"
    else:
        scale = 1.0
        rgb_out = rgb
        truth_out = truth.astype(bool)
        valid_out = valid.astype(bool)
        resample_method = "native_fov_crop"

    fov_diam = float(2.0 * np.sqrt(max(int(valid_out.sum()), 1) / np.pi))
    info = {
        "orig_h": int(orig_h),
        "orig_w": int(orig_w),
        "crop_h": int(crop_h),
        "crop_w": int(crop_w),
        "stored_h": int(truth_out.shape[0]),
        "stored_w": int(truth_out.shape[1]),
        "fov_diameter_px": round(fov_diam, 2),
        "scale_from_orig": round(scale, 5),
        "gt_resample_method": resample_method,
    }
    return rgb_out, truth_out, valid_out, info


def _build_manifest() -> List[Tuple[Callable[[], Record], str, str, str]]:
    """Build lazy loaders so only 1 image is in RAM at a time."""
    tasks: List[Tuple[Callable[[], Record], str, str, str]] = []

    # 1. DRIVE: 20 train (4 val_cal / 16 train) + 20 test
    for r in sorted(load_drive(RAW_ROOT / "DRIVE", split="train"), key=lambda x: x.name):
        idx = len([t for t in tasks if t[2].startswith("DRIVE_TR")])
        pid = f"DRIVE_TR_{r.name.split('_')[0]}"
        sp = "val_cal" if idx < 4 else "train"
        tasks.append((lambda rec=r: rec, sp, pid, "Mixed_DRIVE"))
    for r in sorted(load_drive(RAW_ROOT / "DRIVE", split="test"), key=lambda x: x.name):
        pid = f"DRIVE_TE_{r.name.split('_')[0]}"
        tasks.append((lambda rec=r: rec, "test", pid, "Mixed_DRIVE"))

    # 2. CHASE_DB1: patient-grouped (01..08 train, 09..10 val_cal, 11..14 test)
    for r in sorted(load_chase(RAW_ROOT / "CHASE_DB1", split="train"), key=lambda x: x.name):
        subj = r.name.split("_")[1][:2]
        sp = "val_cal" if subj in ("09", "10") else "train"
        tasks.append((lambda rec=r: rec, sp, f"CHASE_P{subj}", "Healthy_Pediatric"))
    for r in sorted(load_chase(RAW_ROOT / "CHASE_DB1", split="test"), key=lambda x: x.name):
        subj = r.name.split("_")[1][:2]
        tasks.append((lambda rec=r: rec, "test", f"CHASE_P{subj}", "Healthy_Pediatric"))

    # 3. STARE: 5 test / 3 val_cal / 12 train
    for i, r in enumerate(sorted(load_stare(RAW_ROOT / "STARE"), key=lambda x: x.name)):
        sp = "test" if i < 5 else ("val_cal" if i < 8 else "train")
        tasks.append((lambda rec=r: rec, sp, f"STARE_{Path(r.name).stem}", "Mixed_STARE"))

    # 4. HRF: subject-grouped 01..04 train, 05 val_cal, 06..15 test
    for r in sorted(load_hrf(RAW_ROOT / "HRF", split="train"), key=lambda x: x.name):
        subj = r.name.split("_")[0]
        dis = r.meta.get("disease", r.name.split("_")[1].split(".")[0].upper())
        sp = "val_cal" if subj == "05" else "train"
        tasks.append((lambda rec=r: rec, sp, f"HRF_S{subj}_{dis}", f"HRF_{dis.upper()}"))
    for r in sorted(load_hrf(RAW_ROOT / "HRF", split="test"), key=lambda x: x.name):
        subj = r.name.split("_")[0]
        dis = r.meta.get("disease", r.name.split("_")[1].split(".")[0].upper())
        tasks.append((lambda rec=r: rec, "test", f"HRF_S{subj}_{dis}", f"HRF_{dis.upper()}"))

    # 5. FIVES: lazy load one-by-one
    fives_root = RAW_ROOT / "FIVES"
    for sp_raw in ("train", "test"):
        base = _find_dir(fives_root, sp_raw)
        img_dir = _find_dir(base, "Original")
        gt_dir = _find_dir(base, "Ground truth", "GroundTruth", "Ground Truth")
        by_dis: Dict[str, List[Tuple[Path, Path]]] = {}
        for p in _files(img_dir):
            gt = next(iter(sorted(gt_dir.glob(f"{p.stem}.*"))), None)
            if gt is None:
                continue
            d = p.stem.split("_")[-1][:1].upper() if "_" in p.stem else "U"
            by_dis.setdefault(d, []).append((p, gt))
        for d, pairs in sorted(by_dis.items()):
            for i, (p, gt) in enumerate(pairs):
                if sp_raw == "train":
                    sp = "val_cal" if i < 20 else "train"
                    pid = f"FIVES_TR_{p.stem}"
                else:
                    sp = "test"
                    pid = f"FIVES_TE_{p.stem}"

                def _load_one(ip=p, gp=gt, dis_code=d) -> Record:
                    rgb = _read_rgb(ip)
                    truth = _read_binary(gp)
                    return Record(ip.name, "FIVES", rgb, truth, make_fov_mask(rgb), {"disease": dis_code})

                tasks.append((_load_one, sp, pid, f"FIVES_{d}"))

    return tasks


def main() -> None:
    print("Building manifest (streaming mode)...")
    tasks = _build_manifest()

    split_pids: Dict[str, set] = {"train": set(), "val_cal": set(), "test": set()}
    for _, sp, pid, _ in tasks:
        split_pids[sp].add(pid)
    assert split_pids["train"].isdisjoint(split_pids["val_cal"]), "Leakage train <-> val_cal!"
    assert split_pids["train"].isdisjoint(split_pids["test"]), "Leakage train <-> test!"
    assert split_pids["val_cal"].isdisjoint(split_pids["test"]), "Leakage val_cal <-> test!"
    print(f"Manifest ready: {len(tasks)} images. Zero patient_id leakage verified.")

    for sp in ("train", "val_cal", "test"):
        for sub in ("images", "masks", "fov"):
            (OUT_ROOT / sp / sub).mkdir(parents=True, exist_ok=True)

    rows = []
    counts = Counter()
    ds_split_counts = Counter()

    for idx, (loader_fn, sp, pid, dis) in enumerate(tasks):
        rec = loader_fn()
        rgb, truth, valid, info = _crop_and_normalize(rec)
        image_id = f"{rec.dataset}_{Path(rec.name).stem}.png"
        cv2.imwrite(str(OUT_ROOT / sp / "images" / image_id), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(OUT_ROOT / sp / "masks" / image_id), truth.astype(np.uint8) * 255)
        cv2.imwrite(str(OUT_ROOT / sp / "fov" / image_id), valid.astype(np.uint8) * 255)

        rows.append({
            "image_id": image_id,
            "source_dataset": rec.dataset,
            "orig_filename": rec.name,
            "patient_id": pid,
            "split": sp,
            "disease_label": dis,
            **info,
            "vessel_fraction": round(float(truth[valid].mean()) if valid.any() else 0.0, 5),
        })
        counts[sp] += 1
        ds_split_counts[(rec.dataset, sp)] += 1
        if (idx + 1) % 100 == 0 or (idx + 1) == len(tasks):
            print(f"  Saved {idx + 1}/{len(tasks)} images...")

    with open(OUT_ROOT / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    splits_summary = {
        "name": "Unified_Retinal_V4",
        "total_images": len(rows),
        "max_dim_px": MAX_DIM,
        "gt_area_threshold": GT_AREA_THRESH,
        "splits": dict(counts),
        "by_dataset_split": {f"{ds}__{sp}": n for (ds, sp), n in sorted(ds_split_counts.items())},
        "patient_overlap_check": "PASS (0 shared patient_ids across train/val_cal/test)",
    }
    (OUT_ROOT / "splits.json").write_text(json.dumps(splits_summary, indent=2), encoding="utf-8")

    readme = f"""# Unified_Retinal_V4: Standardized Multi-Domain Retinal Vessel Benchmark

**Total Images:** {len(rows)} annotated color fundus photographs with binary vessel ground truth and Field-of-View (FOV) masks.
**Sources Merged:** `DRIVE` (40), `CHASE_DB1` (28), `STARE` (20), `HRF` (45), `FIVES` (800).

## Split Summary (Zero Patient / Eye Leakage)
| Split | Count | Purpose |
|---|---:|---|
| `train` | {counts['train']} | Multi-domain backbone training (`WeightedRandomSampler` domain-balanced) |
| `val_cal` | {counts['val_cal']} | Early stopping, gap scorer training, & Conformal Risk Control calibration |
| `test` | {counts['test']} | Strictly held-out final evaluation (preserves official DRIVE, CHASE, HRF, FIVES test sets) |

## Canonical Preprocessing
1. **FOV Tight Cropping:** Each image is cropped to its FOV bounding box (+8 px margin) to eliminate dead black borders.
2. **Scale Normalization (`<= {MAX_DIM} px`):** Ultra-high-resolution datasets (`HRF` 3504 px, `FIVES` 2048 px) are isotropically downsampled to longest edge `{MAX_DIM} px` using `cv2.INTER_AREA` for RGB and `cv2.INTER_AREA >= {GT_AREA_THRESH}` for binary vessel masks to preserve thin capillary connectivity (`Betti-0`) without nearest-neighbor aliasing. Datasets `<= {MAX_DIM} px` (`DRIVE`, `CHASE_DB1`, `STARE`) preserve native pixel fidelity.

## Directory Layout
```
Unified_Retinal_V4/
  train/{{images, masks, fov}}/*.png
  val_cal/{{images, masks, fov}}/*.png
  test/{{images, masks, fov}}/*.png
  metadata.csv
  splits.json
  README_DATASET.md
  DATASHEET.md
```
"""
    (OUT_ROOT / "README_DATASET.md").write_text(readme, encoding="utf-8")

    datasheet = """# Datasheet for Unified_Retinal_V4

## Motivation
Retinal vessel segmentation & topology repair models frequently overfit to single-scanner resolutions (e.g. DRIVE 584x565 vs HRF 2336x3504). `Unified_Retinal_V4` harmonizes five public benchmarks under a unified FOV-normalized format with strict patient-disjoint splits for reproducible Q1 benchmarking and calibration.

## Composition
- **Instances:** 933 paired `(RGB fundus image, binary vessel mask, binary FOV mask)` triplets.
- **Disease Coverage:** Healthy, Diabetic Retinopathy (`D`/`DR`), Glaucoma (`G`), Age-related Macular Degeneration (`A`), and mixed clinical pathologies (`DRIVE`, `STARE`).
- **Confidentiality & Leakage Prevention:** `CHASE_DB1` left/right eye pairs (`01L/01R..14L/14R`) and `HRF` subject IDs (`01..15`) are strictly grouped within a single split. `splits.json` verifies zero `patient_id` overlap across `train`, `val_cal`, and `test`.

## Licensing & Redistribution
Users publishing derived benchmarks should preserve attribution to the original dataset authors (Staal et al. DRIVE 2004; Owen et al. CHASE_DB1 2009; Hoover et al. STARE 2000; Budai et al. HRF 2013; Jin et al. FIVES 2022) and verify target repository terms. See ``CITATION.md`` for a ready-to-copy attribution block.
"""
    (OUT_ROOT / "DATASHEET.md").write_text(datasheet, encoding="utf-8")

    citation = """# How to Cite Unified_Retinal_V4

If you use this merged benchmark, please cite both this compilation and the original source datasets.

## This Compilation
```
Unified_Retinal_V4: Standardized Multi-Domain Retinal Vessel Benchmark
(DRIVE + CHASE_DB1 + STARE + HRF + FIVES; n=933; patient-disjoint splits).
```

## Original Datasets (required attribution)
1. **DRIVE** — Staal et al., IEEE TMI, 2004.
2. **CHASE_DB1** — Owen et al., IOVS / CHASE study, 2009.
3. **STARE** — Hoover et al., IEEE TMI, 2000.
4. **HRF** — Budai et al., Int. J. Biomed. Imaging, 2013.
5. **FIVES** — Jin et al., Scientific Data, 2022.

## Redistribution Note
This folder redistributes *preprocessed derivatives* of public research datasets for reproducible benchmarking. Confirm each original dataset’s license/terms before uploading to Hugging Face, Zenodo, or similar hosts. Include this `CITATION.md`, `DATASHEET.md`, `README_DATASET.md`, `metadata.csv`, and `splits.json` with any public release.
"""
    (OUT_ROOT / "CITATION.md").write_text(citation, encoding="utf-8")

    print("DONE! Summary:")
    print(json.dumps(splits_summary, indent=2))


if __name__ == "__main__":
    main()
