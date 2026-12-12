"""Prepare, preprocess, train (2D 50-epoch), and export nnU-Net v2 maps on official DRIVE 20/20 split."""
import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vesselrepair.data import load_dataset
from vesselrepair.metrics import pixel_metrics

DRIVE_ROOT = Path(r"F:\content\drive\MyDrive\MedicalResearch\DRIVE")
NNUNET_BASE = Path(r"F:\content\drive\MyDrive\MedicalResearch\nnunet_v2")
OUT_PATH = Path(r"F:\content\drive\MyDrive\MedicalResearch\Checkpoints_v3\nnunet_drive_maps.joblib")


def setup_env():
    for sub in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        d = NNUNET_BASE / sub
        d.mkdir(parents=True, exist_ok=True)
        os.environ[sub] = str(d)
    os.environ["nnUNet_compile"] = "false"
    os.environ["nnUNet_n_proc_DA"] = "1"
    os.environ["OMP_NUM_THREADS"] = "2"


def prepare_dataset():
    ds_dir = NNUNET_BASE / "nnUNet_raw" / "Dataset001_DRIVE"
    img_tr = ds_dir / "imagesTr"
    lab_tr = ds_dir / "labelsTr"
    img_ts = ds_dir / "imagesTs"
    for d in (img_tr, lab_tr, img_ts):
        d.mkdir(parents=True, exist_ok=True)

    train_recs = load_dataset("DRIVE", DRIVE_ROOT, "train")
    test_recs = load_dataset("DRIVE", DRIVE_ROOT, "test")

    for i, r in enumerate(train_recs):
        cid = f"DRIVE_{i:03d}"
        for c in range(3):
            Image.fromarray(r.rgb[..., c]).save(img_tr / f"{cid}_{c:04d}.png")
        Image.fromarray((r.truth & r.valid).astype(np.uint8)).save(lab_tr / f"{cid}.png")

    for i, r in enumerate(test_recs):
        cid = f"DRIVET_{i:03d}"
        for c in range(3):
            Image.fromarray(r.rgb[..., c]).save(img_ts / f"{cid}_{c:04d}.png")

    ds_json = {
        "channel_names": {"0": "R", "1": "G", "2": "B"},
        "labels": {"background": 0, "vessel": 1},
        "numTraining": len(train_recs),
        "file_ending": ".png",
    }
    (ds_dir / "dataset.json").write_text(json.dumps(ds_json, indent=2))
    return train_recs, test_recs


def run_cmd(args):
    print(">>", " ".join(args), flush=True)
    subprocess.run(args, check=True, env=os.environ.copy())


def _extract_prob_npz(npz_path: Path) -> np.ndarray:
    z = np.load(npz_path)
    arr = z["probabilities"]  # shape (2, 1, H, W) or (2, H, W)
    p = np.squeeze(arr[1]).astype(np.float32)
    return p


def _maps_from_fold_probs(fold_probs: list[np.ndarray]) -> dict:
    stack = np.stack(fold_probs, axis=0).astype(np.float32)
    mean = stack.mean(axis=0)
    var = stack.var(axis=0)
    eps = 1e-6
    mc = np.clip(mean, eps, 1 - eps)
    ent = (-mc * np.log(mc) - (1 - mc) * np.log(1 - mc)).astype(np.float32)
    sc = np.clip(stack, eps, 1 - eps)
    mi = np.maximum(0.0, ent - (-sc * np.log(sc) - (1 - sc) * np.log(1 - sc)).mean(axis=0)).astype(np.float32)
    return {"mean": mean, "variance": var, "entropy": ent, "mi": mi}


def main():
    setup_env()
    train_recs, test_recs = prepare_dataset()
    scripts_dir = Path(sys.executable).parent / "Scripts"
    preproc = str(scripts_dir / "nnUNetv2_plan_and_preprocess.exe")
    train_exe = str(scripts_dir / "nnUNetv2_train.exe")
    pred_exe = str(scripts_dir / "nnUNetv2_predict.exe")

    pp_dir = NNUNET_BASE / "nnUNet_preprocessed" / "Dataset001_DRIVE"
    if not (pp_dir / "nnUNetPlans.json").exists():
        run_cmd([preproc, "-d", "1", "-c", "2d", "--verify_dataset_integrity", "-np", "4"])

    trainer = "nnUNetTrainer_10epochs"
    folds = [0, 1, 2, 3, 4]
    res_dir = NNUNET_BASE / "nnUNet_results" / "Dataset001_DRIVE" / f"{trainer}__nnUNetPlans__2d"
    for f in folds:
        ckpt = res_dir / f"fold_{f}" / "checkpoint_final.pth"
        if not ckpt.exists():
            run_cmd([train_exe, "1", "2d", str(f), "-tr", trainer, "--npz"])

    # Predict each fold separately on imagesTs so we obtain both 5-fold ensemble mean and inter-fold uncertainty
    img_ts = NNUNET_BASE / "nnUNet_raw" / "Dataset001_DRIVE" / "imagesTs"
    pred_base = NNUNET_BASE / "preds_test_folds"
    for f in folds:
        out_f = pred_base / f"fold_{f}"
        if len(list(out_f.glob("DRIVET_*.npz"))) < len(test_recs):
            out_f.mkdir(parents=True, exist_ok=True)
            run_cmd([pred_exe, "-i", str(img_ts), "-o", str(out_f), "-d", "1", "-c", "2d",
                     "-f", str(f), "-tr", trainer, "--save_probabilities", "-npp", "2", "-nps", "2"])

    test_maps = {}
    for i, r in enumerate(test_recs):
        cid = f"DRIVET_{i:03d}"
        fold_ps = [_extract_prob_npz(pred_base / f"fold_{f}" / f"{cid}.npz") for f in folds]
        test_maps[r.name] = _maps_from_fold_probs(fold_ps)

    # Also collect OOF validation maps from fold_*/validation/*.npz for scorer/CRC calibration
    oof_maps = {}
    for f in folds:
        val_dir = res_dir / f"fold_{f}" / "validation"
        for p in sorted(val_dir.glob("DRIVE_*.npz")):
            idx = int(p.stem.split("_")[1])
            r = train_recs[idx]
            prob = _extract_prob_npz(p)
            oof_maps[r.name] = _maps_from_fold_probs([prob])

    # Threshold from OOF validation maps
    best_t, best_d = 0.5, -1.0
    for t in np.arange(0.30, 0.71, 0.05):
        ds = [pixel_metrics(oof_maps[r.name]["mean"] >= t, r.truth, r.valid)["dice"]
              for r in train_recs if r.name in oof_maps]
        if ds and float(np.mean(ds)) > best_d:
            best_d, best_t = float(np.mean(ds)), float(t)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "test_maps": test_maps,
        "oof_maps": oof_maps,
        "test_thr": {r.name: best_t for r in test_recs},
        "oof_thr": {r.name: best_t for r in train_recs},
        "trainer": trainer,
        "oof_dice": best_d,
    }, OUT_PATH)
    print(f"Saved nnU-Net v2 DRIVE maps -> {OUT_PATH} (OOF thr={best_t:.2f}, OOF Dice={best_d:.4f})")


if __name__ == "__main__":
    main()
