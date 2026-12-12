"""Train leakage-free Unified_Retinal_V4 backbones (domain-balanced).

Dataset root (fixed splits, patient/eye-disjoint):
    F:/content/drive/MyDrive/MedicalResearch/Unified_Retinal_V4
        train/    576
        val_cal/   94
        test/     263

Checkpoints:
    F:/content/drive/MyDrive/MedicalResearch/Checkpoints_v4/

This script only trains + caches MC maps. Full repair benchmarks:
    python scripts/run_v4_benchmarks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import torch

ROOT = Path(r"f:\OneDrive\Desktop\Segmentation")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vesselrepair.data.datasets import load_unified  # noqa: E402
from vesselrepair.models import build_model  # noqa: E402
from vesselrepair.train import TrainConfig  # noqa: E402
from vesselrepair.uncertainty import predict_mc_dropout  # noqa: E402
from vesselrepair.unified import train_unified_balanced  # noqa: E402

RAW_ROOT = Path(r"F:\content\drive\MyDrive\MedicalResearch")
UNIFIED_ROOT = RAW_ROOT / "Unified_Retinal_V4"
CKPT_DIR = RAW_ROOT / "Checkpoints_v4"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (42, 43, 44)


def _assert_leakage_free() -> None:
    import pandas as pd

    meta = pd.read_csv(UNIFIED_ROOT / "metadata.csv")
    splits = {sp: set(g.patient_id) for sp, g in meta.groupby("split")}
    assert splits["train"].isdisjoint(splits["val_cal"]), "LEAKAGE: train ∩ val_cal"
    assert splits["train"].isdisjoint(splits["test"]), "LEAKAGE: train ∩ test"
    assert splits["val_cal"].isdisjoint(splits["test"]), "LEAKAGE: val_cal ∩ test"
    print(
        f"Leakage check PASS | train={len(meta[meta.split=='train'])} "
        f"val_cal={len(meta[meta.split=='val_cal'])} test={len(meta[meta.split=='test'])}"
    )


def _predict_cache(tag: str, models, records, t_per_seed: int = 4):
    cpath = CKPT_DIR / f"{tag}.joblib"
    if cpath.exists():
        print(f"  [Cache hit] {cpath.name}")
        return joblib.load(cpath)
    out = {}
    for idx, r in enumerate(records):
        passes = []
        for s_idx, m in enumerate(models):
            passes.append(
                predict_mc_dropout(m, r.rgb, n_samples=t_per_seed, device=DEVICE, infer_scale=1.0, seed=s_idx)
            )
        p = sum(d["mean"] for d in passes) / len(passes)
        ent = sum(d["entropy"] for d in passes) / len(passes)
        mi = sum(d["mi"] for d in passes) / len(passes)
        var = sum(d["variance"] for d in passes) / len(passes)
        out[r.name] = {
            "mean": p.astype("float32"),
            "entropy": ent.astype("float32"),
            "mi": mi.astype("float32"),
            "variance": var.astype("float32"),
        }
        if (idx + 1) % 50 == 0 or (idx + 1) == len(records):
            print(f"    Predicted {idx + 1}/{len(records)} -> {tag}")
    joblib.dump(out, cpath, compress=3)
    return out


def train_backbone(tag: str, model_name: str, train_recs, val_recs, patch_size: int, batch_size: int, max_epochs: int):
    meta_path = CKPT_DIR / f"{tag}_meta.json"
    models, ths = [], []
    for s in SEEDS:
        wpath = CKPT_DIR / f"{tag}_s{s}.pt"
        if wpath.exists() and meta_path.exists():
            print(f"  [Cache hit] {wpath.name}")
            m = build_model(model_name, 16, 0.2).to(DEVICE)
            m.load_state_dict(torch.load(wpath, map_location=DEVICE))
            models.append(m)
            continue
        cfg = TrainConfig(
            model=model_name,
            base_channels=16,
            dropout_rate=0.2,
            lr=1e-3,
            weight_decay=1e-4,
            max_epochs=max_epochs,
            patience=8,
            batch_size=batch_size,
            cldice_weight=0.10,
            augment=True,
            patch_size=patch_size,
            seed=s,
        )
        m, th, info = train_unified_balanced(
            train_recs, val_recs, cfg, device=DEVICE, samples_per_epoch=320
        )
        torch.save(m.state_dict(), wpath)
        models.append(m)
        ths.append(th)
        print(f"  Saved {wpath.name} | {info}")
    if meta_path.exists():
        th = float(json.loads(meta_path.read_text(encoding="utf-8"))["best_th"])
    else:
        th = float(round(sum(ths) / max(len(ths), 1), 3)) if ths else 0.5
        meta_path.write_text(json.dumps({"best_th": th, "seeds": list(SEEDS)}, indent=2), encoding="utf-8")
    return models, th


def main():
    print(f"=== V4 Unified Train (device={DEVICE}) ===")
    print(f"Dataset: {UNIFIED_ROOT}")
    assert UNIFIED_ROOT.exists(), f"Missing dataset at {UNIFIED_ROOT}"
    _assert_leakage_free()

    train_recs = load_unified(UNIFIED_ROOT, split="train")
    val_recs = load_unified(UNIFIED_ROOT, split="val_cal")
    test_recs = load_unified(UNIFIED_ROOT, split="test")
    print(f"Loaded records train={len(train_recs)} val_cal={len(val_recs)} test={len(test_recs)}")

    for tag, model_name, ps, bs, ep in (
        ("Unified_DropoutUNet", "dropout_unet", 256, 8, 35),
        ("Unified_TransformerUNet_MiTB2", "transformer_unet", 384, 4, 30),
    ):
        print(f"\n--- {tag} ---")
        models, th = train_backbone(tag, model_name, train_recs, val_recs, ps, bs, ep)
        print(f"  Ensemble threshold={th}")
        _predict_cache(f"{tag}_val_cal", models, val_recs, t_per_seed=4)
        _predict_cache(f"{tag}_test", models, test_recs, t_per_seed=4)

    print("\nTraining + prediction caches ready.")
    print("Next: python scripts/run_v4_benchmarks.py")
    print(f"Accuracy tables: {ROOT / 'Results' / 'V4_Pipeline' / 'v4_accuracy_report.csv'}")


if __name__ == "__main__":
    main()
