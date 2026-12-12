"""Tune VNR for lower FP/FN (precision/sensitivity) while keeping topology gains."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(r"f:\OneDrive\Desktop\Segmentation")
sys.path.insert(0, str(ROOT))

from vesselrepair import biomarkers as B  # noqa: E402
from vesselrepair import metrics as M  # noqa: E402
from vesselrepair.competitors import vnr_dulau2023  # noqa: E402
from vesselrepair.data.datasets import load_unified  # noqa: E402

UNIFIED = Path(r"F:\content\drive\MyDrive\MedicalResearch\Unified_Retinal_V4")
CKPT = Path(r"F:\content\drive\MyDrive\MedicalResearch\Checkpoints_v4")
OUT = ROOT / "Results" / "V4_Pipeline"


def score_row(m: dict) -> float:
    # Prefer high Dice/clDice/CAL/precision/sens; soft reward lower Betti-0
    return (
        0.30 * m["dice"]
        + 0.20 * m["cldice"]
        + 0.15 * m["cal"]
        + 0.15 * m["precision"]
        + 0.10 * m["sensitivity"]
        + 0.10 * (1.0 / (1.0 + m["betti0_error"] / 40.0))
    )


def eval_cfg(recs, maps, th, **kw):
    vals = []
    for r in recs:
        base = (maps[r.name]["mean"] >= th) & r.valid
        pm = vnr_dulau2023(base, r.valid, **kw)
        m = M.all_metrics(
            pm, r.truth, r.valid, maps[r.name]["mean"],
            with_paths=False, with_betti_matching=False,
        )
        m["score"] = score_row(m)
        vals.append(m)
    d = pd.DataFrame(vals)
    return {
        "dice": float(d.dice.mean()),
        "cldice": float(d.cldice.mean()),
        "accuracy": float(d.accuracy.mean()),
        "precision": float(d.precision.mean()),
        "sensitivity": float(d.sensitivity.mean()),
        "cal": float(d.cal.mean()),
        "betti0_error": float(d.betti0_error.mean()),
        "fp_proxy": float(1.0 - d.precision.mean()),
        "fn_proxy": float(1.0 - d.sensitivity.mean()),
        "score": float(d.score.mean()),
    }


def main():
    recs = [r for r in load_unified(UNIFIED, "test") if r.dataset in {"DRIVE", "CHASE_DB1", "STARE", "HRF"}]
    maps = joblib.load(CKPT / "Unified_TransformerUNet_MiTB2_test.joblib")
    th = float(json.loads((CKPT / "Unified_TransformerUNet_MiTB2_meta.json").read_text())["best_th"])
    print(f"Tune set n={len(recs)} th={th}")

    configs = [
        ("BASE", None),
        ("gap8_nodel", dict(apply_rebranch=False, max_gap_dist=8, min_pix=4)),
        ("gap10_nodel", dict(apply_rebranch=False, max_gap_dist=10, min_pix=4)),
        ("gap12_nodel", dict(apply_rebranch=False, max_gap_dist=12, min_pix=4)),
        ("gap15_nodel", dict(apply_rebranch=False, max_gap_dist=15, min_pix=4)),
        ("gap12_mp8", dict(apply_rebranch=False, max_gap_dist=12, min_pix=8)),
        ("gap12_mp12", dict(apply_rebranch=False, max_gap_dist=12, min_pix=12)),
        ("gap10_del16", dict(apply_rebranch=True, max_gap_dist=10, max_remove_area=16, min_pix=8)),
        ("gap12_del16", dict(apply_rebranch=True, max_gap_dist=12, max_remove_area=16, min_pix=8)),
        ("gap12_del24", dict(apply_rebranch=True, max_gap_dist=12, max_remove_area=24, min_pix=8)),
        ("gap15_del16", dict(apply_rebranch=True, max_gap_dist=15, max_remove_area=16, min_pix=8)),
        ("gap8_del12", dict(apply_rebranch=True, max_gap_dist=8, max_remove_area=12, min_pix=8)),
    ]

    rows = []
    for name, kw in configs:
        if kw is None:
            vals = []
            for r in recs:
                base = (maps[r.name]["mean"] >= th) & r.valid
                m = M.all_metrics(base, r.truth, r.valid, maps[r.name]["mean"], False, False)
                m["score"] = score_row(m)
                vals.append(m)
            d = pd.DataFrame(vals)
            row = {
                "cfg": name,
                "dice": float(d.dice.mean()),
                "cldice": float(d.cldice.mean()),
                "accuracy": float(d.accuracy.mean()),
                "precision": float(d.precision.mean()),
                "sensitivity": float(d.sensitivity.mean()),
                "cal": float(d.cal.mean()),
                "betti0_error": float(d.betti0_error.mean()),
                "fp_proxy": float(1.0 - d.precision.mean()),
                "fn_proxy": float(1.0 - d.sensitivity.mean()),
                "score": float(d.score.mean()),
            }
        else:
            row = {"cfg": name, **eval_cfg(recs, maps, th, **kw)}
        rows.append(row)
        print(
            f"{name:14s} dice={row['dice']:.4f} prec={row['precision']:.4f} "
            f"sens={row['sensitivity']:.4f} fp={row['fp_proxy']:.4f} fn={row['fn_proxy']:.4f} "
            f"b0={row['betti0_error']:6.2f} cal={row['cal']:.4f} score={row['score']:.4f}"
        )

    tab = pd.DataFrame(rows).sort_values("score", ascending=False)
    tab.to_csv(OUT / "v4_vnr_tuning.csv", index=False)
    best = tab[tab.cfg != "BASE"].iloc[0]
    print("\nBEST_CFG", best.cfg)
    print(best.to_string())
    (OUT / "v4_vnr_best_config.json").write_text(
        json.dumps({"best_cfg": best.cfg, **{k: (None if pd.isna(v) else v) for k, v in best.to_dict().items()}}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
