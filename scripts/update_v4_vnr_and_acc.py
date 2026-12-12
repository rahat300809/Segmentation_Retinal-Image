"""Recompute fair FP/FN-aware VNR rows + refresh V4 accuracy tables."""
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


def main():
    df = pd.read_csv(OUT / "v4_all_per_image_methods.csv")
    test = load_unified(UNIFIED, split="test")
    new_vnr = []
    for tag in ("Unified_DropoutUNet", "Unified_TransformerUNet_MiTB2"):
        maps = joblib.load(CKPT / f"{tag}_test.joblib")
        th = float(json.loads((CKPT / f"{tag}_meta.json").read_text(encoding="utf-8"))["best_th"])
        print(f"VNR retune apply: {tag} th={th}")
        for i, r in enumerate(test):
            mp = maps[r.name]
            base = (mp["mean"] >= th) & r.valid
            pm = vnr_dulau2023(base, r.valid)  # new defaults gap12/min_pix12/nodel
            met = M.all_metrics(
                pm, r.truth, r.valid, mp["mean"],
                with_paths=(r.dataset in {"DRIVE", "CHASE_DB1", "STARE"}),
                with_betti_matching=False,
            )
            bio = B.biomarkers(pm, r.valid)
            new_vnr.append({
                "image": r.name, "dataset": r.dataset, "backbone": tag,
                "method": "vnr_dulau2023", "threshold": th,
                **met, **{f"bio_{k}": v for k, v in bio.items()},
                "disease": r.meta.get("disease", ""),
            })
            if (i + 1) % 50 == 0 or (i + 1) == len(test):
                print(f"  {tag} {i+1}/{len(test)}")

    vnr_df = pd.DataFrame(new_vnr)
    keep = df[df.method != "vnr_dulau2023"].copy()
    for c in keep.columns:
        if c not in vnr_df.columns:
            vnr_df[c] = np.nan
    df2 = pd.concat([keep, vnr_df[keep.columns]], ignore_index=True)
    df2.to_csv(OUT / "v4_all_per_image_methods.csv", index=False)

    metrics = [m for m in ["dice", "cldice", "accuracy", "sensitivity", "specificity", "precision", "betti0_error", "cal", "path_correct"] if m in df2.columns]
    key_methods = ["base", "learned", "learned_hgb", "geodesic_prob", "carneiro_esteves2024", "vnr_dulau2023"]
    rows = []
    for bb in sorted(df2.backbone.unique()):
        for ds in list(sorted(df2.dataset.unique())) + ["ALL5"]:
            for meth in key_methods:
                sub = df2[(df2.backbone == bb) & (df2.method == meth)] if ds == "ALL5" else df2[(df2.backbone == bb) & (df2.dataset == ds) & (df2.method == meth)]
                if len(sub) == 0:
                    continue
                row = {"backbone": bb, "dataset": ds, "method": meth, "n": int(sub.image.nunique() if ds == "ALL5" else len(sub))}
                for m in metrics:
                    row[f"{m}_mean"] = float(sub[m].mean())
                    row[f"{m}_std"] = float(sub[m].std(ddof=0)) if len(sub) > 1 else 0.0
                rows.append(row)
    rep = pd.DataFrame(rows)
    rep.to_csv(OUT / "v4_accuracy_report.csv", index=False)

    compact = []
    for bb in sorted(df2.backbone.unique()):
        for ds in list(sorted(df2.dataset.unique())) + ["ALL5"]:
            for meth in ["base", "learned", "vnr_dulau2023"]:
                sub = df2[(df2.backbone == bb) & (df2.method == meth)] if ds == "ALL5" else df2[(df2.backbone == bb) & (df2.dataset == ds) & (df2.method == meth)]
                if len(sub) == 0:
                    continue
                compact.append({
                    "backbone": bb, "dataset": ds, "method": meth,
                    "n": int(sub.image.nunique() if ds == "ALL5" else len(sub)),
                    "accuracy": round(float(sub.accuracy.mean()), 4),
                    "dice": round(float(sub.dice.mean()), 4),
                    "precision": round(float(sub.precision.mean()), 4),
                    "sensitivity": round(float(sub.sensitivity.mean()), 4),
                    "cldice": round(float(sub.cldice.mean()), 4),
                    "betti0_error": round(float(sub.betti0_error.mean()), 2),
                    "cal": round(float(sub.cal.mean()), 4),
                })
    pd.DataFrame(compact).to_csv(OUT / "v4_accuracy_base_vs_learned.csv", index=False)
    print(pd.DataFrame(compact)[lambda x: x.dataset == "ALL5"].to_string(index=False))
    print("DONE update_v4_vnr_and_acc")


if __name__ == "__main__":
    main()
