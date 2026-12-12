"""Train the gap scorer on out-of-fold maps of the training images (+ synthetic gaps).

usage:
  python scripts/train_scorer.py --dataset DRIVE --root data/DRIVE --maps maps/drive_train_oof \
      --kind logreg --synthetic-copies 2 --out runs/drive/scorer_logreg.joblib
Ablation of the label source: --no-real  or  --synthetic-copies 0
"""
import argparse
from pathlib import Path

from _common import load_config, load_maps, load_records, load_thresholds

from vesselrepair.features import FEATURE_COLUMNS, FEATURE_GROUPS
from vesselrepair.scorer import CandidateConfig, GapScorer, training_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--kind", default="logreg", choices=["logreg", "hgb"])
    ap.add_argument("--synthetic-copies", type=int, default=2)
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--drop-group", nargs="*", default=[], choices=sorted(FEATURE_GROUPS),
                    help="feature groups to remove (ablation)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg_d = load_config(a.config)
    recs = load_records(a.dataset, a.root, "train", **cfg_d.get("loader", {}))
    thr = load_thresholds(a.maps)
    maps = {r.name: load_maps(a.maps, r.name) for r in recs}
    cc = CandidateConfig(**cfg_d.get("candidates", {}))
    df = training_table(recs, maps, thr, cc, a.synthetic_copies, not a.no_real, a.seed)
    print("training rows:", len(df), df.groupby("source")["label"].value_counts().to_dict())
    drop = {c for g in a.drop_group for c in FEATURE_GROUPS[g]}
    feats = [c for c in FEATURE_COLUMNS if c not in drop]
    sc = GapScorer(a.kind, feats, a.seed).fit(df)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sc.save(a.out)
    df.to_csv(Path(a.out).with_suffix(".training_rows.csv"), index=False)
    coef = sc.coefficients()
    if coef is not None:
        print("standardised coefficients (logistic regression):")
        print(coef.round(3).to_string())
    print(f"scorer -> {a.out}")


if __name__ == "__main__":
    main()
