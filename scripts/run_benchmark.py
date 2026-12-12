"""Evaluate every repair method on a test split, with identical metrics for all.

Writes to --out:
  per_image_methods.csv   one row per (image, method): pixel, topology, CAL, path,
                          biomarker and bridge metrics
  candidates_ours.csv     every geodesic candidate with features, label, score
  candidates_notebook.csv notebook-style straight candidates (Rules-5G, naive)
  pr_curves.csv           bridge precision / recall vs threshold for each scorer
  summary.csv             mean +/- SD per method

usage:
  python scripts/run_benchmark.py --dataset DRIVE --root data/DRIVE --split test --maps maps/drive_test \
      --scorer runs/drive/scorer_logreg.joblib --lambda-json runs/drive/lambda.json --out results/drive_test
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from _common import load_config, load_maps, load_records, load_thresholds

from vesselrepair.benchmark import MethodSettings, pr_sweep, run_image
from vesselrepair.scorer import CandidateConfig, GapScorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--maps", required=True)
    ap.add_argument("--scorer", default=None)
    ap.add_argument("--lambda-json", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-paths", action="store_true", help="skip the (slower) path connectivity metric")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg_d = load_config(a.config)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    recs = load_records(a.dataset, a.root, a.split, **cfg_d.get("loader", {}))
    thr = load_thresholds(a.maps)
    scorer = GapScorer.load(a.scorer) if a.scorer else None
    lam = json.loads(Path(a.lambda_json).read_text())["lambda"] if a.lambda_json else 0.5
    settings = MethodSettings(learned_threshold=lam, with_paths=not a.no_paths, **cfg_d.get("methods", {}))
    cc = CandidateConfig(**cfg_d.get("candidates", {}))
    rows, ours, nb = [], [], []
    for r in recs:
        rr, ics = run_image(r, load_maps(a.maps, r.name), thr[r.name], scorer, settings, cc)
        rows += rr; ours.append(ics["ours"]); nb.append(ics["notebook"])
        print(f"  {r.name}: " + ", ".join(f"{x['method']} clDice={x['cldice']:.4f}" for x in rr[:1] + rr[-1:]))
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_image_methods.csv", index=False)
    for name, ics in (("ours", ours), ("notebook", nb)):
        tabs = [i.table for i in ics if len(i.table)]
        if tabs:
            pd.concat(tabs, ignore_index=True).to_csv(out / f"candidates_{name}.csv", index=False)
        else:
            print(f"note: no {name} candidates in any image")
    curves = []
    for name, ics, col in (("naive_distance", nb, "score_naive"), ("rules_5g", nb, "score_rules5g"),
                           ("geodesic_prob", ours, "score_geodesic_prob"), ("learned", ours, "score")):
        if all((col in i.table) or not len(i.table) for i in ics) and any(len(i.table) for i in ics):
            c = pr_sweep(ics, col, skip_redundant=(name in ("geodesic_prob", "learned")))
            c.insert(0, "method", name); curves.append(c)
    if curves:
        pd.concat(curves).to_csv(out / "pr_curves.csv", index=False)
    num = df.select_dtypes("number").columns.drop(["threshold"], errors="ignore")
    summ = df.groupby("method")[list(num)].agg(["mean", "std"])
    summ.to_csv(out / "summary.csv")
    cols = ["dice", "cldice", "betti0_error", "betti1_error", "cal", "bridge_precision_strict", "bridge_recall"]
    print(df.groupby("method")[[c for c in cols if c in df]].mean().round(4).to_string())
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
