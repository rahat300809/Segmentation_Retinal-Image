"""Re-analyse the per-image results already in Results/Q1_Paper with corrected statistics.

Review section 3.2: two-sided tests only, Holm correction per metric,
Hodges-Lehmann differences with bootstrap 95% CIs, counts of images that
improved / got worse, the smallest attainable exact p-value, and bridge
precision with a Wilson 95% CI. No new experiments: this only re-reads the CSVs.

usage: python scripts/reanalyze_existing_results.py [--results Results/Q1_Paper] [--out Results/Q1_Paper/reanalysis]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vesselrepair.stats import comparison_table  # noqa: E402

METHODS = {"Base": "base", "Closing": "closing_r2", "Naive": "naive_d12", "Ours": "rules_5g"}
METRICS = {"Dice": "dice", "clDice": "cldice", "B0": "betti0_error"}


def to_long(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        for mk, mname in METHODS.items():
            row = {"image": r["Image"], "dataset": dataset, "method": mname}
            for col, met in METRICS.items():
                row[met] = r[f"{col}_{mk}"]
            rows.append(row)
    return pd.DataFrame(rows)


def bridge_summary(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    out = []
    for label, b, fp in (("rules_5g (Ours)", "Ours_Bridges", "Ours_FP"), ("naive_d12", "Naive_Bridges", "Naive_FP")):
        n, f = int(df[b].sum()), int(df[fp].sum())
        lo, hi = proportion_confint(n - f, n, method="wilson") if n else (np.nan, np.nan)
        per_img_fp = df[fp].to_numpy()
        out.append({"dataset": dataset, "method": label, "images": len(df), "bridges": n, "false_merges": f,
                    "precision": (n - f) / n if n else np.nan, "precision_ci_low": lo, "precision_ci_high": hi,
                    "false_merges_per_image_mean": per_img_fp.mean(), "false_merges_per_image_max": per_img_fp.max(),
                    "images_with_any_false_merge": int((per_img_fp > 0).sum())})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="Results/Q1_Paper")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = Path(a.results)
    out = Path(a.out) if a.out else res / "reanalysis"
    out.mkdir(parents=True, exist_ok=True)
    files = {"DRIVE_5fold_CV": res / "drive_5fold_20images_per_image.csv", "CHASE_DB1_14test": res / "chase_db1_14test_results.csv"}
    tables, bridges = [], []
    for ds, f in files.items():
        if not f.exists():
            print(f"skip {f} (missing)"); continue
        df = pd.read_csv(f)
        long = to_long(df, ds)
        t = comparison_table(long, "base", ["closing_r2", "naive_d12", "rules_5g"], list(METRICS.values()))
        t.insert(0, "dataset", ds)
        t2 = comparison_table(long, "naive_d12", ["rules_5g"], list(METRICS.values()))
        t2.insert(0, "dataset", ds)
        t3 = comparison_table(long, "closing_r2", ["rules_5g"], list(METRICS.values()))
        t3.insert(0, "dataset", ds)
        tables += [t, t2, t3]
        bridges.append(bridge_summary(df, ds))
        long.to_csv(out / f"{ds}_long.csv", index=False)
    if not tables:
        sys.exit("no result files found")
    T = pd.concat(tables, ignore_index=True)
    B = pd.concat(bridges, ignore_index=True)
    T.to_csv(out / "paired_tests_corrected.csv", index=False)
    B.to_csv(out / "bridge_precision_with_ci.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    show = T[["dataset", "metric", "reference", "method", "mean_a", "mean_b", "hl_diff", "hl_ci_low", "hl_ci_high",
              "n_improved", "n_worse", "p_two_sided", "p_holm", "min_attainable_p"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    print()
    print(B.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
