"""Statistics and figures from one or more per_image_methods.csv files.

* paired two-sided Wilcoxon tests vs a reference method, Holm-corrected per metric,
  Hodges-Lehmann differences with bootstrap 95% CIs (stats.comparison_table)
* mixed model across datasets when more than one dataset is given
* bridge precision-recall curves (pr_curves.csv) with each method's operating point
* biomarker agreement with ground truth (ICC(2,1), Bland-Altman) if --biomarkers-gt is given

usage:
  python scripts/analyze.py --results results/drive_test results/chase_test --reference base --out results/analysis
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vesselrepair.stats import comparison_table, mixed_model  # noqa: E402

METRICS = ["dice", "cldice", "betti0_error", "betti1_error", "euler_error", "cal", "path_correct", "auc_pr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--reference", default="base")
    ap.add_argument("--primary", default="learned", help="method for the mixed model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(Path(r) / "per_image_methods.csv") for r in a.results], ignore_index=True)
    df["image"] = df["dataset"] + "/" + df["image"]
    methods = [m for m in df["method"].unique() if m != a.reference]
    metrics = [m for m in METRICS if m in df and df[m].notna().any()]
    tabs = []
    for ds, d in df.groupby("dataset"):
        t = comparison_table(d, a.reference, methods, metrics)
        t.insert(0, "dataset", ds); tabs.append(t)
    T = pd.concat(tabs, ignore_index=True)
    T.to_csv(out / "paired_tests.csv", index=False)
    print(T[["dataset", "metric", "method", "mean_a", "mean_b", "hl_diff", "hl_ci_low", "hl_ci_high", "p_holm"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if df["dataset"].nunique() > 1 and a.primary in df["method"].unique():
        mm = pd.DataFrame([mixed_model(df, m, a.reference, a.primary) for m in metrics])
        mm.to_csv(out / "mixed_model.csv", index=False)
        print(mm.to_string(index=False))
    # bridge metrics
    bcols = [c for c in df if c.startswith("bridge_")]
    if bcols:
        B = df.dropna(subset=["bridge_bridges"]).groupby(["dataset", "method"])[bcols].sum(numeric_only=True)
        B["precision_strict"] = (B["bridge_true"] / B["bridge_bridges"]).where(B["bridge_bridges"] > 0)
        B["recall"] = (B["bridge_gaps_repaired"] / B["bridge_reference_gaps"]).where(B["bridge_reference_gaps"] > 0)
        B.to_csv(out / "bridge_totals.csv")
        print(B[["bridge_bridges", "bridge_true", "bridge_false", "bridge_unverifiable", "precision_strict", "recall"]].to_string())
    # PR curves
    for r in a.results:
        f = Path(r) / "pr_curves.csv"
        if not f.exists():
            continue
        c = pd.read_csv(f)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for m, g in c.groupby("method"):
            ax.plot(g["recall"], g["precision_strict"], marker=".", label=m)
        ax.set_xlabel("Bridge recall (reference gaps repaired)")
        ax.set_ylabel("Bridge precision (strict)")
        ax.set_ylim(0, 1.02); ax.set_xlim(0, 1); ax.grid(alpha=0.3); ax.legend()
        ax.set_title(Path(r).name)
        fig.tight_layout(); fig.savefig(out / f"pr_{Path(r).name}.png", dpi=200); plt.close(fig)
    print(f"analysis -> {out}")


if __name__ == "__main__":
    main()
