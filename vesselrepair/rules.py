"""The original hand-set rules, kept as named baselines (review items M7, 5.5 F).

``RULES_5G`` is the final five-gate model described in the report (section 4.3):
  1. both components: area >= 5 px and mean probability >= th + 0.05
  2. gap distance <= 12 px
  3. gap mean probability >= max(0.30, th - 0.15)
  4. bottleneck minimum probability >= 0.20
  5. collinearity >= 0.65 (and an orientation could be estimated)

``RULE5_IMAGE25`` is the earlier rule tuned on Image 25 (cells 359-361) and
``NOTEBOOK_FINAL`` the setting frozen in cell 366 (area >= 3, comp prob >= 0.54).

None of these may be re-tuned on test images. They are reported as baselines
next to the learned scorer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rules_5g(df: pd.DataFrame, th: float) -> np.ndarray:
    ok = (
        (df["comp_area_min"] >= 5)
        & (df["comp_prob_min"] >= th + 0.05)
        & (df["distance"] <= 12.0)
        & (df["gap_mean_prob"] >= max(0.30, th - 0.15))
        & (df["gap_min_prob"] >= 0.20)
        & (df["orient_valid"] > 0)
        & (df["collinearity"] >= 0.65)
    )
    return ok.to_numpy()


def rule5_image25(df: pd.DataFrame, th: float) -> np.ndarray:
    ok = (df["orient_valid"] > 0) & (df["distance"] <= 12.5) & (df["gap_mean_prob"] >= 0.25) & (df["collinearity"] >= 0.30)
    return ok.to_numpy()


def notebook_final(df: pd.DataFrame, th: float) -> np.ndarray:
    ok = (df["comp_area_min"] >= 3) & (df["comp_prob_min"] >= 0.54)
    return ok.to_numpy() & rule5_image25(df, th)


def naive_distance(df: pd.DataFrame, th: float, d: float = 12.0) -> np.ndarray:
    return (df["distance"] <= d).to_numpy()


RULE_SETS = {"rules_5g": rules_5g, "rule5_image25": rule5_image25, "notebook_final": notebook_final,
             "naive_distance": naive_distance}


def rules_5g_score(df: pd.DataFrame, th: float) -> np.ndarray:
    """A continuous version of Rules-5G for precision-recall curves.

    The score is the smallest normalised margin over the five gates, so sweeping
    a threshold on it traces a curve through the hand-set operating point
    (score >= 0 reproduces ``rules_5g``).
    """
    m = np.stack([
        (df["comp_area_min"] - 5) / 5.0,
        (df["comp_prob_min"] - (th + 0.05)) / 0.1,
        (12.0 - df["distance"]) / 4.0,
        (df["gap_mean_prob"] - max(0.30, th - 0.15)) / 0.1,
        (df["gap_min_prob"] - 0.20) / 0.1,
        (df["collinearity"].fillna(-1.0) - 0.65) / 0.2,
    ], 1)
    return np.nanmin(m, axis=1)
