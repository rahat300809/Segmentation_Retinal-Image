"""Acceptance thresholds with a stated false-merge guarantee (review section 5.5 E).

Two procedures, both calibrated on images that are exchangeable with the test
images (held-out training images, or a few labelled target images under shift):

``crc_threshold``  Conformal risk control (Angelopoulos et al., ICLR 2024).
    Loss for image i at threshold lam: L_i(lam) = FP_i(lam) / K_i, the number
    of accepted false bridges divided by the number of candidates K_i in that
    image ("false merges per candidate"). It is non-increasing in lam and lies
    in [0, 1], so the bound E[L_test(lam_hat)] <= alpha holds in expectation.
    ``loss="fp_capped"`` uses min(FP_i, B) / B instead, i.e. controls the
    expected (capped) number of false merges per image at alpha * B.

``ltt_threshold``  Learn-then-Test (Angelopoulos et al., 2021) for the
    false-merge PROPORTION among accepted bridges, FP_i / max(A_i, 1), which is
    not monotone in lam. Hoeffding-Bentkus p-values with fixed-sequence testing
    from strict to lenient thresholds give P(risk(lam_hat) <= alpha) >= 1 - delta.

Labels: "unverifiable" bridges count as false (strict) unless ``lenient=True``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from scipy import stats


@dataclass
class CalImage:
    scores: np.ndarray  # candidate scores
    is_false: np.ndarray  # bool, bridge would be a false merge
    comp_pairs: Optional[np.ndarray] = None  # (K, 2) components, to skip redundant bridges like ``repair.accept``

    @property
    def k(self):
        return len(self.scores)


def _accepted(img: CalImage, lam: float) -> np.ndarray:
    sel = img.scores >= lam
    if img.comp_pairs is None or not sel.any():
        return sel
    from .repair import _UnionFind

    order = np.argsort(-img.scores, kind="stable")
    uf = _UnionFind(int(img.comp_pairs.max()) + 1)
    out = np.zeros_like(sel)
    for i in order:
        if sel[i] and uf.union(int(img.comp_pairs[i, 0]), int(img.comp_pairs[i, 1])):
            out[i] = True
    return out


def _counts(img: CalImage, lam: float):
    acc = _accepted(img, lam)
    return int(acc.sum()), int((acc & img.is_false).sum())


def default_grid(images: Sequence[CalImage], n: int = 200) -> np.ndarray:
    allsc = np.concatenate([i.scores for i in images if i.k]) if images else np.array([0.0, 1.0])
    qs = np.unique(np.quantile(allsc, np.linspace(0, 1, n))) if len(allsc) else np.array([0.0, 1.0])
    return np.concatenate([qs, [np.inf]])


def crc_threshold(images: Sequence[CalImage], alpha: float, loss: str = "fp_per_candidate", B: float = 5.0,
                  grid: Optional[np.ndarray] = None) -> float:
    n = len(images)
    grid = np.sort(default_grid(images) if grid is None else grid)

    def L(img, lam):
        _, fp = _counts(img, lam)
        if loss == "fp_per_candidate":
            return fp / max(img.k, 1)
        if loss == "fp_capped":
            return min(fp, B) / B
        raise ValueError(loss)

    for lam in grid:  # ascending: first feasible = most lenient threshold
        r = np.mean([L(i, lam) for i in images])
        if n / (n + 1) * r + 1.0 / (n + 1) <= alpha:
            return float(lam)
    return float("inf")


def hb_pvalue(risk_hat: float, alpha: float, n: int) -> float:
    """Hoeffding-Bentkus p-value for H0: risk > alpha, losses in [0, 1]."""
    def h1(a, b):
        a = min(max(a, 1e-12), 1 - 1e-12)
        return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
    p_h = np.exp(-n * h1(min(risk_hat, alpha), alpha))
    p_b = np.e * stats.binom.cdf(np.ceil(n * risk_hat), n, alpha)
    return float(min(p_h, p_b, 1.0))


def ltt_threshold(images: Sequence[CalImage], alpha: float, delta: float = 0.1, grid: Optional[np.ndarray] = None) -> float:
    n = len(images)
    grid = np.sort(default_grid(images) if grid is None else grid)[::-1]  # strict -> lenient
    lam_hat = float("inf")
    for lam in grid:
        risks = []
        for img in images:
            a, fp = _counts(img, lam)
            risks.append(fp / max(a, 1))
        if hb_pvalue(float(np.mean(risks)), alpha, n) <= delta:
            lam_hat = float(lam)
        else:
            break
    return lam_hat


def realised(images: Sequence[CalImage], lam: float) -> dict:
    acc, fp, k = [], [], []
    for img in images:
        a, f = _counts(img, lam)
        acc.append(a); fp.append(f); k.append(img.k)
    acc, fp, k = map(np.asarray, (acc, fp, k))
    return {"threshold": lam, "accepted_per_image": float(acc.mean()), "fp_per_image": float(fp.mean()),
            "fp_per_candidate": float(np.mean(fp / np.maximum(k, 1))),
            "false_merge_proportion": float(np.mean(fp / np.maximum(acc, 1)))}
