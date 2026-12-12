"""Per-image evaluation metrics (review section 3.1).

All metrics are computed inside the field of view and reported per image
(mean +/- SD across images, never "pooled" pixel counts unless stated).

Pixel:     Dice/F1, sensitivity, specificity, accuracy, precision, MCC,
           AUC-ROC and AUC-PR (threshold-free, need the probability map)
Topology:  clDice, Betti-0 and Betti-1 errors, Euler error, CAL,
           path-based connectivity (correct / too long / too short or missing),
           Betti matching error if the ``betti_matching`` package is installed
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import disk

from . import topology as T


# ------------------------------------------------------------------ pixel
def pixel_metrics(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray,
                  prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    v = valid.astype(bool)
    p, g = pred.astype(bool)[v], truth.astype(bool)[v]
    tp = float(np.sum(p & g)); fp = float(np.sum(p & ~g))
    fn = float(np.sum(~p & g)); tn = float(np.sum(~p & ~g))
    out = {
        "dice": 2 * tp / max(2 * tp + fp + fn, 1),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "precision": tp / max(tp + fp, 1),
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
    }
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    out["mcc"] = (tp * tn - fp * fn) / denom if denom > 0 else 0.0
    if prob is not None:
        from sklearn.metrics import average_precision_score, roc_auc_score

        scores = prob[v].astype(np.float64)
        if g.any() and (~g).any():
            out["auc_roc"] = float(roc_auc_score(g, scores))
            out["auc_pr"] = float(average_precision_score(g, scores))
        else:
            out["auc_roc"] = out["auc_pr"] = float("nan")
    return out


# --------------------------------------------------------------- topology
def cldice(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> float:
    p = pred.astype(bool) & valid.astype(bool)
    g = truth.astype(bool) & valid.astype(bool)
    sp, sg = T.skeleton(p), T.skeleton(g)
    tprec = np.sum(sp & g) / max(np.sum(sp), 1)
    tsens = np.sum(sg & p) / max(np.sum(sg), 1)
    return float(2 * tprec * tsens / (tprec + tsens)) if tprec + tsens > 0 else 0.0


def betti_errors(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> Dict[str, float]:
    p = pred.astype(bool) & valid.astype(bool)
    g = truth.astype(bool) & valid.astype(bool)
    b0p, b0g, b1p, b1g = T.betti0(p), T.betti0(g), T.betti1(p), T.betti1(g)
    return {
        "betti0_pred": b0p, "betti0_gt": b0g, "betti0_error": abs(b0p - b0g),
        "betti1_pred": b1p, "betti1_gt": b1g, "betti1_error": abs(b1p - b1g),
        "euler_error": abs((b0p - b1p) - (b0g - b1g)),
    }


def betti_matching_error(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> Dict[str, float]:
    """Betti matching error (Stucki et al., ICML 2023) via the authors' package.

    For binary masks every matched persistence pair has the same (birth, death),
    so the error reduces to the number of unmatched features in both images,
    per homology dimension; that count is returned.

    Install the Python bindings from https://github.com/nstucki/Betti-matching-3D .
    The attribute names below follow those bindings; check them against the
    version you install. Any failure returns NaN, so a missing or mismatched
    dependency never silently becomes a zero.
    """
    nan = {"betti_matching_error_0": float("nan"), "betti_matching_error_1": float("nan")}
    try:
        import betti_matching  # type: ignore
    except Exception:  # pragma: no cover - optional dependency
        return nan
    try:  # pragma: no cover - depends on the optional package
        p = (pred.astype(bool) & valid.astype(bool)).astype(np.float64)
        g = (truth.astype(bool) & valid.astype(bool)).astype(np.float64)
        # sublevel filtration: foreground must have the lower value
        res = betti_matching.compute_matching(1 - p, 1 - g)
        res = res[0] if isinstance(res, (list, tuple)) else res
        out = {}
        for dim in (0, 1):
            n1 = len(res.input1_unmatched_birth_coordinates[dim])
            n2 = len(res.input2_unmatched_birth_coordinates[dim])
            out[f"betti_matching_error_{dim}"] = float(n1 + n2)
        return out
    except Exception:  # pragma: no cover
        return nan


def cal_metric(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray, alpha: int = 2, beta: int = 2) -> Dict[str, float]:
    """CAL = Connectivity x Area x Length (Gegundez-Arias et al., IEEE TMI 2012)."""
    v = valid.astype(bool)
    S = pred.astype(bool) & v
    G = truth.astype(bool) & v
    nG = max(int(G.sum()), 1)
    c = 1 - min(1.0, abs(T.betti0(S) - T.betti0(G)) / nG)
    dS, dG = ndimage.binary_dilation(S, disk(alpha)), ndimage.binary_dilation(G, disk(alpha))
    a = np.sum((dS & G) | (S & dG)) / max(np.sum(S | G), 1)
    sS, sG = T.skeleton(S), T.skeleton(G)
    bS, bG = ndimage.binary_dilation(S, disk(beta)), ndimage.binary_dilation(G, disk(beta))
    l_ = np.sum((sS & bG) | (bS & sG)) / max(np.sum(sS | sG), 1)
    return {"cal_c": float(c), "cal_a": float(a), "cal_l": float(l_), "cal": float(c * a * l_)}


def _skeleton_graph(skel: np.ndarray):
    ys, xs = np.nonzero(skel)
    index = -np.ones(skel.shape, dtype=np.int64)
    index[ys, xs] = np.arange(len(ys))
    rows, cols, w = [], [], []
    h, wd = skel.shape
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < h) & (x2 >= 0) & (x2 < wd)
        ok[ok] &= skel[y2[ok], x2[ok]]
        a = index[ys[ok], xs[ok]]
        b = index[y2[ok], x2[ok]]
        d = np.hypot(dy, dx)
        rows += [a, b]; cols += [b, a]; w += [np.full(len(a), d)] * 2
    if not rows:
        return coo_matrix((len(ys), len(ys))).tocsr(), ys, xs, index
    g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(len(ys), len(ys)))
    return g.tocsr(), ys, xs, index


def path_connectivity(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray, n_pairs: int = 200,
                      max_dist: float = 60.0, snap: float = 3.0, tol: float = 0.10, seed: int = 0) -> Dict[str, float]:
    """Path-based connectivity ("correct / too long / too short or missing").

    Pairs of ground-truth centreline points in the same GT component and at most
    ``max_dist`` px apart are sampled. Each point is snapped to the nearest
    predicted centreline pixel within ``snap`` px. The predicted geodesic length
    is compared with the GT geodesic length: within +/- ``tol`` = correct,
    longer = too long, shorter or no path = too short / missing.
    """
    v = valid.astype(bool)
    sg = T.skeleton(truth.astype(bool) & v)
    sp = T.skeleton(pred.astype(bool) & v)
    if sg.sum() < 2 or sp.sum() < 2:
        return {"path_correct": float("nan"), "path_too_long": float("nan"), "path_missing": float("nan")}
    gG, gy, gx, _ = _skeleton_graph(sg)
    gP, py, px, pidx = _skeleton_graph(sp)
    rng = np.random.default_rng(seed)
    dist_to_p, (ny, nx) = ndimage.distance_transform_edt(~sp, return_indices=True)
    ok = dist_to_p[gy, gx] <= snap
    cand = np.nonzero(ok)[0]
    counts = {"correct": 0, "too_long": 0, "missing": 0}
    if len(cand) < 2:
        return {"path_correct": 0.0, "path_too_long": 0.0, "path_missing": 1.0}
    tried = 0
    sources = rng.choice(cand, size=min(len(cand), n_pairs), replace=False)
    for s in sources:
        dg = dijkstra(gG, indices=int(s), limit=max_dist * 1.5)
        near = cand[(np.hypot(gy[cand] - gy[s], gx[cand] - gx[s]) <= max_dist) & np.isfinite(dg[cand]) & (cand != s)]
        if len(near) == 0:
            continue
        t = int(rng.choice(near))
        lg = dg[t]
        if lg <= 0:
            continue
        ps = pidx[ny[gy[s], gx[s]], nx[gy[s], gx[s]]]
        pt = pidx[ny[gy[t], gx[t]], nx[gy[t], gx[t]]]
        lp = dijkstra(gP, indices=int(ps), limit=lg * (1 + tol) * 3)[int(pt)]
        tried += 1
        if not np.isfinite(lp) or lp < lg * (1 - tol):
            counts["missing"] += 1
        elif lp > lg * (1 + tol):
            counts["too_long"] += 1
        else:
            counts["correct"] += 1
    n = max(tried, 1)
    return {"path_correct": counts["correct"] / n, "path_too_long": counts["too_long"] / n,
            "path_missing": counts["missing"] / n}


def all_metrics(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray, prob: Optional[np.ndarray] = None,
                with_paths: bool = True, with_betti_matching: bool = False) -> Dict[str, float]:
    out = pixel_metrics(pred, truth, valid, prob)
    out["cldice"] = cldice(pred, truth, valid)
    out.update(betti_errors(pred, truth, valid))
    out.update(cal_metric(pred, truth, valid))
    if with_paths:
        out.update(path_connectivity(pred, truth, valid))
    if with_betti_matching:
        out.update(betti_matching_error(pred, truth, valid))
    return out
