"""Vessel biomarkers and agreement statistics (review section 5.9).

Biomarkers are computed on the full mask / centreline inside the FOV:
fractal dimension (box counting on the centreline), vessel length density
(centreline pixels per FOV pixel), branch-point count (junction clusters) and
tortuosity (mean distance factor = arc length / chord length over segments of
at least ``min_seg`` px between junctions and endpoints).

Agreement with values from ground truth: ICC(2,1) (two-way random effects,
absolute agreement, single measurement; Shrout & Fleiss) and Bland-Altman bias
and 95% limits of agreement.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import ndimage

from . import topology as T


def fractal_dimension(mask: np.ndarray) -> float:
    m = mask.astype(bool)
    if m.sum() < 2:
        return float("nan")
    size = 2 ** int(np.floor(np.log2(min(m.shape))))
    sizes = 2 ** np.arange(1, int(np.log2(size)))
    counts = []
    for s in sizes:
        h, w = (m.shape[0] // s) * s, (m.shape[1] // s) * s
        blocks = m[:h, :w].reshape(h // s, s, w // s, s).any(axis=(1, 3))
        counts.append(blocks.sum())
    counts = np.asarray(counts, float)
    ok = counts > 0
    if ok.sum() < 2:
        return float("nan")
    slope, _ = np.polyfit(np.log(1.0 / sizes[ok]), np.log(counts[ok]), 1)
    return float(slope)


def _segments(skel: np.ndarray):
    junc = ndimage.binary_dilation(T.junctions(skel), structure=np.ones((3, 3)))
    segs = skel & ~junc
    lab, n = T.label8(segs)
    return lab, n


def tortuosity(skel: np.ndarray, min_seg: int = 10) -> float:
    lab, n = _segments(skel)
    vals = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        seg = lab[sl] == i
        if seg.sum() < min_seg:
            continue
        ends = T.endpoints(seg)
        ey, ex = np.nonzero(ends)
        if len(ey) != 2:
            continue
        ys, xs = np.nonzero(seg)
        # arc length along an 8-connected chain: count straight and diagonal steps
        k = np.ones((3, 3)); k[1, 1] = 0
        straight = ndimage.convolve(seg.astype(int), np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]), mode="constant") * seg
        diag = ndimage.convolve(seg.astype(int), np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]]), mode="constant") * seg
        arc = (straight.sum() + np.sqrt(2) * diag.sum()) / 2.0
        chord = np.hypot(ey[0] - ey[1], ex[0] - ex[1])
        if chord > 0:
            vals.append(arc / chord)
    return float(np.mean(vals)) if vals else float("nan")


def branch_points(skel: np.ndarray) -> int:
    return int(T.label8(T.junctions(skel))[1])


def biomarkers(mask: np.ndarray, valid: np.ndarray) -> Dict[str, float]:
    m = mask.astype(bool) & valid.astype(bool)
    sk = T.skeleton(m)
    return {"fractal_dimension": fractal_dimension(sk), "length_density": float(sk.sum() / max(valid.sum(), 1)),
            "branch_points": branch_points(sk), "tortuosity": tortuosity(sk),
            "vessel_density": float(m.sum() / max(valid.sum(), 1))}


def icc_2_1(x: np.ndarray, y: np.ndarray) -> float:
    """ICC(2,1) between two raters (e.g. method vs ground truth) over n images."""
    data = np.stack([np.asarray(x, float), np.asarray(y, float)], 1)
    data = data[~np.isnan(data).any(1)]
    n, k = data.shape
    if n < 2:
        return float("nan")
    gm = data.mean()
    msr = k * np.sum((data.mean(1) - gm) ** 2) / (n - 1)
    msc = n * np.sum((data.mean(0) - gm) ** 2) / (k - 1)
    sse = np.sum((data - data.mean(1, keepdims=True) - data.mean(0, keepdims=True) + gm) ** 2)
    mse = sse / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / denom) if denom != 0 else float("nan")


def bland_altman(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[~np.isnan(d)]
    bias, sd = float(d.mean()), float(d.std(ddof=1)) if len(d) > 1 else float("nan")
    return {"bias": bias, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd}
