"""Per-candidate evidence (review items M1 and 5.5 D).

The five gate features of the report are all here (component area and mean
probability, gap distance, gap mean probability, bottleneck minimum
probability, collinearity). Added: uncertainty ALONG THE GAP (MC variance,
mutual information, entropy), path length / tortuosity, endpoint widths,
green-channel contrast and the candidate type. The ablation in the paper
removes these groups one at a time.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import ndimage

from .candidates import Candidate, SegContext

FEATURE_GROUPS: Dict[str, List[str]] = {
    "probability": ["gap_mean_prob", "gap_min_prob", "gap_mean_prob_minus_th", "comp_prob_min", "comp_prob_max"],
    "uncertainty": ["gap_mean_var", "gap_max_var", "gap_mean_mi", "gap_max_mi", "gap_mean_entropy"],
    "geometry": ["distance", "path_length", "path_ratio", "comp_area_min", "comp_area_max", "is_es"],
    "orientation": ["collinearity", "orient_path", "orient_pca", "orient_valid"],
    "width": ["width_a", "width_b", "width_ratio"],
    "appearance": ["green_contrast"],
}
FEATURE_COLUMNS: List[str] = [c for cols in FEATURE_GROUPS.values() for c in cols]


# ------------------------------------------------------------- orientation
def path_walk_direction(skel: np.ndarray, y: int, x: int, steps: int = 7) -> Optional[np.ndarray]:
    """Notebook cell 327: walk up to ``steps`` pixels inward along the centreline."""
    h, w = skel.shape
    cur, prev, path = (y, x), None, [(y, x)]
    for _ in range(steps):
        cy, cx = cur
        nb = [(cy + dy, cx + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
              if (dy or dx) and 0 <= cy + dy < h and 0 <= cx + dx < w and skel[cy + dy, cx + dx] and (cy + dy, cx + dx) != prev
              and (cy + dy, cx + dx) not in path]
        if not nb:
            break
        if prev is None:
            nxt = nb[0]
        else:
            d0 = np.array([cy - prev[0], cx - prev[1]], float); d0 /= max(np.linalg.norm(d0), 1e-8)
            nxt = max(nb, key=lambda p: float(np.dot(d0, np.array([p[0] - cy, p[1] - cx], float) /
                                                     max(np.hypot(p[0] - cy, p[1] - cx), 1e-8))))
        prev, cur = cur, nxt
        path.append(cur)
    if len(path) < 3:
        return None
    d = np.array(path[-1], float) - np.array(path[0], float)
    n = np.linalg.norm(d)
    return d / n if n > 0 else None  # points INTO the component


def pca_direction(skel: np.ndarray, labels: np.ndarray, y: int, x: int, radius: int = 12) -> Optional[np.ndarray]:
    """Notebook 'radius PCA' orientation, restricted to the endpoint's own component."""
    comp = labels[y, x]
    y0, y1 = max(y - radius, 0), y + radius + 1
    x0, x1 = max(x - radius, 0), x + radius + 1
    ys, xs = np.nonzero(skel[y0:y1, x0:x1] & (labels[y0:y1, x0:x1] == comp))
    ys, xs = ys + y0, xs + x0
    keep = np.hypot(ys - y, xs - x) <= radius
    pts = np.stack([ys[keep], xs[keep]], 1).astype(float)
    if len(pts) < 3:
        return None
    c = pts.mean(0)
    _, vec = np.linalg.eigh(np.cov((pts - c).T))
    d = vec[:, -1]
    if np.dot(d, np.array([y, x]) - c) < 0:
        d = -d
    return d / max(np.linalg.norm(d), 1e-8)  # points OUT of the component, toward the endpoint


def _orientation(ctx: SegContext, cand: Candidate):
    g = np.array(cand.p2, float) - np.array(cand.p1, float)
    g /= max(np.linalg.norm(g), 1e-8)
    da = path_walk_direction(ctx.skel, *cand.p1)
    if cand.kind == "ee":
        db = path_walk_direction(ctx.skel, *cand.p2)
        o_path = float(-(np.dot(da, g) + np.dot(db, -g)) / 2) if da is not None and db is not None else np.nan
    else:  # endpoint-segment: only the endpoint side has a direction
        o_path = float(-np.dot(da, g)) if da is not None else np.nan
    ra = pca_direction(ctx.skel, ctx.labels, *cand.p1)
    if cand.kind == "ee":
        rb = pca_direction(ctx.skel, ctx.labels, *cand.p2)
        o_pca = float((np.dot(ra, g) + np.dot(rb, -g)) / 2) if ra is not None and rb is not None else np.nan
    else:
        o_pca = float(np.dot(ra, g)) if ra is not None else np.nan
    coll = o_path if not np.isnan(o_path) else o_pca
    return o_path, o_pca, coll


# ------------------------------------------------------------------ features
def gap_pixels(ctx: SegContext, cand: Candidate) -> np.ndarray:
    """Bridge pixels that are not already foreground (the actual gap), inside the FOV."""
    p = cand.path
    inside = ctx.valid[p[:, 0], p[:, 1]]
    gap = inside & ~ctx.binary[p[:, 0], p[:, 1]]
    if gap.sum() == 0:  # touching components: use the interior of the path
        gap = inside.copy()
        if len(gap) > 2:
            gap[0] = gap[-1] = False
    return p[gap] if gap.any() else p[inside]


def candidate_features(ctx: SegContext, cand: Candidate) -> Dict[str, float]:
    gp = gap_pixels(ctx, cand)
    rr, cc = gp[:, 0], gp[:, 1]
    m = ctx.maps
    zero = np.zeros_like(ctx.prob)
    var, mi, ent = m.get("variance", zero), m.get("mi", zero), m.get("entropy", zero)
    path = cand.path.astype(float)
    plen = float(np.sum(np.hypot(*np.diff(path, axis=0).T))) if len(path) > 1 else 0.0
    o_path, o_pca, coll = _orientation(ctx, cand)
    a, b = cand.comp_a, cand.comp_b
    wa = 2 * float(ctx.radius[cand.p1]); wb = 2 * float(ctx.radius[cand.p2])
    f = {
        "distance": cand.distance,
        "path_length": plen,
        "path_ratio": plen / max(cand.distance, 1e-6),
        "is_es": float(cand.kind == "es"),
        "comp_area_a": float(ctx.comp_area[a]), "comp_area_b": float(ctx.comp_area[b]),
        "comp_area_min": float(min(ctx.comp_area[a], ctx.comp_area[b])),
        "comp_area_max": float(max(ctx.comp_area[a], ctx.comp_area[b])),
        "comp_prob_a": float(ctx.comp_prob[a]), "comp_prob_b": float(ctx.comp_prob[b]),
        "comp_prob_min": float(min(ctx.comp_prob[a], ctx.comp_prob[b])),
        "comp_prob_max": float(max(ctx.comp_prob[a], ctx.comp_prob[b])),
        "gap_n": float(len(rr)),
        "gap_mean_prob": float(ctx.prob[rr, cc].mean()) if len(rr) else 0.0,
        "gap_min_prob": float(ctx.prob[rr, cc].min()) if len(rr) else 0.0,
        "gap_mean_var": float(var[rr, cc].mean()) if len(rr) else 0.0,
        "gap_max_var": float(var[rr, cc].max()) if len(rr) else 0.0,
        "gap_mean_mi": float(mi[rr, cc].mean()) if len(rr) else 0.0,
        "gap_max_mi": float(mi[rr, cc].max()) if len(rr) else 0.0,
        "gap_mean_entropy": float(ent[rr, cc].mean()) if len(rr) else 0.0,
        "orient_path": o_path, "orient_pca": o_pca, "collinearity": coll,
        "orient_valid": float(not np.isnan(coll)),
        "width_a": wa, "width_b": wb, "width_ratio": min(wa, wb) / max(wa, wb, 1e-6),
        "threshold": ctx.threshold,
    }
    f["gap_mean_prob_minus_th"] = f["gap_mean_prob"] - ctx.threshold
    f["green_contrast"] = _green_contrast(ctx, gp)
    return f


def _green_contrast(ctx: SegContext, gp: np.ndarray, ring: int = 4) -> float:
    """(background - gap) / background on the green channel; vessels are darker."""
    if ctx.rgb is None or len(gp) == 0:
        return np.nan
    g = ctx.rgb[..., 1].astype(np.float32)
    y0, x0 = max(gp[:, 0].min() - ring - 1, 0), max(gp[:, 1].min() - ring - 1, 0)
    y1, x1 = min(gp[:, 0].max() + ring + 2, g.shape[0]), min(gp[:, 1].max() + ring + 2, g.shape[1])
    loc = np.zeros((y1 - y0, x1 - x0), bool)
    loc[gp[:, 0] - y0, gp[:, 1] - x0] = True
    band = ndimage.binary_dilation(loc, iterations=ring) & ~ndimage.binary_dilation(loc, iterations=1)
    band &= ~ctx.binary[y0:y1, x0:x1] & ctx.valid[y0:y1, x0:x1]
    if band.sum() == 0:
        return np.nan
    bg = float(g[y0:y1, x0:x1][band].mean())
    return (bg - float(g[gp[:, 0], gp[:, 1]].mean())) / max(bg, 1.0)


def features_table(ctx: SegContext, cands: List[Candidate]) -> pd.DataFrame:
    rows = []
    for c in cands:
        f = candidate_features(ctx, c)
        f.update({"cid": c.cid, "kind": c.kind, "comp_a": c.comp_a, "comp_b": c.comp_b,
                  "y1": c.p1[0], "x1": c.p1[1], "y2": c.p2[0], "x2": c.p2[1]})
        rows.append(f)
    return pd.DataFrame(rows)
