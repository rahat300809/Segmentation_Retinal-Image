"""Gap candidates and bridge paths (review section 5.5 C).

Changes from the notebook (cells 361-366):

* ``endpoint_to_segment=True`` adds endpoint -> nearest skeleton pixel of
  another component, because many real breaks end at a T-junction;
* ``path="geodesic"`` routes the bridge along the minimum-cost path on
  cost = -log(p) + c instead of a straight line, which removes the
  "dark pixel in the middle of a gap" failure (report Discovery B) by
  construction; ``path="straight"`` reproduces the notebook;
* KD-trees replace the O(n^2) endpoint loop;
* ``one_per_pair=True`` keeps one candidate per component pair;
* isolated single-pixel skeleton fragments count as endpoints.

The notebook's DBSCAN de-duplication (eps = 5 on gap midpoints, keep the
shortest) is still available (``dedupe_eps=5``) and is used for the
notebook-faithful baselines. It is OFF by default because it merges candidates
of DIFFERENT component pairs whose midpoints are close, silently discarding
real gaps (on a synthetic test image it kept candidates for 6 of 17 reference
gaps; per-pair de-duplication keeps all 17).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
from skimage.draw import line
from skimage.graph import route_through_array
from sklearn.cluster import DBSCAN

from . import topology as T


@dataclass
class SegContext:
    """Everything about one thresholded prediction that candidate code needs."""

    binary: np.ndarray
    valid: np.ndarray
    prob: np.ndarray
    threshold: float
    maps: Dict[str, np.ndarray] = field(default_factory=dict)
    rgb: Optional[np.ndarray] = None
    isolated_endpoints: bool = True

    def __post_init__(self):
        self.binary = self.binary.astype(bool) & self.valid.astype(bool)
        self.skel = T.skeleton(self.binary)
        self.ends = T.endpoints(self.skel, include_isolated=self.isolated_endpoints)
        self.labels, self.n_comp = T.label8(self.binary)
        self.radius = T.local_radius(self.binary)
        idx = self.labels.ravel()
        self.comp_area = np.bincount(idx, minlength=self.n_comp + 1)
        self.comp_prob = np.bincount(idx, weights=self.prob.ravel(), minlength=self.n_comp + 1) / np.maximum(self.comp_area, 1)


@dataclass
class Candidate:
    cid: int
    kind: str  # "ee" endpoint-endpoint, "es" endpoint-segment
    p1: Tuple[int, int]
    p2: Tuple[int, int]
    comp_a: int
    comp_b: int
    distance: float
    path: np.ndarray = None  # (N, 2) int, includes both ends
    path_kind: str = "straight"


def straight_path(p1, p2) -> np.ndarray:
    rr, cc = line(int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))
    return np.stack([rr, cc], 1)


def geodesic_path(p1, p2, prob: np.ndarray, valid: np.ndarray, margin: int = 10, step_cost: float = 0.05) -> np.ndarray:
    """Minimum-cost path on -log(p) + step_cost inside a crop around the two points."""
    h, w = prob.shape
    y0 = max(min(p1[0], p2[0]) - margin, 0); y1 = min(max(p1[0], p2[0]) + margin + 1, h)
    x0 = max(min(p1[1], p2[1]) - margin, 0); x1 = min(max(p1[1], p2[1]) + margin + 1, w)
    crop = np.clip(prob[y0:y1, x0:x1], 1e-4, 1.0)
    cost = -np.log(crop) + step_cost
    cost[~valid[y0:y1, x0:x1]] = 1e3
    path, _ = route_through_array(cost, (p1[0] - y0, p1[1] - x0), (p2[0] - y0, p2[1] - x0),
                                  fully_connected=True, geometric=True)
    return np.asarray(path, dtype=int) + np.array([y0, x0])


def generate_candidates(ctx: SegContext, max_dist: float = 15.0, min_dist: float = 2.0,
                        endpoint_to_segment: bool = True, dedupe_eps: Optional[float] = None,
                        one_per_pair: bool = True, path: str = "geodesic", geodesic_margin: int = 10) -> List[Candidate]:
    ey, ex = np.nonzero(ctx.ends)
    if len(ey) == 0:
        return []
    ep = np.stack([ey, ex], 1)
    ep_comp = ctx.labels[ey, ex]
    raw: List[Tuple[str, tuple, tuple, int, int, float]] = []

    tree = cKDTree(ep)
    for i, j in tree.query_pairs(max_dist):
        a, b = ep_comp[i], ep_comp[j]
        d = float(np.hypot(*(ep[i] - ep[j])))
        if a and b and a != b and d >= min_dist:
            raw.append(("ee", tuple(ep[i]), tuple(ep[j]), int(a), int(b), d))

    if endpoint_to_segment:
        sy, sx = np.nonzero(ctx.skel & ~ctx.ends)
        if len(sy):
            sk = np.stack([sy, sx], 1)
            sk_comp = ctx.labels[sy, sx]
            stree = cKDTree(sk)
            for i, nbrs in enumerate(stree.query_ball_point(ep, max_dist)):
                if not nbrs:
                    continue
                nbrs = np.asarray(nbrs)
                other = nbrs[(sk_comp[nbrs] != ep_comp[i]) & (sk_comp[nbrs] > 0)]
                if len(other) == 0:
                    continue
                d = np.hypot(*(sk[other] - ep[i]).T)
                for comp in np.unique(sk_comp[other]):
                    sel = other[sk_comp[other] == comp]
                    ds = d[sk_comp[other] == comp]
                    k = int(np.argmin(ds))
                    if ds[k] >= min_dist:
                        raw.append(("es", tuple(ep[i]), tuple(sk[sel[k]]), int(ep_comp[i]), int(comp), float(ds[k])))

    if not raw:
        return []

    keep = np.arange(len(raw))
    if dedupe_eps:
        mids = np.array([[(r[1][0] + r[2][0]) / 2, (r[1][1] + r[2][1]) / 2] for r in raw])
        lab = DBSCAN(eps=dedupe_eps, min_samples=2).fit_predict(mids)
        dists = np.array([r[5] for r in raw])
        kept = [i for i in range(len(raw)) if lab[i] == -1]
        for c in set(lab) - {-1}:
            members = np.nonzero(lab == c)[0]
            kept.append(int(members[np.argmin(dists[members])]))
        keep = np.array(sorted(kept))

    if one_per_pair:
        best: Dict[Tuple[int, int], int] = {}
        for i in keep:
            r = raw[i]
            key = (min(r[3], r[4]), max(r[3], r[4]))
            if key not in best or r[5] < raw[best[key]][5]:
                best[key] = i
        keep = np.array(sorted(best.values()))

    out = []
    for n, i in enumerate(keep):
        kind, p1, p2, a, b, d = raw[i]
        if path == "geodesic":
            pth = geodesic_path(p1, p2, ctx.prob, ctx.valid, geodesic_margin)
        else:
            pth = straight_path(p1, p2)
        out.append(Candidate(n, kind, p1, p2, a, b, d, pth, path))
    return out
