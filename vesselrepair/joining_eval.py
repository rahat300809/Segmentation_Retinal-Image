"""Reference gaps, the true-join definition and bridge precision / recall
(review items M4, M5, M10 and section 3.1).

Definitions (state these in the paper)
--------------------------------------
GT assignment of a predicted component
    Each predicted centreline pixel within ``tol`` px of a ground-truth vessel
    pixel takes that pixel's GT component label. The component gets the
    majority label if at least ``min_match`` of its centreline pixels matched,
    otherwise it is UNASSIGNED (label 0), e.g. a choroidal or noise component.

True join
    A bridge between predicted components a and b is TRUE if (1) a and b are
    assigned to the same GT component and (2) at least ``frac`` (default 80%)
    of the bridge centreline pixels lie within ``tol`` (default 2 px) of the GT
    centreline. It is UNVERIFIABLE if a or b is unassigned (strict scoring
    counts it as false; lenient scoring drops it). Otherwise it is FALSE.

Reference gap (the recall denominator)
    An unordered pair of predicted components (a, b), both assigned to the same
    GT component, whose closest centreline pixels are at most ``max_dist`` px
    apart and whose GT-centreline geodesic distance (between the GT skeleton
    pixels nearest to those two points) is at most ``max_gt_path`` px.
    A reference gap is REPAIRED if an accepted true bridge connects a and b.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import topology as T
from .candidates import Candidate, SegContext
from .metrics import _skeleton_graph


@dataclass
class GTContext:
    truth: np.ndarray
    valid: np.ndarray
    tol: float = 2.0

    def __post_init__(self):
        g = self.truth.astype(bool) & self.valid.astype(bool)
        self.truth = g
        self.gt_labels, self.n_gt = T.label8(g)
        self.gt_skel = T.skeleton(g)
        self.dist_to_gt, (self._iy, self._ix) = ndimage.distance_transform_edt(~g, return_indices=True)
        self.dist_to_gt_skel, (self._sy, self._sx) = ndimage.distance_transform_edt(~self.gt_skel, return_indices=True)
        self._graph, self._gy, self._gx, self._gidx = _skeleton_graph(self.gt_skel)

    def gt_label_at(self, ys, xs):
        lab = self.gt_labels[self._iy[ys, xs], self._ix[ys, xs]]
        return np.where(self.dist_to_gt[ys, xs] <= self.tol, lab, 0)

    def gt_geodesic(self, p, q, limit: float, return_path: bool = False):
        a = self._gidx[self._sy[p], self._sx[p]]
        b = self._gidx[self._sy[q], self._sx[q]]
        if a < 0 or b < 0:
            return (np.inf, None) if return_path else np.inf
        dist, pred = dijkstra(self._graph, indices=int(a), limit=limit, return_predecessors=True)
        d = float(dist[int(b)])
        if not return_path:
            return d
        if not np.isfinite(d):
            return d, None
        node, path = int(b), [int(b)]
        while node != int(a) and node >= 0:
            node = int(pred[node]); path.append(node)
        idx = np.asarray(path[::-1])
        return d, np.stack([self._gy[idx], self._gx[idx]], 1)


def assign_components(ctx: SegContext, gt: GTContext, min_match: float = 0.5) -> np.ndarray:
    """GT component label for every predicted component (index = predicted label)."""
    assign = np.zeros(ctx.n_comp + 1, dtype=int)
    ys, xs = np.nonzero(ctx.skel)
    if len(ys) == 0:
        return assign
    comp = ctx.labels[ys, xs]
    lab = gt.gt_label_at(ys, xs)
    for c in np.unique(comp):
        sel = comp == c
        labs = lab[sel]
        matched = labs[labs > 0]
        if len(matched) >= min_match * sel.sum() and len(matched):
            assign[c] = int(np.bincount(matched).argmax())
    # components whose skeleton is empty (one or two pixels): use their pixels
    for c, sl in enumerate(ndimage.find_objects(ctx.labels), start=1):
        if sl is None or assign[c] != 0 or ctx.comp_area[c] > 2:
            continue
        yy, xx = np.nonzero(ctx.labels[sl] == c)
        yy, xx = yy + sl[0].start, xx + sl[1].start
        l = gt.gt_label_at(yy, xx)
        if (l > 0).any():
            assign[c] = int(np.bincount(l[l > 0]).argmax())
    return assign


def label_candidate(cand: Candidate, assign: np.ndarray, gt: GTContext, frac: float = 0.8) -> str:
    a, b = assign[cand.comp_a], assign[cand.comp_b]
    if a == 0 or b == 0:
        return "unverifiable"
    if a != b:
        return "false"
    p = cand.path
    on = gt.dist_to_gt_skel[p[:, 0], p[:, 1]] <= gt.tol
    return "true" if on.mean() >= frac else "false"


def reference_gaps(ctx: SegContext, gt: GTContext, assign: np.ndarray, max_dist: float = 15.0,
                   max_gt_path: float = 20.0) -> Set[Tuple[int, int]]:
    ys, xs = np.nonzero(ctx.skel)
    if len(ys) == 0:
        return set()
    pts = np.stack([ys, xs], 1)
    comp = ctx.labels[ys, xs]
    tree = cKDTree(pts)
    pairs = tree.query_pairs(max_dist, output_type="ndarray")
    best: Dict[Tuple[int, int], Tuple[float, int, int]] = {}
    if len(pairs):
        a, b = comp[pairs[:, 0]], comp[pairs[:, 1]]
        ok = (a != b) & (assign[a] > 0) & (assign[a] == assign[b])
        pairs, a, b = pairs[ok], a[ok], b[ok]
        d = np.hypot(*(pts[pairs[:, 0]] - pts[pairs[:, 1]]).T)
        for (i, j), ai, bi, di in zip(pairs, a, b, d):
            key = (int(min(ai, bi)), int(max(ai, bi)))
            if key not in best or di < best[key][0]:
                best[key] = (float(di), int(i), int(j))
    # a gap must be "adjacent": the GT centreline between the two components may not
    # pass through a third predicted component (A-B-C: only A-B and B-C are gaps)
    gaps = set()
    for key, (d, i, j) in best.items():
        g, path = gt.gt_geodesic(tuple(pts[i]), tuple(pts[j]), limit=max_gt_path * 1.5, return_path=True)
        if g > max_gt_path or path is None:
            continue
        on = ctx.labels[path[:, 0], path[:, 1]]
        on = on[(on > 0)]
        if np.all(np.isin(on, key)):
            gaps.add(key)
    return gaps


def evaluate_bridges(accepted: Sequence[Candidate], labels: Dict[int, str], ref: Set[Tuple[int, int]]) -> Dict[str, float]:
    n = len(accepted)
    n_true = sum(labels[c.cid] == "true" for c in accepted)
    n_false = sum(labels[c.cid] == "false" for c in accepted)
    n_unv = sum(labels[c.cid] == "unverifiable" for c in accepted)
    repaired = {(min(c.comp_a, c.comp_b), max(c.comp_a, c.comp_b)) for c in accepted if labels[c.cid] == "true"}
    rec = len(repaired & ref) / len(ref) if ref else float("nan")
    prec_strict = n_true / n if n else float("nan")
    prec_len = n_true / (n_true + n_false) if (n_true + n_false) else float("nan")
    f1 = 2 * prec_strict * rec / (prec_strict + rec) if n and ref and (prec_strict + rec) > 0 else float("nan")
    return {"bridges": n, "true": n_true, "false": n_false, "unverifiable": n_unv,
            "false_merges_strict": n_false + n_unv, "precision_strict": prec_strict,
            "precision_lenient": prec_len, "reference_gaps": len(ref), "gaps_repaired": len(repaired & ref),
            "recall": rec, "f1": f1}


def label_all(ctx: SegContext, gt: GTContext, cands: Iterable[Candidate], frac: float = 0.8):
    assign = assign_components(ctx, gt)
    labels = {c.cid: label_candidate(c, assign, gt, frac) for c in cands}
    return assign, labels
