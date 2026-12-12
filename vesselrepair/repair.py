"""Accepting and rendering bridges, plus the baseline repair methods.

* bridges are drawn with a width equal to the mean of the two endpoint radii
  (the notebook drew 1-pixel lines), and never remove predicted pixels;
* acceptance is greedy by score; a candidate whose two components are already
  joined by an earlier accepted bridge is skipped (no redundant bridges);
* baselines: morphological closing, naive distance bridging, probability-only
  geodesic bridging.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from scipy import ndimage
from skimage.morphology import disk

from .candidates import Candidate, SegContext


class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.p[ra] = rb
        return True


def accept(cands: Sequence[Candidate], scores: np.ndarray, threshold: float, skip_redundant: bool = True,
           n_comp: Optional[int] = None) -> List[Candidate]:
    order = np.argsort(-np.asarray(scores, float), kind="stable")
    n = (n_comp or max([max(c.comp_a, c.comp_b) for c in cands], default=0)) + 1
    uf = _UnionFind(n)
    out = []
    for i in order:
        if not np.isfinite(scores[i]) or scores[i] < threshold:
            continue
        c = cands[i]
        if skip_redundant and not uf.union(c.comp_a, c.comp_b):
            continue
        out.append(c)
    return out


def render(ctx: SegContext, bridges: Sequence[Candidate], width: str = "endpoint") -> np.ndarray:
    out = ctx.binary.copy()
    for c in bridges:
        p = c.path
        line = np.zeros_like(out)
        line[p[:, 0], p[:, 1]] = True
        r = 0
        if width == "endpoint":
            r = int(round((ctx.radius[c.p1] + ctx.radius[c.p2]) / 2)) - 1
        if r > 0:
            y0, x0 = max(p[:, 0].min() - r, 0), max(p[:, 1].min() - r, 0)
            y1, x1 = p[:, 0].max() + r + 1, p[:, 1].max() + r + 1
            line[y0:y1, x0:x1] = ndimage.binary_dilation(line[y0:y1, x0:x1], structure=disk(r))
        out |= line & ctx.valid
    return out


def bridge_mask(ctx: SegContext, bridges: Sequence[Candidate]) -> np.ndarray:
    return render(ctx, bridges) & ~ctx.binary


# ----------------------------------------------------------------- baselines
def morphological_closing(binary: np.ndarray, valid: np.ndarray, radius: int = 2) -> np.ndarray:
    return (binary | ndimage.binary_closing(binary, structure=disk(radius))) & valid
