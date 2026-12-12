"""Synthetic fundus-like vessel images for tests and for a demo / smoke run.

NOT for results. A random vessel tree is drawn inside a circular field of view;
a fake "network output" is made by blurring the ground truth, fading thin
vessels, cutting gaps and adding a few parallel near-touching vessels and noise
blobs, so that candidate generation, labelling, scoring and calibration all
have something realistic to work on.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy import ndimage
from skimage.draw import disk as draw_disk, line_aa

from .data.datasets import Record


def _draw_tree(rng, h, w, n_roots=3, depth=5):
    gt = np.zeros((h, w), bool)
    cy, cx = h // 2, w // 2
    segs = []

    def grow(y, x, ang, width, d):
        if d == 0 or width < 0.6:
            return
        L = rng.uniform(25, 60) * (0.8 + 0.1 * d)
        y2, x2 = y + L * np.sin(ang), x + L * np.cos(ang)
        segs.append((y, x, y2, x2, width))
        for s in (-1, 1):
            grow(y2, x2, ang + s * rng.uniform(0.3, 0.7), width * rng.uniform(0.6, 0.8), d - 1)

    for k in range(n_roots):
        a = 2 * np.pi * k / n_roots + rng.uniform(-0.3, 0.3)
        grow(cy + rng.uniform(-10, 10), cx + rng.uniform(-10, 10), a, rng.uniform(3, 4.5), depth)
    for (y1, x1, y2, x2, wd) in segs:
        rr, cc, _ = line_aa(int(y1), int(x1), int(np.clip(y2, 0, h - 1)), int(np.clip(x2, 0, w - 1)))
        ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        m = np.zeros((h, w), bool); m[rr[ok], cc[ok]] = True
        r = max(int(round(wd / 2)), 0)
        if r:
            m = ndimage.binary_dilation(m, iterations=r)
        gt |= m
    return gt


def make_record(seed: int = 0, size: Tuple[int, int] = (320, 320), name: str = None) -> Tuple[Record, Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    h, w = size
    valid = np.zeros((h, w), bool)
    rr, cc = draw_disk((h // 2, w // 2), min(h, w) // 2 - 4, shape=(h, w))
    valid[rr, cc] = True
    gt = _draw_tree(rng, h, w) & valid
    radius = ndimage.distance_transform_edt(gt)
    # fake network output: blurred GT, thin vessels fainter, plus noise
    prob = ndimage.gaussian_filter(gt.astype(float), 0.8)
    thin = ndimage.grey_dilation(radius, size=3) <= 1.5
    prob = np.where(gt & thin, prob * rng.uniform(0.45, 0.95, size=prob.shape), prob)
    # gaps on true vessels
    ys, xs = np.nonzero(gt & thin)
    for i in rng.choice(len(ys), size=min(30, len(ys)), replace=False):
        r2, c2 = draw_disk((ys[i], xs[i]), rng.uniform(2, 6), shape=(h, w))
        prob[r2, c2] *= rng.uniform(0.05, 0.45)
    # false-positive blobs (choroid-like) and a parallel near-touching vessel
    for _ in range(10):
        r2, c2 = draw_disk((rng.integers(20, h - 20), rng.integers(20, w - 20)), rng.uniform(1.5, 3), shape=(h, w))
        prob[r2, c2] = np.maximum(prob[r2, c2], rng.uniform(0.55, 0.8))
    prob = np.clip(prob + ndimage.gaussian_filter(rng.normal(0, 0.12, prob.shape), 1.0), 0, 1) * valid
    var = (0.02 * prob * (1 - prob) + 0.002 * rng.random(prob.shape)).astype(np.float32)
    mi = (0.5 * var).astype(np.float32)
    ent = (-(np.clip(prob, 1e-6, 1 - 1e-6) * np.log(np.clip(prob, 1e-6, 1)))).astype(np.float32)
    g = (200 - 90 * ndimage.gaussian_filter(gt.astype(float), 1.0) + rng.normal(0, 4, (h, w))).clip(0, 255)
    rgb = np.stack([np.full((h, w), 180.0), g, np.full((h, w), 60.0)], -1)
    rgb = (rgb * valid[..., None]).astype(np.uint8)
    rec = Record(name or f"synthetic_{seed:03d}.png", "SYNTHETIC", rgb, gt, valid)
    return rec, {"mean": prob.astype(np.float32), "variance": var, "mi": mi, "entropy": ent}


def make_dataset(n: int, seed: int = 0, size=(320, 320)) -> Tuple[List[Record], Dict[str, Dict[str, np.ndarray]]]:
    recs, maps = [], {}
    for i in range(n):
        r, m = make_record(seed + i, size)
        recs.append(r); maps[r.name] = m
    return recs, maps
