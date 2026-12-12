"""Skeleton and topology primitives with STATED conventions.

Conventions (report these in the paper; review item 3.1):
* skeleton: ``skimage.morphology.skeletonize`` (Zhang-Suen thinning in 2D),
  computed on the binary mask restricted to the field of view;
* foreground connectivity: 8-neighbourhood; background connectivity:
  4-neighbourhood (the complementary pair, so Betti numbers are consistent);
* Betti-0: number of 8-connected foreground components;
* Betti-1: number of holes = 4-connected background components that do not
  touch the image border (the image is padded by one background pixel).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

EIGHT = np.ones((3, 3), dtype=bool)
FOUR = ndimage.generate_binary_structure(2, 1)
_NEIGH = np.ones((3, 3), dtype=np.uint8)
_NEIGH[1, 1] = 0


def skeleton(mask: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    m = mask.astype(bool)
    if valid is not None:
        m = m & valid.astype(bool)
    return skeletonize(m)


def neighbour_count(skel: np.ndarray) -> np.ndarray:
    return ndimage.convolve(skel.astype(np.uint8), _NEIGH, mode="constant", cval=0) * skel


def endpoints(skel: np.ndarray, include_isolated: bool = False) -> np.ndarray:
    """Centreline pixels with one neighbour; ``include_isolated`` adds 0-neighbour
    pixels (fragments whose skeleton is a single point, which the notebook could
    never join)."""
    n = neighbour_count(skel)
    return skel & ((n == 1) | ((n == 0) if include_isolated else False))


def junctions(skel: np.ndarray) -> np.ndarray:
    return skel & (neighbour_count(skel) >= 3)


def label8(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    return ndimage.label(mask.astype(bool), structure=EIGHT)


def betti0(mask: np.ndarray) -> int:
    return int(label8(mask)[1])


def betti1(mask: np.ndarray) -> int:
    padded = np.pad(~mask.astype(bool), 1, constant_values=True)
    _, n_bg = ndimage.label(padded, structure=FOUR)
    return int(max(n_bg - 1, 0))


def euler_characteristic(mask: np.ndarray) -> int:
    return betti0(mask) - betti1(mask)


def local_radius(mask: np.ndarray) -> np.ndarray:
    """Distance to background: approximate vessel radius at each foreground pixel."""
    return ndimage.distance_transform_edt(mask.astype(bool))
