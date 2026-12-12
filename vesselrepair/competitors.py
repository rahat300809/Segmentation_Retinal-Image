"""Wrappers for external topology-repair competitors under identical FOV and evaluation protocol.

Includes:
1. VNR (Dulau et al., ICCV 2023): ``external_competitors/ICCV2023`` gapFilling + rebranchOrRemove.
2. Carneiro-Esteves et al. (Neurocomputing / MICCAI TGI3 2024): ``external_competitors/plug-and-play-reco-regularization``
   pretrained 2D MONAI U-Net iterative reconnector (``2D_model_cco``, trained on synthetic CCO trees).
3. DMT Persistence Skeleton (Hu et al. 2021 / Gupta et al. 2023 prior): Discrete Morse Theory
   superlevel saddle-peak 1D unstable manifold reconnection along probability ridges.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from scipy import ndimage
from scipy.sparse.csgraph import minimum_spanning_tree
from skimage.morphology import skeletonize
from skimage.segmentation import watershed

from . import topology as T

REPO_ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = REPO_ROOT / "external_competitors"

_CE_CACHE = {}


def _ensure_vnr_path():
    p = str(EXT_DIR / "ICCV2023")
    if p not in sys.path:
        sys.path.insert(0, p)


def _group_points_by_label(pts: np.ndarray, labels: np.ndarray) -> dict[int, list[tuple[int, int]]]:
    groups: dict[int, list[tuple[int, int]]] = {}
    if len(pts) == 0:
        return groups
    labs = labels[pts[:, 0], pts[:, 1]]
    for (y, x), lab in zip(pts, labs):
        groups.setdefault(int(lab), []).append((int(y), int(x)))
    return groups


def _fast_check_branching(pair, labels, stats, main_label: int, comp_end: dict, comp_cross: dict, skel: np.ndarray):
    from gapFilling import getLinePixList

    p1, p2 = pair
    l1, l2 = int(labels[p1]), int(labels[p2])
    if l1 == l2:
        return []
    if l1 != main_label and l2 == main_label:
        smallest = p1
        s_lab = l1
    elif l1 == main_label and l2 != main_label:
        smallest = p2
        s_lab = l2
    elif stats[l1, cv2.CC_STAT_AREA] < stats[l2, cv2.CC_STAT_AREA]:
        smallest = p1
        s_lab = l1
    else:
        smallest = p2
        s_lab = l2

    cand = [pt for pt in (comp_end.get(s_lab, []) + comp_cross.get(s_lab, [])) if pt not in pair]
    if not cand:
        return []
    cand_arr = np.asarray(cand, dtype=np.float64)
    dists = np.hypot(cand_arr[:, 0] - smallest[0], cand_arr[:, 1] - smallest[1])
    nearest = cand[int(np.argmin(dists))]

    u = (pair[::-1] + [nearest]) if smallest == p1 else (pair + [nearest])
    q1, q2, q3 = u
    if q1 == q2 or q2 == q3:
        return []
    a = np.array([q2[0] - q1[0], q2[1] - q1[1]], dtype=np.float64)
    b = np.array([q2[0] - q3[0], q2[1] - q3[1]], dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return []
    angle = round(float(np.degrees(np.arccos(np.clip(np.dot(a, b) / denom, -1.0, 1.0)))))
    if angle < 135:
        return []

    line_pts = getLinePixList(q1, q2)
    sum_path = 0
    for e in line_pts:
        if e != q1 and e != q2:
            sum_path += int(skel[e])
    return pair if sum_path == 0 else []


def vnr_dulau2023(mask: np.ndarray, valid: np.ndarray, apply_rebranch: bool = False,
                  min_pix: int = 12, max_remove_area: int = 16,
                  max_gap_dist: float = 12.0) -> np.ndarray:
    """Run VNR (Dulau et al., ICCV 2023) on a binary vessel mask inside ``valid`` FOV.

    FP/FN-aware defaults (V4 tune on Unified MiT-B2 held-out DRIVE/CHASE/STARE/HRF):
    - ``max_gap_dist=12``: short gaps only → fewer false bridges (lower FP).
    - ``min_pix=12``: drop tiny noise blobs before pairing → fewer spurious joins.
    - ``apply_rebranch=False``: no mass component deletion (avoids Betti gaming + FN from
      wiping true capillaries). Set True + ``max_remove_area`` only for official-style cleanup.
    """
    _ensure_vnr_path()
    from gapFilling import getMutualShortestDistancePairs, propagateBranchWidth, removeSmallPix

    m = (mask.astype(bool) & valid.astype(bool))
    if m.sum() < 10:
        return m
    img = m.astype(np.uint8) * 255
    img = removeSmallPix(img, minPixAreaToKeep=min_pix)
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(img, connectivity=8)
    if n_lab <= 2:
        return (img > 0) & valid.astype(bool)

    main_label = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    skel = skeletonize(img > 0)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    nbrs = cv2.filter2D(skel.astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT) * skel
    ends = np.argwhere(nbrs == 1)
    crosses = np.argwhere(nbrs == 3)
    comp_end = _group_points_by_label(ends, labels)
    comp_cross = _group_points_by_label(crosses, labels)

    def _accept_pair(pair) -> bool:
        if not pair or len(pair) != 2:
            return False
        (y0, x0), (y1, x1) = pair
        dist = float(np.hypot(y0 - y1, x0 - x1))
        return dist <= float(max_gap_dist)

    valid_pairs = []
    if len(ends) >= 2:
        for e in getMutualShortestDistancePairs(ends, ends):
            try:
                pair = _fast_check_branching(e, labels, stats, main_label, comp_end, comp_cross, skel)
                if pair and _accept_pair(pair):
                    valid_pairs.append(pair)
            except Exception:
                continue
    if len(ends) >= 1 and len(crosses) >= 1:
        for e in getMutualShortestDistancePairs(ends, crosses):
            try:
                pair = _fast_check_branching(e, labels, stats, main_label, comp_end, comp_cross, skel)
                if pair and _accept_pair(pair):
                    valid_pairs.append(pair)
            except Exception:
                continue

    for vp in valid_pairs:
        y0, x0 = vp[0]
        y1, x1 = vp[1]
        cv2.line(img, (x0, y0), (x1, y1), 200, 1)
        try:
            img = propagateBranchWidth(img, (x1, y1))
        except Exception:
            img[img == 200] = 255

    gf = ((img > 0).astype(np.uint8) * 255)
    if not apply_rebranch:
        return (gf > 0) & valid.astype(bool)

    try:
        rr = _fast_rebranch_or_remove(gf.copy(), max_remove_area=max_remove_area)
        return (rr > 0) & valid.astype(bool)
    except Exception:
        return (gf > 0) & valid.astype(bool)


def _fast_rebranch_or_remove(img: np.ndarray, max_remove_area: int = 32) -> np.ndarray:
    """ICCV2023 ``rebranchOrRemove`` with deletion capped to tiny noise blobs.

    Official code deletes any non-main component that fails to rebranch, which
    forces a single connected component. For fair joining benchmarks we only
    delete components with ``CC_STAT_AREA <= max_remove_area``.
    """
    from rebranchOrRemove import getPListBelongsToLine, propagateBranchWidth

    img = np.copy(img)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(img.astype(np.uint8), connectivity=8)
    if num_labels <= 2:
        return img
    main_label = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1

    skel = skeletonize(img > 0)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    nbrs = cv2.filter2D(skel.astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT) * skel
    ends = np.argwhere(nbrs == 1)
    crosses = np.argwhere(nbrs == 3)
    comp_end = _group_points_by_label(ends, labels)
    comp_cross = _group_points_by_label(crosses, labels)
    _, labels_skel, stats_skel, _ = cv2.connectedComponentsWithStats(skel.astype(np.uint8), connectivity=8)

    to_rebranch = []
    to_remove = []
    for label in range(1, num_labels):
        if label == main_label:
            continue
        branch_end_p = comp_end.get(label, [])
        branch_cross_p = comp_cross.get(label, [])
        rebranch_list = []
        for end_p in branch_end_p:
            other = [p for p in (branch_end_p + branch_cross_p) if p != end_p]
            if not other:
                continue
            arr_o = np.asarray(other, dtype=np.float64)
            dists = np.hypot(arr_o[:, 0] - end_p[0], arr_o[:, 1] - end_p[1])
            nearest = other[int(np.argmin(dists))]
            for p in getPListBelongsToLine(img, nearest, end_p):
                if img[p] == 255 and labels[p] == main_label:
                    rebranch_list.append((end_p, p, float(np.hypot(end_p[0] - p[0], end_p[1] - p[1]))))
                    break

        rebranched = False
        for end_p, new_p, plen in sorted(rebranch_list, key=lambda x: x[2]):
            min_cc_area = stats_skel[labels_skel[end_p], cv2.CC_STAT_AREA]
            if plen < min_cc_area:
                to_rebranch.append((end_p, new_p))
                rebranched = True
                break
        if not rebranched and int(stats[label, cv2.CC_STAT_AREA]) <= int(max_remove_area):
            to_remove.append(label)

    if to_remove:
        rm_mask = np.isin(labels, to_remove)
        img[rm_mask] = 0
    for end_p, new_p in to_rebranch:
        cv2.line(img, end_p[::-1], new_p[::-1], 200, 1)
        try:
            img = propagateBranchWidth(img, end_p[::-1])
        except Exception:
            img[img == 200] = 255
    return img


def _load_carneiro_model(model_name: str = "2D_model_cco", device: Optional[str] = None):
    import monai

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (model_name, dev)
    if key in _CE_CACHE:
        return _CE_CACHE[key]
    m_dir = EXT_DIR / "plug-and-play-reco-regularization" / "modeles" / model_name
    cfg = json.loads((m_dir / "config_training.json").read_text())
    net = monai.networks.nets.UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
        norm=cfg["norm"],
    ).to(dev).eval()
    sd = torch.load(m_dir / "best_metric_model.pth", map_location=dev, weights_only=False)
    net.load_state_dict(sd, strict=True)
    _CE_CACHE[key] = (net, tuple(cfg["patch_size"]), dev)
    return _CE_CACHE[key]


def carneiro_esteves_2024(mask: np.ndarray, valid: np.ndarray, model_name: str = "2D_model_cco",
                          iterations: int = 5, device: Optional[str] = None) -> np.ndarray:
    """Run Carneiro-Esteves et al. (2024) learned binary vessel reconnector (official MONAI UNet)."""
    import monai

    net, patch_size, dev = _load_carneiro_model(model_name, device)
    v = valid.astype(bool)
    cur = (mask.astype(bool) & v).astype(np.float32)
    if cur.sum() < 4:
        return cur > 0.5
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16) if str(dev).startswith("cuda") else torch.no_grad():
        for _ in range(iterations):
            x = torch.from_numpy(cur)[None, None].to(dev)
            out = monai.inferers.sliding_window_inference(x, patch_size, 32, net, mode="gaussian", overlap=0.5)
            cur = ((torch.sigmoid(out.float())[0, 0].cpu().numpy() >= 0.5) & v).astype(np.float32)
    return (cur > 0.5) & v


def dmt_persistence_reconnect(prob: np.ndarray, mask: np.ndarray, valid: np.ndarray,
                              threshold: float = 0.5, th_persistence: float = 0.08,
                              max_dist: int = 15) -> np.ndarray:
    """Discrete Morse Theory (DMT) persistence-filtered ridge reconnection baseline.

    Extracts 1D Morse ridge candidates via watershed/cost-pathing on the inverted
    likelihood field ``1 - prob`` within the band ``prob >= threshold - th_persistence``,
    bridging nearby foreground components whose saddle height clears the persistence bar.
    """
    from skimage.graph import route_through_array

    v = valid.astype(bool)
    base = mask.astype(bool) & v
    lab, n = T.label8(base)
    if n < 2:
        return base

    ridge_floor = max(0.05, float(threshold) - float(th_persistence))
    candidate_band = (prob >= ridge_floor) & v
    out = base.copy()
    skel = T.skeleton(base)
    ends = T.endpoints(skel)
    ey, ex = np.nonzero(ends)
    if len(ey) < 2:
        return out

    # Order endpoints and check nearby components connected within the persistence band
    coords = np.column_stack([ey, ex])
    comp_ids = lab[ey, ex]
    cost_arr = np.where(candidate_band, np.clip(1.0 - prob, 1e-4, 1.0), 1e6)
    dil = ndimage.binary_dilation(base, structure=np.ones((3, 3)))
    cost_arr = np.where(dil, np.minimum(cost_arr, 0.25), cost_arr)

    used_pairs = set()
    for i in range(len(coords)):
        y1, x1 = int(coords[i, 0]), int(coords[i, 1])
        c1 = int(comp_ids[i])
        dy = coords[:, 0] - y1
        dx = coords[:, 1] - x1
        dists = np.hypot(dy, dx)
        nbrs = np.nonzero((dists >= 2.0) & (dists <= max_dist) & (comp_ids != c1))[0]
        if len(nbrs) == 0:
            continue
        best_j = nbrs[int(np.argmin(dists[nbrs]))]
        pair_key = (min(c1, int(comp_ids[best_j])), max(c1, int(comp_ids[best_j])))
        if pair_key in used_pairs:
            continue
        y2, x2 = int(coords[best_j, 0]), int(coords[best_j, 1])
        pad = 4
        r0, r1 = max(0, min(y1, y2) - pad), min(prob.shape[0], max(y1, y2) + pad + 1)
        c0, c1_ = max(0, min(x1, x2) - pad), min(prob.shape[1], max(x1, x2) + pad + 1)
        sub_cost = cost_arr[r0:r1, c0:c1_]
        try:
            path, total = route_through_array(sub_cost, (y1 - r0, x1 - c0), (y2 - r0, x2 - c0), fully_connected=True)
        except Exception:
            continue
        if total >= 1e5:
            continue
        pts = np.asarray(path)
        py, px = pts[:, 0] + r0, pts[:, 1] + c0
        interior = ~base[py, px]
        if interior.any() and prob[py[interior], px[interior]].min() >= ridge_floor:
            out[py, px] = True
            used_pairs.add(pair_key)
    return out & v
