"""Training losses, all restricted to the field of view.

``masked_bce_dice_loss`` and ``soft_cldice_loss`` reproduce the notebook
(cells 108, 130-131). ``skeleton_recall_loss`` (Kirchhoff et al., ECCV 2024)
is added as a cheaper topology-aware training baseline (review item M9).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from skimage.morphology import skeletonize


def masked_bce_dice_loss(logits, targets, valid, bce_weight: float = 0.5):
    bce_map = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    bce = (bce_map * valid).sum() / valid.sum().clamp_min(1.0)
    probs = torch.sigmoid(logits) * valid
    tgt = targets * valid
    dims = (1, 2, 3)
    inter = (probs * tgt).sum(dim=dims)
    denom = probs.sum(dim=dims) + tgt.sum(dim=dims)
    dice = (2 * inter + 1.0) / (denom + 1.0)
    dice_loss = (1.0 - dice).mean()
    return bce_weight * bce + (1 - bce_weight) * dice_loss


# --------------------------------------------------------------------- clDice
def _soft_erode(x):
    v = -F.max_pool2d(-x, kernel_size=(3, 1), stride=1, padding=(1, 0))
    h = -F.max_pool2d(-x, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.minimum(v, h)


def _soft_dilate(x):
    return F.max_pool2d(x, kernel_size=3, stride=1, padding=1)


def _soft_open(x):
    return _soft_dilate(_soft_erode(x))


def soft_skeletonize(x, iterations: int = 10):
    skel = F.relu(x - _soft_open(x))
    for _ in range(iterations):
        x = _soft_erode(x)
        delta = F.relu(x - _soft_open(x))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice_loss(logits, targets, valid, iterations: int = 10, eps: float = 1e-6):
    pred = torch.sigmoid(logits) * valid
    tgt = targets * valid
    sp, st = soft_skeletonize(pred, iterations), soft_skeletonize(tgt, iterations)
    dims = (1, 2, 3)
    tprec = (sp * tgt).sum(dims) / sp.sum(dims).clamp_min(eps)
    tsens = (st * pred).sum(dims) / st.sum(dims).clamp_min(eps)
    cl = 2 * tprec * tsens / (tprec + tsens).clamp_min(eps)
    return 1 - cl.mean()


# ------------------------------------------------------------ Skeleton Recall
def tubed_skeleton(truth: np.ndarray, radius: int = 1) -> np.ndarray:
    """Ground-truth skeleton dilated by ``radius`` (precomputed once per image)."""
    sk = skeletonize(truth.astype(bool))
    if radius > 0:
        sk = ndimage.binary_dilation(sk, structure=np.ones((3, 3)), iterations=radius)
    return sk.astype(np.float32)


def skeleton_recall_loss(logits, tubed_skel, valid, eps: float = 1e-6):
    """1 - soft recall of the prediction on the tubed GT skeleton."""
    pred = torch.sigmoid(logits) * valid
    ts = tubed_skel * valid
    dims = (1, 2, 3)
    recall = (pred * ts).sum(dims) / ts.sum(dims).clamp_min(eps)
    return 1 - recall.mean()


def total_loss(logits, targets, valid, cldice_weight: float = 0.0, skel_recall_weight: float = 0.0,
               tubed_skel=None):
    """Weighted sum used by ``vesselrepair.train``.

    With ``cldice_weight = w`` this is the notebook's ``BCE-Dice + w * clDice``
    (``cd_total_loss``), so lambda = 0.10 means the same thing as in the report.
    """
    loss = masked_bce_dice_loss(logits, targets, valid)
    if cldice_weight > 0:
        loss = loss + cldice_weight * soft_cldice_loss(logits, targets, valid)
    if skel_recall_weight > 0:
        if tubed_skel is None:
            raise ValueError("skeleton recall needs the tubed skeleton tensor")
        loss = loss + skel_recall_weight * skeleton_recall_loss(logits, tubed_skel, valid)
    return loss
