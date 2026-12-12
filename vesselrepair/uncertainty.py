"""Probability and uncertainty maps at native resolution (review items M1, M6, 3.3).

Three uncertainty sources are compared in the paper:

* ``mc_dropout``  - Dropout2d active, BatchNorm frozen (as in the notebook), T fixed
  (default 30; the report mixed 30 and 50)
* ``tta``         - 8 dihedral transforms (flips x 90-degree rotations)
* ``ensemble``    - several independently trained models

Each returns mean probability, variance, predictive entropy and mutual
information (epistemic part). If the network needs a smaller input
(HRF, FIVES), ``infer_scale`` resizes the IMAGE, and the maps are upsampled
back to the native grid; ground truth is never touched.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-7


def _to_tensor(rgb: np.ndarray, device) -> torch.Tensor:
    x = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None]
    return torch.from_numpy(np.ascontiguousarray(x)).to(device)


def _resize(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0:
        return x
    return F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False, recompute_scale_factor=False)


def summarize_samples(samples: np.ndarray) -> Dict[str, np.ndarray]:
    """samples: (T, H, W) probabilities -> mean, variance, entropy, mutual information."""
    s = np.clip(samples, EPS, 1 - EPS)
    mean = s.mean(0)
    ent = -(mean * np.log(mean) + (1 - mean) * np.log(1 - mean))
    exp_ent = -(s * np.log(s) + (1 - s) * np.log(1 - s)).mean(0)
    return {"mean": mean.astype(np.float32), "variance": s.var(0).astype(np.float32),
            "entropy": ent.astype(np.float32), "mi": np.maximum(ent - exp_ent, 0).astype(np.float32)}


@torch.no_grad()
def _forward(model: nn.Module, x: torch.Tensor, out_hw, scale: float) -> np.ndarray:
    xs = _resize(x, scale)
    h, w = xs.shape[-2:]
    ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16  # reflect-pad to a multiple of 16, as in the notebook
    if ph or pw:
        xs = F.pad(xs, (0, pw, 0, ph), mode="reflect")
    prob = torch.sigmoid(model(xs))[..., :h, :w]
    if prob.shape[-2:] != tuple(out_hw):
        prob = F.interpolate(prob, size=out_hw, mode="bilinear", align_corners=False)
    return prob[0, 0].cpu().numpy()


def enable_mc_dropout(model: nn.Module) -> None:
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train()


def predict_deterministic(model: nn.Module, rgb: np.ndarray, device="cpu", infer_scale: float = 1.0) -> Dict[str, np.ndarray]:
    model.eval()
    p = _forward(model, _to_tensor(rgb, device), rgb.shape[:2], infer_scale)
    z = np.zeros_like(p)
    return {"mean": p.astype(np.float32), "variance": z, "entropy": z, "mi": z}


def predict_mc_dropout(model: nn.Module, rgb: np.ndarray, n_samples: int = 30, device="cpu",
                       infer_scale: float = 1.0, seed: int = 0) -> Dict[str, np.ndarray]:
    torch.manual_seed(seed)
    enable_mc_dropout(model)
    x = _to_tensor(rgb, device)
    samples = np.stack([_forward(model, x, rgb.shape[:2], infer_scale) for _ in range(n_samples)])
    model.eval()
    return summarize_samples(samples)


def predict_tta(model: nn.Module, rgb: np.ndarray, device="cpu", infer_scale: float = 1.0) -> Dict[str, np.ndarray]:
    model.eval()
    x = _to_tensor(rgb, device)
    samples = []
    for k in range(4):
        for flip in (False, True):
            xt = torch.rot90(x, k, dims=(2, 3))
            if flip:
                xt = torch.flip(xt, dims=(3,))
            hw = xt.shape[-2:]
            p = torch.from_numpy(_forward(model, xt, hw, infer_scale))[None, None]
            if flip:
                p = torch.flip(p, dims=(3,))
            p = torch.rot90(p, -k, dims=(2, 3))
            samples.append(p[0, 0].numpy())
    return summarize_samples(np.stack(samples))


def predict_ensemble(models: Sequence[nn.Module], rgb: np.ndarray, device="cpu", infer_scale: float = 1.0) -> Dict[str, np.ndarray]:
    x = _to_tensor(rgb, device)
    samples = []
    for m in models:
        m.eval()
        samples.append(_forward(m, x, rgb.shape[:2], infer_scale))
    return summarize_samples(np.stack(samples))


def predict(method: str, model_or_models, rgb: np.ndarray, device="cpu", infer_scale: float = 1.0,
            n_samples: int = 30, seed: int = 0) -> Dict[str, np.ndarray]:
    if method == "none":
        return predict_deterministic(model_or_models, rgb, device, infer_scale)
    if method == "mc_dropout":
        return predict_mc_dropout(model_or_models, rgb, n_samples, device, infer_scale, seed)
    if method == "tta":
        return predict_tta(model_or_models, rgb, device, infer_scale)
    if method == "ensemble":
        return predict_ensemble(model_or_models, rgb, device, infer_scale)
    raise ValueError(method)


def load_external(path: str, shape) -> Dict[str, np.ndarray]:
    """Load maps exported by an external backbone (nnU-Net, FR-UNet, ...).

    Accepts ``.npy`` (probability only) or ``.npz`` with keys among
    ``mean``/``prob``, ``variance``, ``entropy``, ``mi``. Maps of another size
    are resized to ``shape`` (bilinear).
    """
    if path.endswith(".npy"):
        maps = {"mean": np.load(path)}
    else:
        z = np.load(path)
        maps = {k: z[k] for k in z.files}
        if "prob" in maps and "mean" not in maps:
            maps["mean"] = maps.pop("prob")
    out = {}
    for k in ("mean", "variance", "entropy", "mi"):
        a = maps.get(k)
        if a is None:
            a = np.zeros(shape, dtype=np.float32)
        a = np.squeeze(a).astype(np.float32)
        if a.shape != tuple(shape):
            t = torch.from_numpy(a)[None, None]
            a = F.interpolate(t, size=tuple(shape), mode="bilinear", align_corners=False)[0, 0].numpy()
        out[k] = a
    return out
