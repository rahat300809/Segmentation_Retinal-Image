"""Adapters for external stronger backbones: FR-UNet (official weights) and nnU-Net v2."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import Grayscale, Normalize, ToTensor

from .data.datasets import Record
from .metrics import pixel_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]
FRUNET_DIR = REPO_ROOT / "external_competitors" / "FR-UNet"


def _register_bunch_stub():
    import munch

    if "bunch" not in sys.modules:
        bmod = types.ModuleType("bunch")
        bmod.Bunch = munch.Munch
        sys.modules["bunch"] = bmod


def _pad_multiple(t: torch.Tensor, mult: int = 16):
    _, _, h, w = t.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph or pw:
        t = F.pad(t, (0, pw, 0, ph), mode="constant", value=0.0)
    return t, h, w


def predict_frunet_mc(
    records: Sequence[Record],
    weight_path: str | Path,
    n_mc: int = 8,
    device: Optional[str] = None,
    seed: int = 0,
    max_side: int = 592,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Run official FR-UNet with MC-Dropout (Dropout2d=0.2 built into FR-UNet blocks).

    Follows FR-UNet's exact Grayscale + global Z-score + per-image min-max [0, 1] normalization,
    returning ``mean``, ``variance``, ``entropy``, and ``mi`` per record name.

    Large inputs (e.g. CHASE ~960x999) are temporarily resized so longest side <= ``max_side``
    for GPU memory safety, then probability maps are bilinearly upsampled back to native size.
    """
    _register_bunch_stub()
    if str(FRUNET_DIR) not in sys.path:
        sys.path.insert(0, str(FRUNET_DIR))
    from models.fr_unet import FR_UNet

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(dev).startswith("cuda"):
        torch.cuda.empty_cache()
    ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}
    model = FR_UNet(num_classes=1, num_channels=1, feature_scale=2, dropout=0.2, fuse=True, out_ave=True).to(dev)
    model.load_state_dict(sd, strict=True)

    imgs_t = [ToTensor()(Grayscale(1)(Image.fromarray(r.rgb))) for r in records]
    all_cat = torch.cat(imgs_t, dim=0)
    mean, std = float(all_cat.mean()), float(all_cat.std())
    norm_fn = Normalize([mean], [std])

    torch.manual_seed(seed)
    out_maps: Dict[str, Dict[str, np.ndarray]] = {}
    for rec, im in zip(records, imgs_t):
        orig_h, orig_w = int(im.shape[-2]), int(im.shape[-1])
        longest = max(orig_h, orig_w)
        if longest > max_side:
            scale = max_side / float(longest)
            new_h = max(16, int(round(orig_h * scale)))
            new_w = max(16, int(round(orig_w * scale)))
            im_in = F.interpolate(im.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False)[0]
        else:
            im_in = im

        n = norm_fn(im_in)
        n = (n - n.min()) / (n.max() - n.min() + 1e-8)
        x, h, w = _pad_multiple(n.unsqueeze(0), 16)
        x = x.to(dev)

        # Deterministic mean pass
        model.eval()
        with torch.no_grad():
            det_small = torch.sigmoid(model(x))[0, 0, :h, :w].detach()

        # MC stochastic dropout passes for uncertainty quantification
        if n_mc > 1:
            model.train()
            samples_t = []
            with torch.no_grad():
                for _ in range(n_mc):
                    samples_t.append(torch.sigmoid(model(x))[0, 0, :h, :w].detach())
            samples = torch.stack(samples_t, dim=0)
            mc_mean = samples.mean(dim=0)
            p_small = 0.5 * det_small + 0.5 * mc_mean
            var_small = samples.var(dim=0)
            eps = 1e-6
            pc = p_small.clamp(eps, 1 - eps)
            ent_small = (-pc * torch.log(pc) - (1 - pc) * torch.log(1 - pc))
            sc = samples.clamp(eps, 1 - eps)
            mean_ent = (-sc * torch.log(sc) - (1 - sc) * torch.log(1 - sc)).mean(dim=0)
            mi_small = torch.clamp(ent_small - mean_ent, min=0.0)
        else:
            p_small = det_small
            var_small = torch.zeros_like(p_small)
            eps = 1e-6
            pc = p_small.clamp(eps, 1 - eps)
            ent_small = (-pc * torch.log(pc) - (1 - pc) * torch.log(1 - pc))
            mi_small = torch.zeros_like(p_small)

        def _to_native(t: torch.Tensor) -> np.ndarray:
            if t.shape[-2] != orig_h or t.shape[-1] != orig_w:
                t = F.interpolate(t[None, None].float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False)[0, 0]
            return t.float().cpu().numpy().astype(np.float32)

        out_maps[rec.name] = {
            "mean": _to_native(p_small),
            "det_mean": _to_native(det_small),
            "variance": _to_native(var_small),
            "entropy": _to_native(ent_small),
            "mi": _to_native(mi_small),
        }
        del x, det_small, p_small, var_small, ent_small, mi_small
        if str(dev).startswith("cuda"):
            torch.cuda.empty_cache()

    model.cpu()
    del model
    if str(dev).startswith("cuda"):
        torch.cuda.empty_cache()
    return out_maps


def pick_best_thresholds(records: Sequence[Record], maps: Dict[str, Dict[str, np.ndarray]],
                         grid=np.arange(0.30, 0.71, 0.05)) -> Dict[str, float]:
    """Select global optimal F1/Dice threshold across records or return 0.5."""
    best_t, best_d = 0.5, -1.0
    for t in grid:
        ds = [pixel_metrics(maps[r.name]["mean"] >= t, r.truth, r.valid)["dice"] for r in records]
        if float(np.mean(ds)) > best_d:
            best_d, best_t = float(np.mean(ds)), float(t)
    return {r.name: best_t for r in records}
