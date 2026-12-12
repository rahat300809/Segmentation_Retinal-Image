"""Backbone training with inner validation, threshold selection and fixed seeds.

Same protocol as the notebook (AdamW 1e-3, weight decay 1e-4, up to 20 epochs,
patience 5, threshold chosen on the inner validation images only, then refit on
all training images for the best epoch count), with three changes:

* augmentation (flips, 90-degree rotations, mild colour jitter) and optional
  random patches for large images (HRF, FIVES);
* the threshold maximises the MEAN PER-IMAGE Dice (the notebook used pooled
  pixel counts), matching how results are reported;
* everything is seeded and the run configuration is saved with the weights.
"""
from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data.datasets import Record, inner_split
from .losses import total_loss, tubed_skeleton
from .metrics import pixel_metrics
from .models import build_model


@dataclass
class TrainConfig:
    model: str = "dropout_unet"
    base_channels: int = 16
    dropout_rate: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 20
    patience: int = 5
    batch_size: int = 2
    cldice_weight: float = 0.10
    skel_recall_weight: float = 0.0
    augment: bool = True
    patch_size: Optional[int] = None  # e.g. 512 for HRF / FIVES
    train_scale: float = 1.0  # resize images for training (labels resized with nearest; eval stays native)
    n_inner_val: int = 4
    seed: int = 0
    refit_on_all: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class VesselDataset(Dataset):
    def __init__(self, records: Sequence[Record], cfg: TrainConfig, train: bool, seed: int = 0):
        self.records, self.cfg, self.train = list(records), cfg, train
        self.rng = np.random.default_rng(seed)
        self.skels = [tubed_skeleton(r.truth & r.valid) for r in self.records] if cfg.skel_recall_weight > 0 else None

    def __len__(self):
        return len(self.records)

    def _scale(self, img, truth, valid, skel):
        s = self.cfg.train_scale
        if s == 1.0:
            return img, truth, valid, skel
        import cv2
        h, w = truth.shape
        size = (max(16, int(round(w * s))), max(16, int(round(h * s))))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        nn_ = lambda a: cv2.resize(a.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(np.float32)
        return img, nn_(truth), nn_(valid), (nn_(skel) if skel is not None else None)

    def __getitem__(self, i):
        r = self.records[i]
        img = r.rgb.astype(np.float32) / 255.0
        truth = r.truth.astype(np.float32)
        valid = r.valid.astype(np.float32)
        skel = self.skels[i] if self.skels is not None else None
        img, truth, valid, skel = self._scale(img, truth, valid, skel)
        if self.train and self.cfg.patch_size:
            ps = self.cfg.patch_size
            h, w = truth.shape
            y0 = int(self.rng.integers(0, max(h - ps, 0) + 1)); x0 = int(self.rng.integers(0, max(w - ps, 0) + 1))
            sl = (slice(y0, y0 + ps), slice(x0, x0 + ps))
            img, truth, valid = img[sl], truth[sl], valid[sl]
            skel = skel[sl] if skel is not None else None
        if self.train and self.cfg.augment:
            square = truth.shape[0] == truth.shape[1]
            # 90-degree turns would change the shape of non-square images (DRIVE is 584 x 565)
            k = int(self.rng.integers(0, 4)) if square else int(self.rng.choice([0, 2]))
            flip_h, flip_v = bool(self.rng.integers(0, 2)), bool(self.rng.integers(0, 2))
            def aug(a):
                a = np.rot90(a, k, axes=(0, 1))
                a = a[:, ::-1] if flip_h else a
                return a[::-1] if flip_v else a
            img, truth, valid = aug(img), aug(truth), aug(valid)
            skel = aug(skel) if skel is not None else None
            gain = self.rng.uniform(0.9, 1.1, size=3).astype(np.float32)
            img = np.clip(img * gain + self.rng.uniform(-0.05, 0.05), 0, 1)
        out = {
            "image": torch.from_numpy(np.ascontiguousarray(np.transpose(img, (2, 0, 1)))).float(),
            "mask": torch.from_numpy(np.ascontiguousarray(truth))[None].float(),
            "valid": torch.from_numpy(np.ascontiguousarray(valid))[None].float(),
        }
        out["skel"] = torch.from_numpy(np.ascontiguousarray(skel))[None].float() if skel is not None else torch.zeros(1)
        return out


def _loader(records, cfg, train, seed):
    g = torch.Generator().manual_seed(seed)
    bs = cfg.batch_size if train else 1
    return DataLoader(VesselDataset(records, cfg, train, seed), batch_size=bs, shuffle=train, num_workers=0, generator=g)


def _epoch(model, loader, cfg, device, optimizer=None) -> float:
    train = optimizer is not None
    model.train(train)
    tot, n = 0.0, 0
    use_amp = str(device).startswith("cuda") and torch.cuda.is_available()
    with torch.set_grad_enabled(train):
        for b in loader:
            x, y, v = b["image"].to(device), b["mask"].to(device), b["valid"].to(device)
            skel = b["skel"].to(device) if cfg.skel_recall_weight > 0 else None
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                loss = total_loss(logits.float(), y, v, cfg.cldice_weight, cfg.skel_recall_weight, skel)
            else:
                loss = total_loss(model(x), y, v, cfg.cldice_weight, cfg.skel_recall_weight, skel)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            tot += float(loss.item()) * x.size(0); n += x.size(0)
    return tot / max(n, 1)


def _new_model(cfg, device):
    return build_model(cfg.model, cfg.base_channels, cfg.dropout_rate).to(device)


def fit(train_records, val_records, cfg: TrainConfig, device="cpu", log=print) -> Tuple[torch.nn.Module, int, float]:
    set_seed(cfg.seed)
    model = _new_model(cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    tl, vl = _loader(train_records, cfg, True, cfg.seed), _loader(val_records, cfg, False, cfg.seed)
    best, best_state, best_epoch, bad = float("inf"), copy.deepcopy(model.state_dict()), 1, 0
    for ep in range(1, cfg.max_epochs + 1):
        tr = _epoch(model, tl, cfg, device, opt)
        va = _epoch(model, vl, cfg, device)
        log(f"epoch {ep:02d} train {tr:.4f} val {va:.4f}")
        if va < best - 1e-4:
            best, best_state, best_epoch, bad = va, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= cfg.patience:
                log("early stop"); break
    model.load_state_dict(best_state)
    return model, best_epoch, best


def fit_fixed(records, epochs: int, cfg: TrainConfig, device="cpu", log=print):
    set_seed(cfg.seed + 1000)
    model = _new_model(cfg, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    tl = _loader(records, cfg, True, cfg.seed + 1000)
    for ep in range(1, epochs + 1):
        log(f"refit epoch {ep:02d} loss {_epoch(model, tl, cfg, device, opt):.4f}")
    return model


def select_threshold(prob_maps: List[np.ndarray], records: Sequence[Record],
                     grid=np.round(np.arange(0.30, 0.801, 0.025), 3)) -> Tuple[float, List[float]]:
    """Threshold maximising the mean per-image Dice on the given (inner-validation) images."""
    scores = []
    for t in grid:
        scores.append(float(np.mean([pixel_metrics(p >= t, r.truth, r.valid)["dice"] for p, r in zip(prob_maps, records)])))
    return float(grid[int(np.argmax(scores))]), scores


def train_backbone(records: Sequence[Record], cfg: TrainConfig, out_dir: str | Path, device="cpu", log=print):
    """Inner split -> early stopping -> threshold on inner val -> optional refit -> save."""
    from .uncertainty import predict_deterministic

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    tr, va = inner_split(records, cfg.n_inner_val, seed=cfg.seed)
    model, best_epoch, best_loss = fit(tr, va, cfg, device, log)
    probs = [predict_deterministic(model, r.rgb, device, cfg.train_scale)["mean"] for r in va]
    thr, curve = select_threshold(probs, va)
    log(f"threshold {thr:.3f} (inner-val mean Dice {max(curve):.4f}), best epoch {best_epoch}")
    if cfg.refit_on_all:
        model = fit_fixed(records, best_epoch, cfg, device, log)
    torch.save({"model_state_dict": model.state_dict(), "threshold": thr, "config": asdict(cfg),
                "best_epoch": best_epoch, "inner_val": [r.name for r in va]}, out_dir / f"backbone_seed{cfg.seed}.pth")
    (out_dir / f"backbone_seed{cfg.seed}.json").write_text(json.dumps(
        {"threshold": thr, "best_epoch": best_epoch, "best_val_loss": best_loss, "config": asdict(cfg),
         "inner_val": [r.name for r in va], "train": [r.name for r in tr]}, indent=2))
    return model, thr


def load_backbone(path: str | Path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = TrainConfig(**ck.get("config", {})) if "config" in ck else TrainConfig()
    model = build_model(cfg.model, cfg.base_channels, cfg.dropout_rate).to(device)
    state = ck.get("model_state_dict", ck)
    model.load_state_dict(state, strict=True)
    return model, float(ck.get("threshold", 0.5)), cfg


def out_of_fold_predictions(records: Sequence[Record], cfg: TrainConfig, k: int = 4, device="cpu",
                            uncertainty: str = "mc_dropout", n_samples: int = 30, log=print):
    """Out-of-fold maps for the TRAINING images, used to train the gap scorer.

    Predictions of a model on its own training images have unrealistically few
    gaps; out-of-fold maps look like test-time maps.
    """
    from .data.datasets import kfold_split
    from .uncertainty import predict

    maps, thresholds = {}, {}
    for fold, (tr, te) in enumerate(kfold_split(records, k, seed=cfg.seed)):
        c = copy.deepcopy(cfg); c.seed = cfg.seed + 100 * (fold + 1)
        tr_in, va = inner_split(tr, min(cfg.n_inner_val, max(1, len(tr) // 4)), seed=c.seed)
        model, _, _ = fit(tr_in, va, c, device, log)
        probs = [predict("none", model, r.rgb, device, c.train_scale)["mean"] for r in va]
        thr, _ = select_threshold(probs, va)
        for r in te:
            maps[r.name] = predict(uncertainty, model, r.rgb, device, c.train_scale, n_samples)
            thresholds[r.name] = thr
    return maps, thresholds
