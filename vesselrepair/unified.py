"""Unified multi-domain training, domain-balanced sampling, and cross-backbone calibration."""
from __future__ import annotations

import copy
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .data.datasets import Record
from .losses import total_loss, tubed_skeleton
from .metrics import pixel_metrics
from .models import build_model
from .train import TrainConfig, set_seed
from .uncertainty import predict_deterministic, predict_mc_dropout


class BalancedPatchDataset(Dataset):
    """Multi-domain retinal dataset with safe zero-padding and scale jitter."""

    def __init__(
        self,
        records: Sequence[Record],
        patch_size: int = 384,
        augment: bool = True,
        scale_jitter: Tuple[float, float] = (0.85, 1.15),
        skel_recall_weight: float = 0.0,
        seed: int = 0,
    ):
        self.records = list(records)
        self.ps = int(patch_size)
        self.augment = augment
        self.scale_jitter = scale_jitter
        self.skel_recall_weight = skel_recall_weight
        self.rng = np.random.default_rng(seed)
        self.skels = (
            [tubed_skeleton(r.truth & r.valid) for r in self.records]
            if skel_recall_weight > 0
            else None
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        r = self.records[i]
        img = r.rgb.astype(np.float32) / 255.0
        truth = r.truth.astype(np.float32)
        valid = r.valid.astype(np.float32)
        skel = self.skels[i].astype(np.float32) if self.skels is not None else None

        if self.augment and self.scale_jitter is not None:
            s = float(self.rng.uniform(self.scale_jitter[0], self.scale_jitter[1]))
            if abs(s - 1.0) > 0.02:
                h, w = truth.shape
                sz = (max(32, int(round(w * s))), max(32, int(round(h * s))))
                img = cv2.resize(img, sz, interpolation=cv2.INTER_AREA)
                truth = (cv2.resize(truth, sz, interpolation=cv2.INTER_AREA) >= 0.35).astype(np.float32)
                valid = (cv2.resize(valid, sz, interpolation=cv2.INTER_AREA) >= 0.5).astype(np.float32)
                if skel is not None:
                    skel = (cv2.resize(skel, sz, interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)

        ps = self.ps
        h, w = truth.shape
        if h < ps or w < ps:
            ph, pw = max(0, ps - h), max(0, ps - w)
            img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="constant")
            truth = np.pad(truth, ((0, ph), (0, pw)), mode="constant")
            valid = np.pad(valid, ((0, ph), (0, pw)), mode="constant")
            if skel is not None:
                skel = np.pad(skel, ((0, ph), (0, pw)), mode="constant")
            h, w = truth.shape

        y0 = int(self.rng.integers(0, h - ps + 1))
        x0 = int(self.rng.integers(0, w - ps + 1))
        sl = (slice(y0, y0 + ps), slice(x0, x0 + ps))
        img, truth, valid = img[sl], truth[sl], valid[sl]
        if skel is not None:
            skel = skel[sl]

        if self.augment:
            k = int(self.rng.integers(0, 4))
            fh = bool(self.rng.integers(0, 2))
            fv = bool(self.rng.integers(0, 2))

            def _aug(a: np.ndarray) -> np.ndarray:
                a = np.rot90(a, k, axes=(0, 1))
                a = a[:, ::-1] if fh else a
                return a[::-1] if fv else a

            img, truth, valid = _aug(img), _aug(truth), _aug(valid)
            if skel is not None:
                skel = _aug(skel)
            gain = self.rng.uniform(0.9, 1.1, size=3).astype(np.float32)
            img = np.clip(img * gain + self.rng.uniform(-0.05, 0.05), 0.0, 1.0)

        out = {
            "image": torch.from_numpy(np.ascontiguousarray(np.transpose(img, (2, 0, 1)))).float(),
            "mask": torch.from_numpy(np.ascontiguousarray(truth))[None].float(),
            "valid": torch.from_numpy(np.ascontiguousarray(valid))[None].float(),
        }
        out["skel"] = (
            torch.from_numpy(np.ascontiguousarray(skel))[None].float()
            if skel is not None
            else torch.zeros(1)
        )
        return out


def make_domain_weights(records: Sequence[Record]) -> List[float]:
    """Inverse-dataset-frequency weights so every source dataset has equal sampling mass."""
    counts = Counter(r.dataset for r in records)
    return [1.0 / float(counts[r.dataset]) for r in records]


def train_unified_balanced(
    train_records: Sequence[Record],
    val_records: Sequence[Record],
    cfg: TrainConfig,
    device: str,
    samples_per_epoch: Optional[int] = None,
    val_eval_max: int = 24,
) -> Tuple[torch.nn.Module, float, Dict]:
    """Train a domain-balanced multi-dataset model with CosineAnnealing & val Dice early stop."""
    set_seed(cfg.seed)
    ps = cfg.patch_size or 384
    ds = BalancedPatchDataset(
        train_records,
        patch_size=ps,
        augment=cfg.augment,
        skel_recall_weight=cfg.skel_recall_weight,
        seed=cfg.seed,
    )
    weights = make_domain_weights(train_records)
    n_samples = samples_per_epoch or min(max(len(train_records), 240), 400)
    gen = torch.Generator().manual_seed(cfg.seed)
    sampler = WeightedRandomSampler(weights, num_samples=n_samples, replacement=True, generator=gen)
    loader = DataLoader(ds, batch_size=cfg.batch_size, sampler=sampler, num_workers=0, drop_last=False)

    model = build_model(cfg.model, cfg.base_channels, cfg.dropout_rate).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.max_epochs, 1), eta_min=cfg.lr * 0.05)

    # Balanced validation subset for fast per-epoch checkpoint selection
    val_sub = _balanced_subset(val_records, max_total=val_eval_max)

    use_amp = str(device).startswith("cuda") and torch.cuda.is_available()
    best_dice = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 1
    no_imp = 0

    for ep in range(1, cfg.max_epochs + 1):
        model.train()
        ep_loss, n_seen = 0.0, 0
        for b in loader:
            x = b["image"].to(device)
            y = b["mask"].to(device)
            v = b["valid"].to(device)
            skel = b["skel"].to(device) if cfg.skel_recall_weight > 0 else None
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                loss = total_loss(logits.float(), y, v, cfg.cldice_weight, cfg.skel_recall_weight, skel)
            else:
                loss = total_loss(model(x), y, v, cfg.cldice_weight, cfg.skel_recall_weight, skel)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * x.size(0)
            n_seen += x.size(0)
        sched.step()

        # Quick val check (T=1 deterministic eval for speed, MC=8 at final test)
        val_dices = []
        for r in val_sub:
            p = predict_deterministic(model, r.rgb, device=device, infer_scale=1.0)["mean"]
            val_dices.append(pixel_metrics(p >= 0.5, r.truth, r.valid)["dice"])
        mean_val = float(np.mean(val_dices))
        if mean_val > best_dice + 1e-4:
            best_dice = mean_val
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = ep
            no_imp = 0
        else:
            no_imp += 1
        if ep % 5 == 0 or ep == 1 or ep == cfg.max_epochs:
            print(
                f"  [Unified {cfg.model} s={cfg.seed}] ep={ep}/{cfg.max_epochs} "
                f"loss={ep_loss/max(n_seen,1):.4f} val_dice={mean_val:.4f} (best={best_dice:.4f}@{best_epoch})"
            )
        if no_imp >= cfg.patience:
            print(f"  Early stop at ep={ep} (best={best_dice:.4f}@{best_epoch})")
            break

    model.load_state_dict(best_state)
    # Tune optimal binary probability threshold on val_sub
    val_probs = [predict_mc_dropout(model, r.rgb, n_samples=4, device=device, infer_scale=1.0, seed=cfg.seed)["mean"] for r in val_sub]
    best_th, best_th_dice = 0.5, -1.0
    for th in np.linspace(0.35, 0.60, 11):
        d = float(np.mean([pixel_metrics(p >= th, r.truth, r.valid)["dice"] for p, r in zip(val_probs, val_sub)]))
        if d > best_th_dice:
            best_th_dice = d
            best_th = float(round(th, 3))

    return model, best_th, {"best_val_dice": best_dice, "best_epoch": best_epoch, "best_th": best_th}


def _balanced_subset(records: Sequence[Record], max_total: int = 24) -> List[Record]:
    by_ds: Dict[str, List[Record]] = {}
    for r in records:
        by_ds.setdefault(r.dataset, []).append(r)
    per_ds = max(1, max_total // max(len(by_ds), 1))
    out: List[Record] = []
    for ds in sorted(by_ds):
        out.extend(by_ds[ds][:per_ds])
    return out[:max_total]
