"""Train the segmentation backbone on a training split (one run per seed).

usage:
  python scripts/train_backbone.py --dataset DRIVE --root data/DRIVE --config configs/drive.yaml --seeds 0 1 2 --out runs/drive
"""
import argparse
from dataclasses import fields

from _common import device, load_config, load_records

from vesselrepair.train import TrainConfig, train_backbone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg_d = load_config(a.config)
    names = {f.name for f in fields(TrainConfig)}
    train_kw = {k: v for k, v in cfg_d.get("train", {}).items() if k in names}
    recs = load_records(a.dataset, a.root, "train", **cfg_d.get("loader", {}))
    for s in a.seeds:
        cfg = TrainConfig(**{**train_kw, "seed": s})
        print(f"=== seed {s} ===")
        train_backbone(recs, cfg, a.out, device())


if __name__ == "__main__":
    main()
