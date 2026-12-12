"""Write probability / uncertainty maps at native resolution, one .npz per image.

Either from trained checkpoints (``--checkpoints``; several = deep ensemble) or
out-of-fold on the TRAINING split (``--oof K``), which is what the gap scorer
is trained on.

Maps from an external backbone are imported with ``--external-dir``.

usage:
  python scripts/export_maps.py --dataset DRIVE --root data/DRIVE --split test \
      --checkpoints runs/drive/backbone_seed0.pth --uncertainty mc_dropout --out maps/drive_test
  python scripts/export_maps.py --dataset DRIVE --root data/DRIVE --split train --oof 4 \
      --config configs/drive.yaml --out maps/drive_train_oof
"""
import argparse
import json
from dataclasses import fields
from pathlib import Path

from _common import device, load_config, load_records, save_maps

from vesselrepair.train import TrainConfig, load_backbone, out_of_fold_predictions
from vesselrepair.uncertainty import predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--checkpoints", nargs="*", default=[])
    ap.add_argument("--oof", type=int, default=0, help="K for out-of-fold maps on the given split")
    ap.add_argument("--config", default=None)
    ap.add_argument("--uncertainty", default="mc_dropout", choices=["none", "mc_dropout", "tta", "ensemble"])
    ap.add_argument("--mc-samples", type=int, default=30)
    ap.add_argument("--infer-scale", type=float, default=None)
    ap.add_argument("--external-dir", default=None,
                    help="folder of <image stem>.npy/.npz maps from another backbone (nnU-Net, FR-UNet, ...)")
    ap.add_argument("--threshold", type=float, default=0.5, help="binarisation threshold for --external-dir maps")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    cfg_d = load_config(a.config)
    recs = load_records(a.dataset, a.root, a.split, **cfg_d.get("loader", {}))
    dev = device()
    thresholds = {}
    if a.external_dir:
        from vesselrepair.uncertainty import load_external

        for r in recs:
            stem = Path(r.name).stem
            src = next((p for p in Path(a.external_dir).glob(f"{stem}.np*")), None)
            if src is None:
                raise SystemExit(f"no external map for {r.name} in {a.external_dir}")
            save_maps(out, r.name, load_external(str(src), r.shape))
            thresholds[r.name] = a.threshold
    elif a.oof:
        names = {f.name for f in fields(TrainConfig)}
        cfg = TrainConfig(**{k: v for k, v in cfg_d.get("train", {}).items() if k in names})
        maps, thr = out_of_fold_predictions(recs, cfg, a.oof, dev, a.uncertainty, a.mc_samples)
        for r in recs:
            save_maps(out, r.name, maps[r.name])
        thresholds = thr
    else:
        if not a.checkpoints:
            raise SystemExit("give --checkpoints or --oof")
        loaded = [load_backbone(p, dev) for p in a.checkpoints]
        models = [m for m, _, _ in loaded]
        thr = float(sum(t for _, t, _ in loaded) / len(loaded))
        scale = a.infer_scale if a.infer_scale is not None else loaded[0][2].train_scale
        for r in recs:
            src = models if a.uncertainty == "ensemble" else models[0]
            maps = predict(a.uncertainty, src, r.rgb, dev, scale, a.mc_samples)
            save_maps(out, r.name, maps)
            thresholds[r.name] = thr
            print(f"  {r.name}")
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    print(f"maps -> {out}")


if __name__ == "__main__":
    main()
