"""Choose the acceptance threshold on calibration images (conformal risk control / Learn-then-Test).

Calibration images must not be test images. Use out-of-fold maps of the
training images, or a few labelled images of the target dataset under shift.

usage:
  python scripts/calibrate.py --dataset DRIVE --root data/DRIVE --split train --maps maps/drive_train_oof \
      --scorer runs/drive/scorer_logreg.joblib --method crc --alpha 0.05 --out runs/drive/lambda.json
  # recalibration on 5 CHASE_DB1 training images:  --dataset CHASE_DB1 ... --split train --n-images 5
"""
import argparse
import json
from pathlib import Path

import numpy as np

from _common import load_config, load_maps, load_records, load_thresholds

from vesselrepair.conformal import CalImage, crc_threshold, ltt_threshold, realised
from vesselrepair.scorer import CandidateConfig, GapScorer, build_image_candidates


def cal_images(recs, maps_dir, scorer, cc, lenient=False):
    thr = load_thresholds(maps_dir)
    out = []
    for r in recs:
        ic = build_image_candidates(r.name, r.rgb, r.valid, load_maps(maps_dir, r.name), thr[r.name], cc, r.truth)
        t = ic.table
        if not len(t):
            out.append(CalImage(np.zeros(0), np.zeros(0, bool), np.zeros((0, 2), int)))
            continue
        bad = (t["label"] == "false") if lenient else (t["label"] != "true")
        out.append(CalImage(scorer.score(t), bad.to_numpy(), t[["comp_a", "comp_b"]].to_numpy()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--maps", required=True)
    ap.add_argument("--scorer", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--method", default="crc", choices=["crc", "ltt"])
    ap.add_argument("--loss", default="fp_per_candidate", choices=["fp_per_candidate", "fp_capped"])
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--B", type=float, default=5.0)
    ap.add_argument("--n-images", type=int, default=0, help="use only the first N images (target recalibration)")
    ap.add_argument("--lenient", action="store_true", help="do not count unverifiable bridges as false")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg_d = load_config(a.config)
    recs = load_records(a.dataset, a.root, a.split, **cfg_d.get("loader", {}))
    if a.n_images:
        recs = recs[: a.n_images]
    cc = CandidateConfig(**cfg_d.get("candidates", {}))
    imgs = cal_images(recs, a.maps, GapScorer.load(a.scorer), cc, a.lenient)
    n = len(imgs)
    if a.method == "crc":
        lam = crc_threshold(imgs, a.alpha, a.loss, a.B)
        if a.alpha < 1.0 / (n + 1):
            print(f"warning: alpha {a.alpha} < 1/(n+1) = {1/(n+1):.3f}: CRC cannot certify it with {n} images")
    else:
        lam = ltt_threshold(imgs, a.alpha, a.delta)
    info = {"lambda": lam, "method": a.method, "loss": a.loss, "alpha": a.alpha, "delta": a.delta, "B": a.B,
            "n_calibration_images": n, "calibration_images": [r.name for r in recs], "lenient": a.lenient,
            "on_calibration_set": realised(imgs, lam)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
