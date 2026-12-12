# Q1 revision: what changed in the code and why

The original notebooks are kept for provenance: `Segmantation.ipynb` is unchanged. `Retinal_Vessel_Accepted_Pipeline.ipynb`
is rewritten on top of the new `vesselrepair/` package, with the same stages. All
experiments for the paper should be run from the package (scripts or the revised notebook).

## 1. Review item → code

| Review item | Change | Where |
|---|---|---|
| M1 "uncertainty-guided" in name only (no gate used MC variance) | MC variance, mutual information and entropy **along the gap** are scorer features; ablation flag `--drop-group uncertainty` | `features.py`, `scripts/train_scorer.py` |
| M2 weak backbone, non-standard protocol | Official DRIVE 20/20 split (error message points to the official archive if test labels are missing); 3 seeds; augmentation; any backbone's maps importable (`--external-dir`) | `data/datasets.py`, `train.py`, `scripts/export_maps.py` |
| M3 tiny effect sizes | Hodges–Lehmann differences with BCa bootstrap CIs, effect size r, images improved / worse | `stats.py` |
| M4 one operating point per method | Bridge precision–recall sweeps for naive, Rules-5G (continuous margin), geodesic and learned | `benchmark.pr_sweep`, `rules.rules_5g_score` |
| M5 no recall | Reference gaps (adjacent component pairs on the same GT vessel, ≤ 20 px GT path) → recall, F1 | `joining_eval.reference_gaps` |
| M6 CHASE_DB1 resized, contradicts the claim | Native 999 × 960; GT never resized; documented FOV mask; protocol 20/8 or 14/14; CHASE-trained, cross-domain and 5-image recalibration settings | `data/datasets.py`, notebook Evaluation C |
| M7 gates designed on evaluation images | Rules-5G frozen as a baseline; learned scorer trained on out-of-fold maps of training images; threshold calibrated on other training images | `rules.py`, `scorer.py`, `train.out_of_fold_predictions`, `conformal.py` |
| M8 headline from 4 images | All summaries per image over the full test set, Wilson CIs for bridge precision | `benchmark.py`, notebook |
| M9 novelty | Learned, calibrated gap scorer + conformal risk control (E[false merges / candidate] ≤ α) and Learn-then-Test (false-merge proportion, with prob. ≥ 1 − δ) | `scorer.py`, `conformal.py` |
| M10 "true join" undefined, choroid cases | One definition: same GT component **and** ≥ 80% of the bridge centreline within 2 px of the GT centreline; bridges touching components with no GT counterpart are "unverifiable" (strict: counted false; lenient: dropped) | `joining_eval.py` |
| 3.1 missing metrics | Sensitivity, specificity, accuracy, MCC, AUC-ROC, AUC-PR, Betti-1, Euler, CAL, path connectivity, Betti matching (optional package), biomarkers | `metrics.py`, `biomarkers.py` |
| 3.2 statistics | Two-sided Wilcoxon only, Holm per metric, minimum attainable exact p reported, mixed model across datasets | `stats.py`, `scripts/analyze.py` |
| 5.5 C bottleneck failure | Bridges follow the minimum-cost path on −log p instead of a straight line | `candidates.geodesic_path` |
| 5.9 clinical relevance | Fractal dimension, tortuosity, length density, branch points; ICC(2,1) and Bland–Altman vs ground truth | `biomarkers.py`, notebook Evaluation D |

## 2. Problems found in the original code

1. **DBSCAN de-duplication drops real gaps.** Clustering gap midpoints with eps = 5 merges
   candidates of *different* component pairs and keeps only the shortest. On a synthetic test
   image this left candidates for 6 of 17 reference gaps; de-duplicating per component pair keeps
   all 17. It is now off by default (still used for the notebook-faithful baselines).
2. **"100% precision" for images with no bridges.** `Precision (%)` defaulted to 100 when nothing was
   added, which inflates per-image tables. Now NaN.
3. **Single-pixel fragments could never be joined.** Endpoints required exactly one skeleton
   neighbour, so isolated skeleton points were never candidates. Now included.
4. **CHASE_DB1 ground truth was resized with nearest neighbour** (999 × 960 → 592 × 576), which breaks
   thin vessels and is the likely cause of the Betti-0 increase. Now native resolution.
5. **Bridges were 1 px wide and could be redundant.** Now drawn at the endpoint vessel width;
   a bridge whose components are already joined is skipped.
6. **The final gates used no uncertainty** (only the MC mean), despite the title.
7. **The true-join check was lenient and not component-aware** (≥ 50% of line pixels within
   1 px of any GT pixel). A shortcut between two different GT vessels across GT-covered pixels counted as true.
8. **The 7-step path walk could revisit pixels** (it only excluded the previous pixel). Fixed.
9. **Mixed one- and two-sided tests**; thresholds chosen by pooled Dice on a narrow 0.45–0.55 grid
   in the accepted notebook. Now two-sided only, mean per-image Dice, 0.30–0.80 grid.
10. **90° rotation augmentation breaks batching on non-square images.** This bug was not in the
    original, but it was introduced and then caught by the new end-to-end test. Fixed: 180° turns plus flips for non-square images.

## 3. Re-analysis of the results already in `Results/Q1_Paper` (no new experiments)

`python scripts/reanalyze_existing_results.py` → `Results/Q1_Paper/reanalysis/`

| Dataset | Comparison | Metric | Median difference [95% CI] | Images better / worse | Holm p |
|---|---|---|---|---|---|
| DRIVE 5-fold (n = 20) | Rules-5G vs base | clDice | +0.00056 [+0.00002, +0.00095] | 14 / 6 | 0.106 |
| DRIVE 5-fold | Rules-5G vs base | Dice | +0.00037 [+0.00021, +0.00052] | 17 / 3 | 0.0003 |
| DRIVE 5-fold | Rules-5G vs naive | Betti-0 error | +31 [+25, +44] (naive repairs more) | 0 / 20 | 0.0001 |
| CHASE_DB1 (n = 14) | Rules-5G vs closing | clDice | −0.0024 [−0.0044, −0.0003] | 3 / 11 | 0.035 |
| CHASE_DB1 | Rules-5G vs naive | Dice | −0.0009 [−0.0014, −0.0006] | 0 / 14 | 0.0001 |

Bridge precision with Wilson 95% CIs: DRIVE 82.7% (78.2–86.4%), 56 false merges, 20 of them in a
single image and 9 of 20 images with at least one. CHASE_DB1 94.7% (88.2–97.7%).

So the clDice gain on DRIVE is **not significant** with a two-sided, corrected test. On CHASE_DB1
the rules lose to morphological closing on clDice in 11 of 14 images. The report should say this,
and the revised method has to beat it.

## 4. How to run (real data)

```bash
pip install -r requirements.txt
python -m pytest -q tests                                  # 16 tests on synthetic data, ~5 s

# backbone (3 seeds) and maps
python scripts/train_backbone.py --dataset DRIVE --root data/DRIVE --config configs/drive.yaml --seeds 0 1 2 --out runs/drive
python scripts/export_maps.py --dataset DRIVE --root data/DRIVE --split test --checkpoints runs/drive/backbone_seed0.pth --out maps/drive_test
python scripts/export_maps.py --dataset DRIVE --root data/DRIVE --split train --oof 4 --config configs/drive.yaml --out maps/drive_train_oof

# scorer, calibration, benchmark, statistics
python scripts/train_scorer.py --dataset DRIVE --root data/DRIVE --maps maps/drive_train_oof --out runs/drive/scorer.joblib
python scripts/calibrate.py   --dataset DRIVE --root data/DRIVE --split train --maps maps/drive_train_oof --scorer runs/drive/scorer.joblib --alpha 0.1 --out runs/drive/lambda.json
python scripts/run_benchmark.py --dataset DRIVE --root data/DRIVE --split test --maps maps/drive_test --scorer runs/drive/scorer.joblib --lambda-json runs/drive/lambda.json --out results/drive_test
python scripts/analyze.py --results results/drive_test results/chase_test --out results/analysis
```

Calibrate on images the scorer was not trained on (split the out-of-fold training images, as the
notebook does), otherwise the guarantee does not hold. With n calibration images, conformal risk
control cannot certify α below 1/(n + 1); FIVES (600 training images) is the natural calibration
source for the final paper.

## 5. Not done here (needs your data and GPU)

* No result in this branch comes from real images: everything was tested on synthetic data only.
* nnU-Net / FR-UNet / transformer backbones are run in their own code bases; import their maps with
  `scripts/export_maps.py --external-dir`.
* Betti matching needs the authors' package (Betti-Matching-3D); without it the metric is NaN, never 0.
* VNR (Dulau et al. 2023) and learned reconnection (Carneiro-Esteves et al. 2024) baselines are not
  re-implemented; run the authors' code on the same binary masks and evaluate the outputs with `metrics.all_metrics`.
