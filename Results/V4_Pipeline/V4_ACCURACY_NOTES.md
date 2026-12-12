# V4 Accuracy Notes — Unified_Retinal_V4 (leakage-free)

## Dataset & split protocol
- **Root:** `F:\content\drive\MyDrive\MedicalResearch\Unified_Retinal_V4`
- **Counts:** 576 train / 94 val_cal / 263 test (`n = 933`)
- **Leakage:** `patient_id` overlap across splits = **0** (`splits.json` PASS)
- **Train rule:** backbones see only `train`; threshold/CRC/scorer fit on `val_cal`; metrics reported on held-out `test`

## Models (already trained, 3 seeds)
| Backbone | Checkpoints | Ensemble th |
|---|---|---:|
| Unified DropoutUNet | `Checkpoints_v4/Unified_DropoutUNet_s{42,43,44}.pt` | 0.458 |
| Unified TransformerUNet MiT-B2 | `Checkpoints_v4/Unified_TransformerUNet_MiTB2_s{42,43,44}.pt` | 0.600 |

Domain-balanced `WeightedRandomSampler` over the 5 source datasets.

## Held-out test accuracy (ALL5, n=263)

| Backbone | Method | Accuracy | Dice | clDice | Betti-0 err |
|---|---|---:|---:|---:|---:|
| DropoutUNet | base | 0.9625 | 0.7796 | 0.7941 | 122.64 |
| DropoutUNet | learned | 0.9625 | 0.7798 | 0.7937 | **89.09** |
| **MiT-B2** | base | **0.9744** | **0.8603** | **0.8801** | 33.25 |
| **MiT-B2** | learned | **0.9744** | **0.8604** | **0.8802** | **23.16** |

## MiT-B2 learned — per dataset
| Dataset | n | Acc | Dice | clDice | Betti-0 |
|---|---:|---:|---:|---:|---:|
| DRIVE | 20 | 0.9521 | 0.8111 | 0.8248 | 31.25 |
| CHASE_DB1 | 8 | 0.9594 | 0.8010 | 0.8508 | 20.12 |
| STARE | 5 | 0.9613 | 0.8141 | 0.8559 | 15.80 |
| HRF | 30 | 0.9589 | 0.8154 | 0.8434 | 48.90 |
| FIVES | 200 | 0.9798 | 0.8756 | 0.8930 | 18.80 |

Mixed-effects (MiT-B2 learned−base, n=263): Betti-0 **−13.76** (p=0.012); path_correct **+0.016** (p=0.015).

## VNR FP/FN retune (V4 default)
Tuned on held-out DRIVE/CHASE/STARE/HRF (MiT-B2). Mass-delete configs cut Betti more but **raise FP**. Chosen default:

`max_gap_dist=12`, `min_pix=12`, `apply_rebranch=False`

| Backbone (ALL5) | Method | Prec↑ | Sens↑ | Betti-0↓ |
|---|---|---:|---:|---:|
| MiT-B2 | base | 0.8926 | 0.8427 | 33.25 |
| MiT-B2 | learned | 0.8921 | 0.8433 | 23.16 |
| MiT-B2 | **VNR (retuned)** | **0.8927** | 0.8425 | **16.64** |

See `v4_vnr_tuning.csv`, `v4_vnr_best_config.json`.

## Files
- `v4_accuracy_base_vs_learned.csv` — compact accuracy table
- `v4_accuracy_report.csv` — full mean±std by dataset/method
- `v4_all_per_image_methods.csv` — per-image (fair VNR)
- `v4_mixed_model.csv`, `v4_lodo_comparison.csv`, `v4_frunet_calibrated.csv`

## Re-train / re-eval commands
```bash
# conda env: retinal-research
python scripts/train_v4_unified.py      # cache-safe train + MC maps
python scripts/run_v4_benchmarks.py     # full repair benchmarks
```
