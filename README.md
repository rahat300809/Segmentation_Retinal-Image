# Retinal Blood Vessel Segmentation (DRIVE)

End-to-end experimental pipeline comparing classical vessel enhancement, Random Forest pixel classification, Baseline U-Net, TopoMask augmentation, and **clDice topology-preserving loss** for retinal blood vessel segmentation on the **DRIVE** dataset.

---

## Visual Preview (`21_training.tif` — Fold 1)

![Baseline U-Net Fold 1 Segmentation Overview](temp_segmentation_plot.png)

![Retinal Vessel Prediction and Error Map](output.png)

*Color legend in error map: **Green** = True Positive (TP), **Red** = False Positive (FP), **Blue** = False Negative (FN).*

---

## Methods & Experimental Pipeline

All experiments are implemented and executed sequentially in [`Segmantation.ipynb`](Segmantation.ipynb) using **5-fold cross-validation** across the 20 labeled DRIVE training images (`584 × 565` pixels; 16 outer-train / 4 outer-test per fold, with an inner split of 12 train / 4 validation for early stopping and validation threshold selection):

1. **Classical Vessel Filtering (Frangi / Channel Comparison)**  
   Green-channel extraction and RGB mean/median fusion baselines.
2. **Random Forest Pixel Classifier**  
   8 hand-crafted pixel features trained inside the valid retinal FOV mask across 5 folds.
3. **Baseline U-Net (`base_channels=16`, ~1.94M parameters)**  
   Trained with Masked BCE + Dice loss (`AdamW`, `lr=1e-3`, `weight_decay=1e-4`, up to 20 epochs with early stopping patience 5).
4. **U-Net + TopoMask Augmentation**  
   Topology-aware vessel masking augmentation during training (`skan` + morphological skeleton branches).
5. **U-Net + clDice (Centerline Dice) Loss**  
   Soft-skeletonization (`soft_erode` / iterative morphological thinning) combined with Masked BCE + Dice loss to preserve vessel continuity, evaluated across loss weights `0.05`, `0.10`, and `0.20`.

---

## Quantitative Results

### 1. Classical Green-Channel Baseline (Single Image Reference)

| Method | Dice | Precision | Recall |
| :--- | :---: | :---: | :---: |
| **Green Channel Only** | **0.6683** | **0.7556** | 0.5990 |
| RGB Median Fusion | 0.6124 | 0.6377 | 0.5890 |
| RGB Mean Fusion | 0.6059 | 0.6000 | **0.6119** |

### 2. 5-Fold Cross-Validation Summary (`experiment_cv_reports.json`)

| Model | Mean Dice (± Std) | Mean Precision | Mean Recall |
| :--- | :---: | :---: | :---: |
| Random Forest (8 features) | 0.6847 (± 0.0301) | **0.7672** | 0.6230 |
| **Baseline U-Net** | **0.7612** (± 0.0346) | 0.7561 | 0.7745 |
| U-Net + TopoMask | 0.7412 (± 0.0562) | 0.7198 | **0.7871** |
| U-Net + clDice | 0.7529 (± 0.0452) | 0.7530 | 0.7742 |

<details>
<summary>Per-Fold Cross-Validation Breakdown (Folds 1–5)</summary>

| Model | Fold 1 Dice | Fold 2 Dice | Fold 3 Dice | Fold 4 Dice | Fold 5 Dice |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.7132 | 0.6853 | 0.6338 | 0.6747 | 0.7166 |
| Baseline U-Net | 0.7950 | **0.7783** | **0.6951** | **0.7630** | 0.7748 |
| U-Net + TopoMask | 0.7705 | 0.7722 | 0.6303 | 0.7527 | 0.7806 |
| U-Net + clDice | **0.7952** | 0.7782 | 0.6779 | 0.7240 | **0.7890** |

</details>

### 3. Fold 1 Pooled Evaluation: Baseline U-Net vs. U-Net + clDice

| Metric | Baseline U-Net (`thresh=0.600`) | U-Net + clDice (`thresh=0.475`) | Difference |
| :--- | :---: | :---: | :---: |
| **Dice** | **79.99%** | 79.66% | -0.34% |
| **Precision** | **84.00%** | 75.90% | -8.10% |
| **Recall** | 76.35% | **83.81%** | **+7.46%** |
| True Positives (TP) | 90,709 | **99,570** | +8,861 |
| False Negatives (FN) | 28,102 | **19,241** | -8,861 |

### 4. clDice Loss Weight Ablation Study (Fold 1)

| clDice Weight | Threshold | Dice | Precision | Recall | Test clDice |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.05** | 0.525 | **80.55%** | **81.99%** | 79.15% | 76.77% |
| **0.10** | 0.450 | 80.31% | 81.17% | 79.47% | 76.60% |
| **0.20** | 0.425 | 79.04% | 73.36% | **85.67%** | **76.95%** |

### 5. Skeleton Connectivity & Gap Analysis (`21_training.tif`)

Comparing vessel fragmentation, endpoints, and branch points inside the valid retinal FOV using `skimage.morphology.skeletonize` and 8-connected component labeling (`scipy.ndimage.label`):

| Model Checkpoint | Threshold | Connected Components | Skeleton Pixels | Endpoints | Branch Points |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ground Truth (`21_manual1.gif`) | — | 19 | 7,774 | 122 | 583 |
| Baseline U-Net (`baseline_fold1.pth`) | 0.600 | 156 | 6,162 | 287 | 278 |
| U-Net + clDice (`cldice_weight_0.1_fold1.pth`) | 0.525 | 125 | 6,415 | 264 | 259 |
| **U-Net + clDice (`cldice_fold1.pth`)** | 0.475 | **70** *(~55% fewer breaks)* | **6,796** | — | — |

* **Vessel Gap & Orientation Analysis (Baseline Fold 1):** Detected `247` endpoint nodes and `204` candidate vessel-gap pairs (`148` with valid orientation estimates; `40` well-aligned candidates within `0°–30°`, mean alignment score `75.13°`).
* **GT Component Matching (FOV-masked):** Moving from Baseline (`156` components: `131` single-GT, `5` multi-GT merges, `20` unmatched) to `clDice` (`lambda=0.10`, `125` components: `96` single-GT, `6` multi-GT merges, `23` unmatched) reduces broken endpoints (`287 -> 264`) and recovers additional thin vessel skeleton (`6,162 -> 6,415` pixels).

---

## Repository Structure

| File | Description |
| :--- | :--- |
| [`Segmantation.ipynb`](Segmantation.ipynb) | Full notebook containing all 200 cells, plots, training curves, gap/orientation diagnostics, and a pinned **Master Restart Cell** at the top |
| [`Retinal_Segmentation_Report.pdf`](Retinal_Segmentation_Report.pdf) | Generated ReportLab evaluation summary PDF |
| [`temp_segmentation_plot.png`](temp_segmentation_plot.png) | Fold 1 Baseline U-Net visual comparison panel |
| [`output.png`](output.png) | 6-panel probability map and error overlay plot |

---

## Quick Start & Reproducing Locally

### Environment
Tested locally on **NVIDIA GeForce RTX 5060** with:
- **Python**: `3.12` / `3.14`
- **PyTorch**: `2.11.0+cu128` (CUDA `12.8`)
- **Core Packages**: `numpy`, `pandas`, `matplotlib`, `pillow`, `scikit-image`, `scipy`, `scikit-learn`, `skan`, `kagglehub`, `joblib`, `reportlab`

### Resuming Without Re-training
[`Segmantation.ipynb`](Segmantation.ipynb) includes a pinned **Master Restart Cell** at the very top of the notebook:
1. Run the first code cell (**`📌 MASTER RESTART CELL`**) once to import libraries, initialize CUDA, define the `UNet` architecture, and load saved checkpoints & default inference variables (`pred`, `truth`, `prob`, `record`, `baseline_model`, `cldice_model`).
2. Jump directly to any downstream analysis or skeleton visualization cell without re-running the full 5-fold training pipeline.

### Dataset Setup
Download the DRIVE dataset via `kagglehub`:
```python
import kagglehub
path = kagglehub.dataset_download("andrewmvd/drive-digital-retinal-images-for-vessel-extraction")
```

