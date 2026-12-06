# Uncertainty- and Orientation-Guided Topological Reconnection for Retinal Vessel Segmentation

[![Datasets](https://img.shields.io/badge/Datasets-DRIVE%20%7C%20CHASE__DB1-blue.svg)](#cross-dataset-generalization-chase_db1)
[![Framework](https://img.shields.io/badge/PyTorch-2.11%20%7C%20CUDA%2012.8-ee4c2c.svg)](#environment)
[![Topology](https://img.shields.io/badge/Metric-clDice%20%7C%20Betti--0%20%7C%20Dice-2ca02c.svg)](#quantitative-results)

A **"Prevention + Cure"** retinal vessel segmentation and topological repair framework built on **PyTorch**. Instead of relying on pixel-overlap losses alone (which achieve ~80% Dice while shattering thin capillaries into disconnected fragments), this project combines **clDice-regularized `DropoutUNet` training** with a **model-agnostic, uncertainty- and path-orientation-guided topological reconnection module** evaluated across **DRIVE** ($n=20$ 5-fold OOF) and **CHASE_DB1** ($n=14$ zero-tune external test).

---

## Visual Highlights

### 1. Final Vessel Joining Showcase (Zoomed-In Before vs. After Reconnection)

The close-up patches below show the **final topological joining stage** on unseen DRIVE test vessels (`21`, `22`, `36`) where broken capillaries (`4–10 px` gaps) are safely stitched together without false merges:

![Zoomed-In Vessel Joining Showcase](Results/vessel_joining_closeup_showcase.png)

*Columns: **1. Raw Fundus Patch (RGB)** with endpoint markers (cyan); **2. Ground Truth** proving anatomical continuity; **3. Before Joining** showing broken vessel tips (red dots); **4. After Safe Joining** showing the repaired **bright green bridges** gated by Path-Walk Orientation (`0.95–0.99`), Gap Probability (`0.33–0.43`), and Bottleneck Minimum Probability (`>= 0.20`).*

### 2. Full-Image Held-Out Test Set Reconnection (`DRIVE` Fold 1: Images `21`, `22`, `36`, `38`)

![Held-Out Test Set Visual Gallery](Results/final_test_visual_gallery.png)

*Columns: Ground Truth (left), Base Segmentation Before Reconnection (middle), and Repaired Segmentation with **safe bridges highlighted in bright green** (right). Across all 4 unseen test images, **99 fragmented components were united (`418 -> 319`) at 96.91% bridge precision (`94/97` true joins, only 3 false merges)**.*

![Held-Out Test Set 3-Panel Summary](Results/final_test_reconnection_summary.png)

### 3. Full 5-Fold Cross-Validation Benchmark (`DRIVE`, $n = 20$ Out-of-Fold Images)

![Q1 5-Fold Benchmark Figure](Results/Q1_Paper/Q1_DRIVE_5Fold_Benchmark_Figure.png)

*(A) Morphological Closing (`0.7535`) and Naive Euclidean Bridging (`0.7531`) degrade `clDice` below the Base model (`0.7563`), whereas **Ours (`0.7568`)** is the only method to improve topology; (B) Paired `Betti-0` error reduction ($p = 0.00008$); (C) **86.8% reduction in False Merges** (`425 -> 56 FP`, $p = 0.00009$).*

### 4. Baseline Pixel-Level Error Audit (`21_training.tif` — Fold 1)

![Baseline U-Net Fold 1 Segmentation Overview](temp_segmentation_plot.png)

![Retinal Vessel Prediction and Error Map](output.png)

*Color legend in error map: **Green** = True Positive (TP), **Red** = False Positive (FP), **Blue** = False Negative (FN).*

---

## Core Novelty & Pipeline Architecture ("Prevention + Cure")

1. **Stage 1 — Topological Prevention (`DropoutUNet` + `clDice` Loss):**
   - A 16-channel `DropoutUNet` (`p = 0.2` Spatial `Dropout2d`) trained with Masked BCE + Soft-Dice + Soft-clDice ($\lambda = 0.10$) cuts baseline fragmentation on `21_training.tif` by ~55% (`156 -> 70` components) and provides 30-pass **Monte Carlo Dropout** predictive probability maps and epistemic uncertainty (`Variance` and `Mutual Information`).
2. **Stage 2 — Candidate Gap Extraction & Dual-Orientation Estimation:**
   - Extracts 8-connected skeleton endpoints across distinct connected components (`2 <= d <= 12 px`) and deduplicates nearby pairs via `DBSCAN (eps=5, min_samples=2)`.
   - Uses **7-step inward Skeleton Path-Walk Traversal** (with **Local Radius Covariance PCA** as a short-branch fallback) to estimate true vessel flow angles without distortion from adjacent crossings (e.g., Image 25 Candidate 1: Radius PCA = `0.2410` vs. Path-Walk = `0.9873`).
3. **Stage 3 — Five-Gate Safety Guardrails (`No False Merging` & `No False Separation`):**
   - **Component Confidence & Area Guard:** `Area >= 5 px` and Threshold-Adaptive `Comp Mean Prob >= threshold + 0.05`.
   - **Distance Limit:** `Gap Distance <= 12.0 px`.
   - **Interior Mean Probability:** `Gap Mean Prob >= max(0.30, threshold - 0.15)`.
   - **Bottleneck Minimum Probability Guard:** Every interior bridge pixel must satisfy `MinPx >= 0.20` to prevent bridging dark background gaps.
   - **Directional Collinearity:** `Orientation Score >= 0.65`.

```mermaid
flowchart LR
    A["30-Pass MC Dropout<br/>(Mean Prob & Uncertainty)"] --> B["Skeletonization &<br/>8-Neighbor Endpoints"]
    B --> C["Pair Candidates (2–12 px)<br/>+ DBSCAN Deduplication"]
    C --> D["Dual Orientation<br/>(7-Step Path-Walk + PCA)"]
    D --> E{"5-Gate Safety Check:<br/>Area>=5, CompProb>=th+0.05,<br/>GapMean>=0.30, MinPx>=0.20, Ori>=0.65"}
    E -- Pass --> F["Safe Vessel Join<br/>(Bresenham Bridge Drawn)"]
    E -- Fail --> G["Reject Gap<br/>(Prevent False Merge)"]
```

---

## Quantitative Results

### 1. Held-Out Unseen Test Set (`DRIVE` Fold 1: `21`, `22`, `36`, `38`)

| Test Image | Reconnection Precision | Pixel Dice (`Before -> After`) | clDice (`Before -> After`) | Breaks Repaired (`Comp Before -> After`) |
| :--- | :---: | :---: | :---: | :---: |
| **`21_training.tif`** | **100.00%** (17/17, 0 FP) | `0.80517 -> 0.80543` | `0.83396 -> 0.83466` | **17** (`95 -> 78`) |
| **`22_training.tif`** | **100.00%** (27/27, 0 FP) | `0.78565 -> 0.78604` | `0.74564 -> 0.74632` | **29** (`111 -> 82`) |
| **`36_training.tif`** | **92.00%** (23/25, 2 FP) | `0.81278 -> 0.81335` | `0.83313 -> 0.83353` | **25** (`105 -> 80`) |
| **`38_training.tif`** | **96.43%** (27/28, 1 FP) | `0.79489 -> 0.79635` | `0.82363 -> 0.82648` | **28** (`107 -> 79`) |
| **Overall (`n = 4`)** | **96.91%** (`94/97` TP, `3` FP) | **`0.79962 -> 0.80029`** (`+0.00067`) | **`0.80909 -> 0.81025`** (`+0.00116`) | **99** (`418 -> 319`) |

### 2. Multi-Backbone Plug-and-Play Proof (`DRIVE` Fold 1 Held-Out Test)

| Backbone Architecture | Post-Processing Method | Mean Dice | Mean clDice | Betti-0 Error | False Merges (FP) | Bridge Precision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline U-Net | Base (None) | `0.80046` | `0.81048` | `167.8` | — | — |
| Baseline U-Net | Naive Distance Bridging | `0.80125` | `0.81001` | `100.8` | `31` | `87.80%` |
| Baseline U-Net | **Ours (Safe Reconnect)** | `0.80101` | **`0.81084`** | `132.8` | **`12`** | **`90.77%`** |
| clDice U-Net (`w=0.1`) | Base (None) | `0.80004` | `0.82337` | `136.0` | — | — |
| clDice U-Net (`w=0.1`) | Morph Closing (`r=2`) | `0.80066` | `0.82439` | `103.2` | — | — |
| clDice U-Net (`w=0.1`) | **Ours (Safe Reconnect)** | **`0.80087`** | **`0.82482`** | `107.0` | **`7`** | **`93.86%`** |
| DropoutUNet (`MC=30`) | Base (None) | `0.79478` | `0.80690` | `107.0` | — | — |
| DropoutUNet (`MC=30`) | Morph Closing (`r=2`) | `0.79255` | `0.80634` | `79.0` | — | — |
| DropoutUNet (`MC=30`) | **Ours (Safe Reconnect)** | **`0.79537`** | **`0.80800`** | `85.2` | **`1`** | **`98.84%`** |

### 3. Full 5-Fold Cross-Validation on `DRIVE` (`n = 20` Out-of-Fold Images)

| Method | Pixel Dice (`Mean ± SD`) | clDice (`Mean ± SD`) | Betti-0 Error | False Merges (FP) | Bridge Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Base (`DropoutUNet + clDice`) | `0.7512 ± 0.0581` | `0.7563 ± 0.0661` | `134.8 ± 71.5` | — | — |
| 2. Morphological Closing (`r=2`) | `0.7471 ± 0.0608` | `0.7535 ± 0.0648` | `106.2 ± 48.5` | — | — |
| 3. Naive Distance Bridging | `0.7513 ± 0.0585` | `0.7531 ± 0.0671` | `80.4 ± 37.6` | `425` | `62.02%` |
| **4. Ours (Optimal Safe)** | **`0.7516 ± 0.0580`** | **`0.7568 ± 0.0659`** | **`118.2 ± 65.4`** | **`56` (`-86.8%`)** | **`82.72%`** (`268/324`) |

- **Wilcoxon Signed-Rank Tests ($n = 20$):** `Dice (Ours > Base)` $p = 0.00010$; `clDice (Ours > Closing)` $p = 0.00071$; `clDice (Ours > Naive)` $p = 0.00059$; `clDice (Ours > Base)` two-sided $p = 0.05826$ / one-sided directional $p = 0.02913$; `Betti-0 Error Reduction` $p = 0.00008$; `False Merge Reduction (Ours < Naive)` $p = 0.00009$.

### 4. Cross-Dataset Generalization (`CHASE_DB1`, $n = 14$ Unseen Test Images — Zero Tuning)

Applied with **identical frozen DRIVE thresholds** (no dataset-specific retuning) to `CHASE_DB1` (`14` train / `14` unseen test, resized `592 × 576`):

| Method | Pixel Dice (`Mean ± SD`) | clDice (`Mean ± SD`) | False Merges (FP) | Bridge Precision |
| :--- | :---: | :---: | :---: | :---: |
| 1. Base (`DropoutUNet + clDice`) | `0.6899 ± 0.1195` | `0.6655 ± 0.1450` | — | — |
| 3. Naive Distance Bridging | `0.6915 ± 0.1187` | `0.6678 ± 0.1447` | `32` | `89.15%` |
| **4. Ours (Frozen Zero-Tune)** | **`0.6904 ± 0.1194`** ($p = 0.00012$) | **`0.6666 ± 0.1448`** ($p = 0.00012$) | **`5` (`-84.4%`, $p = 0.00201$)** | **`94.68%`** (`89/94` TP) |

<details>
<summary>Baseline Comparison &amp; clDice Ablation Details (Classical, Random Forest, 5-Fold UNet)</summary>

| Model / Method | Mean Dice (± Std) | Mean Precision | Mean Recall |
| :--- | :---: | :---: | :---: |
| Green Channel (Single Image Baseline) | `0.6683` | `0.7556` | `0.5990` |
| Random Forest (8 handcrafted features, 5-Fold) | `0.6847` (± `0.0301`) | `0.7672` | `0.6230` |
| Baseline U-Net (5-Fold) | `0.7612` (± `0.0346`) | `0.7561` | `0.7745` |
| U-Net + TopoMask (5-Fold) | `0.7412` (± `0.0562`) | `0.7198` | `0.7871` |
| U-Net + clDice (5-Fold) | `0.7529` (± `0.0452`) | `0.7530` | `0.7742` |

</details>

---

## Repository Structure

| File / Folder | Description |
| :--- | :--- |
| [`Segmantation.ipynb`](Segmantation.ipynb) | Main research notebook (Cells 0–369): classical baselines, 5-fold U-Net/clDice training, MC Dropout, dual orientation, Image 25 validation, held-out test reconnection, and interactive image upload evaluation |
| [`Segmantation_Q1_Experiments.ipynb`](Segmantation_Q1_Experiments.ipynb) | Extended Q1 validation suite: Multi-backbone plug-and-play comparison, full 20-image 5-fold OOF benchmark, Wilcoxon significance tests, and external `CHASE_DB1` validation |
| [`Results/`](Results/) | Exported metrics CSVs (`final_test_reconnection_results.csv`, `experiment_cv_reports.json`) and joining visualizations (`vessel_joining_closeup_showcase.png`, `final_test_reconnection_summary.png`, `final_test_visual_gallery.png`) |
| [`Results/Q1_Paper/`](Results/Q1_Paper/) | Q1 benchmark CSVs (`drive_5fold_summary_table.csv`, `drive_5fold_20images_per_image.csv`, `chase_db1_14test_results.csv`) and 300 DPI benchmark figure |
| [`Q1_2025_2026_Methodology_Shortlist_and_Novelty_Report.pdf`](Q1_2025_2026_Methodology_Shortlist_and_Novelty_Report.pdf) | Structured 2025–2026 Q1 literature comparison & novelty report PDF |
| [`Q1_Journal_Research_Gap_Novelty_and_Manuscript_Analysis.docx`](Q1_Journal_Research_Gap_Novelty_and_Manuscript_Analysis.docx) | Full Q1 journal research-gap, novelty, and reviewer-defense manuscript dossier (`.docx`) |
| [`AMADER_NOVELTY_REPORT_BN.pdf`](AMADER_NOVELTY_REPORT_BN.pdf) / [`AMADER_NOVELTY_REPORT_BN.md`](AMADER_NOVELTY_REPORT_BN.md) | Comprehensive Bengali summary of novelties & 2025–2026 comparison |
| [`RESEARCH_PROJECT_ANALYSIS_BN.md`](RESEARCH_PROJECT_ANALYSIS_BN.md) | Detailed Bengali project background & hypothesis analysis |
| [`Q1_Reference_Papers_2025_2026/`](Q1_Reference_Papers_2025_2026/) | 10 curated 2025–2026 open-access reference PDFs (`IEEE TMI 2025`, `WACV 2026`, `UGCP 2026`, `FPG-Seg 2026`, etc.) |

---

## Quick Start & Reproducing Locally

### Environment
Tested locally on **NVIDIA GeForce RTX 5060** with:
- **Python**: `3.12` / `3.14`
- **PyTorch**: `2.11.0+cu128` (CUDA `12.8`)
- **Core Packages**: `numpy`, `pandas`, `matplotlib`, `pillow`, `scikit-image`, `scipy`, `scikit-learn`, `skan`, `kagglehub`, `joblib`, `reportlab`

### Running Without Re-Training
[`Segmantation.ipynb`](Segmantation.ipynb) contains a pinned **Master Restart Cell** at the top of the notebook:
1. Run the first code cell (**`📌 MASTER RESTART CELL`**) once to initialize CUDA, load `UNet` / `DropoutUNet` checkpoints, and restore cached state variables.
2. Jump directly to any downstream gap-reconnection, test-set evaluation, or Q1 experiment cell.

### Datasets
- **DRIVE:** `kagglehub.dataset_download("andrewmvd/drive-digital-retinal-images-for-vessel-extraction")`
- **CHASE_DB1:** Open-access dataset via Hugging Face (`Zomba/CHASE_DB1-retinal-dataset`) — auto-fetched in `Q1 EXP 4`.
