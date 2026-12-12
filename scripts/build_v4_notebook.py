"""Create Retinal_Vessel_V4_Accepted_Pipeline.ipynb by copying V3 without modifying V2 or V3."""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V3_PATH = ROOT / "Retinal_Vessel_V3_Accepted_Pipeline.ipynb"
V4_PATH = ROOT / "Retinal_Vessel_V4_Accepted_Pipeline.ipynb"


def md_cell(text: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code_cell(text: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.splitlines()],
    }


def main():
    nb = json.loads(V3_PATH.read_text(encoding="utf-8"))

    # 1. Update Cell 0 (V4 Title & Summary)
    nb["cells"][0] = md_cell("""# Continuity-Preserving Retinal Vessel Segmentation & Safe Topological Joining
### Complete Q1 Unified Version (v4.0): Publishable Merged Multi-Domain Dataset (`Unified_Retinal_V4`, `n = 933`), Dataset-Balanced Unified `TransformerUNet (MiT-B2)` & `DropoutUNet`, Fixed `HRF` Scale Normalization, Calibrated `FR-UNet`, & Leave-One-Dataset-Out (LODO) Zero-Shot Generalization

**What V4 adds and fixes beyond V3 (`Retinal_Vessel_V2_Accepted_Pipeline.ipynb` and `Retinal_Vessel_V3_Accepted_Pipeline.ipynb` remain preserved untouched):**
1. **Publishable Merged Multi-Domain Dataset (`Unified_Retinal_V4`, `n = 933`):** Merges `DRIVE` (40), `CHASE_DB1` (28), `STARE` (20), `HRF` (45), and `FIVES` (800) into `F:/content/drive/MyDrive/MedicalResearch/Unified_Retinal_V4` with strict patient/eye-disjoint splits (`576 train / 94 val_cal / 263 test`), `metadata.csv`, `splits.json`, `README_DATASET.md`, and `DATASHEET.md`.
2. **HRF Scale-Shift Fix:** Tight FOV cropping + canonical `<= 1024 px` normalization (`INTER_AREA` RGB, `INTER_AREA >= 0.25` GT to preserve thin capillary connectivity without nearest-neighbor shattering).
3. **Dataset-Balanced Pooled Training (`WeightedRandomSampler`):** Trains unified 3-seed ensembles (`Unified TransformerUNet MiT-B2` and `Unified DropoutUNet`) with equal per-dataset sampling weights and 2-fold OOF Conformal Risk Control (`val_cal`, `n = 94`).
4. **Calibrated Cross-Backbone `FR-UNet`:** Replaces V3's uncalibrated `DropoutUNet -> FR-UNet` transfer with zero-leakage cross-domain `FR-UNet` calibration (`CHASE/train -> DRIVE/test` and `DRIVE/train -> CHASE/test`).
5. **Leave-One-Dataset-Out (LODO) Generalization:** Evaluates zero-shot cross-scanner transfer when holding out `DRIVE` or `HRF` completely from training.""")

    # 2. Update Cell 1 to add V4 paths while preserving V3 checkpoint compatibility for Sections 1-K
    c1 = "".join(nb["cells"][1]["source"])
    if "V4_RESULTS_DIR" not in c1:
        c1 = c1 + (
            "\n# V4 Unified Dataset & Results paths\n"
            'UNIFIED_ROOT = BASE_RESEARCH_DIR / "Unified_Retinal_V4"\n'
            'CHECKPOINT_V4_DIR = BASE_RESEARCH_DIR / "Checkpoints_v4"\n'
            'V4_RESULTS_DIR = REPO_DIR / "Results" / "V4_Pipeline"\n'
        )
    nb["cells"][1]["source"] = [line + "\n" for line in c1.splitlines()]

    # Preserve last 2 cells (Interactive Helper)
    helper_md = copy.deepcopy(nb["cells"][-2])
    helper_code = copy.deepcopy(nb["cells"][-1])
    base_cells = nb["cells"][:-2]

    v4_cells = [
        md_cell("""## Evaluation L (V4): Publishable Merged Dataset (`Unified_Retinal_V4`, `n = 933`)
Inspects the unified dataset manifest, patient-disjoint split counts (`576 train / 94 val_cal / 263 test`), FOV diameter normalization, and verifies zero `patient_id` leakage across splits."""),
        code_cell("""# ==============================================================================
# CELL 23 (V4): Unified_Retinal_V4 Dataset Summary & Leakage Audit
# ==============================================================================
import json as _json
splits_info = _json.loads((UNIFIED_ROOT / "splits.json").read_text(encoding="utf-8"))
print("Unified_Retinal_V4 Location:", UNIFIED_ROOT)
print("Leakage Check:", splits_info["patient_overlap_check"])
meta_v4 = pd.read_csv(UNIFIED_ROOT / "metadata.csv")
display(meta_v4.groupby(["source_dataset", "split"])[["stored_h", "stored_w", "fov_diameter_px", "vessel_fraction"]].agg(
    count=("stored_h", "count"),
    mean_h=("stored_h", "mean"),
    mean_w=("stored_w", "mean"),
    fov_diam=("fov_diameter_px", "mean"),
    vessel_frac=("vessel_fraction", "mean"),
).round(3))"""),
        md_cell("""## Evaluation M (V4): Held-Out Accuracy Notes (`Unified_Retinal_V4` test, `n = 263`, leakage-free)
Models were trained only on `train` (576) with early-stop/CRC on `val_cal` (94). Below: pixel **accuracy**, Dice, clDice, Betti-0 error for `base` vs `learned` on every held-out domain, then the full method table for Unified MiT-B2."""),
        code_cell("""# ==============================================================================
# CELL 24 (V4): Accuracy Report (Base vs Learned) + Full MiT-B2 Method Table
# ==============================================================================
from IPython.display import Image as _IPImage, display as _disp

print("Leakage-free splits:", UNIFIED_ROOT)
print("Checkpoints:", CHECKPOINT_V4_DIR)
acc = pd.read_csv(V4_RESULTS_DIR / "v4_accuracy_base_vs_learned.csv")
print("\\n=== Pixel Accuracy / Dice / clDice / Betti-0 (Base vs Learned) ===")
display(acc)

v4_all = pd.read_csv(V4_RESULTS_DIR / "v4_all_per_image_methods.csv")
mit_v4 = v4_all[v4_all["backbone"] == "Unified_TransformerUNet_MiTB2"].copy()
cols_show = [c for c in ["accuracy", "dice", "cldice", "betti0_error", "betti_matching_error_0", "betti_matching_error_1",
                         "cal", "path_correct", "bridge_precision_strict"] if c in mit_v4.columns]
print("\\n=== Unified TransformerUNet MiT-B2 — all methods × datasets ===")
display(mit_v4.groupby(["dataset", "method"])[cols_show].mean().round(4))

print("\\n=== Overall (ALL5) key methods ===")
rep = pd.read_csv(V4_RESULTS_DIR / "v4_accuracy_report.csv")
ov = rep[rep["dataset"] == "ALL5"][["backbone", "method", "n", "accuracy_mean", "dice_mean", "cldice_mean", "betti0_error_mean"]].copy()
display(ov.round(4))

_disp(_IPImage(filename=str(V4_RESULTS_DIR / "v4_multidataset_summary.png")))"""),
        md_cell("""## Evaluation N (V4): 5-Dataset Mixed-Effects Model, Calibrated `FR-UNet`, & Leave-One-Dataset-Out (LODO) Generalization
Reports the 5-dataset mixed-effects summary (`n = 263`), zero-leakage calibrated `FR-UNet` results, and LODO zero-shot generalization on unseen `DRIVE` and `HRF`."""),
        code_cell("""# ==============================================================================
# CELL 25 (V4): Mixed-Effects Model, Calibrated FR-UNet & LODO Zero-Shot
# ==============================================================================
print("=== V4 Mixed-Effects Model (Unified MiT-B2: Learned vs Base, n=263, 5 Datasets) ===")
display(pd.read_csv(V4_RESULTS_DIR / "v4_mixed_model.csv").round(6))

print("\\n=== Calibrated FR-UNet Cross-Backbone (Zero Test Leakage) ===")
fr_v4 = pd.read_csv(V4_RESULTS_DIR / "v4_frunet_calibrated.csv")
display(fr_v4.groupby(["dataset", "method"])[["dice", "cldice", "betti0_error", "cal", "path_correct"]].mean().round(4))

print("\\n=== Leave-One-Dataset-Out (LODO) Zero-Shot Unseen Domain ===")
lodo_v4 = pd.read_csv(V4_RESULTS_DIR / "v4_lodo_comparison.csv")
display(lodo_v4.groupby(["dataset", "method"])[["dice", "cldice", "betti0_error", "cal"]].mean().round(4))

_disp(_IPImage(filename=str(V4_RESULTS_DIR / "v4_cross_dataset_forest.png")))
_disp(_IPImage(filename=str(V4_RESULTS_DIR / "v4_lodo_and_frunet.png")))"""),
        md_cell("""## Evaluation O (V4): Clinical Biomarker Agreement (`DRIVE`) & `FIVES` Disease Separability AUC (`n = 200`)
Evaluates `ICC(2,1)`, Pearson `r`, and Bland-Altman agreement on `DRIVE` test plus downstream disease separability ROC-AUC (`AMD`, `DR`, `Glaucoma` vs `Normal`) on all `200` `FIVES` test scans."""),
        code_cell("""# ==============================================================================
# CELL 26 (V4): Biomarker ICC(2,1) & FIVES Disease Separability AUC
# ==============================================================================
print("=== DRIVE Test Biomarker Agreement (Unified MiT-B2) ===")
display(pd.read_csv(V4_RESULTS_DIR / "v4_biomarker_agreement.csv").round(4))

print("\\n=== FIVES Disease Separability AUC (n=200, biomarker logistic OOF) ===")
auc_v4 = pd.read_csv(V4_RESULTS_DIR / "v4_fives_disease_auc.csv")
_auc_col = "biomarker_auc" if "biomarker_auc" in auc_v4.columns else "auc_cal"
display(auc_v4.pivot(index="method", columns="contrast", values=_auc_col).round(4))
_disp(_IPImage(filename=str(V4_RESULTS_DIR / "v4_fives_disease_auc.png")))"""),
        md_cell("""## Evaluation P (V4): Qualitative Reconnection Gallery (`DRIVE` & `HRF`)
Visualizes `Base` vs `V4 Unified MiT-B2 + CRC` vs `Ground Truth` on held-out `DRIVE` and `HRF` test images."""),
        code_cell("""# ==============================================================================
# CELL 27 (V4): Qualitative Gallery on DRIVE & HRF Held-Out Test Images
# ==============================================================================
import joblib as _joblib
from vesselrepair.data.datasets import load_unified as _load_unified
from vesselrepair import repair as _R, scorer as _S

_te_recs = _load_unified(UNIFIED_ROOT, split="test")
_sample_drive = next(r for r in _te_recs if r.dataset == "DRIVE")
_sample_hrf = next(r for r in _te_recs if r.dataset == "HRF")
_mit_maps = _joblib.load(CHECKPOINT_V4_DIR / "Unified_TransformerUNet_MiTB2_test.joblib")
_mit_meta = _json.loads((CHECKPOINT_V4_DIR / "Unified_TransformerUNet_MiTB2_meta.json").read_text(encoding="utf-8"))
_mit_th = float(_mit_meta["best_th"])
_mit_sc = _S.GapScorer.load(V4_RESULTS_DIR / "scorer_Unified_TransformerUNet_MiTB2_logreg.joblib")
_cc_v4 = _S.CandidateConfig(max_dist=15.0, min_dist=2.0, path="geodesic")

fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
for row_i, rec in enumerate((_sample_drive, _sample_hrf)):
    mp = _mit_maps[rec.name]
    base_m = (mp["mean"] >= _mit_th) & rec.valid
    ic = _S.build_image_candidates(rec.name, rec.rgb, rec.valid, mp, _mit_th, _cc_v4, rec.truth)
    br = _R.accept(ic.cands, _mit_sc.score(ic.table), 0.50, n_comp=ic.ctx.n_comp) if len(ic.table) else []
    ours_m = _R.render(ic.ctx, br)
    diff = ours_m & ~base_m
    axes[row_i, 0].imshow(rec.rgb); axes[row_i, 0].set_title(f"{rec.dataset}: Fundus ({rec.name})")
    axes[row_i, 1].imshow(base_m, cmap="gray"); axes[row_i, 1].set_title("Base Unified MiT-B2")
    overlay = np.stack([ours_m, ours_m, ours_m], axis=-1).astype(float)
    overlay[diff] = [0.0, 1.0, 0.2]
    axes[row_i, 2].imshow(overlay); axes[row_i, 2].set_title(f"Ours (+{len(br)} Bridges in Green)")
    axes[row_i, 3].imshow(rec.truth & rec.valid, cmap="gray"); axes[row_i, 3].set_title("Ground Truth")
    for ax in axes[row_i]:
        ax.axis("off")
plt.tight_layout()
fig.savefig(V4_RESULTS_DIR / "v4_drive_hrf_gallery.png", dpi=180)
plt.show()"""),
        md_cell("""## Evaluation Q (V4): VNR FP/FN Tuning (`gap=12`, `min_pix=12`, no mass-delete)
Ablation chose the VNR setting that lowers false bridges (FP) while still cutting Betti-0 — without deleting true capillaries (FN). Defaults: `max_gap_dist=12`, `min_pix=12`, `apply_rebranch=False`."""),
        code_cell("""# ==============================================================================
# CELL 28 (V4): VNR FP/FN Tuning Table + Best Config
# ==============================================================================
print("=== VNR tuning (MiT-B2 held-out DRIVE/CHASE/STARE/HRF) ===")
print("fp_proxy ≈ 1-precision (false vessel pixels); fn_proxy ≈ 1-sensitivity (missed vessels)")
display(pd.read_csv(V4_RESULTS_DIR / "v4_vnr_tuning.csv").round(4))
print("\\nBest FP/FN-aware config used in V4:")
display(pd.read_json(V4_RESULTS_DIR / "v4_vnr_best_config.json", typ="series"))
print("\\nVNR vs Base/Learned (ALL5) after retune:")
_acc = pd.read_csv(V4_RESULTS_DIR / "v4_accuracy_report.csv")
_show = _acc[(_acc["dataset"]=="ALL5") & (_acc["method"].isin(["base","learned","vnr_dulau2023"]))][
    ["backbone","method","n","accuracy_mean","dice_mean","precision_mean","sensitivity_mean","betti0_error_mean"]
]
display(_show.round(4))"""),
    ]

    nb["cells"] = base_cells + v4_cells + [helper_md, helper_code]
    V4_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Created {V4_PATH} with {len(nb['cells'])} cells (V2 and V3 untouched).")

    # Add Bengali explainers under every code cell
    import runpy
    runpy.run_path(str(ROOT / "scripts" / "annotate_v4_bn.py"), run_name="__main__")


if __name__ == "__main__":
    main()
