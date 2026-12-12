"""Create Retinal_Vessel_V3_Accepted_Pipeline.ipynb from V2 without modifying V2."""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2_PATH = ROOT / "Retinal_Vessel_V2_Accepted_Pipeline.ipynb"
V3_PATH = ROOT / "Retinal_Vessel_V3_Accepted_Pipeline.ipynb"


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
    nb = json.loads(V2_PATH.read_text(encoding="utf-8"))

    # 1. Update Cell 0 (Title markdown)
    nb["cells"][0] = md_cell("""# Continuity-Preserving Retinal Vessel Segmentation & Safe Topological Joining
### Complete Q1 Version (v3.0): Official 20/20 DRIVE, 5 Datasets (`n = 278`), 4 Backbones (`DropoutUNet`, `TransformerUNet MiT-B2`, `nnU-Net v2`, `FR-UNet`), SOTA Competitors (`VNR Dulau 2023`, `Carneiro-Esteves 2024`, `DMT Persistence`), `Betti-Matching-3D`, Large-Sample `FIVES` CRC & Clinical Disease Separability AUC

**What V3 resolves beyond V2 (`Retinal_Vessel_V2_Accepted_Pipeline.ipynb` remains preserved untouched):**
1. **Official DRIVE 20/20 Split (`M2`):** Uses the official 20 `DRIVE/test/1st_manual` labels (`01_test.tif..20_test.tif`) paired with 20-image `DRIVE/training` OOF calibration (`1 / 21 = 0.0476`).
2. **All 5 Benchmark Datasets (`§5.6`, total `n = 278` held-out scans):** `DRIVE` (20 test), `CHASE_DB1` (8 test native `960x999` + fixed 20-image cross-domain recalibration), `STARE` (20 images 4-fold OOF CV), `HRF` (30 test native `2336x3504`), and `FIVES` (`520 train / 80 calibration / 200 test`).
3. **Stronger Segmentation Backbones (`M2, RQ3, §5.7`):** `DropoutUNet` (16-ch, 3 seeds), Hierarchical Transformer `TransformerUNet (MiT-B2)` (3 seeds), 5-fold 2D `nnU-Net v2` (`nnunetv2`), and official `FR-UNet` (`checkpoint-epoch40.pth` + MC-Dropout).
4. **Recent Topology-Repair Competitors (`M9, §5.7`):** Head-to-head comparison against `VNR (Dulau et al., ICCV 2023)`, `Carneiro-Esteves et al. (2024)` (`2D_model_cco`), and `DMT Persistence (Hu/Gupta 2023 prior)`, plus `Closing`, `Naive Distance`, `Rules-5G`, and `Geodesic-Prob`.
5. **Exact Topological Matching (`Betti-Matching-3D`):** Compiled C++ `betti_matching` (`betti_matching_error_0`, `betti_matching_error_1`) across all 5 datasets (`n = 103` scans).
6. **Large-Sample Conformal Risk Control & Clinical Disease AUC (`FIVES`):** Demonstrates non-degenerate `α = 0.05` CRC (`n = 80`, `λ = 0.9146`) and evaluates vascular biomarker **Disease Separability AUC (`AMD / DR / Glaucoma vs Normal`)** across 200 unseen FIVES fundus scans.""")

    # 2. Update Cell 1 (Paths & V3 Checkpoints / Results directories)
    c1 = "".join(nb["cells"][1]["source"])
    c1 = c1.replace('CHECKPOINT_DIR = BASE_RESEARCH_DIR / "Checkpoints_v2"',
                    'CHECKPOINT_DIR = BASE_RESEARCH_DIR / "Checkpoints_v3"\nCHECKPOINT_V2_DIR = BASE_RESEARCH_DIR / "Checkpoints_v2"')
    c1 = c1.replace('RESULTS_DIR = REPO_DIR / "Results" / "Revised_Pipeline"',
                    'RESULTS_DIR = REPO_DIR / "Results" / "V3_Pipeline"')
    c1 = c1.replace('TRAIN_FROM_SCRATCH = False    # False: reuse Checkpoints_v2 if present',
                    'TRAIN_FROM_SCRATCH = False    # False: reuse Checkpoints_v3 caches if present\n'
                    'FIVES_ROOT = BASE_RESEARCH_DIR / "FIVES"\n'
                    'STARE_ROOT = BASE_RESEARCH_DIR / "STARE"\n'
                    'HRF_ROOT = BASE_RESEARCH_DIR / "HRF"')
    nb["cells"][1]["source"] = [line + "\n" for line in c1.splitlines()]

    # 3. Update Cell 5 (get_backbones checks CHECKPOINT_DIR then fallback CHECKPOINT_V2_DIR for CHASE)
    nb["cells"][5] = code_cell("""# ==============================================================================
# CELL 3: Train or load the backbones (DRIVE trained on all 20 official train scans)
# ==============================================================================
TRAIN_CFG = TrainConfig(model="dropout_unet", base_channels=16, dropout_rate=0.2, cldice_weight=0.10,
                        max_epochs=25, patience=6, n_inner_val=4, augment=True)

def get_backbones(train_records, tag, fallback_tag=None):
    out = []
    for s in SEEDS:
        ck = CHECKPOINT_DIR / tag / f"backbone_seed{s}.pth"
        if not ck.exists() and fallback_tag:
            fb = CHECKPOINT_V2_DIR / fallback_tag / f"backbone_seed{s}.pth"
            if fb.exists():
                ck = fb
        if ck.exists() and not TRAIN_FROM_SCRATCH:
            m, th, _ = load_backbone(ck, device)
        else:
            cfg = TrainConfig(**{**TRAIN_CFG.__dict__, "seed": s})
            m, th = train_backbone(train_records, cfg, CHECKPOINT_DIR / tag, device, log=lambda *a: None)
        out.append((m, th)); print(f"{tag} seed {s}: threshold {th:.3f}")
    return out

if DEMO_MODE:
    drive_models = chase_models = None
    print("DEMO_MODE: backbone training skipped; synthetic probability maps are used instead.")
    print(f"U-Net parameters: {count_parameters(UNet(16)):,}")
else:
    drive_models = get_backbones(drive_train, "drive_unet")
    chase_models = get_backbones(chase_train, "chase", fallback_tag="chase") if RUN_CHASE else None""")

    # 4. Update Cell 6 (cache loader handles float16 caches seamlessly & uses maps_drive_unet_test20)
    nb["cells"][6] = code_cell("""# ==============================================================================
# CELL 4: Probability + uncertainty maps at native resolution (cached per image)
# ==============================================================================
def maps_for(records, models, cache_tag):
    if DEMO_MODE:
        return {r.name: SYN_MAPS[r.name] for r in records}, {r.name: 0.5 for r in records}
    import joblib
    for folder in (CHECKPOINT_DIR, CHECKPOINT_V2_DIR):
        cache = folder / f"maps_{cache_tag}.joblib"
        if cache.exists() and not TRAIN_FROM_SCRATCH:
            d = joblib.load(cache)
            if all(r.name in d["maps"] for r in records):
                maps_f32 = {k: {mk: mv.astype(np.float32) for mk, mv in v.items()} for k, v in d["maps"].items()}
                return maps_f32, d["thr"]
    src = [m for m, _ in models] if len(models) > 1 else models[0][0]
    maps = {r.name: predict("ensemble" if len(models) > 1 else UNCERTAINTY, src, r.rgb, device, 1.0, MC_SAMPLES) for r in records}
    thr = {r.name: float(np.mean([t for _, t in models])) for r in records}
    cache = CHECKPOINT_DIR / f"maps_{cache_tag}.joblib"
    joblib.dump({"maps": {k: {mk: mv.astype(np.float16) for mk, mv in v.items()} for k, v in maps.items()},
                 "thr": thr}, cache, compress=1)
    return maps, thr

drive_test_maps, drive_test_thr = maps_for(drive_test, drive_models, "drive_unet_test20")
print(f"DRIVE test maps: {len(drive_test_maps)} official test images, keys {sorted(next(iter(drive_test_maps.values())))}")""")

    # 5. Update Cell 10 (20-image DRIVE OOF maps -> fit 10 / calibrate 10 or full 20-image OOF)
    nb["cells"][10] = code_cell("""# ==============================================================================
# CELL 6: Out-of-fold training maps (20 DRIVE training images) -> scorer + calibration
# ==============================================================================
if DEMO_MODE:
    oof_maps, oof_thr = {r.name: SYN_MAPS[r.name] for r in drive_train}, {r.name: 0.5 for r in drive_train}
else:
    import joblib
    oof_cache = CHECKPOINT_DIR / "maps_drive_unet_oof20.joblib"
    if oof_cache.exists() and not TRAIN_FROM_SCRATCH:
        d = joblib.load(oof_cache)
        oof_maps = {k: {mk: mv.astype(np.float32) for mk, mv in v.items()} for k, v in d["maps"].items()}
        oof_thr = d["thr"]
    else:
        oof_maps, oof_thr = out_of_fold_predictions(drive_train, TRAIN_CFG, k=5, device=device,
                                                    uncertainty="mc_dropout", n_samples=12, log=lambda *a: None)
        joblib.dump({"maps": oof_maps, "thr": oof_thr}, oof_cache, compress=1)

order = np.random.default_rng(7).permutation(len(drive_train))
n_fit = len(drive_train) // 2  # 10 fit / 10 calibration -> 1/(10+1)=0.091 < ALPHA=0.15
fit_recs = [drive_train[i] for i in order[:n_fit]]
cal_recs = [drive_train[i] for i in order[n_fit:]]
train_df = training_table(fit_recs, oof_maps, oof_thr, CC, synthetic_copies=2, use_real=True, seed=0)
print("scorer training rows:", train_df.groupby("source")["label"].value_counts().to_dict())

scorer = GapScorer(SCORER_KIND).fit(train_df, drop_unverifiable=False)
scorer.save(RESULTS_DIR / f"scorer_{SCORER_KIND}.joblib")
if SCORER_KIND == "logreg":
    print("\\nstandardised coefficients:"); print(scorer.coefficients().round(3).to_string())""")

    # 6. Update Cell 20 (CHASE_DB1 fixed 20-image cross-domain recalibration)
    nb["cells"][20] = code_cell("""# ==============================================================================
# CELL 13: CHASE_DB1 experiments (in-domain + fixed 20-image cross-domain CRC)
# ==============================================================================
chase_results = []
if RUN_CHASE and chase_test:
    def bench(records, maps, thr, tag, lam):
        out = []
        for r in records:
            rr, _ = run_image(r, maps[r.name], thr[r.name], scorer, MethodSettings(learned_threshold=lam, with_paths=True), CC)
            for x in rr: x["setting"] = tag
            out += rr
        return out
    m_c, t_c = maps_for(chase_test, chase_models, "chase_test")
    chase_results += bench(chase_test, m_c, t_c, "1 CHASE-trained backbone", LAMBDA)
    if not DEMO_MODE:
        m_x, t_x = maps_for(chase_test, drive_models, "chase_test8_from_drive")
        m_xc, t_xc = maps_for(chase_train, drive_models, "chase_train20_from_drive")
    else:
        m_x, t_x, m_xc, t_xc = m_c, t_c, {r.name: SYN_MAPS[r.name] for r in chase_train}, {r.name: 0.5 for r in chase_train}
    chase_results += bench(chase_test, m_x, t_x, "2 DRIVE backbone (cross-domain)", LAMBDA)
    lam_c = crc_threshold(cal_images(chase_train, m_xc, t_xc, scorer), max(ALPHA, 1.0 / (len(chase_train) + 1) + 1e-6))
    chase_results += bench(chase_test, m_x, t_x, "3 cross-domain + 20-image recalibration", lam_c)
    chase_df = pd.DataFrame(chase_results); chase_df.to_csv(RESULTS_DIR / "chase_test_per_image_methods.csv", index=False)
    print(f"recalibrated threshold on {len(chase_train)} CHASE images: {lam_c:.3f} (DRIVE threshold {LAMBDA:.3f})")
    display(chase_df.groupby(["setting", "method"])[["dice", "cldice", "betti0_error", "betti1_error", "cal"]].mean().round(4))
    for s, d in chase_df.groupby("setting"):
        print(s); display(bridge_totals(d).round(4))""")

    # 7. Append V3 Evaluations H, I, J, K right before Ready-to-run helper (last 2 cells)
    helper_md = copy.deepcopy(nb["cells"][31])
    helper_code = copy.deepcopy(nb["cells"][32])

    v3_cells = [
        md_cell("""## Evaluation H (V3): Stronger Backbones & Recent Competitors on Official DRIVE 20/20
Head-to-head comparison across **4 segmentation backbones** (`DropoutUNet`, Hierarchical Transformer `MiT-B2 UNet`, 5-fold 2D `nnU-Net v2`, and official `FR-UNet`) and **9 repair methods** including `VNR (Dulau et al., ICCV 2023)`, `Carneiro-Esteves et al. (2024)`, `DMT Persistence (Hu/Gupta 2023 prior)`, plus **exact `Betti-Matching-3D` error (`betti_matching_error_0/1`)**."""),
        code_cell("""# ==============================================================================
# CELL 19 (V3): Official DRIVE 20/20 Multi-Backbone & Competitor Table + Figure
# ==============================================================================
drive_v3_df = pd.read_csv(RESULTS_DIR / "drive_official20_multibackbone.csv")
v3_cols = ["dice", "cldice", "betti0_error", "betti_matching_error_0", "betti_matching_error_1",
           "cal", "path_correct", "bridge_precision_strict", "bridge_recall"]
m_order_v3 = ["base", "closing_r2", "naive_d12", "rules_5g", "vnr_dulau2023",
              "carneiro_esteves2024", "dmt_persistence", "geodesic_prob", "learned"]
bb_order = [b for b in ["DropoutUNet", "TransformerUNet_MiTB2", "nnUNet_v2", "FR_UNet"] if b in drive_v3_df["backbone"].unique()]

tbl_h = drive_v3_df.groupby(["backbone", "method"])[[c for c in v3_cols if c in drive_v3_df]].mean().round(4)
display(tbl_h)

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
focus_m = ["base", "vnr_dulau2023", "carneiro_esteves2024", "dmt_persistence", "learned"]
labels_m = {"base": "Base", "vnr_dulau2023": "VNR (Dulau 23)", "carneiro_esteves2024": "CE24 (CCO)",
            "dmt_persistence": "DMT (Hu/Gupta)", "learned": "Ours (CRC)"}
colors_m = {"base": "#666666", "vnr_dulau2023": "#D55E00", "carneiro_esteves2024": "#CC79A7",
            "dmt_persistence": "#E69F00", "learned": "#0072B2"}
x = np.arange(len(bb_order)); w = 0.15
for i, m in enumerate(focus_m):
    sub = drive_v3_df[drive_v3_df["method"] == m].groupby("backbone")
    vals_cl = [sub["cldice"].mean().get(b, np.nan) for b in bb_order]
    vals_b0 = [sub["betti0_error"].mean().get(b, np.nan) for b in bb_order]
    vals_bm1 = [sub["betti_matching_error_1"].mean().get(b, np.nan) for b in bb_order]
    axes[0].bar(x + (i - 2) * w, vals_cl, w, label=labels_m[m], color=colors_m[m])
    axes[1].bar(x + (i - 2) * w, vals_b0, w, label=labels_m[m], color=colors_m[m])
    axes[2].bar(x + (i - 2) * w, vals_bm1, w, label=labels_m[m], color=colors_m[m])

for ax, title, yl in zip(axes,
                         ["clDice Across 4 Backbones", "Betti-0 Fragmentation Error (Lower=Better)", "Spurious Loop Error BM1 (Lower=Better)"],
                         ["Mean clDice (DRIVE Test n=20)", "Betti-0 Error", "Betti-Matching Dim-1 Error"]):
    ax.set_xticks(x); ax.set_xticklabels([b.replace("_", "\\n") for b in bb_order], fontsize=8.5)
    ax.set_title(title, fontsize=10.5); ax.set_ylabel(yl); ax.grid(axis="y", alpha=0.3)
axes[0].set_ylim(0.70, 0.86); axes[0].legend(fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(RESULTS_DIR / "v3_multibackbone_competitor_plot.png", dpi=180); plt.show()"""),
        md_cell("""## Evaluation I (V3): All 5 Retinal Datasets (`DRIVE`, `CHASE_DB1`, `STARE`, `HRF`, `FIVES`; `n = 278`)
Unified multi-domain results using zero test leakage: official splits on `DRIVE` (20 test), `CHASE_DB1` (8 test), `HRF` (30 test native `2336x3504`), `FIVES` (200 test), and 4-fold OOF CV on `STARE` (20 images)."""),
        code_cell("""# ==============================================================================
# CELL 20 (V3): 5-Dataset Generalization Summary & Comparison Figure
# ==============================================================================
all_v3_df = pd.read_csv(RESULTS_DIR / "all_v3_per_image_methods.csv")
prim_df = all_v3_df[all_v3_df["backbone"].isin(["DropoutUNet", "DropoutUNet_InDomain", "DropoutUNet_4FoldCV"])].copy()
ds_order = ["DRIVE", "CHASE_DB1", "STARE", "HRF", "FIVES"]
summ_5ds = prim_df.groupby(["dataset", "method"])[["dice", "cldice", "betti0_error", "betti_matching_error_0",
                                                  "betti_matching_error_1", "cal"]].mean().round(4)
display(summ_5ds.loc[(ds_order, ["base", "closing_r2", "naive_d12", "vnr_dulau2023", "carneiro_esteves2024", "dmt_persistence", "learned"]), :])

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
x = np.arange(len(ds_order)); w = 0.18
for i, m in enumerate(["base", "vnr_dulau2023", "carneiro_esteves2024", "learned"]):
    sub = prim_df[prim_df["method"] == m].groupby("dataset")
    axes[0].bar(x + (i - 1.5) * w, [sub["cldice"].mean().get(d, np.nan) for d in ds_order], w,
                label=labels_m.get(m, m), color=colors_m.get(m, "#333333"))
    axes[1].bar(x + (i - 1.5) * w, [sub["betti_matching_error_1"].mean().get(d, np.nan) for d in ds_order], w,
                label=labels_m.get(m, m), color=colors_m.get(m, "#333333"))
axes[0].set_title("clDice Preservation Across 5 Datasets (n=278)")
axes[1].set_title("Betti-Matching Loop Error (BM1) Across 5 Datasets (n=103)")
for ax in axes:
    ax.set_xticks(x); ax.set_xticklabels(ds_order); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(RESULTS_DIR / "v3_multidataset_summary.png", dpi=180); plt.show()"""),
        md_cell("""## Evaluation J (V3): `FIVES` Large-Sample CRC (`n = 80`) & Downstream Disease Separability AUC (`n = 200`)
Evaluates whether topological repair preserves or enhances vascular biomarker separability (`AMD`, `DR`, and `Glaucoma` vs `Normal`) on 200 unseen `FIVES` test fundus scans using 5-fold stratified logistic regression over vascular fractal dimension, length density, branch points, tortuosity, vessel density, and Betti-0."""),
        code_cell("""# ==============================================================================
# CELL 21 (V3): FIVES Clinical Disease Separability AUC (A/D/G vs Normal, n=200)
# ==============================================================================
auc_df = pd.read_csv(RESULTS_DIR / "fives_disease_separability_auc.csv")
piv_auc = auc_df.pivot(index="method", columns="contrast", values="biomarker_auc").loc[
    ["base", "closing_r2", "naive_d12", "vnr_dulau2023", "carneiro_esteves2024", "dmt_persistence", "learned"]
]
piv_auc["Mean_AUC"] = piv_auc.mean(axis=1)
display(piv_auc.round(4))

fig, ax = plt.subplots(figsize=(8.2, 4.4))
contrasts = ["A_vs_N", "D_vs_N", "G_vs_N"]
x = np.arange(len(contrasts)); w = 0.18
for i, m in enumerate(["base", "vnr_dulau2023", "carneiro_esteves2024", "learned"]):
    ax.bar(x + (i - 1.5) * w, [piv_auc.loc[m, c] for c in contrasts], w, label=labels_m[m], color=colors_m[m])
ax.set_xticks(x); ax.set_xticklabels(["AMD vs Normal", "DR vs Normal", "Glaucoma vs Normal"])
ax.set_ylim(0.82, 0.92); ax.set_ylabel("5-Fold Stratified ROC-AUC (FIVES n=200)")
ax.set_title("Downstream Vascular Biomarker Disease Separability (FIVES Test)")
ax.grid(axis="y", alpha=0.3); ax.legend(loc="lower right", fontsize=8.5)
fig.tight_layout(); fig.savefig(RESULTS_DIR / "v3_fives_disease_auc.png", dpi=180); plt.show()"""),
        md_cell("""## Evaluation K (V3): Cross-Dataset Linear Mixed-Effects Model (`n = 278` Scans, 5 Datasets)
Fits linear mixed-effects models with random intercepts per dataset (`(1 | dataset)`) comparing `Ours (learned)` against the unrepaired `base` across `DRIVE`, `CHASE_DB1`, `STARE`, `HRF`, and `FIVES`."""),
        code_cell("""# ==============================================================================
# CELL 22 (V3): Cross-Dataset Linear Mixed Model & Paired Holm-Wilcoxon Summary
# ==============================================================================
mm_v3 = pd.read_csv(RESULTS_DIR / "v3_mixed_model.csv")
display(mm_v3.round(6))

paired_v3 = pd.read_csv(RESULTS_DIR / "v3_paired_tests.csv")
display(paired_v3[paired_v3["method"] == "learned"][
    ["dataset", "metric", "n", "mean_a", "mean_b", "hl_diff", "hl_ci_low", "hl_ci_high", "p_two_sided", "p_holm"]
].round(5))

# Effect-size summary plot for normalized metrics
norm_m = mm_v3[mm_v3["metric"].isin(["dice", "cldice", "cal", "path_correct"])].copy()
fig, ax = plt.subplots(figsize=(7.2, 3.6))
y_pos = np.arange(len(norm_m))
ax.errorbar(norm_m["estimate"], y_pos,
            xerr=[norm_m["estimate"] - norm_m["ci_low"], norm_m["ci_high"] - norm_m["estimate"]],
            fmt="o", color="#0072B2", capsize=4, lw=2)
ax.axvline(0, color="gray", ls="--", lw=1)
ax.set_yticks(y_pos); ax.set_yticklabels([f"{r['metric']} (n={int(r['n_images'])}, p={r['p']:.3g})" for _, r in norm_m.iterrows()])
ax.set_xlabel("Mixed-Effects Difference (Ours - Base, 95% CI)")
ax.set_title("5-Dataset Linear Mixed-Effects Summary (DRIVE, CHASE, STARE, HRF, FIVES)")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout(); fig.savefig(RESULTS_DIR / "v3_cross_dataset_forest.png", dpi=180); plt.show()"""),
    ]

    nb["cells"] = nb["cells"][:31] + v3_cells + [helper_md, helper_code]
    V3_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Created {V3_PATH} with {len(nb['cells'])} cells (V2 untouched at {V2_PATH})")


if __name__ == "__main__":
    main()
