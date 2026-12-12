"""V4 End-to-End Unified Multi-Domain Retinal Vessel Benchmark Suite.

Addresses every remaining V3 Q1 gap:
1. Trains & caches 3-seed domain-balanced Unified DropoutUNet & Unified TransformerUNet (MiT-B2)
   on Unified_Retinal_V4/train (576 scans across 5 datasets via WeightedRandomSampler).
2. Evaluates on all 263 strictly held-out Unified_Retinal_V4/test scans (fixing HRF scale shift).
3. Performs 2-fold OOF scorer + Conformal Risk Control (CRC) calibration on val_cal (94 scans).
4. Fixes FR-UNet cross-backbone CRC calibration (DRIVE <-> CHASE_DB1 cross-calibration, 0 test leakage).
5. Runs Leave-One-Dataset-Out (LODO) zero-shot generalization on unseen DRIVE & unseen HRF.
6. Computes 5-dataset mixed-effects statistics, Betti-Matching-3D, biomarker ICC(2,1),
   FIVES disease separability AUC, and saves publication figures in Results/V4_Pipeline/.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(r"f:\OneDrive\Desktop\Segmentation")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vesselrepair import biomarkers as B  # noqa: E402
from vesselrepair import competitors as COMP  # noqa: E402
from vesselrepair import conformal as C  # noqa: E402
from vesselrepair import joining_eval as JE  # noqa: E402
from vesselrepair import metrics as M  # noqa: E402
from vesselrepair import repair as R  # noqa: E402
from vesselrepair import scorer as S  # noqa: E402
from vesselrepair import stats as ST  # noqa: E402
from vesselrepair.benchmark import MethodSettings, run_image  # noqa: E402
from vesselrepair.data.datasets import Record, load_chase, load_drive, load_unified  # noqa: E402
from vesselrepair.external_models import predict_frunet_mc  # noqa: E402
from vesselrepair.models import build_model  # noqa: E402
from vesselrepair.train import TrainConfig  # noqa: E402
from vesselrepair.uncertainty import predict_mc_dropout  # noqa: E402
from vesselrepair.unified import train_unified_balanced  # noqa: E402

RAW_ROOT = Path(r"F:\content\drive\MyDrive\MedicalResearch")
UNIFIED_ROOT = RAW_ROOT / "Unified_Retinal_V4"
CKPT_DIR = RAW_ROOT / "Checkpoints_v4"
OUT_DIR = ROOT / "Results" / "V4_Pipeline"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (42, 43, 44)


def _mc_from_probs(probs_stack: List[np.ndarray]) -> Dict[str, np.ndarray]:
    """Combine multiple MC probability passes into unified uncertainty dictionary."""
    arr = np.stack(probs_stack, axis=0).astype(np.float32)  # (T, H, W)
    p = np.clip(arr.mean(axis=0), 1e-6, 1.0 - 1e-6)
    ent = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    exp_ent = -(arr * np.log(np.clip(arr, 1e-6, 1.0)) + (1.0 - arr) * np.log(np.clip(1.0 - arr, 1e-6, 1.0))).mean(axis=0)
    mi = np.maximum(0.0, ent - exp_ent)
    var = arr.var(axis=0)
    return {
        "prob_mean": p,
        "entropy": ent.astype(np.float32),
        "mutual_info": mi.astype(np.float32),
        "mc_var": var.astype(np.float32),
        "prob_std": np.sqrt(var).astype(np.float32),
    }


def train_or_load_ensemble(
    tag: str,
    model_name: str,
    train_recs: Sequence[Record],
    val_recs: Sequence[Record],
    seeds: Sequence[int],
    patch_size: int,
    batch_size: int,
    max_epochs: int,
    samples_per_epoch: int = 320,
) -> Tuple[List[torch.nn.Module], float]:
    """Train or load cached multi-seed unified models + ensemble threshold."""
    meta_path = CKPT_DIR / f"{tag}_meta.json"
    models: List[torch.nn.Module] = []
    ths: List[float] = []
    for s in seeds:
        wpath = CKPT_DIR / f"{tag}_s{s}.pt"
        if wpath.exists() and meta_path.exists():
            m = build_model(model_name, 16, 0.2).to(DEVICE)
            m.load_state_dict(torch.load(wpath, map_location=DEVICE))
            models.append(m)
        else:
            cfg = TrainConfig(
                model=model_name,
                base_channels=16,
                dropout_rate=0.2,
                lr=1e-3,
                weight_decay=1e-4,
                max_epochs=max_epochs,
                patience=8,
                batch_size=batch_size,
                cldice_weight=0.10,
                augment=True,
                patch_size=patch_size,
                seed=s,
            )
            m, th, info = train_unified_balanced(
                train_recs, val_recs, cfg, device=DEVICE, samples_per_epoch=samples_per_epoch
            )
            torch.save(m.state_dict(), wpath)
            models.append(m)
            ths.append(th)
            print(f"  Saved {wpath.name} ({info})")
    if meta_path.exists():
        th_ens = float(json.loads(meta_path.read_text(encoding="utf-8"))["best_th"])
    else:
        th_ens = float(round(np.mean(ths), 3))
        meta_path.write_text(json.dumps({"best_th": th_ens, "seeds": list(seeds)}, indent=2), encoding="utf-8")
    return models, th_ens


def predict_ensemble_cached(
    cache_name: str,
    models: Sequence[torch.nn.Module],
    records: Sequence[Record],
    t_per_seed: int = 4,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Run MC ensemble inference across models and cache to disk."""
    cpath = CKPT_DIR / f"{cache_name}.joblib"
    if cpath.exists():
        print(f"  [Cache hit] {cpath.name}")
        return joblib.load(cpath)
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for idx, r in enumerate(records):
        passes = []
        for s_idx, m in enumerate(models):
            mp = predict_mc_dropout(m, r.rgb, n_samples=t_per_seed, device=DEVICE, infer_scale=1.0, seed=s_idx)
            passes.append(mp)
        if len(passes) == 1:
            out[r.name] = passes[0]
        else:
            p = np.mean([d["mean"] for d in passes], axis=0)
            ent = np.mean([d["entropy"] for d in passes], axis=0)
            mi = np.mean([d["mi"] for d in passes], axis=0)
            var_w = np.mean([d["variance"] for d in passes], axis=0)
            var_b = np.var([d["mean"] for d in passes], axis=0)
            var_tot = var_w + var_b
            out[r.name] = {
                "mean": p.astype(np.float32),
                "entropy": ent.astype(np.float32),
                "mi": mi.astype(np.float32),
                "variance": var_tot.astype(np.float32),
            }
        if (idx + 1) % 50 == 0 or (idx + 1) == len(records):
            print(f"    Predicted {idx + 1}/{len(records)} for {cache_name}")
    joblib.dump(out, cpath, compress=3)
    return out


def calibrate_oof_on_val(
    records: Sequence[Record],
    maps_by_name: Dict[str, Dict[str, np.ndarray]],
    th: float,
    cand_cfg: S.CandidateConfig,
    alpha: float = 0.15,
) -> Tuple[S.GapScorer, S.GapScorer, float, float]:
    """2-fold OOF scorer + CRC calibration on val_cal, then refit scorers on all val_cal."""
    recs = list(records)
    half_a = recs[0::2]
    half_b = recs[1::2]
    thr_map = {r.name: th for r in recs}

    cal_imgs_lr: List[C.CalImage] = []
    cal_imgs_hgb: List[C.CalImage] = []
    for train_fold, cal_fold in ((half_a, half_b), (half_b, half_a)):
        df_tr = S.training_table(train_fold, maps_by_name, thr_map, cand_cfg, synthetic_copies=2, seed=42)
        sc_lr = S.GapScorer("logreg", seed=42).fit(df_tr)
        sc_hgb = S.GapScorer("hgb", seed=42).fit(df_tr)
        for r in cal_fold:
            ic = S.build_image_candidates(r.name, r.rgb, r.valid, maps_by_name[r.name], th, cand_cfg, r.truth)
            if len(ic.table) == 0:
                continue
            cp = np.array([[c.comp_a, c.comp_b] for c in ic.cands], dtype=int)
            is_f = (ic.table["label"] != "true").to_numpy()
            cal_imgs_lr.append(C.CalImage(sc_lr.score(ic.table), is_f, cp))
            cal_imgs_hgb.append(C.CalImage(sc_hgb.score(ic.table), is_f, cp))

    lam_lr = C.crc_threshold(cal_imgs_lr, alpha=alpha, loss="fp_per_candidate")
    lam_hgb = C.crc_threshold(cal_imgs_hgb, alpha=alpha, loss="fp_per_candidate")
    if not np.isfinite(lam_lr):
        lam_lr = 0.50
    if not np.isfinite(lam_hgb):
        lam_hgb = 0.50

    df_full = S.training_table(recs, maps_by_name, thr_map, cand_cfg, synthetic_copies=2, seed=42)
    final_lr = S.GapScorer("logreg", seed=42).fit(df_full)
    final_hgb = S.GapScorer("hgb", seed=42).fit(df_full)
    return final_lr, final_hgb, float(lam_lr), float(lam_hgb)


def evaluate_all_methods(
    tag: str,
    records: Sequence[Record],
    maps_by_name: Dict[str, Dict[str, np.ndarray]],
    th: float,
    scorer_lr: S.GapScorer,
    scorer_hgb: S.GapScorer,
    lam_lr: float,
    lam_hgb: float,
    cand_cfg: S.CandidateConfig,
    bm_names: set,
    path_datasets: set,
    run_carneiro_on_fives: bool = True,
) -> Tuple[pd.DataFrame, List]:
    """Evaluate base + closing + naive + rules_5g + VNR + Carneiro + DMT + geodesic + learned + learned_hgb."""
    eval_cache = CKPT_DIR / f"{tag}_eval.csv"
    if eval_cache.exists():
        print(f"  [Cache hit] {eval_cache.name}")
        return pd.read_csv(eval_cache), []
    settings = MethodSettings(
        learned_threshold=lam_lr,
        geodesic_min_prob=0.18,
        naive_distance=12.0,
        with_paths=False,
        with_betti_matching=False,
    )
    rows: List[Dict] = []
    ics_lr = []

    for idx, r in enumerate(records):
        maps = maps_by_name[r.name]
        s_local = MethodSettings(
            learned_threshold=lam_lr,
            geodesic_min_prob=settings.geodesic_min_prob,
            naive_distance=settings.naive_distance,
            with_paths=(r.dataset in path_datasets),
            with_betti_matching=(r.name in bm_names),
        )
        img_rows, cands_dict = run_image(r, maps, th, scorer_lr, s_local, cand_cfg)
        for row in img_rows:
            row["backbone"] = tag
            row["disease"] = r.meta.get("disease", "")
            rows.append(row)
        ic_ours = cands_dict["ours"]
        ics_lr.append(ic_ours)

        # Evaluate learned_hgb
        ot = ic_ours.table
        if len(ot):
            sc_h = scorer_hgb.score(ot)
            br_h = R.accept(ic_ours.cands, sc_h, lam_hgb, n_comp=ic_ours.ctx.n_comp)
            mask_h = R.render(ic_ours.ctx, br_h)
        else:
            br_h, mask_h = [], ic_ours.ctx.binary
        m_h = M.all_metrics(mask_h, r.truth, r.valid, maps["mean"], s_local.with_paths, s_local.with_betti_matching)
        bio_h = {f"bio_{k}": v for k, v in B.biomarkers(mask_h, r.valid).items()}
        ev_h = {f"bridge_{k}": v for k, v in JE.evaluate_bridges(br_h, ic_ours.labels, ic_ours.ref_gaps).items()}
        rows.append({
            "image": r.name, "dataset": r.dataset, "backbone": tag, "method": "learned_hgb",
            **m_h, **bio_h, **ev_h, "disease": r.meta.get("disease", ""),
        })

        # Evaluate competitors (VNR, Carneiro-Esteves 2024, DMT persistence)
        base_bin = (maps["mean"] >= th) & r.valid
        comps = [
            ("vnr_dulau2023", lambda: COMP.vnr_dulau2023(base_bin, r.valid)),
            ("dmt_persistence", lambda: COMP.dmt_persistence_reconnect(maps["mean"], base_bin, r.valid, threshold=th)),
        ]
        if run_carneiro_on_fives or r.dataset != "FIVES":
            comps.append(("carneiro_esteves2024", lambda: COMP.carneiro_esteves_2024(base_bin, r.valid, device=DEVICE)))
        for comp_name, comp_fn in comps:
            cmask = comp_fn()
            m_c = M.all_metrics(cmask, r.truth, r.valid, maps["mean"], s_local.with_paths, s_local.with_betti_matching)
            bio_c = {f"bio_{k}": v for k, v in B.biomarkers(cmask, r.valid).items()}
            rows.append({
                "image": r.name, "dataset": r.dataset, "backbone": tag, "method": comp_name,
                **m_c, **bio_c, "disease": r.meta.get("disease", ""),
            })
        if (idx + 1) % 40 == 0 or (idx + 1) == len(records):
            print(f"    Evaluated {idx + 1}/{len(records)} images for {tag}")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(eval_cache, index=False)
    return df_out, ics_lr


def run_frunet_calibrated(cand_cfg: S.CandidateConfig) -> pd.DataFrame:
    """Fix V3's FR-UNet cross-backbone transfer via zero-leakage cross-domain calibration."""
    print("\n=== Step 5: Calibrated FR-UNet Cross-Backbone Benchmark (Zero Test Leakage) ===")
    cpath = OUT_DIR / "v4_frunet_calibrated.csv"
    if cpath.exists():
        print("  [Cache hit] v4_frunet_calibrated.csv")
        return pd.read_csv(cpath)

    drive_tr = load_drive(RAW_ROOT / "DRIVE", split="train")
    drive_te = load_drive(RAW_ROOT / "DRIVE", split="test")
    chase_tr = load_chase(RAW_ROOT / "CHASE_DB1", split="train")
    chase_te = load_chase(RAW_ROOT / "CHASE_DB1", split="test")

    fr_root = ROOT / "external_competitors" / "FR-UNet" / "pretrained_weights"
    all_rows = []
    if DEVICE.startswith("cuda"):
        torch.cuda.empty_cache()
    # A) Calibrate FR-UNet (DRIVE weights) on CHASE/train -> evaluate unseen on DRIVE/test
    cal_maps_d = predict_frunet_mc(chase_tr, fr_root / "DRIVE" / "checkpoint-epoch40.pth", n_mc=4, device=DEVICE, max_side=592)
    sc_lr_d, sc_hgb_d, lam_lr_d, lam_hgb_d = calibrate_oof_on_val(chase_tr, cal_maps_d, 0.50, cand_cfg, alpha=0.15)
    test_maps_d = predict_frunet_mc(drive_te, fr_root / "DRIVE" / "checkpoint-epoch40.pth", n_mc=8, device=DEVICE, max_side=592)
    df_d, _ = evaluate_all_methods(
        "FR_UNet_Calibrated_DRIVE", drive_te, test_maps_d, 0.50, sc_lr_d, sc_hgb_d, lam_lr_d, lam_hgb_d,
        cand_cfg, {r.name for r in drive_te}, {"DRIVE"},
    )
    df_d["backbone"] = "FR_UNet_Calibrated"
    all_rows.append(df_d)

    # B) Calibrate FR-UNet (CHASE weights) on DRIVE/train -> evaluate unseen on CHASE/test
    cal_maps_c = predict_frunet_mc(drive_tr, fr_root / "CHASEDB1" / "checkpoint-epoch40.pth", n_mc=4, device=DEVICE, max_side=592)
    sc_lr_c, sc_hgb_c, lam_lr_c, lam_hgb_c = calibrate_oof_on_val(drive_tr, cal_maps_c, 0.50, cand_cfg, alpha=0.15)
    test_maps_c = predict_frunet_mc(chase_te, fr_root / "CHASEDB1" / "checkpoint-epoch40.pth", n_mc=8, device=DEVICE, max_side=592)
    df_c, _ = evaluate_all_methods(
        "FR_UNet_Calibrated_CHASE", chase_te, test_maps_c, 0.50, sc_lr_c, sc_hgb_c, lam_lr_c, lam_hgb_c,
        cand_cfg, {r.name for r in chase_te}, {"CHASE_DB1"},
    )
    df_c["backbone"] = "FR_UNet_Calibrated"
    all_rows.append(df_c)

    out_df = pd.concat(all_rows, ignore_index=True)
    out_df.to_csv(cpath, index=False)
    return out_df


def run_lodo_experiments(
    train_all: Sequence[Record],
    val_all: Sequence[Record],
    test_all: Sequence[Record],
    cand_cfg: S.CandidateConfig,
) -> pd.DataFrame:
    """Leave-One-Dataset-Out (LODO) zero-shot generalization for DRIVE and HRF."""
    print("\n=== Step 6: Leave-One-Dataset-Out (LODO) Zero-Shot Generalization ===")
    cpath = OUT_DIR / "v4_lodo_comparison.csv"
    if cpath.exists():
        print("  [Cache hit] v4_lodo_comparison.csv")
        return pd.read_csv(cpath)

    lodo_dfs = []
    for held_out in ("DRIVE", "HRF"):
        print(f"  LODO fold excluding {held_out}...")
        tr_sub = [r for r in train_all if r.dataset != held_out]
        va_sub = [r for r in val_all if r.dataset != held_out]
        te_sub = [r for r in test_all if r.dataset == held_out]

        models, th = train_or_load_ensemble(
            tag=f"lodo_no_{held_out}_mitb2",
            model_name="transformer_unet",
            train_recs=tr_sub,
            val_recs=va_sub,
            seeds=(42,),
            patch_size=384,
            batch_size=4,
            max_epochs=25,
            samples_per_epoch=280,
        )
        val_maps = predict_ensemble_cached(f"lodo_no_{held_out}_val", models, va_sub, t_per_seed=4)
        sc_lr, sc_hgb, lam_lr, lam_hgb = calibrate_oof_on_val(va_sub, val_maps, th, cand_cfg, alpha=0.15)
        te_maps = predict_ensemble_cached(f"lodo_no_{held_out}_test", models, te_sub, t_per_seed=8)
        df_lodo, _ = evaluate_all_methods(
            f"LODO_MiTB2_ZeroShot_{held_out}", te_sub, te_maps, th, sc_lr, sc_hgb, lam_lr, lam_hgb,
            cand_cfg, {r.name for r in te_sub}, {held_out} if held_out == "DRIVE" else set(),
        )
        df_lodo["backbone"] = "LODO_MiTB2_ZeroShot"
        df_lodo["held_out"] = held_out
        lodo_dfs.append(df_lodo)

    out_df = pd.concat(lodo_dfs, ignore_index=True)
    out_df.to_csv(cpath, index=False)
    return out_df


def compute_biomarkers_drive(
    drive_recs: Sequence[Record],
    maps_by_name: Dict[str, Dict[str, np.ndarray]],
    th: float,
    scorer: S.GapScorer,
    lam: float,
    cand_cfg: S.CandidateConfig,
) -> pd.DataFrame:
    """Compute clinical biomarker agreement ICC(2,1) & Pearson r on DRIVE test."""
    records_rows = []
    for r in drive_recs:
        maps = maps_by_name[r.name]
        gt_b = B.biomarkers(r.truth, r.valid)
        base_m = (maps["mean"] >= th) & r.valid
        ic = S.build_image_candidates(r.name, r.rgb, r.valid, maps, th, cand_cfg, r.truth)
        if len(ic.table):
            br = R.accept(ic.cands, scorer.score(ic.table), lam, n_comp=ic.ctx.n_comp)
            lr_m = R.render(ic.ctx, br)
        else:
            lr_m = base_m
        for mname, msk in (("base", base_m), ("learned", lr_m)):
            pb = B.biomarkers(msk, r.valid)
            for k in ("fractal_dimension", "tortuosity", "length_density", "branch_points"):
                records_rows.append({"image": r.name, "method": mname, "biomarker": k, "pred": pb[k], "gt": gt_b[k]})

    raw = pd.DataFrame(records_rows)
    out = []
    for (mname, k), grp in raw.groupby(["method", "biomarker"]):
        icc = B.icc_2_1(grp["pred"].to_numpy(), grp["gt"].to_numpy())
        ba = B.bland_altman(grp["pred"].to_numpy(), grp["gt"].to_numpy())
        corr = float(np.corrcoef(grp["pred"], grp["gt"])[0, 1]) if grp["pred"].std() > 0 else float("nan")
        out.append({"method": mname, "biomarker": k, "ICC(2,1)": icc, "pearson_r": corr, **ba})
    return pd.DataFrame(out)


def compute_fives_disease_auc(df_all: pd.DataFrame) -> pd.DataFrame:
    """Disease separability AUC (A/D/G vs N) on FIVES test via 5-fold OOF logistic regression.

    Matches V3: vascular biomarkers + Betti-0 count as features (not raw CAL/clDice).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    f = df_all[df_all["dataset"] == "FIVES"].copy()
    f["dis_code"] = f["disease"].astype(str).str.split("_").str[-1]
    bio_cols = [
        "bio_fractal_dimension", "bio_length_density", "bio_branch_points",
        "bio_tortuosity", "bio_vessel_density", "betti0_pred",
    ]
    methods = [
        "base", "closing_r2", "naive_d12", "vnr_dulau2023", "carneiro_esteves2024",
        "dmt_persistence", "learned", "learned_hgb", "geodesic_prob", "rules_5g",
    ]
    out = []
    for mname in methods:
        sub = f[f["method"] == mname].dropna(subset=bio_cols)
        if len(sub) < 20:
            continue
        for d in ("A", "D", "G"):
            pair = sub[sub["dis_code"].isin([d, "N"])]
            X = pair[bio_cols].to_numpy(float)
            y = (pair["dis_code"] == d).astype(int).to_numpy()
            if len(np.unique(y)) < 2 or y.sum() < 5 or (1 - y).sum() < 5:
                continue
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            probs_oof = np.zeros(len(y))
            for tr_i, va_i in skf.split(X, y):
                scaler = StandardScaler().fit(X[tr_i])
                clf = LogisticRegression(max_iter=500, random_state=42).fit(scaler.transform(X[tr_i]), y[tr_i])
                probs_oof[va_i] = clf.predict_proba(scaler.transform(X[va_i]))[:, 1]
            auc = float(roc_auc_score(y, probs_oof))
            out.append({
                "dataset": "FIVES",
                "method": mname,
                "contrast": f"{d}_vs_N",
                "n_pos": int(y.sum()),
                "n_neg": int((1 - y).sum()),
                "biomarker_auc": auc,
                "auc_cal": auc,  # notebook/figure compatibility alias
            })
    return pd.DataFrame(out)


def make_figures(
    df_all: pd.DataFrame,
    df_mixed: pd.DataFrame,
    df_lodo: pd.DataFrame,
    df_frunet: pd.DataFrame,
    df_auc: pd.DataFrame,
) -> None:
    """Generate clean Q1 publication figures in Results/V4_Pipeline/."""
    # 1. Mixed-effects forest plot (learned vs base across 5 datasets, Unified MiT-B2)
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    sub = df_mixed[df_mixed["metric"].isin(["dice", "cldice", "cal", "path_correct", "betti0_error"])].copy()
    sub = sub.dropna(subset=["estimate", "ci_low", "ci_high"]).sort_values("estimate")
    y = np.arange(len(sub))
    ax.errorbar(
        sub["estimate"], y,
        xerr=[sub["estimate"] - sub["ci_low"], sub["ci_high"] - sub["estimate"]],
        fmt="o", color="#1b6ca8", ecolor="#1b6ca8", elinewidth=2, capsize=4, markersize=7,
    )
    ax.axvline(0.0, color="#666666", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['metric']} (p={r['p']:.4g})" for _, r in sub.iterrows()], fontsize=10)
    ax.set_xlabel("Mixed-Effects Improvement (Learned - Base, 95% CI)", fontsize=10.5)
    ax.set_title("V4 Unified MiT-B2: 5-Dataset Mixed-Model Topology & Pixel Gains (n=263)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "v4_cross_dataset_forest.png", dpi=200)
    plt.close(fig)

    # 2. Cross-dataset bar comparison: Base vs Learned (Unified MiT-B2) on clDice & Betti-0 Error
    mit = df_all[(df_all["backbone"] == "Unified_TransformerUNet_MiTB2") & (df_all["method"].isin(["base", "learned"]))]
    piv_cl = mit.groupby(["dataset", "method"])["cldice"].mean().unstack()
    piv_b0 = mit.groupby(["dataset", "method"])["betti0_error"].mean().unstack()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    piv_cl.plot(kind="bar", ax=axes[0], color=["#8c8c8c", "#2ca02c"], width=0.7)
    axes[0].set_title("A. clDice Across All 5 Held-Out Domains", fontweight="bold")
    axes[0].set_ylabel("Mean clDice (Higher is Better)")
    axes[0].set_ylim(max(0.5, float(piv_cl.min().min()) - 0.05), min(1.0, float(piv_cl.max().max()) + 0.04))
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", alpha=0.25)

    piv_b0.plot(kind="bar", ax=axes[1], color=["#8c8c8c", "#1f77b4"], width=0.7)
    axes[1].set_title("B. Betti-0 Fragmentation Error Across All 5 Domains", fontweight="bold")
    axes[1].set_ylabel("Mean |Betti-0 Pred - GT| (Lower is Better)")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "v4_multidataset_summary.png", dpi=200)
    plt.close(fig)

    # 3. LODO vs Unified vs Calibrated FR-UNet
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    lodo_sub = df_lodo[df_lodo["method"].isin(["base", "learned"])].groupby(["dataset", "method"])["cldice"].mean().unstack()
    lodo_sub.plot(kind="bar", ax=axes[0], color=["#999999", "#2ca02c"], width=0.65)
    axes[0].set_title("A. LODO Zero-Shot Unseen Domain (clDice)", fontweight="bold")
    axes[0].set_ylabel("Mean clDice")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].grid(axis="y", alpha=0.25)

    fr_sub = df_frunet[df_frunet["method"].isin(["base", "learned"])].groupby(["dataset", "method"])["betti0_error"].mean().unstack()
    fr_sub.plot(kind="bar", ax=axes[1], color=["#999999", "#d62728"], width=0.65)
    axes[1].set_title("B. Calibrated FR-UNet Betti-0 Error Reduction", fontweight="bold")
    axes[1].set_ylabel("Mean Betti-0 Error (Lower is Better)")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "v4_lodo_and_frunet.png", dpi=200)
    plt.close(fig)

    # 4. FIVES Disease AUC (vascular-biomarker logistic OOF)
    if len(df_auc):
        val_col = "biomarker_auc" if "biomarker_auc" in df_auc.columns else "auc_cal"
        auc_p = df_auc[df_auc["method"].isin(["base", "learned", "carneiro_esteves2024", "vnr_dulau2023"])].pivot(
            index="contrast", columns="method", values=val_col
        )
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        auc_p.plot(kind="bar", ax=ax, width=0.72)
        ax.set_title("FIVES Disease Separability (Biomarker Logistic AUC, n=200)", fontweight="bold")
        ax.set_ylabel("ROC-AUC")
        ymin = max(0.70, float(auc_p.min().min()) - 0.04)
        ymax = min(1.0, float(auc_p.max().max()) + 0.03)
        ax.set_ylim(ymin, ymax)
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        fig.savefig(OUT_DIR / "v4_fives_disease_auc.png", dpi=200)
        plt.close(fig)


def main() -> None:
    print(f"=== V4 Benchmark Suite (device={DEVICE}) ===")
    train_recs = load_unified(UNIFIED_ROOT, split="train")
    val_recs = load_unified(UNIFIED_ROOT, split="val_cal")
    test_recs = load_unified(UNIFIED_ROOT, split="test")
    print(f"Loaded Unified_Retinal_V4: train={len(train_recs)}, val_cal={len(val_recs)}, test={len(test_recs)}")

    cand_cfg = S.CandidateConfig(max_dist=15.0, min_dist=2.0, path="geodesic")

    # Select 103 scans for exact Betti-Matching-3D (all DRIVE=20, CHASE=8, STARE=5, HRF=30, + 40 stratified FIVES)
    fives_te = [r for r in test_recs if r.dataset == "FIVES"]
    fives_bm = []
    for d in ("A", "D", "G", "N"):
        fives_bm.extend([r for r in fives_te if r.meta.get("disease", "").endswith(d)][:10])
    bm_names = {r.name for r in test_recs if r.dataset != "FIVES"} | {r.name for r in fives_bm}

    all_dfs = []
    mitb2_test_maps = None
    mitb2_th = 0.5
    mitb2_lr = None
    mitb2_lam = 0.5

    for tag, model_name, ps, bs, ep in (
        ("Unified_DropoutUNet", "dropout_unet", 256, 8, 35),
        ("Unified_TransformerUNet_MiTB2", "transformer_unet", 384, 4, 30),
    ):
        print(f"\n--- Backbone: {tag} ---")
        models, th = train_or_load_ensemble(tag, model_name, train_recs, val_recs, SEEDS, ps, bs, ep, samples_per_epoch=320)
        val_maps = predict_ensemble_cached(f"{tag}_val_cal", models, val_recs, t_per_seed=4)
        sc_lr, sc_hgb, lam_lr, lam_hgb = calibrate_oof_on_val(val_recs, val_maps, th, cand_cfg, alpha=0.15)
        sc_lr.save(OUT_DIR / f"scorer_{tag}_logreg.joblib")
        sc_hgb.save(OUT_DIR / f"scorer_{tag}_hgb.joblib")
        print(f"  Calibrated CRC (alpha=0.15): th={th}, lam_lr={lam_lr:.4f}, lam_hgb={lam_hgb:.4f}")

        test_maps = predict_ensemble_cached(f"{tag}_test", models, test_recs, t_per_seed=4)
        df_b, _ = evaluate_all_methods(
            tag, test_recs, test_maps, th, sc_lr, sc_hgb, lam_lr, lam_hgb,
            cand_cfg, bm_names, {"DRIVE", "CHASE_DB1", "STARE"},
            run_carneiro_on_fives=(tag == "Unified_TransformerUNet_MiTB2"),
        )
        all_dfs.append(df_b)

        if tag == "Unified_TransformerUNet_MiTB2":
            mitb2_test_maps = test_maps
            mitb2_th = th
            mitb2_lr = sc_lr
            mitb2_lam = lam_lr

    df_all = pd.concat(all_dfs, ignore_index=True)
    df_all.to_csv(OUT_DIR / "v4_all_per_image_methods.csv", index=False)

    # Summary table
    metrics_cols = ["dice", "cldice", "betti0_error", "betti1_error", "betti_matching_error_0", "betti_matching_error_1", "cal", "path_correct", "bridge_precision_strict", "bridge_bridges"]
    avail = [c for c in metrics_cols if c in df_all.columns]
    summary = df_all.groupby(["dataset", "backbone", "method"])[avail].agg(["mean", "std"]).round(4)
    summary.to_csv(OUT_DIR / "v4_summary_table.csv")

    # 5-dataset Mixed-Effects Model on Unified_TransformerUNet_MiTB2 (learned vs base)
    mit_df = df_all[df_all["backbone"] == "Unified_TransformerUNet_MiTB2"].copy()
    mixed_rows = []
    for metric in ("dice", "cldice", "betti0_error", "betti1_error", "betti_matching_error_0", "betti_matching_error_1", "cal", "path_correct"):
        res = ST.mixed_model(mit_df, metric=metric, reference="base", method="learned")
        mixed_rows.append({"metric": metric, "method": "learned", **res})
    df_mixed = pd.DataFrame(mixed_rows)
    df_mixed.to_csv(OUT_DIR / "v4_mixed_model.csv", index=False)
    print("\n=== 5-Dataset Mixed-Effects Model (Unified MiT-B2: learned vs base) ===")
    print(df_mixed.to_string(index=False))

    # Calibrated FR-UNet
    df_frunet = run_frunet_calibrated(cand_cfg)

    # LODO Zero-Shot
    df_lodo = run_lodo_experiments(train_recs, val_recs, test_recs, cand_cfg)

    # Biomarker agreement on DRIVE test
    drive_te_recs = [r for r in test_recs if r.dataset == "DRIVE"]
    df_bio = compute_biomarkers_drive(drive_te_recs, mitb2_test_maps, mitb2_th, mitb2_lr, mitb2_lam, cand_cfg)
    df_bio.to_csv(OUT_DIR / "v4_biomarker_agreement.csv", index=False)

    # FIVES Disease AUC
    df_auc = compute_fives_disease_auc(mit_df)
    df_auc.to_csv(OUT_DIR / "v4_fives_disease_auc.csv", index=False)

    # Publication figures
    make_figures(df_all, df_mixed, df_lodo, df_frunet, df_auc)
    print(f"\nALL V4 BENCHMARKS COMPLETE! Outputs saved under {OUT_DIR}")


if __name__ == "__main__":
    main()
