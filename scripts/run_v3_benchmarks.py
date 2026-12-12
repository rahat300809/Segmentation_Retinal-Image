"""V3 Q1 Master Experiment Runner:
1. Official DRIVE 20/20 split across 4 backbones:
   - DropoutUNet (16-ch, 3-seed MC-Dropout)
   - TransformerUNet (MiT-B2 hierarchical ViT encoder + UNet decoder, 3-seed)
   - nnU-Net v2 (2D 5-fold PlainConvUNet)
   - FR-UNet (official pretrained weights + T=8 MC-Dropout)
2. All 9 repair/post-processing methods evaluated identically (including Betti-Matching-3D):
   - base, closing_r2, naive_d12, rules_5g,
     vnr_dulau2023 (ICCV 2023), carneiro_esteves2024 (MICCAI TGI3 2024),
     dmt_persistence (Hu 2021 / Gupta 2023 DMT prior),
     geodesic_prob, learned (Ours: Uncertainty + Geodesic + LogReg + CRC)
3. Multi-dataset evaluation (zero leakage):
   - DRIVE (20 official test)
   - CHASE_DB1 (8 test at 960x999: in-domain, FR-UNet, + fixed Cross-Domain with FIVES & CHASE-20 CRC)
   - STARE (20 images: 4-fold OOF CV with DropoutUNet & MiT-B2)
   - HRF (30 test at native 2336x3504)
   - FIVES (200 test at 1024x1024; 520 train + 80 held-out cal; Biomarker Disease Separability AUC)
4. Cross-dataset mixed-effects statistics and figures saved under Results/V3_Pipeline/.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vesselrepair import benchmark as BM
from vesselrepair import biomarkers as B
from vesselrepair import conformal as C
from vesselrepair import metrics as M
from vesselrepair import repair as R
from vesselrepair import rules as RL
from vesselrepair import scorer as S
from vesselrepair import stats as ST
from vesselrepair import train as TR
from vesselrepair import uncertainty as U
from vesselrepair.competitors import carneiro_esteves_2024, dmt_persistence_reconnect, vnr_dulau2023
from vesselrepair.data import load_dataset
from vesselrepair.data.datasets import Record, kfold_split
from vesselrepair.external_models import pick_best_thresholds, predict_frunet_mc

DATA_ROOT = Path(r"F:\content\drive\MyDrive\MedicalResearch")
CKPT_V2 = DATA_ROOT / "Checkpoints_v2"
CKPT_V3 = DATA_ROOT / "Checkpoints_v3"
OUT_ROOT = ROOT / "Results" / "V3_Pipeline"
EXT_WEIGHTS = ROOT / "external_competitors" / "FR-UNet" / "pretrained_weights"

CC_CFG = S.CandidateConfig(
    max_dist=15.0, min_dist=2.0, endpoint_to_segment=True, one_per_pair=True,
    path="geodesic", true_join_frac=0.8, gt_tol=2, ref_max_gt_path=20.0,
)
METHOD_CFG = dict(closing_radius=2, naive_distance=12.0, geodesic_min_prob=0.2)


def dev():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_or_predict_ensemble(records: Sequence[Record], ckpt_paths: Sequence[Path], cache_path: Path,
                               infer_scale: float = 1.0, n_mc: int = 8) -> tuple[dict, dict]:
    if cache_path.exists():
        d = joblib.load(cache_path)
        if all(r.name in d["maps"] for r in records):
            maps_f32 = {k: {mk: mv.astype(np.float32) for mk, mv in v.items()} for k, v in d["maps"].items()}
            return maps_f32, d["thr"]
    models, thrs = [], []
    for p in ckpt_paths:
        m, thr, _ = TR.load_backbone(p, dev())
        models.append(m)
        thrs.append(thr)
    mean_thr = float(np.mean(thrs))
    maps = {}
    for r in records:
        if len(models) > 1:
            maps[r.name] = U.predict_ensemble(models, r.rgb, dev(), infer_scale)
        else:
            maps[r.name] = U.predict_mc(models[0], r.rgb, dev(), infer_scale, n_samples=n_mc)
    thr_d = {r.name: mean_thr for r in records}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    maps_f16 = {k: {mk: mv.astype(np.float16) for mk, mv in v.items()} for k, v in maps.items()}
    joblib.dump({"maps": maps_f16, "thr": thr_d}, cache_path, compress=1)
    return maps, thr_d


def _load_or_train_backbone(records: Sequence[Record], cfg_base: TR.TrainConfig, seeds: Sequence[int],
                            out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for s in seeds:
        ckpt = out_dir / f"backbone_seed{s}.pth"
        if not ckpt.exists():
            cfg = copy.deepcopy(cfg_base)
            cfg.seed = s
            print(f"[Train] {out_dir.name} seed={s} ({cfg.model})", flush=True)
            TR.train_backbone(records, cfg, out_dir, dev())
        paths.append(ckpt)
    return paths


def _load_or_oof(records: Sequence[Record], cfg_base: TR.TrainConfig, k: int, cache_path: Path,
                 uncertainty: str = "mc_dropout", n_samples: int = 12) -> tuple[dict, dict]:
    if cache_path.exists():
        d = joblib.load(cache_path)
        if all(r.name in d["maps"] for r in records):
            return d["maps"], d["thr"]
    maps, thr = TR.out_of_fold_predictions(records, cfg_base, k=k, device=dev(),
                                           uncertainty=uncertainty, n_samples=n_samples)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"maps": maps, "thr": thr}, cache_path)
    return maps, thr


def fit_scorer_and_crc(records: Sequence[Record], maps: dict, thr: dict,
                       alpha: float = 0.05, cal_records: Optional[Sequence[Record]] = None,
                       cal_maps: Optional[dict] = None, cal_thr: Optional[dict] = None,
                       seed: int = 0) -> tuple[S.GapScorer, float, dict]:
    tbl = S.training_table(records, maps, thr, CC_CFG, 2, True, seed)
    sc = S.GapScorer("logreg", S.FEATURE_COLUMNS, seed=seed).fit(tbl)

    c_recs = cal_records if cal_records is not None else records
    c_maps = cal_maps if cal_maps is not None else maps
    c_thr = cal_thr if cal_thr is not None else thr
    cal_imgs = []
    for r in c_recs:
        ic = S.build_image_candidates(r.name, r.rgb, r.valid, c_maps[r.name], c_thr[r.name], CC_CFG, r.truth)
        t = ic.table
        if not len(t):
            cal_imgs.append(C.CalImage(np.zeros(0), np.zeros(0, bool), np.zeros((0, 2), int)))
        else:
            cal_imgs.append(C.CalImage(sc.score(t), (t["label"] != "true").to_numpy(), t[["comp_a", "comp_b"]].to_numpy()))
    lam = C.crc_threshold(cal_imgs, alpha=alpha, loss="fp_per_candidate", B=5.0)
    cal_info = {
        "n_cal": len(cal_imgs), "alpha": alpha, "lambda": float(lam),
        "realised": C.realised(cal_imgs, lam),
        "n_train_rows": len(tbl),
    }
    return sc, lam, cal_info


def evaluate_suite(
    records: Sequence[Record],
    maps: dict,
    thr: dict,
    scorer: S.GapScorer,
    lam: float,
    dataset_label: str,
    backbone_label: str,
    with_paths: bool = True,
    bm_names: Optional[set] = None,
) -> pd.DataFrame:
    """Evaluate all 9 baseline, competitor, and proposed methods with identical metrics."""
    rows = []
    for r in records:
        m_dict = maps[r.name]
        t = float(thr[r.name])
        prob = m_dict["mean"]
        base_mask = (prob >= t) & r.valid
        use_bm = (r.name in bm_names) if bm_names is not None else True

        settings = BM.MethodSettings(
            closing_radius=METHOD_CFG["closing_radius"],
            naive_distance=METHOD_CFG["naive_distance"],
            geodesic_min_prob=METHOD_CFG["geodesic_min_prob"],
            learned_threshold=lam,
            with_paths=with_paths,
            with_biomarkers=True,
            with_betti_matching=use_bm,
        )
        rr, _ = BM.run_image(r, m_dict, t, scorer, settings, CC_CFG)
        for item in rr:
            item["dataset"] = dataset_label
            item["backbone"] = backbone_label
            rows.append(item)

        comp_preds = {
            "vnr_dulau2023": vnr_dulau2023(base_mask, r.valid),  # V4 FP/FN-aware defaults
            "carneiro_esteves2024": carneiro_esteves_2024(base_mask, r.valid, "2D_model_cco", iterations=5, device=dev()),
            "dmt_persistence": dmt_persistence_reconnect(prob, base_mask, r.valid, t, th_persistence=0.08, max_dist=15),
        }
        for cname, pm in comp_preds.items():
            pm_b = pm.astype(bool) & r.valid
            met = M.all_metrics(pm_b, r.truth, r.valid, prob, with_paths=with_paths, with_betti_matching=use_bm)
            bio = B.biomarkers(pm_b, r.valid)
            rows.append({
                "image": r.name,
                "dataset": dataset_label,
                "backbone": backbone_label,
                "method": cname,
                "threshold": t,
                **met,
                **{f"bio_{k}": v for k, v in bio.items()},
            })

        by_m = {x["method"]: x for x in rows[-9:]}
        print(
            f"  [{dataset_label}/{backbone_label}] {r.name}: "
            f"base clD={by_m['base']['cldice']:.4f} B0={by_m['base']['betti0_error']:.0f} | "
            f"vnr B0={by_m['vnr_dulau2023']['betti0_error']:.0f} | "
            f"ce24 clD={by_m['carneiro_esteves2024']['cldice']:.4f} | "
            f"learned clD={by_m['learned']['cldice']:.4f} B0={by_m['learned']['betti0_error']:.0f}",
            flush=True,
        )
    return pd.DataFrame(rows)


def run_drive_multibackbone():
    print("\n=== STAGE 1: OFFICIAL DRIVE 20/20 MULTI-BACKBONE ===", flush=True)
    tr = load_dataset("DRIVE", DATA_ROOT / "DRIVE", "train")
    te = load_dataset("DRIVE", DATA_ROOT / "DRIVE", "test")
    out_csv = OUT_ROOT / "drive_official20_multibackbone.csv"
    existing = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    done_bbs = set(existing["backbone"].unique()) if len(existing) else set()
    frames = [existing] if len(existing) else []

    # 1. DropoutUNet (16-ch) trained on ALL 20 DRIVE train
    cfg_u = TR.TrainConfig(model="dropout_unet", base_channels=16, dropout_rate=0.2, max_epochs=25, patience=6, n_inner_val=4)
    ckpts_u = _load_or_train_backbone(tr, cfg_u, [0, 1, 2], CKPT_V3 / "drive_unet")
    oof_u, oof_thr_u = _load_or_oof(tr, cfg_u, 5, CKPT_V3 / "maps_drive_unet_oof20.joblib", "mc_dropout", 12)
    te_u, te_thr_u = _load_or_predict_ensemble(te, ckpts_u, CKPT_V3 / "maps_drive_unet_test20.joblib")
    sc_u, lam_u, cal_u = fit_scorer_and_crc(tr, oof_u, oof_thr_u, alpha=0.15)
    print(f"DRIVE DropoutUNet CRC: {cal_u}", flush=True)
    if "DropoutUNet" not in done_bbs:
        frames.append(evaluate_suite(te, te_u, te_thr_u, sc_u, lam_u, "DRIVE", "DropoutUNet"))

    # 2. TransformerUNet (MiT-B2) trained on ALL 20 DRIVE train
    if "TransformerUNet_MiTB2" not in done_bbs:
        cfg_t = TR.TrainConfig(model="mit_b2_unet", dropout_rate=0.2, lr=3e-4, max_epochs=25, patience=6, batch_size=2, n_inner_val=4)
        ckpts_t = _load_or_train_backbone(tr, cfg_t, [0, 1, 2], CKPT_V3 / "drive_mitb2")
        oof_t, oof_thr_t = _load_or_oof(tr, cfg_t, 4, CKPT_V3 / "maps_drive_mitb2_oof20.joblib", "mc_dropout", 8)
        te_t, te_thr_t = _load_or_predict_ensemble(te, ckpts_t, CKPT_V3 / "maps_drive_mitb2_test20.joblib")
        sc_t, lam_t, cal_t = fit_scorer_and_crc(tr, oof_t, oof_thr_t, alpha=0.15)
        print(f"DRIVE TransformerUNet (MiT-B2) CRC: {cal_t}", flush=True)
        frames.append(evaluate_suite(te, te_t, te_thr_t, sc_t, lam_t, "DRIVE", "TransformerUNet_MiTB2"))

    # 3. nnU-Net v2 (2D 5-fold) if already exported
    nn_path = CKPT_V3 / "nnunet_drive_maps.joblib"
    if nn_path.exists() and "nnUNet_v2" not in done_bbs:
        nn_d = joblib.load(nn_path)
        sc_n, lam_n, cal_n = fit_scorer_and_crc(tr, nn_d["oof_maps"], nn_d["oof_thr"], alpha=0.15)
        print(f"DRIVE nnU-Net v2 CRC: {cal_n}", flush=True)
        frames.append(evaluate_suite(te, nn_d["test_maps"], nn_d["test_thr"], sc_n, lam_n, "DRIVE", "nnUNet_v2"))

    # 4. FR-UNet (official pretrained checkpoint + T=8 MC-Dropout)
    if "FR_UNet" not in done_bbs:
        fr_cache = CKPT_V3 / "maps_drive_frunet_test20.joblib"
        if fr_cache.exists():
            fr_d = joblib.load(fr_cache)
            te_fr, te_thr_fr = fr_d["maps"], fr_d["thr"]
        else:
            te_fr = predict_frunet_mc(te, EXT_WEIGHTS / "DRIVE" / "checkpoint-epoch40.pth", n_mc=8, device=dev())
            te_thr_fr = {r.name: 0.50 for r in te}
            joblib.dump({"maps": te_fr, "thr": te_thr_fr}, fr_cache)
        frames.append(evaluate_suite(te, te_fr, te_thr_fr, sc_u, lam_u, "DRIVE", "FR_UNet"))

    df = pd.concat(frames, ignore_index=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved -> {out_csv}", flush=True)
    return sc_u, lam_u


def run_fives():
    print("\n=== STAGE 2: FIVES (520 TRAIN / 80 CAL / 200 TEST + DISEASE AUC) ===", flush=True)
    tr_all = load_dataset("FIVES", DATA_ROOT / "FIVES", "train", scale=0.5)
    te_all = load_dataset("FIVES", DATA_ROOT / "FIVES", "test", scale=0.5)

    # Stratified split of FIVES train into 80 calibration (20 per disease A/D/G/N) and 520 training
    by_dis = {}
    for r in tr_all:
        by_dis.setdefault(r.meta.get("disease", "?"), []).append(r)
    cal_recs, train_recs = [], []
    for k in sorted(by_dis):
        grp = sorted(by_dis[k], key=lambda x: x.name)
        cal_recs += grp[:20]
        train_recs += grp[20:]
    print(f"FIVES split: train={len(train_recs)}, cal={len(cal_recs)}, test={len(te_all)}", flush=True)

    cfg_fu = TR.TrainConfig(model="dropout_unet", base_channels=16, dropout_rate=0.2, lr=1e-3,
                            max_epochs=15, patience=4, batch_size=4, patch_size=512, train_scale=1.0, n_inner_val=20)
    ckpts_fu = _load_or_train_backbone(train_recs, cfg_fu, [0, 1, 2], CKPT_V3 / "fives_unet")
    cal_maps, cal_thr = _load_or_predict_ensemble(cal_recs, ckpts_fu, CKPT_V3 / "maps_fives_cal80.joblib")
    te_maps, te_thr = _load_or_predict_ensemble(te_all, ckpts_fu, CKPT_V3 / "maps_fives_test200.joblib")

    sc_f, lam_f05, cal_f05 = fit_scorer_and_crc(cal_recs, cal_maps, cal_thr, alpha=0.05)
    _, lam_f, cal_f = fit_scorer_and_crc(cal_recs, cal_maps, cal_thr, alpha=0.15)
    print(f"FIVES Large-Sample CRC (n={len(cal_recs)}): alpha=0.05 -> {cal_f05} | alpha=0.15 -> {cal_f}", flush=True)

    # Balanced 40-image subset for expensive BettiMatching on 1024x1024 (10 per disease)
    te_by_dis = {}
    for r in te_all:
        te_by_dis.setdefault(r.meta.get("disease", "?"), []).append(r)
    bm_set = {r.name for k in sorted(te_by_dis) for r in sorted(te_by_dis[k], key=lambda x: x.name)[:10]}

    df_fives = evaluate_suite(te_all, te_maps, te_thr, sc_f, lam_f, "FIVES", "DropoutUNet",
                              with_paths=False, bm_names=bm_set)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    df_fives.to_csv(OUT_ROOT / "fives_test200_methods.csv", index=False)

    # Downstream Disease Separability AUC (AMD/DR/Glaucoma vs Normal) using vascular biomarkers
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    meta_map = {r.name: r.meta["disease"] for r in te_all}
    bio_cols = ["bio_fractal_dimension", "bio_length_density", "bio_branch_points",
                "bio_tortuosity", "bio_vessel_density", "betti0_pred"]
    auc_rows = []
    for method in ["base", "closing_r2", "naive_d12", "vnr_dulau2023", "carneiro_esteves2024", "dmt_persistence", "learned"]:
        sub = df_fives[df_fives["method"] == method].copy()
        sub["disease"] = sub["image"].map(meta_map)
        for pat in ["A", "D", "G"]:
            pair = sub[sub["disease"].isin([pat, "N"])].dropna(subset=bio_cols)
            X = pair[bio_cols].to_numpy(float)
            y = (pair["disease"] == pat).astype(int).to_numpy()
            if len(np.unique(y)) < 2:
                continue
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            probs_oof = np.zeros(len(y))
            for tr_i, va_i in skf.split(X, y):
                scaler = StandardScaler().fit(X[tr_i])
                clf = LogisticRegression(max_iter=500, random_state=42).fit(scaler.transform(X[tr_i]), y[tr_i])
                probs_oof[va_i] = clf.predict_proba(scaler.transform(X[va_i]))[:, 1]
            auc_rows.append({"dataset": "FIVES", "contrast": f"{pat}_vs_N", "method": method,
                             "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                             "biomarker_auc": float(roc_auc_score(y, probs_oof))})
    pd.DataFrame(auc_rows).to_csv(OUT_ROOT / "fives_disease_separability_auc.csv", index=False)
    print(pd.DataFrame(auc_rows).pivot(index="method", columns="contrast", values="biomarker_auc").round(4), flush=True)
    return sc_f, lam_f, cal_recs, cal_maps, cal_thr


def run_chase_stare_hrf(sc_drive, lam_drive, fives_cal=None):
    frames = []
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    # --- CHASE_DB1 ---
    chase_csv = OUT_ROOT / "chase_methods.csv"
    if chase_csv.exists():
        print("\n=== STAGE 3: CHASE_DB1 (loaded cached chase_methods.csv) ===", flush=True)
        frames.append(pd.read_csv(chase_csv))
    else:
        print("\n=== STAGE 3: CHASE_DB1 (IN-DOMAIN + FR-UNET + FIXED CROSS-DOMAIN) ===", flush=True)
        ch_tr = load_dataset("CHASE_DB1", DATA_ROOT / "CHASE_DB1", "train")
        ch_te = load_dataset("CHASE_DB1", DATA_ROOT / "CHASE_DB1", "test")
        ch_frames = []

        # 1. In-domain CHASE DropoutUNet
        ch_ckpts = [CKPT_V2 / "chase" / f"backbone_seed{s}.pth" for s in (0, 1, 2)]
        ch_te_maps, ch_te_thr = _load_or_predict_ensemble(ch_te, ch_ckpts, CKPT_V2 / "maps_chase_test.joblib")
        cfg_ch = TR.TrainConfig(model="dropout_unet", base_channels=16, dropout_rate=0.2, max_epochs=25, patience=5, n_inner_val=4)
        ch_oof, ch_oof_thr = _load_or_oof(ch_tr, cfg_ch, 4, CKPT_V3 / "maps_chase_oof20.joblib", "mc_dropout", 10)
        sc_ch, lam_ch, cal_ch = fit_scorer_and_crc(ch_tr, ch_oof, ch_oof_thr, alpha=0.15)
        print(f"CHASE in-domain CRC (n=20, alpha=0.15): {cal_ch}", flush=True)
        ch_frames.append(evaluate_suite(ch_te, ch_te_maps, ch_te_thr, sc_ch, lam_ch, "CHASE_DB1", "DropoutUNet_InDomain"))

        # 2. Official FR-UNet CHASEDB1
        fr_ch_cache = CKPT_V3 / "maps_chase_frunet_test8.joblib"
        if fr_ch_cache.exists():
            d = joblib.load(fr_ch_cache)
            fr_ch_maps, fr_ch_thr = d["maps"], d["thr"]
        else:
            fr_ch_maps = predict_frunet_mc(ch_te, EXT_WEIGHTS / "CHASEDB1" / "checkpoint-epoch40.pth", n_mc=8, device=dev())
            fr_ch_thr = {r.name: 0.50 for r in ch_te}
            joblib.dump({"maps": fr_ch_maps, "thr": fr_ch_thr}, fr_ch_cache)
        ch_frames.append(evaluate_suite(ch_te, fr_ch_maps, fr_ch_thr, sc_ch, lam_ch, "CHASE_DB1", "FR_UNet"))

        # 3. Cross-domain DRIVE -> CHASE_DB1 calibrated on 20 CHASE train (fixing degenerate n=5 lambda=0.998)
        dr_ckpts = [CKPT_V3 / "drive_unet" / f"backbone_seed{s}.pth" for s in (0, 1, 2)]
        ch_cd_cal_maps, ch_cd_cal_thr = _load_or_predict_ensemble(ch_tr, dr_ckpts, CKPT_V3 / "maps_chase_train20_from_drive.joblib")
        ch_cd_te_maps, ch_cd_te_thr = _load_or_predict_ensemble(ch_te, dr_ckpts, CKPT_V3 / "maps_chase_test8_from_drive.joblib")
        cal_imgs = []
        for r in ch_tr:
            ic = S.build_image_candidates(r.name, r.rgb, r.valid, ch_cd_cal_maps[r.name], ch_cd_cal_thr[r.name], CC_CFG, r.truth)
            t = ic.table
            cal_imgs.append(C.CalImage(sc_drive.score(t), (t["label"] != "true").to_numpy(), t[["comp_a", "comp_b"]].to_numpy())
                            if len(t) else C.CalImage(np.zeros(0), np.zeros(0, bool), np.zeros((0, 2), int)))
        lam_cd20 = C.crc_threshold(cal_imgs, alpha=0.15, loss="fp_per_candidate", B=5.0)
        print(f"CHASE Cross-Domain Fixed CRC (n=20 CHASE train, alpha=0.15): lambda={lam_cd20:.4f}, realised={C.realised(cal_imgs, lam_cd20)}", flush=True)
        ch_frames.append(evaluate_suite(ch_te, ch_cd_te_maps, ch_cd_te_thr, sc_drive, lam_cd20, "CHASE_DB1", "DRIVE_CrossDomain_FixedCRC"))
        df_ch = pd.concat(ch_frames, ignore_index=True)
        df_ch.to_csv(chase_csv, index=False)
        frames.append(df_ch)

    # --- STARE ---
    stare_csv = OUT_ROOT / "stare_methods.csv"
    if stare_csv.exists():
        print("\n=== STAGE 4: STARE (loaded cached stare_methods.csv) ===", flush=True)
        frames.append(pd.read_csv(stare_csv))
    else:
        print("\n=== STAGE 4: STARE 20 IMAGES (4-FOLD OOF CV) ===", flush=True)
        st_all = load_dataset("STARE", DATA_ROOT / "STARE", "all")
        cfg_st = TR.TrainConfig(model="dropout_unet", base_channels=16, dropout_rate=0.2, max_epochs=25, patience=6, n_inner_val=4)
        st_maps, st_thr = _load_or_oof(st_all, cfg_st, 4, CKPT_V3 / "maps_stare_unet_oof20.joblib", "mc_dropout", 12)
        st_frames = []
        for fold, (tr_f, te_f) in enumerate(kfold_split(st_all, 4, seed=0)):
            sc_f, lam_f, _ = fit_scorer_and_crc(tr_f, st_maps, st_thr, alpha=0.15)
            st_frames.append(evaluate_suite(te_f, st_maps, st_thr, sc_f, lam_f, "STARE", "DropoutUNet_4FoldCV"))

        cfg_stm = TR.TrainConfig(model="mit_b2_unet", dropout_rate=0.2, lr=3e-4, max_epochs=20, patience=5, batch_size=2, n_inner_val=3)
        stm_maps, stm_thr = _load_or_oof(st_all, cfg_stm, 4, CKPT_V3 / "maps_stare_mitb2_oof20.joblib", "mc_dropout", 8)
        for fold, (tr_f, te_f) in enumerate(kfold_split(st_all, 4, seed=0)):
            sc_fm, lam_fm, _ = fit_scorer_and_crc(tr_f, stm_maps, stm_thr, alpha=0.15)
            st_frames.append(evaluate_suite(te_f, stm_maps, stm_thr, sc_fm, lam_fm, "STARE", "TransformerUNet_MiTB2"))
        df_st = pd.concat(st_frames, ignore_index=True)
        df_st.to_csv(stare_csv, index=False)
        frames.append(df_st)

    # --- HRF ---
    print("\n=== STAGE 5: HRF (15 TRAIN / 30 TEST AT NATIVE 2336x3504) ===", flush=True)
    hrf_tr = load_dataset("HRF", DATA_ROOT / "HRF", "train")
    hrf_te = load_dataset("HRF", DATA_ROOT / "HRF", "test")
    cfg_hrf = TR.TrainConfig(model="dropout_unet", base_channels=16, dropout_rate=0.2, max_epochs=25, patience=6,
                             batch_size=2, patch_size=512, train_scale=0.5, n_inner_val=3)
    hrf_ckpts = _load_or_train_backbone(hrf_tr, cfg_hrf, [0, 1, 2], CKPT_V3 / "hrf_unet")
    hrf_te_maps, hrf_te_thr = _load_or_predict_ensemble(hrf_te, hrf_ckpts, CKPT_V3 / "maps_hrf_test30.joblib", infer_scale=0.5)
    sc_hrf, lam_hrf = (sc_drive, lam_drive) if fives_cal is None else fives_cal
    hrf_by = {}
    for r in hrf_te:
        hrf_by.setdefault(r.meta["category"], []).append(r)
    hrf_bm = {r.name for c in sorted(hrf_by) for r in hrf_by[c][:5]}
    df_hrf = evaluate_suite(hrf_te, hrf_te_maps, hrf_te_thr, sc_hrf, lam_hrf, "HRF", "DropoutUNet",
                            with_paths=False, bm_names=hrf_bm)
    df_hrf.to_csv(OUT_ROOT / "hrf_methods.csv", index=False)
    frames.append(df_hrf)

    df_other = pd.concat(frames, ignore_index=True)
    df_other.to_csv(OUT_ROOT / "chase_stare_hrf_methods.csv", index=False)
    print(f"Saved -> {OUT_ROOT / 'chase_stare_hrf_methods.csv'}", flush=True)


def run_analysis():
    print("\n=== STAGE 6: CROSS-DATASET STATISTICS ===", flush=True)
    dfs = []
    for fn in ("drive_official20_multibackbone.csv", "chase_stare_hrf_methods.csv", "fives_test200_methods.csv"):
        p = OUT_ROOT / fn
        if p.exists():
            dfs.append(pd.read_csv(p))
    all_df = pd.concat(dfs, ignore_index=True)
    all_df.to_csv(OUT_ROOT / "all_v3_per_image_methods.csv", index=False)

    # Primary balanced cross-dataset slice: DropoutUNet across all 5 datasets (n = 20 + 8 + 20 + 30 + 200 = 278 images)
    prim = all_df[all_df["backbone"].isin(["DropoutUNet", "DropoutUNet_InDomain", "DropoutUNet_4FoldCV"])].copy()
    prim["uid"] = prim["dataset"] + "/" + prim["image"]
    metrics = [m for m in ["dice", "cldice", "betti0_error", "betti1_error", "betti_matching_error_0",
                           "betti_matching_error_1", "cal", "path_correct"] if m in prim and prim[m].notna().any()]
    methods = [m for m in prim["method"].unique() if m != "base"]
    paired_tabs = []
    for ds, d in prim.groupby("dataset"):
        ds_metrics = [m for m in metrics if d[m].notna().any()]
        t = ST.comparison_table(d.drop(columns=["image"]).rename(columns={"uid": "image"}), "base", methods, ds_metrics)
        t.insert(0, "dataset", ds)
        paired_tabs.append(t)
    pd.concat(paired_tabs, ignore_index=True).to_csv(OUT_ROOT / "v3_paired_tests.csv", index=False)

    mm_rows = [ST.mixed_model(prim.dropna(subset=[m]).drop(columns=["image"]).rename(columns={"uid": "image"}), m, "base", "learned")
               for m in metrics if prim[m].notna().any()]
    pd.DataFrame(mm_rows).to_csv(OUT_ROOT / "v3_mixed_model.csv", index=False)

    summ = all_df.groupby(["dataset", "backbone", "method"])[metrics].agg(["mean", "std"]).round(4)
    summ.to_csv(OUT_ROOT / "v3_summary_table.csv")
    print(pd.DataFrame(mm_rows).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["drive", "fives", "others", "analyze", "all"])
    args = ap.parse_args()
    t0 = time.time()
    sc_u = lam_u = None
    fives_cal = None

    if args.stage in ("drive", "all"):
        sc_u, lam_u = run_drive_multibackbone()
    if args.stage in ("fives", "all"):
        sc_f, lam_f, *_ = run_fives()
        fives_cal = (sc_f, lam_f)
    if args.stage in ("others", "all"):
        if sc_u is None:
            tr = load_dataset("DRIVE", DATA_ROOT / "DRIVE", "train")
            oof_d = joblib.load(CKPT_V3 / "maps_drive_unet_oof20.joblib")
            sc_u, lam_u, _ = fit_scorer_and_crc(tr, oof_d["maps"], oof_d["thr"], alpha=0.05)
        if fives_cal is None and (CKPT_V3 / "maps_fives_cal80.joblib").exists():
            tr_all = load_dataset("FIVES", DATA_ROOT / "FIVES", "train", scale=0.5)
            by_dis = {}
            for r in tr_all:
                by_dis.setdefault(r.meta.get("disease", "?"), []).append(r)
            cal_recs = [r for k in sorted(by_dis) for r in sorted(by_dis[k], key=lambda x: x.name)[:20]]
            d_cal = joblib.load(CKPT_V3 / "maps_fives_cal80.joblib")
            sc_f, lam_f, _ = fit_scorer_and_crc(cal_recs, d_cal["maps"], d_cal["thr"], alpha=0.05)
            fives_cal = (sc_f, lam_f)
        run_chase_stare_hrf(sc_u, lam_u, fives_cal=fives_cal)
    if args.stage in ("analyze", "all"):
        run_analysis()
    print(f"\nCompleted stage={args.stage} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
