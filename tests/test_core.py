"""Unit tests on synthetic data (run: python -m pytest -q tests)."""
import numpy as np
import pytest
import torch

from vesselrepair import topology as T
from vesselrepair.biomarkers import bland_altman, fractal_dimension, icc_2_1, tortuosity
from vesselrepair.candidates import SegContext, generate_candidates
from vesselrepair.conformal import CalImage, crc_threshold, hb_pvalue, ltt_threshold, realised
from vesselrepair.joining_eval import GTContext, label_all, reference_gaps
from vesselrepair.losses import soft_cldice_loss, total_loss
from vesselrepair.metrics import all_metrics, cal_metric, cldice, pixel_metrics
from vesselrepair.models import DropoutUNet, UNet, count_parameters
from vesselrepair.repair import accept, render
from vesselrepair.rules import rules_5g, rules_5g_score
from vesselrepair.scorer import CandidateConfig, GapScorer, build_image_candidates, training_table
from vesselrepair.stats import comparison_table, hodges_lehmann, holm, paired_test
from vesselrepair.synthetic import make_dataset, make_record


def _line_mask(h=64, w=64, y=32, x0=5, x1=58, gap=None):
    m = np.zeros((h, w), bool)
    m[y - 1:y + 2, x0:x1] = True
    if gap:
        m[:, gap[0]:gap[1]] = False
    return m


# ---------------------------------------------------------------- topology
def test_betti_numbers():
    m = np.zeros((20, 20), bool); m[2:8, 2:8] = True; m[4:6, 4:6] = False  # one ring
    m[12:15, 12:15] = True  # one blob
    assert T.betti0(m) == 2 and T.betti1(m) == 1


def test_endpoints_of_broken_line():
    sk = T.skeleton(_line_mask(gap=(28, 34)))
    assert T.endpoints(sk).sum() == 4


# ------------------------------------------------------------------ metrics
def test_metrics_perfect_prediction():
    rec, maps = make_record(1)
    m = all_metrics(rec.truth, rec.truth, rec.valid, rec.truth.astype(float), with_paths=True)
    assert m["dice"] == pytest.approx(1.0) and m["cldice"] == pytest.approx(1.0)
    assert m["betti0_error"] == 0 and m["betti1_error"] == 0
    assert m["cal"] == pytest.approx(1.0) and m["auc_roc"] == pytest.approx(1.0)
    assert m["path_correct"] == pytest.approx(1.0)


def test_gap_lowers_cldice_and_cal_connectivity():
    gt = _line_mask(); pred = _line_mask(gap=(28, 34)); v = np.ones_like(gt)
    assert cldice(pred, gt, v) < 1.0
    assert cal_metric(pred, gt, v)["cal_c"] < 1.0


# -------------------------------------------------------------------- models
def test_unet_matches_report_size_and_notebook_keys():
    u = UNet(16)
    assert 1.9e6 < count_parameters(u) < 2.0e6  # report: about 1.94 M
    d = DropoutUNet(16)
    d.load_state_dict(u.state_dict(), strict=True)  # notebook transfers UNet -> DropoutUNet weights
    x = torch.rand(1, 3, 72, 88)
    assert u(x).shape == (1, 1, 72, 88)


def test_losses_finite():
    lg = torch.randn(2, 1, 32, 32); y = (torch.rand(2, 1, 32, 32) > 0.8).float(); v = torch.ones_like(y)
    assert torch.isfinite(total_loss(lg, y, v, cldice_weight=0.1))
    assert 0 <= soft_cldice_loss(lg, y, v).item() <= 1


# --------------------------------------------------------- candidates/labels
def test_broken_line_gives_true_candidate_and_reference_gap():
    gt = _line_mask(); v = np.ones_like(gt)
    prob = np.where(gt, 0.9, 0.02); prob[:, 28:34] *= 0.4
    ctx = SegContext(prob >= 0.5, v, prob, 0.5)
    cands = generate_candidates(ctx, path="geodesic")
    assert len(cands) == 1 and cands[0].distance >= 6
    g = GTContext(gt, v)
    assign, labels = label_all(ctx, g, cands)
    assert labels[cands[0].cid] == "true"
    assert reference_gaps(ctx, g, assign) == {(1, 2)}
    out = render(ctx, accept(cands, np.array([1.0]), 0.5))
    assert T.betti0(out) == 1


def test_parallel_vessels_bridge_is_false():
    gt = np.zeros((64, 64), bool)
    gt[20:22, 5:30] = True; gt[28:30, 34:60] = True  # two separate GT vessels
    v = np.ones_like(gt); prob = np.where(gt, 0.9, 0.05)
    ctx = SegContext(prob >= 0.5, v, prob, 0.5)
    cands = generate_candidates(ctx, max_dist=15, path="straight")
    _, labels = label_all(ctx, GTContext(gt, v), cands)
    assert cands and all(l == "false" for l in labels.values())


def test_rules_5g_score_matches_rule():
    rec, maps = make_record(3)
    ic = build_image_candidates(rec.name, rec.rgb, rec.valid, maps, 0.5, CandidateConfig(path="straight"), rec.truth)
    t = ic.table
    assert len(t) > 0
    np.testing.assert_array_equal(rules_5g(t, 0.5), rules_5g_score(t, 0.5) >= 0)


# ------------------------------------------------------------------ conformal
def test_crc_controls_risk_on_exchangeable_images():
    rng = np.random.default_rng(0)
    def img():
        k = rng.integers(5, 30)
        y = rng.random(k) < 0.7  # 70% of candidates are real gaps
        s = np.clip(np.where(y, rng.normal(0.7, 0.15, k), rng.normal(0.35, 0.15, k)), 0, 1)
        return CalImage(s, ~y)
    cal = [img() for _ in range(200)]; test = [img() for _ in range(2000)]
    for alpha in (0.05, 0.1):
        lam = crc_threshold(cal, alpha)
        assert realised(test, lam)["fp_per_candidate"] <= alpha + 0.01
    lam = ltt_threshold(cal, 0.1, 0.1)
    assert realised(test, lam)["false_merge_proportion"] <= 0.1 + 0.01


def test_hb_pvalue_monotone():
    assert hb_pvalue(0.02, 0.1, 100) < hb_pvalue(0.08, 0.1, 100) < 1.0


# ---------------------------------------------------------------------- scorer
def test_scorer_learns_on_synthetic_data():
    recs, maps = make_dataset(8, seed=10)
    thr = {r.name: 0.5 for r in recs}
    df = training_table(recs[:6], maps, thr, CandidateConfig(), synthetic_copies=1)
    sc = GapScorer("logreg").fit(df)
    from sklearn.metrics import roc_auc_score
    test = training_table(recs[6:], maps, thr, CandidateConfig(), synthetic_copies=1)
    test = test[test["label"] != "unverifiable"]
    assert roc_auc_score(test["y"], sc.score(test)) > 0.7


# ------------------------------------------------------------------- stats
def test_holm_and_hl():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert hodges_lehmann(np.array([1.0, 2.0, 3.0])) == pytest.approx(2.0)


def test_paired_test_two_sided_and_min_p():
    a = np.linspace(0.7, 0.8, 14); b = a + 0.0002 * np.arange(1, 15)  # distinct, untied differences
    r = paired_test(a, b, n_boot=500)
    assert r["n_improved"] == 14 and r["p_two_sided"] == pytest.approx(r["min_attainable_p"], rel=1e-6)
    assert r["hl_ci_low"] <= r["hl_diff"] <= r["hl_ci_high"]


def test_comparison_table_shape():
    import pandas as pd
    rows = [{"image": i, "method": m, "dice": 0.7 + 0.01 * i + (0.002 if m == "x" else 0)} for i in range(10) for m in ("base", "x", "y")]
    t = comparison_table(pd.DataFrame(rows), "base", ["x", "y"], ["dice"], n_boot=200)
    assert list(t["method"]) == ["x", "y"] and (t["p_holm"] >= t["p_two_sided"]).all()


# --------------------------------------------------------------- biomarkers
def test_biomarkers_basic():
    sk = np.zeros((100, 100), bool); sk[50, 10:90] = True
    assert tortuosity(sk) == pytest.approx(1.0, abs=0.05)
    full = np.ones((256, 256), bool)
    assert fractal_dimension(full) == pytest.approx(2.0, abs=0.05)
    x = np.arange(10.0)
    assert icc_2_1(x, x) == pytest.approx(1.0)
    assert bland_altman(x + 1, x)["bias"] == pytest.approx(1.0)
