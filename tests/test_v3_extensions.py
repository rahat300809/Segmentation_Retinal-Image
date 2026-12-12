"""V3 extension tests: Betti-Matching-3D, TransformerUNet, external competitors, and fast FOV."""
import numpy as np
import torch

from vesselrepair.competitors import carneiro_esteves_2024, dmt_persistence_reconnect, vnr_dulau2023
from vesselrepair.data.datasets import make_fov_mask
from vesselrepair.metrics import betti_matching_error
from vesselrepair.models.transformer_unet import TransformerUNet


def _broken_vessel_case():
    prob = np.zeros((96, 96), dtype=np.float32)
    prob[48, 12:44] = 0.9
    prob[48, 50:84] = 0.9
    prob[48, 44:50] = 0.42
    truth = np.zeros((96, 96), dtype=bool)
    truth[48, 12:84] = True
    valid = np.ones((96, 96), dtype=bool)
    return prob, prob >= 0.5, truth, valid


def test_betti_matching_error_available():
    _, pred, truth, valid = _broken_vessel_case()
    out = betti_matching_error(pred, truth, valid)
    assert out["betti_matching_error_0"] >= 1.0
    assert out["betti_matching_error_1"] == 0.0


def test_transformer_unet_arbitrary_size():
    m = TransformerUNet(encoder_weights=None, dropout_rate=0.1)
    x = torch.rand(1, 3, 75, 91)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (1, 1, 75, 91)


def test_competitors_run_within_fov():
    prob, pred, _, valid = _broken_vessel_case()
    valid[:5, :] = False
    for out in (
        vnr_dulau2023(pred, valid),
        carneiro_esteves_2024(pred, valid, iterations=2, device="cpu"),
        dmt_persistence_reconnect(prob, pred, valid, threshold=0.5, th_persistence=0.12),
    ):
        assert out.shape == pred.shape
        assert not out[:5, :].any()


def test_fast_fov_mask_circle():
    rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:128, :128]
    inside = (yy - 64) ** 2 + (xx - 64) ** 2 <= 45 ** 2
    rgb[inside] = [180, 90, 60]
    m = make_fov_mask(rgb)
    assert m.dtype == bool and 0.3 < m.mean() < 0.5
