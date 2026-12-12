"""Hierarchical Vision Transformer U-Net (SegFormer MiT-B2 + UNet decoder with MC Dropout)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerUNet(nn.Module):
    """MiT-B2 hierarchical Transformer encoder with U-Net decoder and MC Dropout.

    Applies ImageNet normalization, pads input to a multiple of 32, injects
    spatial Dropout2d on the decoder output before the final 1x1 logit head so
    MC-Dropout uncertainty matches ``DropoutUNet``, and crops back to ``(H, W)``.
    """

    def __init__(self, encoder_name: str = "mit_b2", encoder_weights: str | None = "imagenet",
                 dropout_rate: float = 0.2):
        super().__init__()
        import segmentation_models_pytorch as smp

        self.backbone = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,
        )
        self.drop = nn.Dropout2d(p=dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def _forward_single(self, x_norm: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x_norm.shape
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        if pad_h or pad_w:
            x_norm = F.pad(x_norm, (0, pad_w, 0, pad_h), mode="reflect")
        feats = self.backbone.encoder(x_norm)
        dec = self.backbone.decoder(feats)
        dec = self.drop(dec)
        logits = self.backbone.segmentation_head(dec)
        return logits[:, :, :h, :w]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        x_norm = (x - self.mean) / self.std
        if (h * w) <= (1024 * 1024) or self.training:
            # Guard large val images too when spatial area exceeds ~1.1M px
            if (h * w) <= (1200 * 1200):
                return self._forward_single(x_norm)
        # Overlap-tiled inference for large scans (HRF 2336x3504, FIVES 2048x2048) to stay within 8GB VRAM
        tile, stride = 768, 512
        out = torch.zeros((x.shape[0], 1, h, w), dtype=torch.float32, device=x.device)
        cnt = torch.zeros_like(out)
        ys = list(range(0, max(h - tile, 0) + 1, stride))
        if ys[-1] + tile < h:
            ys.append(max(h - tile, 0))
        xs = list(range(0, max(w - tile, 0) + 1, stride))
        if xs[-1] + tile < w:
            xs.append(max(w - tile, 0))
        for y0 in ys:
            for x0 in xs:
                y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                out[:, :, y0:y1, x0:x1] += self._forward_single(x_norm[:, :, y0:y1, x0:x1]).float()
                cnt[:, :, y0:y1, x0:x1] += 1.0
        return out / cnt.clamp_min(1.0)
