"""U-Net and Dropout U-Net.

Layer names match the notebook (Segmantation.ipynb cells 107, 210-211), so the
existing checkpoints (``cldice_weight_0.1_fold1.pth``,
``dropout_cldice_best.pth``) load with ``strict=True``.

Stronger backbones (nnU-Net, FR-UNet, transformer U-Nets) are run in their own
code bases. Export their probability maps as ``.npy`` / ``.npz`` and pass them
to ``scripts/run_benchmark.py --external-probs``; the repair module is
backbone-agnostic (review item M2).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DropoutDoubleConv(DoubleConv):
    def __init__(self, in_channels: int, out_channels: int, dropout_rate: float = 0.2):
        super().__init__(in_channels, out_channels)
        self.dropout = nn.Dropout2d(p=dropout_rate)

    def forward(self, x):
        return self.dropout(self.block(x))


class _UNetBase(nn.Module):
    def _make(self, block, c):
        self.enc1 = block(3, c)
        self.enc2 = block(c, c * 2)
        self.enc3 = block(c * 2, c * 4)
        self.enc4 = block(c * 4, c * 8)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.bottleneck = block(c * 8, c * 16)
        self.up4 = nn.ConvTranspose2d(c * 16, c * 8, 2, stride=2)
        self.dec4 = block(c * 16, c * 8)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec3 = block(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec2 = block(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec1 = block(c * 2, c)
        self.out_conv = nn.Conv2d(c, 1, kernel_size=1)

    @staticmethod
    def _align(x, ref):
        if x.shape[2:] != ref.shape[2:]:
            x = F.interpolate(x, size=ref.shape[2:], mode="bilinear", align_corners=False)
        return x

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self._align(self.up4(b), e4), e4], dim=1))
        d3 = self.dec3(torch.cat([self._align(self.up3(d4), e3), e3], dim=1))
        d2 = self.dec2(torch.cat([self._align(self.up2(d3), e2), e2], dim=1))
        d1 = self.dec1(torch.cat([self._align(self.up1(d2), e1), e1], dim=1))
        return self.out_conv(d1)


class UNet(_UNetBase):
    """The 16-channel U-Net of the report (about 1.94 M parameters)."""

    def __init__(self, base_channels: int = 16):
        super().__init__()
        self._make(DoubleConv, base_channels)


class DropoutUNet(_UNetBase):
    """U-Net with spatial dropout after every block, for MC-dropout uncertainty."""

    def __init__(self, base_channels: int = 16, dropout_rate: float = 0.2):
        super().__init__()
        self._make(lambda i, o: DropoutDoubleConv(i, o, dropout_rate), base_channels)


def build_model(name: str = "unet", base_channels: int = 16, dropout_rate: float = 0.2) -> nn.Module:
    name = name.lower()
    if name == "unet":
        return UNet(base_channels)
    if name in ("dropout_unet", "dropoutunet"):
        return DropoutUNet(base_channels, dropout_rate)
    if name in ("mit_b2_unet", "transformer_unet"):
        from .transformer_unet import TransformerUNet

        return TransformerUNet(encoder_name="mit_b2", encoder_weights="imagenet", dropout_rate=dropout_rate)
    raise ValueError(
        f"Unknown model '{name}'. For nnU-Net / FR-UNet / transformer backbones, export "
        "probability maps and use --external-probs."
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
