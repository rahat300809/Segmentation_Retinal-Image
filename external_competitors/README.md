# External competitor code (clone locally)

These third-party repos are **not** vendored in git (nested remotes + large `.pth` weights).
Clone them under `external_competitors/` before running V3/V4 competitor benchmarks:

```bash
cd external_competitors
git clone https://github.com/Franblueee/FR-UNet.git
git clone https://github.com/lucas-cordeiro/Betti-Matching-3D.git
# ICCV2023 VNR (Dulau et al.) — place official gapFilling sources in ICCV2023/
# Carneiro-Esteves 2024 plug-and-play reconnector — place under plug-and-play-reco-regularization/
# Structural uncertainty baseline — place under struct-uncertainty/
```

Download official FR-UNet `checkpoint-epoch40.pth` weights into each dataset folder under `FR-UNet/pretrained_weights/`.

The `vesselrepair` package expects these paths relative to the repo root.
