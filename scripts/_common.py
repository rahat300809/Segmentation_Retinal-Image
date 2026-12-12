"""Shared helpers for the command-line scripts."""
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vesselrepair.data import load_dataset  # noqa: E402
from vesselrepair.data.datasets import Record  # noqa: E402


def load_config(path):
    return yaml.safe_load(Path(path).read_text()) if path else {}


def load_records(dataset: str, root: str, split: str, **kw) -> List[Record]:
    recs = load_dataset(dataset, root, split, **kw)
    print(f"{dataset} [{split}]: {len(recs)} images, e.g. {recs[0].name} {recs[0].shape}")
    return recs


def save_maps(out_dir: Path, name: str, maps: Dict[str, np.ndarray]):
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{Path(name).stem}.npz", **{k: v.astype(np.float16) for k, v in maps.items()})


def load_maps(maps_dir: Path, name: str) -> Dict[str, np.ndarray]:
    z = np.load(Path(maps_dir) / f"{Path(name).stem}.npz")
    return {k: z[k].astype(np.float32) for k in z.files}


def load_thresholds(maps_dir: Path) -> Dict[str, float]:
    return json.loads((Path(maps_dir) / "thresholds.json").read_text())


def device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
