"""Loading Polyvore-U outfits and pre-extracted ResNet-34 item features.

Tuple file format (from lzcn/outfit-datasets), one outfit per line:

    uid, size, top_id, bottom_id, shoe_id, 0, 1, 2

Item ids index into the per-category lists in ``items.json`` (top, bottom, shoe).
Every Polyvore-U-630 outfit has exactly three items, so we keep the compact form
``(uid, top, bottom, shoe)`` everywhere in this project.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPLIT_DIR = DATA_DIR / "polyvore-u" / "original" / "tuples_630"
LMDB_DIR = DATA_DIR / "polyvore-u" / "features" / "resnet34"
IMAGE_LMDB_DIR = DATA_DIR / "polyvore-u" / "features" / "images"
PROC_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
FIG_DIR = RESULTS_DIR / "figures"

CATS = ("top", "bottom", "shoe")
FEAT_DIM = 512
NUM_USERS = 630


def load_tuples(name: str) -> np.ndarray:
    """Return an int64 array of shape [n, 4]: (uid, top, bottom, shoe)."""
    a = pd.read_csv(SPLIT_DIR / name, header=None).to_numpy(np.int64)
    if not (a[:, 1] == 3).all() or not (a[:, 5:] == [0, 1, 2]).all():
        raise ValueError(f"{name}: expected 3-item (top, bottom, shoe) outfits")
    return a[:, [0, 2, 3, 4]]


@dataclass
class Split:
    pos: np.ndarray  # [n_pos, 4] outfits the user created
    neg: np.ndarray  # [n_neg, 4] random item mixes assigned to the same users


def load_splits() -> dict:
    return {s: Split(load_tuples(f"{s}_pos"), load_tuples(f"{s}_neg")) for s in ("train", "valid", "test")}


def load_fitb() -> np.ndarray:
    """Fill-in-the-blank questions: [n_questions, 4 candidates, 4]; candidate 0 is correct."""
    return load_tuples("test_fitb").reshape(-1, 4, 4)


def load_features() -> list:
    """Per-category float32 ResNet-34 features, [n_items_c, 512] (see outfitrec.prepare)."""
    paths = [PROC_DIR / f"resnet34_{c}.npy" for c in CATS]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{missing[0]} not found; run `python -m outfitrec.prepare` first")
    return [np.load(p) for p in paths]


def train_item_stats(feats: list, train_pos: np.ndarray):
    """Per-category feature mean/std over items that appear in training outfits.

    Only training items are used so no statistics leak from validation/test.
    Returns two float32 arrays of shape [3, 512].
    """
    means, stds = [], []
    for c, f in enumerate(feats):
        x = f[np.unique(train_pos[:, 1 + c])]
        means.append(x.mean(0))
        stds.append(x.std(0) + 1e-6)
    return np.stack(means).astype(np.float32), np.stack(stds).astype(np.float32)


class FeatureBank:
    """All item features on one device, gathered by (top, bottom, shoe) ids."""

    def __init__(self, feats: list, device):
        self.device = torch.device(device)
        self.feats = [torch.from_numpy(f).to(self.device) for f in feats]

    def gather(self, outfits) -> torch.Tensor:
        """outfits: [B, 3] item ids (tensor or array) -> [B, 3, 512] features."""
        if not torch.is_tensor(outfits):
            outfits = torch.as_tensor(outfits)
        outfits = outfits.to(self.device)
        return torch.stack([self.feats[c][outfits[:, c]] for c in range(3)], dim=1)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
