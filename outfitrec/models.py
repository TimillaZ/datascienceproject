"""Scoring models: the cosine-similarity baseline and the compatibility MLP (Model 1)."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import FEAT_DIM


class CompatMLP(nn.Module):
    """Feed-forward compatibility network (proposal Step 2).

    Input: concatenated (standardized) ResNet-34 features of top, bottom and shoes.
    Output: one logit; sigmoid(logit) is the probability that the outfit is a real,
    compatible outfit rather than a random mix of items.
    """

    def __init__(self, mean, std, hidden=(512, 256), dropout=0.0):
        super().__init__()
        self.config = {"hidden": list(hidden), "dropout": float(dropout)}
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))  # [3, 512]
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        layers, d = [], 3 * FEAT_DIM
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, 1)
        self.embed_dim = d

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 3, 512] raw features -> [B, embed_dim] penultimate-layer outfit embedding."""
        return self.body(((x - self.mean) / self.std).flatten(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x)).squeeze(-1)


def save_model(model: CompatMLP, path, extra=None):
    torch.save({"config": model.config, "state_dict": model.state_dict(), "extra": extra or {}}, path)


def load_model(path, device) -> CompatMLP:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    sd = ckpt["state_dict"]
    model = CompatMLP(sd["mean"], sd["std"], **ckpt["config"])
    model.load_state_dict(sd)
    return model.to(device).eval()


@torch.no_grad()
def mlp_scores(model: CompatMLP, bank, outfits: np.ndarray, batch_size=131072) -> np.ndarray:
    """Compatibility logits for outfits [n, 3] (item ids)."""
    model.eval()
    out = []
    for i in range(0, len(outfits), batch_size):
        out.append(model(bank.gather(outfits[i : i + batch_size])).float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def mlp_embeddings(model: CompatMLP, bank, outfits: np.ndarray, batch_size=131072) -> torch.Tensor:
    """L2-normalized penultimate-layer embeddings for outfits [n, 3], kept on the model device."""
    model.eval()
    out = [F.normalize(model.embed(bank.gather(outfits[i : i + batch_size])), dim=1)
           for i in range(0, len(outfits), batch_size)]
    return torch.cat(out)


@torch.no_grad()
def cosine_baseline(bank, outfits: np.ndarray, center=None, batch_size=262144) -> np.ndarray:
    """Average pairwise cosine similarity of the three items' features (proposal baseline).

    center: optional [3, 512] per-category mean to subtract first. With raw ResNet
    features (all non-negative after ReLU) cosine similarities are all positive and
    dominated by shared "generic image" directions; centering removes that offset.
    """
    out = []
    c = None if center is None else torch.as_tensor(center, device=bank.device)
    for i in range(0, len(outfits), batch_size):
        x = bank.gather(outfits[i : i + batch_size])
        if c is not None:
            x = x - c
        x = F.normalize(x, dim=2)
        s = ((x[:, 0] * x[:, 1]).sum(1) + (x[:, 0] * x[:, 2]).sum(1) + (x[:, 1] * x[:, 2]).sum(1)) / 3
        out.append(s.cpu())
    return torch.cat(out).numpy()
