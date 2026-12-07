"""User style profiles and the personalized score (proposal Step 3, Model 2).

A user's style profile is built from k outfits sampled from that user's *training*
history only (default k = 5, matching "the user provides five outfits they like").
Each outfit is mapped to a unit vector phi(o); the preference score of a candidate
outfit o for user u is

    mean aggregator: cos(phi(o), mean_j phi(o_j))        (the proposal's style vector)
    max aggregator:  max_j cos(phi(o), phi(o_j))          (nearest-neighbour ablation)

Two outfit representations phi are compared:
    content: per-category-centered, L2-normalized ResNet-34 features of the three
             items, concatenated (1536-d). Uses no learned parameters.
    mlp:     the compatibility MLP's penultimate-layer activations, L2-normalized.

Model 2 then ranks by  (1 - alpha) * z(compat logit) + alpha * z(preference),
where z() standardizes with validation-set statistics and alpha is tuned on
validation data.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from .data import NUM_USERS

REPRESENTATIONS = ("content", "mlp")


class OutfitEncoder:
    """Maps outfits ([n, 3] item ids) to unit-norm vectors on the feature bank's device."""

    def __init__(self, kind, bank, model=None, center=None):
        if kind not in REPRESENTATIONS:
            raise ValueError(kind)
        self.kind, self.bank, self.model = kind, bank, model
        if kind == "content":
            self.center = torch.as_tensor(center, device=bank.device)
        elif model is None:
            raise ValueError("mlp representation needs a model")

    @torch.no_grad()
    def encode(self, outfits) -> torch.Tensor:
        x = self.bank.gather(outfits)
        if self.kind == "content":
            return F.normalize(x - self.center, dim=2).flatten(1) / math.sqrt(3)
        self.model.eval()
        return F.normalize(self.model.embed(x), dim=1)


def group_by_user(outfits_with_uid: np.ndarray) -> list:
    """[n, 4] (uid, top, bottom, shoe) -> list indexed by uid of [n_u, 3] arrays."""
    order = np.argsort(outfits_with_uid[:, 0], kind="stable")
    rows = outfits_with_uid[order]
    bounds = np.searchsorted(rows[:, 0], np.arange(NUM_USERS + 1))
    return [rows[bounds[u] : bounds[u + 1], 1:] for u in range(NUM_USERS)]


def sample_profiles(train_by_user: list, k: int, seed: int) -> np.ndarray:
    """Sample k training outfits per user (without replacement) -> [n_users, k, 3]."""
    rng = np.random.default_rng(seed)
    return np.stack([rows[rng.choice(len(rows), size=k, replace=False)] for rows in train_by_user])


@torch.no_grad()
def encode_profiles(encoder: OutfitEncoder, profiles: np.ndarray) -> torch.Tensor:
    n_users, k, _ = profiles.shape
    return encoder.encode(profiles.reshape(-1, 3)).reshape(n_users, k, -1)


@torch.no_grad()
def preference_scores(encoder, outfits, uids, prof_repr, agg="mean", batch_size=65536) -> np.ndarray:
    """Similarity between each candidate outfit and its user's profile.

    outfits: [n, 3] item ids; uids: [n] user each candidate is scored for;
    prof_repr: [n_users, k, d] encoded profile outfits.
    """
    device = prof_repr.device
    uids_t = torch.as_tensor(np.asarray(uids), device=device)
    out = torch.empty(len(outfits), device=device)
    if agg == "mean":
        centroid = F.normalize(prof_repr.mean(1), dim=1)
        for i in range(0, len(outfits), batch_size):
            r = encoder.encode(outfits[i : i + batch_size])
            out[i : i + batch_size] = (r * centroid[uids_t[i : i + batch_size]]).sum(1)
    elif agg == "max":
        # process one user at a time: [n_u, d] @ [d, k] -> max over the k profile outfits
        uids_np = np.asarray(uids)
        order = np.argsort(uids_np, kind="stable")
        bounds = np.searchsorted(uids_np[order], np.arange(prof_repr.shape[0] + 1))
        for u in range(prof_repr.shape[0]):
            idx = order[bounds[u] : bounds[u + 1]]
            for j in range(0, len(idx), batch_size):
                sub = idx[j : j + batch_size]
                r = encoder.encode(outfits[sub])
                out[torch.as_tensor(sub, device=device)] = (r @ prof_repr[u].T).max(1).values
    else:
        raise ValueError(agg)
    return out.cpu().numpy()


class ZScore:
    """Standardize a score using statistics from a reference (validation) set."""

    def __init__(self, ref: np.ndarray):
        self.mu, self.sd = float(np.mean(ref)), float(np.std(ref) + 1e-12)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mu) / self.sd


def combine(z_compat: np.ndarray, z_pref: np.ndarray, alpha: float) -> np.ndarray:
    """Model 2 score. alpha = 0 is Model 1 (compatibility only); alpha = 1 is preference only."""
    return (1 - alpha) * z_compat + alpha * z_pref
