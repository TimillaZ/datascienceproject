"""Per-user ranking metrics and bootstrap confidence intervals.

Evaluation follows the Polyvore-U protocol of Lu et al. (2019) as implemented in
lzcn/outfit-recommendation (datasets/metrics/user_metric.py): metrics are computed
separately for each user over that user's candidate outfits, then averaged over
users. Our implementation is written from scratch and vectorized over users so the
many ablations in evaluate.py run in seconds.
"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


def auc_score(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney U statistic (ties get half credit)."""
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def per_user_metrics(scores, labels, uids, k: int = 10) -> pd.DataFrame:
    """AUC and NDCG@k computed separately for each user's candidates.

    Vectorized: one lexsort over (user, score) gives within-user ranks for all users.
    AUC uses average ranks for tied scores (exact Mann-Whitney); NDCG@k uses binary
    relevance with ties broken by input order. Returns a DataFrame indexed by uid.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(np.float64)
    u = np.asarray(uids)
    users, g = np.unique(u, return_inverse=True)
    n_users = len(users)

    # ascending score within user -> ranks for AUC (average over ties)
    order = np.lexsort((s, g))
    gs, ss, ys = g[order], s[order], y[order]
    start = np.searchsorted(gs, np.arange(n_users))
    pos_in_group = np.arange(len(gs)) - start[gs] + 1.0
    new_run = np.r_[True, (gs[1:] != gs[:-1]) | (ss[1:] != ss[:-1])]
    run = np.cumsum(new_run) - 1
    avg_rank = (np.bincount(run, weights=pos_in_group) / np.bincount(run))[run]
    n_pos = np.bincount(gs, weights=ys, minlength=n_users)
    n_tot = np.bincount(gs, minlength=n_users).astype(np.float64)
    n_neg = n_tot - n_pos
    rank_sum = np.bincount(gs, weights=avg_rank * ys, minlength=n_users)
    auc = (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

    # descending score within user (stable) -> NDCG@k
    order = np.lexsort((np.arange(len(s)), -s, g))
    gs, ys = g[order], y[order]
    pos = np.arange(len(gs)) - start[gs]
    top = pos < k
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = np.bincount(gs[top], weights=ys[top] * disc[pos[top]], minlength=n_users)
    idcg = np.cumsum(disc)[np.minimum(n_pos, k).astype(int) - 1]
    ndcg = dcg / idcg

    return pd.DataFrame({"auc": auc, f"ndcg{k}": ndcg}, index=pd.Index(users, name="uid"))


def bootstrap_mean_ci(values, n_boot: int = 10000, seed: int = 0, level: float = 0.95):
    """Mean and percentile-bootstrap CI of the mean, resampling users with replacement."""
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(values.mean()), float(lo), float(hi)


def paired_comparison(new, old, n_boot: int = 10000, seed: int = 0) -> dict:
    """Compare two per-user metric vectors (same user order): mean delta, 95% CI, Wilcoxon p."""
    delta = np.asarray(new, dtype=np.float64) - np.asarray(old, dtype=np.float64)
    mean, lo, hi = bootstrap_mean_ci(delta, n_boot=n_boot, seed=seed)
    p = float(wilcoxon(delta).pvalue) if np.any(delta != 0) else 1.0
    return {
        "delta": mean,
        "ci_lo": lo,
        "ci_hi": hi,
        "wilcoxon_p": p,
        "frac_users_improved": float((delta > 0).mean()),
        "frac_users_worse": float((delta < 0).mean()),
    }
