"""Recommend complete outfits for one clothing item (proposal Step 4).

Given a query item (a top, bottom or pair of shoes) and a user's k liked outfits:
  1. take every item of the two missing categories from a candidate pool
     (default: all items that appear in the test split, ~13.5k per category);
  2. form every possible outfit (query, a, b) -- about 180 million for the full pool;
  3. score each with Model 2 = (1 - alpha) z(compatibility) + alpha z(style preference);
  4. return the 3 best outfits, skipping any outfit that reuses an item already
     recommended so the three suggestions are actually different.

Exhaustive scoring is cheap because the MLP's first layer splits over items:
    W [x_top; x_bottom; x_shoe] = W_top x_top + W_bottom x_bottom + W_shoe x_shoe,
so each item's first-layer projection is computed once and only the later, smaller
layers run per pair. The content-based preference score splits the same way.

    python -m outfitrec.recommend --user 12 --test-outfit 0 --query top

Item images for the figure are read remotely from the Hugging Face LMDB (see images.py).
"""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from .data import CATS, FIG_DIR, RESULTS_DIR, SPLIT_DIR
from .images import draw_outfits
from .personalize import ZScore, encode_profiles


@torch.no_grad()
def recommend(model, bank, query_cat, query_item, pools, encoder, prof_repr_u, zc: ZScore, zp: ZScore,
              alpha, n=3, pool_chunk_elems=1.5e8):
    """Return the top-n outfits (as [n, 3] item ids) plus their scores.

    pools: dict category -> 1-D array of candidate item ids for the two missing categories.
    prof_repr_u: [k, d] encoded profile of this user (from personalize.encode_profiles).
    """
    device = bank.device
    model.eval()
    lin1 = model.body[0]
    rest = model.body[1:]
    W = lin1.weight.view(lin1.out_features, 3, -1)  # [h1, 3, 512]
    cent = F.normalize(prof_repr_u.mean(0), dim=0)
    ca, cb = [c for c in range(3) if c != query_cat]
    ids = {query_cat: torch.as_tensor([query_item], device=device),
           ca: torch.as_tensor(pools[ca], device=device), cb: torch.as_tensor(pools[cb], device=device)}

    proj, pref_part = {}, {}
    for c, idx in ids.items():
        x = bank.feats[c][idx]
        proj[c] = ((x - model.mean[c]) / model.std[c]) @ W[:, c].T  # [n_c, h1]
        if encoder.kind == "content":  # cos(phi(o), cent) = sum over items of block dot products / sqrt(3)
            blk = F.normalize(x - encoder.center[c], dim=1)
            pref_part[c] = (blk @ cent.view(3, -1)[c]) / np.sqrt(3)
    base = proj[query_cat] + lin1.bias  # [1, h1]

    n_a, n_b, h1 = len(ids[ca]), len(ids[cb]), lin1.out_features
    m = max(1, int(pool_chunk_elems // (n_b * h1)))
    best_s, best_ij = [], []
    keep = 200  # candidates kept per chunk before the diversity filter
    for i in range(0, n_a, m):
        pre = base + proj[ca][i : i + m, None, :] + proj[cb][None, :, :]  # [m, n_b, h1]
        h = rest(pre.view(-1, h1))
        compat = model.head(h).squeeze(-1)
        if encoder.kind == "content":
            pref = (pref_part[query_cat] + pref_part[ca][i : i + m, None] + pref_part[cb][None, :]).reshape(-1)
        else:
            pref = F.normalize(h, dim=1) @ cent
        score = (1 - alpha) * (compat - zc.mu) / zc.sd + alpha * (pref - zp.mu) / zp.sd
        s, flat = score.topk(min(keep, score.numel()))
        best_s.append(s)
        best_ij.append(torch.stack([flat // n_b + i, flat % n_b], 1))
    s = torch.cat(best_s)
    ij = torch.cat(best_ij)
    order = s.argsort(descending=True)
    picked, used = [], set()
    for o in order.tolist():
        a, b = int(ids[ca][ij[o, 0]]), int(ids[cb][ij[o, 1]])
        if (ca, a) in used or (cb, b) in used:
            continue
        outfit = [0, 0, 0]
        outfit[query_cat], outfit[ca], outfit[cb] = query_item, a, b
        picked.append((outfit, float(s[o])))
        used |= {(ca, a), (cb, b)}
        if len(picked) == n:
            break
    return picked


def item_names():
    with open(SPLIT_DIR / "items.json") as f:
        return json.load(f)


def load_experiment():
    """Experiment with the selected Model 1 (seed 0) and Model 2 settings from evaluate.py."""
    from .evaluate import Experiment

    with open(RESULTS_DIR / "sweep.json") as f:
        best = json.load(f)["best"]
    with open(RESULTS_DIR / "summary.json") as f:
        choice = json.load(f)["model2_choice"]
    return Experiment({0: best["name"]}), choice["representation"], choice["alpha"]


def run_query(exp, rep, alpha, user, test_outfit=0, query="top", k=5, pool=0, images=True, title=None):
    """Recommend outfits for the `query` item of one of `user`'s test outfits with Model 1 and Model 2.

    Saves results/recommend_*.json and, if images=True, results/figures/recommend_*.png.
    """
    enc = exp.encoder(rep)
    tp = exp.splits["test"].pos
    truth = tp[tp[:, 0] == user, 1:][test_outfit]
    qc = CATS.index(query)
    rng = np.random.default_rng(0)
    pools = {}
    for c in range(3):
        p = np.unique(tp[:, 1 + c])
        pools[c] = rng.choice(p, size=pool, replace=False) if pool else p

    prof = exp.profiles(k, 0)
    prof_repr = encode_profiles(enc, prof)
    zc = ZScore(exp.compat("valid"))
    zp = ZScore(exp.pref("valid", rep, k, 0))
    names = item_names()
    out = {"user": user, "query": {query: int(truth[qc])}, "truth": truth.tolist(),
           "profile": prof[user].tolist(), "alpha": alpha, "representation": rep}
    for label, a in (("model1", 0.0), ("model2", alpha)):
        recs = recommend(exp.models[0], exp.bank, qc, int(truth[qc]), pools, enc, prof_repr[user], zc, zp, a)
        out[label] = [{"outfit": o, "score": s, "images": [names[c][o[c]] for c in range(3)]} for o, s in recs]
        print(f"user {user} {label} (alpha={a:.2f}): " + "; ".join(str(o) for o, _ in recs))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"recommend_u{user}_o{test_outfit}_{query}"
    with open(RESULTS_DIR / f"{stem}.json", "w") as f:
        json.dump(out, f, indent=1)
    if images:
        groups = [(f"{k} outfits the user likes", prof[user].tolist()),
                  ("their real outfit", [truth.tolist()]),
                  ("Model 1: top 3", [r["outfit"] for r in out["model1"]]),
                  ("Model 2: top 3", [r["outfit"] for r in out["model2"]])]
        draw_outfits(groups, FIG_DIR / f"{stem}.png", title or f"user {user}, query: the {query} of their real outfit",
                     names)
        print(f"figure: {FIG_DIR / f'{stem}.png'}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--user", type=int, default=0)
    p.add_argument("--test-outfit", type=int, default=0, help="index among this user's test outfits; its "
                   "--query item is used as the query")
    p.add_argument("--query", choices=CATS, default="top")
    p.add_argument("--k", type=int, default=5, help="number of liked outfits in the profile")
    p.add_argument("--pool", type=int, default=0, help="random subset size per category (0 = all test items)")
    p.add_argument("--no-images", action="store_true", help="skip fetching item images for the figure")
    args = p.parse_args()
    exp, rep, alpha = load_experiment()
    run_query(exp, rep, alpha, args.user, args.test_outfit, args.query, args.k, args.pool, not args.no_images)


if __name__ == "__main__":
    main()
