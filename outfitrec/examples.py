"""Qualitative examples for the report.

For three users -- the one personalization helped most, a typical user, and the one it
hurt most (by per-user AUC change on the "mix" test protocol) -- we draw:

  1. examples_ranking_u<uid>.png: the user's 5 profile outfits, then the top 3 outfits of
     their own test candidate list (their real test outfits + random mixes + other users'
     outfits) under Model 1 and under Model 2, each labelled with where it came from;
  2. recommend_u<uid>_o0_top.png: full-catalogue recommendations for the top of one of
     their real test outfits (see recommend.py).

    python -m outfitrec.examples
"""

import numpy as np
import pandas as pd

from .data import FIG_DIR, RESULTS_DIR
from .evaluate import KIND_OTHER, KIND_POS, KIND_RANDOM
from .images import draw_outfits
from .recommend import load_experiment, run_query

SOURCE = {KIND_POS: "theirs", KIND_RANDOM: "random mix", KIND_OTHER: "another user's"}


def ranking_example(exp, rep, alpha, u, label, delta, k=5):
    c = exp.cands["test"]
    m = c.uid == u
    outfits, kind = c.outfits[m], c.kind[m]
    s1 = exp.compat("test")[m]
    s2 = exp.model2_scores("test", rep, k, 0, alpha)[m]
    prof = exp.profiles(k, 0)[u]
    groups = [(f"{k} outfits the user likes", prof.tolist())]
    med = {}
    for name, s in (("Model 1", s1), ("Model 2", s2)):
        order = np.argsort(-s)
        rank = np.empty(len(s), int)
        rank[order] = np.arange(1, len(s) + 1)
        med[name] = int(np.median(rank[kind == KIND_POS]))
        groups.append((f"{name}: top 3", [(outfits[i].tolist(), SOURCE[int(kind[i])]) for i in order[:3]]))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"examples_ranking_u{u}.png"
    n_pos = int((kind == KIND_POS).sum())
    draw_outfits(groups, path, f"user {u} ({label}; AUC change {delta:+.3f}): {len(kind)} test candidates, "
                 f"{n_pos} really theirs; median rank of theirs: Model 1 {med['Model 1']}, Model 2 {med['Model 2']}")
    print(f"figure: {path}")


def main():
    ana = pd.read_csv(RESULTS_DIR / "user_analysis.csv").sort_values("delta_mix_auc")
    picks = {
        "helped most": int(ana.uid.iloc[-1]),
        "typical": int(ana.uid.iloc[len(ana) // 2]),
        "hurt most": int(ana.uid.iloc[0]),
    }
    exp, rep, alpha = load_experiment()
    for label, u in picks.items():
        d = float(ana.set_index("uid").loc[u, "delta_mix_auc"])
        ranking_example(exp, rep, alpha, u, label, d)
        run_query(exp, rep, alpha, u, 0, "top",
                  title=f"user {u} ({label}): recommendations for the top of one of their real outfits")


if __name__ == "__main__":
    main()
