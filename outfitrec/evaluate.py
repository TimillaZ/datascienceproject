"""Main experiment: cosine Baseline vs. Model 1 (compatibility MLP) vs. Model 2 (MLP + user style).

Every metric is computed per user and then averaged over the 630 users; error bars are
95% percentile-bootstrap intervals over users (10,000 resamples).

Candidate protocols (built for each user from the held-out split):
    random : the user's outfits vs. the dataset's random item mixes (10 per positive).
             This is the standard Polyvore-U protocol; it mostly measures compatibility.
    other  : the user's outfits vs. real outfits created by *other* users (10 per positive).
             Every candidate is a compatible outfit, so only personal taste separates them.
    mix    : both kinds of negatives together (20 per positive); the realistic setting.
             Model 2's weight alpha and representation are tuned on validation "mix".

Also reported: fill-in-the-blank accuracy, conditional completion (given one item, rank
the true pair of complementary items among 99 distractor pairs), profile-size sweep,
representation / aggregator ablations, a shuffled-profile control, training-seed variation
and a per-user analysis of when personalization helps.

    python -m outfitrec.evaluate
"""

import argparse
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import (CKPT_DIR, NUM_USERS, RESULTS_DIR, FeatureBank, get_device, load_features, load_fitb,
                   load_splits, train_item_stats)
from .metrics import bootstrap_mean_ci, paired_comparison, per_user_metrics
from .models import cosine_baseline, load_model, mlp_scores
from .personalize import (OutfitEncoder, ZScore, combine, encode_profiles, group_by_user, preference_scores,
                          sample_profiles)

KIND_POS, KIND_RANDOM, KIND_OTHER = 0, 1, 2
PROTOCOLS = {"random": (KIND_RANDOM,), "other": (KIND_OTHER,), "mix": (KIND_RANDOM, KIND_OTHER)}
ALPHAS = np.round(np.linspace(0, 1, 21), 2)
K_SWEEP = [1, 2, 5, 10, 20, 50, 100, 200]
N_DRAWS = 5  # independent random choices of the k profile outfits


@dataclass
class Candidates:
    outfits: np.ndarray  # [n, 3] item ids
    uid: np.ndarray  # [n] the user the candidate is ranked for
    kind: np.ndarray  # [n] KIND_*

    @property
    def label(self):
        return (self.kind == KIND_POS).astype(np.int8)

    def mask(self, protocol):
        return (self.kind == KIND_POS) | np.isin(self.kind, PROTOCOLS[protocol])


def build_candidates(split, seed: int, ratio: int = 10) -> Candidates:
    rng = np.random.default_rng(seed)
    pos, neg = split.pos, split.neg
    outfits, uid, kind = [pos[:, 1:], neg[:, 1:]], [pos[:, 0], neg[:, 0]], [
        np.full(len(pos), KIND_POS), np.full(len(neg), KIND_RANDOM)]
    for u in range(NUM_USERS):
        mine = pos[:, 0] == u
        pick = rng.choice(np.flatnonzero(~mine), size=ratio * int(mine.sum()), replace=False)
        outfits.append(pos[pick, 1:])
        uid.append(np.full(len(pick), u))
        kind.append(np.full(len(pick), KIND_OTHER))
    return Candidates(np.concatenate(outfits), np.concatenate(uid), np.concatenate(kind))


def metrics_by_protocol(cands: Candidates, scores: np.ndarray, protocols=tuple(PROTOCOLS)) -> dict:
    out = {}
    for p in protocols:
        m = cands.mask(p)
        out[p] = per_user_metrics(scores[m], cands.label[m], cands.uid[m])
    return out


def mean_over(dfs):
    """Average per-user metric DataFrames (e.g. over profile draws)."""
    return sum(dfs) / len(dfs)


class Experiment:
    def __init__(self, model_names):
        t0 = time.time()
        self.device = get_device()
        self.splits = load_splits()
        feats = load_features()
        self.bank = FeatureBank(feats, self.device)
        self.mean, _ = train_item_stats(feats, self.splits["train"].pos)
        self.train_by_user = group_by_user(self.splits["train"].pos)
        self.models = {s: load_model(CKPT_DIR / f"{n}.pt", self.device) for s, n in model_names.items()}
        self.cands = {"valid": build_candidates(self.splits["valid"], seed=1000),
                      "test": build_candidates(self.splits["test"], seed=2000)}
        self._cache = {}
        print(f"setup {time.time() - t0:.1f}s; candidates: "
              + ", ".join(f"{k}={len(v.uid):,}" for k, v in self.cands.items()))

    def encoder(self, rep, model_seed=0):
        if rep == "content":
            return OutfitEncoder("content", self.bank, center=self.mean)
        return OutfitEncoder("mlp", self.bank, model=self.models[model_seed])

    def cached(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    # ---- component scores -------------------------------------------------------------
    def compat(self, split, model_seed=0, outfits=None):
        o = self.cands[split].outfits if outfits is None else outfits
        return self.cached(("compat", split, model_seed), lambda: mlp_scores(self.models[model_seed], self.bank, o))

    def baseline(self, split, centered):
        return self.cached(("base", split, centered), lambda: cosine_baseline(
            self.bank, self.cands[split].outfits, center=self.mean if centered else None))

    def profiles(self, k, draw, shuffle=False):
        prof = sample_profiles(self.train_by_user, k, seed=1000 * k + draw)
        if shuffle:  # control: every user gets a random *other* user's profile (a derangement)
            rng = np.random.default_rng(99 + draw)
            perm = rng.permutation(NUM_USERS)
            while np.any(perm == np.arange(NUM_USERS)):
                perm = rng.permutation(NUM_USERS)
            prof = prof[perm]
        return prof

    def pref(self, split, rep, k, draw, agg="mean", model_seed=0, shuffle=False):
        key = ("pref", split, rep, k, draw, agg, model_seed, shuffle)

        def compute():
            enc = self.encoder(rep, model_seed)
            prof = encode_profiles(enc, self.profiles(k, draw, shuffle))
            c = self.cands[split]
            return preference_scores(enc, c.outfits, c.uid, prof, agg)

        return self.cached(key, compute)

    # ---- Model 2 ----------------------------------------------------------------------
    def model2_scores(self, split, rep, k, draw, alpha, agg="mean", model_seed=0, shuffle=False):
        zc = ZScore(self.compat("valid", model_seed))
        zp = ZScore(self.pref("valid", rep, k, draw, agg, model_seed))  # normalizer from the real profiles
        return combine(zc(self.compat(split, model_seed)),
                       zp(self.pref(split, rep, k, draw, agg, model_seed, shuffle)), alpha)

    def alpha_curve(self, split, rep, k, agg="mean", model_seed=0, protocols=tuple(PROTOCOLS), draws=N_DRAWS):
        """Mean per-user AUC/NDCG for each alpha (averaged over profile draws)."""
        rows = []
        for a in ALPHAS:
            per = [metrics_by_protocol(self.cands[split],
                                       self.model2_scores(split, rep, k, d, a, agg, model_seed), protocols)
                   for d in range(draws)]
            for p in protocols:
                df = mean_over([x[p] for x in per])
                rows.append({"alpha": a, "protocol": p, "auc": df.auc.mean(), "ndcg10": df.ndcg10.mean()})
        return pd.DataFrame(rows)

    def tune_alpha(self, rep, k, agg="mean", model_seed=0, protocol="mix"):
        curve = self.alpha_curve("valid", rep, k, agg, model_seed, protocols=(protocol,))
        best = curve.loc[curve.auc.idxmax()]
        return float(best.alpha), float(best.auc)

    def model2_test(self, rep, k, alpha, agg="mean", model_seed=0, shuffle=False):
        per = [metrics_by_protocol(self.cands["test"],
                                   self.model2_scores("test", rep, k, d, alpha, agg, model_seed, shuffle))
               for d in range(N_DRAWS)]
        avg = {p: mean_over([x[p] for x in per]) for p in PROTOCOLS}
        draw_sd = {p: {m: float(np.std([x[p][m].mean() for x in per])) for m in ("auc", "ndcg10")}
                   for p in PROTOCOLS}
        return avg, draw_sd


def summarize(name, per_protocol, rows, extra=None):
    for p, df in per_protocol.items():
        row = {"method": name, "protocol": p}
        for m in ("auc", "ndcg10"):
            mean, lo, hi = bootstrap_mean_ci(df[m].values)
            row.update({m: mean, f"{m}_lo": lo, f"{m}_hi": hi})
        row.update(extra or {})
        rows.append(row)


def fmt(row, m):
    return f"{row[m]:.4f} [{row[m + '_lo']:.4f}, {row[m + '_hi']:.4f}]"


# ---------------------------------------------------------------------------------------
# Additional tasks
# ---------------------------------------------------------------------------------------
def fitb_eval(exp: Experiment, rep, k, alpha):
    """Fill-in-the-blank: pick the right item among 4 (other 2 items given). Per-user accuracy."""
    q = load_fitb()  # [Q, 4, 4]
    uid, outfits = q[:, 0, 0], q[:, :, 1:].reshape(-1, 3)
    uid_rep = np.repeat(uid, 4)
    res = {}
    zc = ZScore(exp.compat("valid"))
    compat = zc(mlp_scores(exp.models[0], exp.bank, outfits))
    res["Baseline (cosine, raw)"] = cosine_baseline(exp.bank, outfits)
    res["Model 1 (MLP)"] = compat
    enc = exp.encoder(rep)
    m2 = []
    for d in range(N_DRAWS):
        prof = encode_profiles(enc, exp.profiles(k, d))
        zp = ZScore(exp.pref("valid", rep, k, d))
        m2.append(combine(compat, zp(preference_scores(enc, outfits, uid_rep, prof)), alpha))
    out = {}
    for name, s in res.items():
        correct = (s.reshape(-1, 4).argmax(1) == 0).astype(float)
        out[name] = pd.Series(correct).groupby(uid).mean()
    out["Model 2 (MLP + style)"] = mean_over(
        [pd.Series((s.reshape(-1, 4).argmax(1) == 0).astype(float)).groupby(uid).mean() for s in m2])
    return out


def build_completion(test_pos, variant, seed, n_cand=100):
    """For each test outfit and each query slot c, keep item c fixed and offer the true
    pair of other items plus (n_cand - 1) distractor pairs.

    variant "random": distractor items drawn independently from the test-split item pool.
    variant "other":  distractor pairs taken together from other users' test outfits.
    Returns outfits [Q, n_cand, 3] (candidate 0 is the truth) and uid [Q].
    """
    rng = np.random.default_rng(seed)
    n = len(test_pos)
    uid_all, items = test_pos[:, 0], test_pos[:, 1:]
    out_o, out_u = [], []
    for c in range(3):
        cand = np.repeat(items[:, None, :], n_cand, axis=1).copy()  # [n, n_cand, 3]
        others = [s for s in range(3) if s != c]
        if variant == "random":
            for s in others:
                pool = np.unique(items[:, s])
                cand[:, 1:, s] = rng.choice(pool, size=(n, n_cand - 1))
        else:
            src = rng.integers(0, n, size=(n, n_cand - 1))
            bad = uid_all[src] == uid_all[:, None]
            while bad.any():
                src[bad] = rng.integers(0, n, size=int(bad.sum()))
                bad = uid_all[src] == uid_all[:, None]
            for s in others:
                cand[:, 1:, s] = items[src, s]
        out_o.append(cand)
        out_u.append(uid_all)
    return np.concatenate(out_o), np.concatenate(out_u)


def completion_eval(exp: Experiment, rep, k, alpha):
    rows, per_user = [], {}
    tp = exp.splits["test"].pos
    zc = ZScore(exp.compat("valid"))
    enc = exp.encoder(rep)
    for variant in ("random", "other"):
        outfits, uid = build_completion(tp, variant, seed=3000 + (variant == "other"))
        q, n_cand, _ = outfits.shape
        flat = outfits.reshape(-1, 3)
        uid_rep = np.repeat(uid, n_cand)
        compat = zc(mlp_scores(exp.models[0], exp.bank, flat))
        scores = {"Baseline (cosine, raw)": [cosine_baseline(exp.bank, flat)], "Model 1 (MLP)": [compat]}
        scores["Model 2 (MLP + style)"] = []
        for d in range(N_DRAWS):
            prof = encode_profiles(enc, exp.profiles(k, d))
            zp = ZScore(exp.pref("valid", rep, k, d))
            scores["Model 2 (MLP + style)"].append(
                combine(compat, zp(preference_scores(enc, flat, uid_rep, prof)), alpha))
        for name, lst in scores.items():
            hr3, mrr = [], []
            for s in lst:
                s = s.reshape(q, n_cand)
                rank = 1 + (s[:, 1:] > s[:, :1]).sum(1) + 0.5 * (s[:, 1:] == s[:, :1]).sum(1)
                df = pd.DataFrame({"hr3": (rank <= 3).astype(float), "mrr": 1.0 / rank, "uid": uid})
                g = df.groupby("uid").mean()
                hr3.append(g.hr3)
                mrr.append(g.mrr)
            per_user[(variant, name)] = pd.DataFrame({"hr3": mean_over(hr3), "mrr": mean_over(mrr)})
            row = {"variant": variant, "method": name}
            for m in ("hr3", "mrr"):
                mean, lo, hi = bootstrap_mean_ci(per_user[(variant, name)][m].values)
                row.update({m: mean, f"{m}_lo": lo, f"{m}_hi": hi})
            rows.append(row)
        for m in ("hr3", "mrr"):
            cmp = paired_comparison(per_user[(variant, "Model 2 (MLP + style)")][m],
                                    per_user[(variant, "Model 1 (MLP)")][m])
            rows.append({"variant": variant, "method": f"delta M2-M1 ({m})", m: cmp["delta"],
                         f"{m}_lo": cmp["ci_lo"], f"{m}_hi": cmp["ci_hi"], "wilcoxon_p": cmp["wilcoxon_p"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="skip the slower sweeps (for debugging)")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "sweep.json") as f:
        sweep = json.load(f)
    best = sweep["best"]
    model_names = {r["seed"]: r["name"] for r in sweep["runs"]
                   if r["hidden"] == best["hidden"] and r["dropout"] == best["dropout"]
                   and r["resample_negatives"] == best["resample_negatives"]}
    print(f"Model 1 config: hidden={best['hidden']} dropout={best['dropout']} "
          f"resample={best['resample_negatives']} seeds={sorted(model_names)}")
    exp = Experiment(model_names)
    summary = {"model1_config": best}
    K = 5  # proposal: the user provides five outfits

    # ---- 1. choose Model 2's representation and alpha on validation ("mix") ------------
    t0 = time.time()
    choice = {}
    for rep in ("content", "mlp"):
        a, auc = exp.tune_alpha(rep, K)
        choice[rep] = {"alpha": a, "valid_mix_auc": auc}
        print(f"[tune] rep={rep:7s} best alpha={a:.2f} valid mix AUC={auc:.4f}")
    rep = max(choice, key=lambda r: choice[r]["valid_mix_auc"])
    alpha = choice[rep]["alpha"]
    summary["model2_choice"] = {"representation": rep, "alpha": alpha, "k": K, "candidates": choice}
    print(f"Model 2: rep={rep} alpha={alpha} ({time.time() - t0:.0f}s)")

    # ---- 2. main comparison on test ---------------------------------------------------
    rows, per_user = [], {}
    methods = {
        "Baseline (cosine, raw)": metrics_by_protocol(exp.cands["test"], exp.baseline("test", False)),
        "Baseline (cosine, centered)": metrics_by_protocol(exp.cands["test"], exp.baseline("test", True)),
        "Model 1 (MLP)": metrics_by_protocol(exp.cands["test"], exp.compat("test")),
    }
    methods["Style only (alpha=1)"], _ = exp.model2_test(rep, K, 1.0)
    methods["Model 2 (MLP + style)"], draw_sd = exp.model2_test(rep, K, alpha)
    methods["Model 2, shuffled profiles (control)"], _ = exp.model2_test(rep, K, alpha, shuffle=True)
    for name, per in methods.items():
        summarize(name, per, rows)
        per_user[name] = per
    main_table = pd.DataFrame(rows)
    main_table.to_csv(RESULTS_DIR / "main_table.csv", index=False)
    summary["model2_profile_draw_sd"] = draw_sd
    print("\nTest results (mean over users, 95% bootstrap CI):")
    for _, r in main_table.iterrows():
        print(f"  {r.method:38s} {r.protocol:6s} AUC {fmt(r, 'auc')}  NDCG@10 {fmt(r, 'ndcg10')}")

    paired = {}
    for p in PROTOCOLS:
        for m in ("auc", "ndcg10"):
            paired[f"{p}/{m}"] = paired_comparison(per_user["Model 2 (MLP + style)"][p][m],
                                                   per_user["Model 1 (MLP)"][p][m])
            paired[f"{p}/{m}/m1_vs_baseline"] = paired_comparison(per_user["Model 1 (MLP)"][p][m],
                                                                  per_user["Baseline (cosine, raw)"][p][m])
            paired[f"{p}/{m}/control_vs_m1"] = paired_comparison(
                per_user["Model 2, shuffled profiles (control)"][p][m], per_user["Model 1 (MLP)"][p][m])
    summary["paired"] = paired
    print("\nModel 2 - Model 1 (per-user paired, 95% bootstrap CI, Wilcoxon p):")
    for key, v in paired.items():
        if key.count("/") == 1:
            print(f"  {key:12s} {v['delta']:+.4f} [{v['ci_lo']:+.4f}, {v['ci_hi']:+.4f}]  p={v['wilcoxon_p']:.2g}  "
                  f"users improved {v['frac_users_improved']:.0%}")

    # per-user table for later analysis
    pu = []
    for name, per in per_user.items():
        for p, df in per.items():
            pu.append(df.assign(method=name, protocol=p).reset_index())
    pd.concat(pu).to_csv(RESULTS_DIR / "per_user_test.csv", index=False)

    # ---- 3. alpha curves (validation and test) ----------------------------------------
    curves = []
    for r in ("content", "mlp"):
        for split in ("valid", "test"):
            curves.append(exp.alpha_curve(split, r, K).assign(split=split, representation=r))
    pd.concat(curves).to_csv(RESULTS_DIR / "alpha_curves.csv", index=False)

    # ---- 4. user style consistency vs. personalization gain ---------------------------
    enc = exp.encoder("content")
    consistency = []
    for u in range(NUM_USERS):
        r = enc.encode(exp.train_by_user[u])
        consistency.append(float(r.mean(0).norm()))
    ana = pd.DataFrame({"uid": np.arange(NUM_USERS), "style_consistency": consistency})
    for p in PROTOCOLS:
        for m in ("auc", "ndcg10"):
            ana[f"delta_{p}_{m}"] = (per_user["Model 2 (MLP + style)"][p][m]
                                     - per_user["Model 1 (MLP)"][p][m]).values
    ana.to_csv(RESULTS_DIR / "user_analysis.csv", index=False)
    from scipy.stats import spearmanr
    summary["consistency_spearman"] = {
        p: {"rho": float(spearmanr(ana.style_consistency, ana[f"delta_{p}_auc"]).statistic),
            "p": float(spearmanr(ana.style_consistency, ana[f"delta_{p}_auc"]).pvalue)} for p in PROTOCOLS}
    print("\nSpearman(style consistency, delta AUC):", summary["consistency_spearman"])

    # ---- 5. extra tasks: fill-in-the-blank and conditional completion -----------------
    fitb = fitb_eval(exp, rep, K, alpha)
    frows = []
    for name, acc in fitb.items():
        mean, lo, hi = bootstrap_mean_ci(acc.values)
        frows.append({"method": name, "acc": mean, "acc_lo": lo, "acc_hi": hi})
    cmp = paired_comparison(fitb["Model 2 (MLP + style)"], fitb["Model 1 (MLP)"])
    frows.append({"method": "delta M2-M1", "acc": cmp["delta"], "acc_lo": cmp["ci_lo"], "acc_hi": cmp["ci_hi"],
                  "wilcoxon_p": cmp["wilcoxon_p"]})
    pd.DataFrame(frows).to_csv(RESULTS_DIR / "fitb.csv", index=False)
    print("\nFITB:\n", pd.DataFrame(frows).to_string(index=False))

    comp = completion_eval(exp, rep, K, alpha)
    comp.to_csv(RESULTS_DIR / "completion.csv", index=False)
    print("\nCompletion (given one item, rank true pair among 100):\n", comp.to_string(index=False))

    if not args.quick:
        # ---- 6. profile size sweep (alpha re-tuned on validation for each k) -----------
        krows = []
        for k in K_SWEEP:
            a, _ = exp.tune_alpha(rep, k)
            avg, sd = exp.model2_test(rep, k, a)
            for p, df in avg.items():
                for m in ("auc", "ndcg10"):
                    d = df[m] - per_user["Model 1 (MLP)"][p][m]
                    mean, lo, hi = bootstrap_mean_ci(d.values)
                    krows.append({"k": k, "alpha": a, "protocol": p, "metric": m, "value": df[m].mean(),
                                  "draw_sd": sd[p][m], "delta": mean, "delta_lo": lo, "delta_hi": hi})
            print(f"[k sweep] k={k:3d} alpha={a:.2f} "
                  + " ".join(f"{p}={avg[p].auc.mean():.4f}" for p in PROTOCOLS))
        pd.DataFrame(krows).to_csv(RESULTS_DIR / "k_sweep.csv", index=False)

        # ---- 7. representation x aggregator ablation ----------------------------------
        arows = []
        for r in ("content", "mlp"):
            for agg in ("mean", "max"):
                for k in (5, 20):
                    a, vauc = exp.tune_alpha(r, k, agg)
                    avg, _ = exp.model2_test(r, k, a, agg)
                    for p, df in avg.items():
                        arows.append({"representation": r, "aggregator": agg, "k": k, "alpha": a,
                                      "valid_mix_auc": vauc, "protocol": p, "auc": df.auc.mean(),
                                      "ndcg10": df.ndcg10.mean()})
                    print(f"[ablation] {r:7s} {agg:4s} k={k:2d} alpha={a:.2f} valid={vauc:.4f} "
                          + " ".join(f"{p}={avg[p].auc.mean():.4f}" for p in PROTOCOLS))
        pd.DataFrame(arows).to_csv(RESULTS_DIR / "ablation_repr_agg.csv", index=False)

        # ---- 8. training-seed variation ------------------------------------------------
        srows = []
        for s in sorted(model_names):
            m1 = metrics_by_protocol(exp.cands["test"], exp.compat("test", s))
            a, _ = exp.tune_alpha(rep, K, model_seed=s)
            m2, _ = exp.model2_test(rep, K, a, model_seed=s)
            for p in PROTOCOLS:
                srows.append({"seed": s, "protocol": p, "alpha": a,
                              "m1_auc": m1[p].auc.mean(), "m2_auc": m2[p].auc.mean(),
                              "m1_ndcg10": m1[p].ndcg10.mean(), "m2_ndcg10": m2[p].ndcg10.mean()})
            print(f"[seed {s}] alpha={a:.2f} " + " ".join(
                f"{p}: M1 {m1[p].auc.mean():.4f} M2 {m2[p].auc.mean():.4f}" for p in PROTOCOLS))
        pd.DataFrame(srows).to_csv(RESULTS_DIR / "seed_variation.csv", index=False)

    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nWrote results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
