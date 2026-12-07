"""Make the report figures from the CSV/JSON files written by sweep.py and evaluate.py.

    python -m outfitrec.figures
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import CKPT_DIR, FIG_DIR, RESULTS_DIR  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, LIGHT_GRAY, INK, MUTED = "#8a8985", "#c9c8c3", "#0b0b0b", "#52514e"
PROTO_LABEL = {"random": "vs. random mixes", "other": "vs. other users' outfits", "mix": "vs. both (mixed)"}
PROTO_TICK = {"random": "vs. random\nitem mixes", "other": "vs. other users'\noutfits", "mix": "vs. both\n(mixed)"}
PROTO_COLOR = {"random": BLUE, "other": ORANGE, "mix": AQUA}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": LIGHT_GRAY,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ecebe8", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "lines.linewidth": 2,
})


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name)
    plt.close(fig)
    print(f"wrote {FIG_DIR / name}")


def training_curves():
    with open(RESULTS_DIR / "sweep.json") as f:
        sweep = json.load(f)
    hidden = sweep["best"]["hidden"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, resample in zip(axes, (False, True)):
        for color, dropout in zip((BLUE, ORANGE, AQUA), (0.0, 0.2, 0.5)):
            run = [r for r in sweep["runs"] if r["hidden"] == hidden and r["dropout"] == dropout
                   and r["resample_negatives"] == resample and r["seed"] == 0]
            if not run:
                continue
            with open(CKPT_DIR / f"{run[0]['name']}.json") as f:
                h = pd.DataFrame(json.load(f)["history"])
            ax.plot(h.epoch, h.valid_loss, color=color, label=f"dropout {dropout:g} (valid)")
            ax.plot(h.epoch, h.train_loss, color=color, ls="--", lw=1.2, label=f"dropout {dropout:g} (train)")
            best = h.valid_loss.idxmin()
            ax.plot(h.epoch[best], h.valid_loss[best], "o", color=color, ms=6, mec="white", mew=1.5)
        ax.set_title("fresh random negatives each epoch" if resample else "fixed supplied negatives",
                     color=INK)
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("BCE loss (eval mode)")
    axes[0].legend(fontsize=7, ncol=1, loc="lower right")
    fig.suptitle(f"Compatibility MLP, hidden={hidden}: train (dashed) vs. validation (solid) loss; "
                 "dots = early-stopping epoch", fontsize=9, color=MUTED, y=1.04)
    save(fig, "training_curves.png")


def main_bars():
    t = pd.read_csv(RESULTS_DIR / "main_table.csv")
    # dot-and-whisker (not bars): the AUC axis does not start at zero
    methods = [("Baseline (cosine, centered)", "Cosine baseline (centered)", GRAY, "s", True),
               ("Model 1 (MLP)", "Model 1: compatibility MLP", BLUE, "o", True),
               ("Model 2 (MLP + style)", "Model 2: MLP + 5-outfit style", ORANGE, "o", True),
               ("Model 2, shuffled profiles (control)", "Model 2 with someone else's profile", GRAY, "o", False)]
    protos = ["random", "other", "mix"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, metric, ylabel in zip(axes, ("auc", "ndcg10"), ("per-user AUC", "per-user NDCG@10")):
        for j, (key, label, color, marker, filled) in enumerate(methods):
            sub = t[t.method == key].set_index("protocol").loc[protos]
            x = np.arange(3) + (j - 1.5) * 0.17
            err = np.vstack([sub[metric] - sub[f"{metric}_lo"], sub[f"{metric}_hi"] - sub[metric]])
            ax.errorbar(x, sub[metric], yerr=err, fmt=marker, ms=8, color=color, ecolor=color, elinewidth=1.5,
                        capsize=3, mfc=color if filled else "white", mec=color, mew=1.5, label=label)
        if metric == "auc":
            ax.axhline(0.5, color=MUTED, lw=1, ls=":")
            ax.text(2.45, 0.505, "chance", fontsize=7, color=MUTED, ha="right")
        else:
            ax.set_ylim(bottom=0)
        ax.set_xticks(range(3), [PROTO_TICK[p] for p in protos])
        ax.set_xlim(-0.5, 2.5)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(ylabel)
    axes[1].legend(fontsize=7, loc="upper right", ncol=1)
    fig.suptitle("Test set, mean over 630 users (error bars: 95% bootstrap CI over users)", fontsize=9, color=MUTED,
                 y=1.02)
    save(fig, "main_results.png")


def alpha_curves():
    c = pd.read_csv(RESULTS_DIR / "alpha_curves.csv")
    with open(RESULTS_DIR / "summary.json") as f:
        choice = json.load(f)["model2_choice"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, rep in zip(axes, ("content", "mlp")):
        for p in ("random", "other", "mix"):
            for split, ls, lw in (("valid", ":", 1.2), ("test", "-", 2)):
                d = c[(c.representation == rep) & (c.protocol == p) & (c.split == split)]
                ax.plot(d.alpha, d.auc, ls=ls, lw=lw, color=PROTO_COLOR[p],
                        label=f"{PROTO_LABEL[p]}" if split == "test" else None)
        a = choice["candidates"][rep]["alpha"]
        ax.axvline(a, color=MUTED, lw=1, ls="--")
        ax.text(a + 0.02, 0.98, f"chosen on validation: {a:.2f}", fontsize=7, color=MUTED,
                transform=ax.get_xaxis_transform(), va="top")
        ax.set_title(f"style vector from {'ResNet features' if rep == 'content' else 'MLP embedding'}",
                     color=INK)
        ax.set_xlabel("alpha (0 = Model 1 only, 1 = style only)")
    axes[0].set_ylabel("per-user AUC")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.15))
    fig.suptitle("Weight on the style score; solid = test, dotted = validation (k = 5 profile outfits)",
                 fontsize=9, color=MUTED, y=1.04)
    save(fig, "alpha_curves.png")


def k_sweep():
    path = RESULTS_DIR / "k_sweep.csv"
    if not path.exists():
        return
    d = pd.read_csv(path)
    d = d[d.metric == "auc"]
    fig, ax = plt.subplots(figsize=(5, 3))
    for p in ("random", "other", "mix"):
        s = d[d.protocol == p]
        ax.fill_between(s.k, s.delta_lo, s.delta_hi, color=PROTO_COLOR[p], alpha=0.15, lw=0)
        ax.plot(s.k, s.delta, "o-", color=PROTO_COLOR[p], ms=4, label=PROTO_LABEL[p])
    ax.axhline(0, color=MUTED, lw=1)
    ax.axvline(5, color=MUTED, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xticks(sorted(d.k.unique()), [str(k) for k in sorted(d.k.unique())])
    ax.set_xlabel("number of liked outfits in the user's profile (k)")
    ax.set_ylabel("AUC gain over Model 1")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Gain vs. profile size (alpha re-tuned on validation per k; band = 95% CI)", fontsize=9,
                 color=MUTED)
    save(fig, "k_sweep.png")


def user_analysis():
    d = pd.read_csv(RESULTS_DIR / "user_analysis.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"wspace": 0.3})
    for p in ("other", "mix"):
        axes[0].hist(d[f"delta_{p}_auc"], bins=40, color=PROTO_COLOR[p], alpha=0.75, label=PROTO_LABEL[p],
                     edgecolor="white", linewidth=0.5)
    axes[0].axvline(0, color=INK, lw=1)
    axes[0].set_xlabel("per-user AUC change\n(Model 2 minus Model 1)")
    axes[0].set_ylabel("number of users")
    axes[0].legend(fontsize=7)
    axes[1].scatter(d.style_consistency, d.delta_other_auc, s=9, color=ORANGE, alpha=0.6, lw=0)
    z = np.polyfit(d.style_consistency, d.delta_other_auc, 1)
    xs = np.linspace(d.style_consistency.min(), d.style_consistency.max(), 10)
    axes[1].plot(xs, np.polyval(z, xs), color=INK, lw=1.2)
    axes[1].axhline(0, color=MUTED, lw=1)
    axes[1].set_xlabel("style consistency of the user's training outfits\n(length of their mean outfit vector)")
    axes[1].set_ylabel("AUC change\n(vs. other users' outfits)")
    save(fig, "user_analysis.png")


def completion():
    path = RESULTS_DIR / "completion.csv"
    if not path.exists():
        return
    d = pd.read_csv(path)
    methods = [("Baseline (cosine, raw)", "Cosine baseline", LIGHT_GRAY),
               ("Model 1 (MLP)", "Model 1", BLUE), ("Model 2 (MLP + style)", "Model 2", ORANGE)]
    fig, ax = plt.subplots(figsize=(5, 3))
    variants = ["random", "other"]
    for j, (key, label, color) in enumerate(methods):
        s = d[d.method == key].set_index("variant").loc[variants]
        x = np.arange(2) + (j - 1) * 0.26
        err = np.vstack([s.hr3 - s.hr3_lo, s.hr3_hi - s.hr3])
        ax.bar(x, s.hr3, 0.24, color=color, label=label, edgecolor="white",
               yerr=err, error_kw={"elinewidth": 1, "capsize": 2, "ecolor": INK})
    ax.axhline(0.03, color=MUTED, lw=1, ls=":")
    ax.text(-0.45, 0.035, "chance (3/100)", fontsize=7, color=MUTED, ha="left")
    ax.set_xticks(range(2), ["distractors: random items", "distractors: other users' pairs"])
    ax.set_ylabel("hit rate @ 3")
    ax.legend(fontsize=7)
    ax.set_title("Given one item, is the true pair in the top 3 of 100?", fontsize=9, color=MUTED)
    save(fig, "completion.png")


def main():
    training_curves()
    main_bars()
    alpha_curves()
    k_sweep()
    user_analysis()
    completion()


if __name__ == "__main__":
    main()
