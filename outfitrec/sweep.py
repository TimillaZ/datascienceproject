"""Hyper-parameter sweep for the compatibility MLP, then extra seeds for the best config.

Grid (selection uses validation loss only; test data is never looked at here):
    hidden    in {[256], [512, 256], [1024, 512]}
    dropout   in {0, 0.2, 0.5}
    negatives in {fixed supplied negatives, resampled every epoch}
The best configuration is retrained with seeds 1-4 to measure seed-to-seed variation.
Runs whose checkpoint already exists are loaded instead of retrained.

    python -m outfitrec.sweep
"""

import json

from .data import CKPT_DIR, RESULTS_DIR
from .train import parse_args, run_name, train

GRID_HIDDEN = [[256], [512, 256], [1024, 512]]
GRID_DROPOUT = [0.0, 0.2, 0.5]
GRID_RESAMPLE = [False, True]
EXTRA_SEEDS = [1, 2, 3, 4]


def run(hidden, dropout, resample, seed):
    argv = ["--dropout", str(dropout), "--seed", str(seed), "--hidden", *map(str, hidden)]
    if resample:
        argv.append("--resample-negatives")
    args = parse_args(argv)
    path = CKPT_DIR / f"{run_name(args)}.json"
    if path.exists() and (CKPT_DIR / f"{run_name(args)}.pt").exists():
        with open(path) as f:
            s = json.load(f)
        print(f"[{s['name']}] cached: valid loss {s['best_valid_loss']:.4f}, auc {s['best_valid_auc']:.4f}")
    else:
        s = train(args)
    return {"name": s["name"], "hidden": hidden, "dropout": dropout, "resample_negatives": resample,
            "seed": seed, "best_epoch": s["best_epoch"], "valid_loss": s["best_valid_loss"],
            "valid_auc": s["best_valid_auc"]}


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = [run(h, d, r, 0) for r in GRID_RESAMPLE for h in GRID_HIDDEN for d in GRID_DROPOUT]
    best = min(rows, key=lambda r: r["valid_loss"])
    print(f"best config: hidden={best['hidden']} dropout={best['dropout']} resample={best['resample_negatives']} "
          f"(valid loss {best['valid_loss']:.4f}, auc {best['valid_auc']:.4f})")
    rows += [run(best["hidden"], best["dropout"], best["resample_negatives"], s) for s in EXTRA_SEEDS]
    with open(RESULTS_DIR / "sweep.json", "w") as f:
        json.dump({"runs": rows, "best": best}, f, indent=1)


if __name__ == "__main__":
    main()
