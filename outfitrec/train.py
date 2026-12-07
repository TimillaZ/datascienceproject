"""Train the outfit-compatibility MLP (Model 1).

Positives are the outfits users created; negatives are random item mixes (10 per
positive). By default we use the fixed negatives supplied with Polyvore-U; with
--resample-negatives a fresh set of random mixes (uniform over training items of each
category) is drawn every epoch, an idea taken from the "randmix" negative sampling in
lzcn/outfit-recommendation. Loss: binary cross-entropy; optimizer: Adam; early stopping
on validation loss (validation always uses the fixed supplied negatives).

    python -m outfitrec.train --dropout 0.2 --seed 0 [--resample-negatives]
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import CKPT_DIR, FeatureBank, get_device, load_features, load_splits, train_item_stats
from .metrics import auc_score
from .models import CompatMLP, save_model


def labelled(split):
    x = np.concatenate([split.pos[:, 1:], split.neg[:, 1:]])
    y = np.concatenate([np.ones(len(split.pos)), np.zeros(len(split.neg))]).astype(np.float32)
    return x, y


@torch.no_grad()
def evaluate(model, bank, x, y, batch_size=131072):
    model.eval()
    logits = torch.cat([model(bank.gather(x[i : i + batch_size])) for i in range(0, len(x), batch_size)])
    yt = y.to(logits.device)
    loss = F.binary_cross_entropy_with_logits(logits, yt).item()
    return loss, auc_score(logits.cpu().numpy(), y.cpu().numpy())


def run_name(args):
    hidden = "-".join(map(str, args.hidden))
    neg = "_rs" if args.resample_negatives else ""
    return f"mlp_h{hidden}_do{args.dropout:g}_wd{args.weight_decay:g}{neg}_s{args.seed}"


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = get_device()

    splits = load_splits()
    feats = load_features()
    bank = FeatureBank(feats, device)
    mean, std = train_item_stats(feats, splits["train"].pos)

    x_tr, y_tr = labelled(splits["train"])
    x_va, y_va = labelled(splits["valid"])
    x_tr, y_tr = torch.as_tensor(x_tr, device=device), torch.as_tensor(y_tr, device=device)
    x_va, y_va = torch.as_tensor(x_va, device=device), torch.as_tensor(y_va)
    n_pos = len(splits["train"].pos)
    pools = [torch.as_tensor(np.unique(splits["train"].pos[:, 1 + c]), device=device) for c in range(3)]
    # fixed subset of training data, scored in eval mode, to compare train vs. valid loss fairly
    sub = torch.as_tensor(rng.choice(len(x_tr), size=len(x_va), replace=False), device=device)
    x_trsub, y_trsub = x_tr[sub], y_tr[sub].cpu()

    model = CompatMLP(mean, std, hidden=args.hidden, dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    name = run_name(args)
    print(f"[{name}] {sum(p.numel() for p in model.parameters()):,} params, "
          f"{len(x_tr):,} train / {len(x_va):,} valid outfits on {device}")
    history, best, best_state, bad_epochs = [], float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        if args.resample_negatives:  # fresh random mixes for this epoch
            n_neg = len(x_tr) - n_pos
            x_tr[n_pos:] = torch.stack([p[torch.randint(len(p), (n_neg,), device=device)] for p in pools], 1)
        perm = torch.randperm(len(x_tr), device=device)
        running, n = 0.0, 0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i : i + args.batch_size]
            loss = F.binary_cross_entropy_with_logits(model(bank.gather(x_tr[idx])), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.item() * len(idx)
            n += len(idx)
        tr_loss, tr_auc = evaluate(model, bank, x_trsub, y_trsub)
        va_loss, va_auc = evaluate(model, bank, x_va, y_va)
        history.append({"epoch": epoch, "running_train_loss": running / n, "train_loss": tr_loss,
                        "train_auc": tr_auc, "valid_loss": va_loss, "valid_auc": va_auc})
        print(f"  epoch {epoch:2d}  train {tr_loss:.4f} (auc {tr_auc:.4f})  "
              f"valid {va_loss:.4f} (auc {va_auc:.4f})  {time.time() - t0:.1f}s")
        if va_loss < best - 1e-5:
            best, bad_epochs = va_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"  early stop: no valid-loss improvement for {args.patience} epochs")
                break

    model.load_state_dict(best_state)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"name": name, "args": vars(args), "best_epoch": best_epoch,
               "best_valid_loss": best, "best_valid_auc": history[best_epoch - 1]["valid_auc"],
               "history": history}
    save_model(model, CKPT_DIR / f"{name}.pt", extra=summary)
    with open(CKPT_DIR / f"{name}.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"  best epoch {best_epoch}: valid loss {best:.4f}, auc {summary['best_valid_auc']:.4f}")
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hidden", type=int, nargs="+", default=[512, 256])
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resample-negatives", action="store_true",
                   help="draw new random-mix negatives every epoch instead of the fixed supplied ones")
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
