"""Train the label-conditioned GRU with label dropout (Phase 3).

    uv run python train_cfg.py --epochs 30

Vocabulary is extended past the 23 generative tokens: 23-25 are the family labels, 26 is <NULL>.
The label sits right after <BOS>, so one network learns both p(x|y) and p(x) and no architecture
change is needed. Writes runs/cfg/.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from protgen.data import FAMILIES, IGNORE_INDEX, ProteinDataset
from protgen.models.rnn import ProteinGRU

ROOT = Path(__file__).resolve().parent
LABEL0 = 23
NULL = LABEL0 + len(FAMILIES)
CFG_VOCAB = NULL + 1


def conditioned_batch(x, x_shifted, family, p_drop):
    """[<BOS>, label, residues..., <EOS>] and its targets; the label is never itself predicted."""
    label = LABEL0 + family
    if p_drop:
        drop = torch.rand(len(x), device=x.device) < p_drop
        label = torch.where(drop, torch.full_like(label, NULL), label)
    x_in = torch.cat([x[:, :1], label[:, None], x[:, 1:]], dim=1)
    ignore = torch.full((len(x), 1), IGNORE_INDEX, dtype=x_shifted.dtype, device=x.device)
    return x_in, torch.cat([ignore, x_shifted], dim=1)


def run_epoch(model, loader, device, p_drop, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = count = 0.0
    with torch.set_grad_enabled(training):
        for x, x_shifted, family, _length in loader:
            x, x_shifted = x.to(device), x_shifted.to(device)
            x_in, target = conditioned_batch(x, x_shifted, family.to(device), p_drop)
            loss = F.cross_entropy(model(x_in).flatten(0, 1), target.flatten(),
                                   ignore_index=IGNORE_INDEX)
            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            n = int((target != IGNORE_INDEX).sum())
            loss_sum += float(loss.detach()) * n
            count += n
    return loss_sum / count


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="cfg")
    parser.add_argument("--p-drop", type=float, default=0.15)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(ProteinDataset(ROOT / "data/train.csv"),
                              batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(ProteinDataset(ROOT / "data/val.csv"), batch_size=512)

    model = ProteinGRU(CFG_VOCAB, args.embedding_dim, args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    run_dir = ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}, "
          f"p_drop {args.p_drop}")

    history, best = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = run_epoch(model, train_loader, device, args.p_drop, optimizer)
        cond = run_epoch(model, val_loader, device, 0.0)
        uncond = run_epoch(model, val_loader, device, 1.0)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_cond": cond, "val_uncond": uncond})
        marker = ""
        if cond < best:
            best, marker = cond, "  <- best"
            torch.save(model.state_dict(), run_dir / "model.pt")
        print(f"epoch {epoch:3d}  train {train_loss:.4f}  "
              f"val cond {cond:.4f} (ppl {np.exp(cond):.2f})  "
              f"uncond {uncond:.4f} (ppl {np.exp(uncond):.2f})  "
              f"({time.time() - start:.0f}s){marker}", flush=True)
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    print(f"best conditional val ppl {np.exp(best):.2f}")


if __name__ == "__main__":
    main()
