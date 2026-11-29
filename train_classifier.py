"""Train the family classifier on the frozen GRU's hidden states.

    uv run python train_classifier.py --epochs 5
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from protgen.data import FAMILIES, ProteinDataset
from protgen.models.classifier import FamilyHead
from protgen.models.rnn import ProteinGRU

ROOT = Path(__file__).resolve().parent
PAD = 0


def position_weights(mask, lengths):
    return mask.float()


def run_epoch(gru, head, loader, device, optimizer=None):
    head.train(optimizer is not None)
    loss_sum = weight_sum = correct = seen = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for x, _shifted, family, length in loader:
            x, family = x.to(device), family.to(device)
            mask = x != PAD
            logits = head(gru.encode(x))
            target = family[:, None].expand(mask.shape)
            ce = F.cross_entropy(logits.flatten(0, 1), target.flatten(),
                                 reduction="none").view(mask.shape) * mask
            weights = position_weights(mask, length.to(device)) * mask
            loss = (ce * weights).sum() / weights.sum().clamp(min=1e-8)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total = float(weights.sum())
            loss_sum += float(loss.detach()) * total
            weight_sum += total
            correct += float(((logits.argmax(-1) == target) & mask).sum())
            seen += float(mask.sum())
    return loss_sum / weight_sum, correct / seen


@torch.no_grad()
def accuracy_curve(gru, head, data, device, bins=10):
    head.eval()
    hits, counts = np.zeros(bins), np.zeros(bins)
    clean_hits = clean_total = 0
    for x, _shifted, family, length in DataLoader(data, batch_size=512):
        x, family = x.to(device), family.to(device)
        ok = (head(gru.encode(x)).argmax(-1) == family[:, None]).cpu().numpy()
        for row, n in enumerate(length.tolist()):
            for t in range(1, n + 1):
                b = min(bins - 1, int(bins * t / n))
                counts[b] += 1
                hits[b] += ok[row, t]
            clean_hits += int(ok[row, n + 1])
            clean_total += 1
    return hits / counts, clean_hits / clean_total


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="runs/gru/model.pt")
    parser.add_argument("--name", default="classifier")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = ProteinDataset(ROOT / "data/train.csv")
    val_data = ProteinDataset(ROOT / "data/val.csv")

    gru = ProteinGRU().to(device)
    gru.load_state_dict(torch.load(ROOT / args.checkpoint, map_location=device,
                                   weights_only=True))
    gru.requires_grad_(False).eval()
    head = FamilyHead(gru.hidden_dim, len(FAMILIES)).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=args.lr)
    print(f"frozen GRU + {sum(p.numel() for p in head.parameters()):,}-parameter head on {device}")

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=512)
    run_dir = ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    best = 0.0
    for e in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(gru, head, train_loader, device, optimizer)
        val_loss, val_acc = run_epoch(gru, head, val_loader, device)
        marker = ""
        if val_acc > best:
            best, marker = val_acc, "  <- best"
            torch.save(head.state_dict(), run_dir / "head.pt")
        print(f"epoch {e:2d}  train {train_loss:.4f}/{train_acc:.3f}  "
              f"val {val_loss:.4f}/{val_acc:.3f}{marker}", flush=True)

    head.load_state_dict(torch.load(run_dir / "head.pt", map_location=device, weights_only=True))
    curve, clean = accuracy_curve(gru, head, val_data, device, args.bins)
    centres = (np.arange(args.bins) + 0.5) / args.bins

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(centres, curve, "o-", label="partial prefix")
    ax.axhline(clean, ls="--", c="gray", label=f"full sequence ({clean:.3f})")
    ax.axhline(1 / len(FAMILIES), ls=":", c="red", label="chance")
    ax.set(xlabel="fraction of sequence seen", ylabel="accuracy", ylim=(0, 1.02))
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = ROOT / "results/figures/predictor_accuracy.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)

    table = ROOT / "results/eval/predictor_accuracy.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"fraction_seen": np.append(centres, np.nan),
                  "accuracy": np.append(curve, clean),
                  "kind": ["partial"] * args.bins + ["clean"]}).to_csv(table, index=False)
    print(f"clean {clean:.3f}; partial by decile {np.round(curve, 3).tolist()}")
    print(f"wrote {out.relative_to(ROOT)} and {table.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
