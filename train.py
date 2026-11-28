"""Train one autoregressive model, keep the best-validation checkpoint, and sample from it.

    uv run python train.py --model gru --name gru_h256 --epochs 20
    uv run python train.py --model mlp --name mlp_h256 --context-size 3

Writes runs/<name>/ (checkpoint + loss history, gitignored) and results/sequences/<name>.csv
(the samples, ready for eval/eval.py). The test split is never touched here.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.models.mlp import ProteinMLP
from protgen.models.rnn import ProteinGRU

ROOT = Path(__file__).resolve().parent
PAD, BOS, EOS = 0, 1, 2


def build_model(args, vocab_size):
    if args.model == "mlp":
        return ProteinMLP(vocab_size, args.embedding_dim, args.hidden_dim, args.context_size)
    return ProteinGRU(vocab_size, args.embedding_dim, args.hidden_dim, args.num_layers,
                      dropout=args.dropout)


def run_epoch(model, loader, device, optimizer=None):
    """One pass over `loader`; trains when an optimizer is given. Returns loss per residue."""
    training = optimizer is not None
    model.train(training)
    loss_sum, token_count = 0.0, 0
    with torch.set_grad_enabled(training):
        for x, target, _family, _length in loader:
            x, target = x.to(device), target.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(),
                                   ignore_index=IGNORE_INDEX)
            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # RNNs can blow up
                optimizer.step()
            # Weight by real tokens, so the smaller last batch does not count extra.
            n = int((target != IGNORE_INDEX).sum())
            loss_sum += loss.item() * n
            token_count += n
    return loss_sum / token_count


@torch.no_grad()
def generate(model, num_sequences, device, max_length=127, temperature=1.0):
    """Sample token by token. Returns (batch, steps) token ids, <PAD> after each <EOS>.

    The whole prefix is fed back every step, so any model works unchanged (MLP, RNN,
    transformer). O(length^2) work, fine for length <= 128; switch to
    ProteinGRU.step() (carries the hidden state) if sampling ever gets slow.
    """
    model.eval()
    seq = torch.full((num_sequences, 1), BOS, dtype=torch.long, device=device)
    done = torch.zeros(num_sequences, dtype=torch.bool, device=device)
    for _ in range(max_length + 1):  # up to 127 residues, then a final <EOS>
        logits = model(seq)[:, -1] / temperature
        logits[:, [PAD, BOS]] = float("-inf")  # never legal continuations
        next_token = torch.multinomial(torch.softmax(logits, dim=-1), 1).squeeze(1)
        next_token[done] = PAD
        done |= next_token == EOS
        seq = torch.cat([seq, next_token[:, None]], dim=1)
        if done.all():
            break
    return seq


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("mlp", "gru"), required=True)
    parser.add_argument("--name", required=True, help="run name: runs/<name>/, results/sequences/<name>.csv")
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=1, help="GRU layers (1 = notebook model)")
    parser.add_argument("--dropout", type=float, default=0.1, help="GRU dropout")
    parser.add_argument("--context-size", type=int, default=3, help="MLP context window")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-samples", type=int, default=256, help="match the controls")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = ProteinDataset(ROOT / "data/train.csv")
    val_data = ProteinDataset(ROOT / "data/val.csv")
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=512)

    model = build_model(args, train_data.vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    run_dir = ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "model.pt"
    print(f"{args.model} on {device}, {sum(p.numel() for p in model.parameters()):,} parameters")

    history, best_val = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = run_epoch(model, train_loader, device, optimizer)
        val_loss = run_epoch(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        marker = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), checkpoint)
            marker = "  <- best"
        print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"ppl {np.exp(val_loss):.2f}  ({time.time() - start:.0f}s){marker}", flush=True)
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    torch.manual_seed(args.seed)
    tokens = generate(model, args.num_samples, device, temperature=args.temperature)
    sequences = [train_data.decode(row) for row in tokens.cpu()]
    out = ROOT / "results/sequences" / f"{args.name}.csv"
    pd.DataFrame({"setting": args.name, "sequence": sequences}).to_csv(out, index=False)
    lengths = np.array([len(s) for s in sequences])
    print(f"best val ppl {np.exp(best_val):.2f}; wrote {len(sequences)} samples to "
          f"{out.relative_to(ROOT)} (length median {np.median(lengths):.0f}, "
          f"{np.mean((lengths >= 68) & (lengths <= 127)):.0%} within 68-127)")


if __name__ == "__main__":
    main()
