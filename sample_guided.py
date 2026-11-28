"""Classifier-guided sampling from the frozen GRU (Phase 2).

    uv run python sample_guided.py --family HU --lambdas 0 0.5 1 2 5

Writes results/sequences/gru_cg.csv, one `setting` per lambda.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from protgen.data import FAMILIES
from protgen.models.classifier import FamilyHead
from protgen.models.rnn import ProteinGRU
from protgen.sampling import EOS, decode, sample, save_samples

ROOT = Path(__file__).resolve().parent
CANDIDATES = torch.arange(EOS, 23)  # <EOS> and the 20 residues: every legal continuation


def classifier_score(gru, head, family, lam, device):
    """`score` for protgen.sampling.sample: base logits + lam * log p(family | x<=i, candidate)."""
    cands = CANDIDATES.to(device)
    k = len(cands)

    def score(tokens, state):
        logits, hidden = gru.step(tokens, state)
        if lam:
            n = len(tokens)
            _, after = gru.step(cands.repeat(n), hidden.repeat_interleave(k, dim=1))
            logits = logits.clone()
            logits[:, EOS:] += lam * head.log_prob(after[-1], family).view(n, k)
        return logits, hidden

    return score


@torch.no_grad()
def family_agreement(gru, head, sequences, family, device):
    """Fraction of sequences the classifier assigns to `family`, read at the last residue."""
    from protgen.data import AA

    vocab = {residue: i + EOS + 1 for i, residue in enumerate(AA)}
    hits = 0
    for seq in sequences:
        if not seq:
            continue
        x = torch.tensor([[1] + [vocab[r] for r in seq]], device=device)
        hits += int(head(gru.encode(x))[0, -1].argmax() == family)
    return hits / max(len(sequences), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="runs/gru/model.pt")
    parser.add_argument("--head", default="runs/classifier/head.pt")
    parser.add_argument("--family", default="HU", choices=FAMILIES)
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0, 0.5, 1, 2, 5])
    parser.add_argument("--num", type=int, default=256)
    parser.add_argument("--out", default="results/sequences/gru_cg.csv")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    family = FAMILIES.index(args.family)

    gru = ProteinGRU().to(device)
    gru.load_state_dict(torch.load(ROOT / args.checkpoint, map_location=device,
                                   weights_only=True))
    gru.requires_grad_(False).eval()
    head = FamilyHead(gru.hidden_dim, len(FAMILIES)).to(device)
    head.load_state_dict(torch.load(ROOT / args.head, map_location=device, weights_only=True))
    head.requires_grad_(False).eval()

    groups = {}
    print(f"guiding towards {args.family} (id {family}) on {device}")
    for lam in args.lambdas:
        score = classifier_score(gru, head, family, lam, device)
        tokens = sample(score, num=args.num, device=device, temperature=args.temperature,
                        seed=args.seed)
        sequences = [decode(row) for row in tokens.cpu()]
        groups[f"lam{lam:g}"] = sequences
        lengths = np.array([len(s) for s in sequences])
        print(f"  lambda {lam:<5g} length median {np.median(lengths):5.0f}  "
              f"in 68-127 {np.mean((lengths >= 68) & (lengths <= 127)):5.0%}  "
              f"{args.family} {family_agreement(gru, head, sequences, family, device):5.0%}")

    out = ROOT / args.out
    save_samples(out, groups, family=args.family)
    print(f"wrote {sum(len(v) for v in groups.values())} sequences to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
