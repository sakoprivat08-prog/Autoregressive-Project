"""Guided sampling from the GRU: classifier guidance (Phase 2) and CFG (Phase 3).

    uv run python sample_guided.py --method classifier --family HU --strengths 0 0.5 1 2 5
    uv run python sample_guided.py --method cfg        --family HU --strengths 0 0.5 1 2 5

Both go through protgen.sampling.sample, so only the `score` closure differs. Writes
results/sequences/gru_cg.csv or gru_cfg.csv, one `setting` per guidance strength.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from protgen.data import FAMILIES
from protgen.models.classifier import FamilyHead
from protgen.models.rnn import ProteinGRU
from protgen.sampling import EOS, decode, sample, save_samples
from train_cfg import CFG_VOCAB, LABEL0, NULL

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


def cfg_score(model, family, w, device):
    """`score` for the CFG model: (1+w) * log p(x|y) - w * log p(x|<NULL>).

    The label is fed as a token after <BOS> on the first step, so the shared sampler needs no
    knowledge of it. Ids 23-26 are the labels and <NULL>: legal inputs, never legal outputs.
    """
    label = torch.full((1,), LABEL0 + family, device=device)
    null = torch.full((1,), NULL, device=device)

    def score(tokens, state):
        n = len(tokens)
        if state is None:
            _, start = model.step(tokens, None)
            cond_logits, cond = model.step(label.expand(n), start)
            uncond_logits, uncond = model.step(null.expand(n), start)
        else:
            cond, uncond = state
            cond_logits, cond = model.step(tokens, cond)
            uncond_logits, uncond = model.step(tokens, uncond)
        logits = ((1 + w) * torch.log_softmax(cond_logits, dim=-1)
                  - w * torch.log_softmax(uncond_logits, dim=-1))
        logits[:, LABEL0:] = float("-inf")
        return logits, (cond, uncond)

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
    parser.add_argument("--method", default="classifier", choices=("classifier", "cfg"))
    parser.add_argument("--checkpoint", default="runs/gru/model.pt")
    parser.add_argument("--cfg-checkpoint", default="runs/cfg/model.pt")
    parser.add_argument("--head", default="runs/classifier/head.pt")
    parser.add_argument("--family", default="HU", choices=FAMILIES)
    parser.add_argument("--strengths", type=float, nargs="+", default=[0, 0.5, 1, 2, 5],
                        help="lambda for classifier guidance, w for CFG")
    parser.add_argument("--num", type=int, default=256)
    parser.add_argument("--out", help="default: results/sequences/gru_cg|gru_cfg.csv")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    family = FAMILIES.index(args.family)
    tag = "lam" if args.method == "classifier" else "w"
    out = ROOT / (args.out or f"results/sequences/gru_c{'g' if tag == 'lam' else 'fg'}.csv")

    gru = ProteinGRU().to(device)
    gru.load_state_dict(torch.load(ROOT / args.checkpoint, map_location=device,
                                   weights_only=True))
    gru.requires_grad_(False).eval()
    head = FamilyHead(gru.hidden_dim, len(FAMILIES)).to(device)
    head.load_state_dict(torch.load(ROOT / args.head, map_location=device, weights_only=True))
    head.requires_grad_(False).eval()

    cfg_model = None
    if args.method == "cfg":
        cfg_model = ProteinGRU(CFG_VOCAB).to(device)
        cfg_model.load_state_dict(torch.load(ROOT / args.cfg_checkpoint, map_location=device,
                                             weights_only=True))
        cfg_model.requires_grad_(False).eval()

    groups = {}
    print(f"{args.method} guidance towards {args.family} (id {family}) on {device}")
    for strength in args.strengths:
        score = (classifier_score(gru, head, family, strength, device) if cfg_model is None
                 else cfg_score(cfg_model, family, strength, device))
        tokens = sample(score, num=args.num, device=device, temperature=args.temperature,
                        seed=args.seed)
        sequences = [decode(row) for row in tokens.cpu()]
        groups[f"{tag}{strength:g}"] = sequences
        lengths = np.array([len(s) for s in sequences])
        print(f"  {tag} {strength:<5g} length median {np.median(lengths):5.0f}  "
              f"in 68-127 {np.mean((lengths >= 68) & (lengths <= 127)):5.0%}  "
              f"{args.family} {family_agreement(gru, head, sequences, family, device):5.0%}")

    save_samples(out, groups, family=args.family)
    print(f"wrote {sum(len(v) for v in groups.values())} sequences to {out}")


if __name__ == "__main__":
    main()
