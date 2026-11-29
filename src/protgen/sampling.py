"""Shared sampler. A method supplies score(tokens, state) -> (logits, state)."""

from pathlib import Path

import pandas as pd
import torch

from protgen.data import AA, total_tokens

PAD, BOS, EOS = 0, 1, 2
MAX_RESIDUES = 127
ID_TO_TOKEN = dict(enumerate(total_tokens))


def decode(tokens):
    residues = set(AA)
    return "".join(token for token in (ID_TO_TOKEN.get(int(t), "") for t in tokens)
                   if token in residues)


@torch.no_grad()
def sample(score, num=256, device="cpu", *, max_length=MAX_RESIDUES, min_length=0,
           temperature=1.0, seed=42):
    torch.manual_seed(seed)
    tokens = torch.full((num,), BOS, dtype=torch.long, device=device)
    done = torch.zeros(num, dtype=torch.bool, device=device)
    state, columns = None, []

    for step in range(max_length + 1):
        logits, state = score(tokens, state)
        logits = logits.float().clone() / temperature

        logits[:, [PAD, BOS]] = float("-inf")
        if step < min_length:
            logits[:, EOS] = float("-inf")

        tokens = torch.multinomial(torch.softmax(logits, dim=-1), 1).squeeze(1)
        tokens[done] = PAD
        done |= tokens == EOS
        columns.append(tokens)
        if bool(done.all()):
            break
    return torch.stack(columns, dim=1)


def save_samples(path, groups, family=None):
    frame = pd.DataFrame([{"setting": setting, "sequence": sequence}
                          for setting, sequences in groups.items() for sequence in sequences])
    if family is not None:
        frame.insert(1, "family", family)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


if __name__ == "__main__":
    def uniform(tokens, state):
        return torch.zeros(len(tokens), len(total_tokens)), None

    tokens = sample(uniform, num=8, min_length=5, seed=0)
    assert tokens.shape[0] == 8, tokens.shape

    for row in tokens:
        stop = (row == EOS).nonzero().flatten()
        body = row[:int(stop[0])] if len(stop) else row
        assert not ((body == PAD) | (body == BOS)).any(), "<PAD>/<BOS> generated inside a sequence"
        if len(stop):
            assert (row[int(stop[0]) + 1:] == PAD).all(), "a token after <EOS>"
    assert not (tokens[:, :5] == EOS).any(), "<EOS> before min_length=5"

    assert torch.equal(tokens, sample(uniform, num=8, min_length=5, seed=0)), "seed not respected"
    print(f"ok: {tokens.shape[1]} steps, lengths {[len(decode(row)) for row in tokens]}")
