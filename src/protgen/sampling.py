"""The one sampler every method shares.

    tokens = sample(score, num=256, device=device)

`score(tokens, state) -> (logits, state)` is the only thing a method supplies. `tokens` is the
(B,) batch of tokens drawn at the previous step (<BOS> on the first call), `state` is whatever the
method wants to carry along (a GRU hidden state, a pair of them, None), and `logits` is the
(B, vocab_size) score this step is sampled from - already in log space, already including whatever
guidance term the method adds.

Why this file exists: the two guidance methods differ *only* in that term. If each had its own
loop, any difference in the final comparison could be a difference in the sampling code rather
than a difference in the method, and the comparison would not be defensible. Here they share the
seed, the temperature, the legality masking, the stopping rule and the output format, and `score`
is the only thing that varies:

    plain GRU                 lambda t, h: model.step(t, h)
    classifier guidance       base logits + lam * log p(y | prefix + candidate)   (20 candidates)
    classifier-free guidance  (1 + w) * logits(label) - w * logits(<NULL>)

Temperature divides the logits *after* the method has combined them, so a lambda or w sweep is
only comparable at a fixed temperature. Keep temperature=1.0 for the sweeps and say so in the
report.
"""

from pathlib import Path

import pandas as pd
import torch

from protgen.data import AA, total_tokens

PAD, BOS, EOS = 0, 1, 2
MAX_RESIDUES = 127  # the longest sequence in data/, so the longest worth generating
ID_TO_TOKEN = dict(enumerate(total_tokens))


def decode(tokens):
    """Token ids -> residue string. <BOS>, <EOS> and <PAD> are dropped, as in ProteinDataset."""
    residues = set(AA)
    return "".join(token for token in (ID_TO_TOKEN.get(int(t), "") for t in tokens)
                   if token in residues)


@torch.no_grad()
def sample(score, num=256, device="cpu", *, max_length=MAX_RESIDUES, min_length=0,
           temperature=1.0, seed=42):
    """Draw `num` sequences from `score`. Returns (num, steps) token ids, <PAD> after each <EOS>.

    max_length  residues at most, after which one final step gets a chance to emit <EOS>.
    min_length  residues before <EOS> is allowed at all. Forcing a length is a sampling-time
                hack, not a better model: the MLP needed min_length=68 to reach realistic
                lengths and then piled up at the 127 cap. Leave it at 0 unless the report
                explicitly discusses why it was raised.
    seed        fixed, so two methods sampled with the same seed see the same random numbers.
    """
    torch.manual_seed(seed)
    tokens = torch.full((num,), BOS, dtype=torch.long, device=device)
    done = torch.zeros(num, dtype=torch.bool, device=device)
    state, columns = None, []

    for step in range(max_length + 1):
        logits, state = score(tokens, state)
        logits = logits.float().clone() / temperature

        logits[:, [PAD, BOS]] = float("-inf")   # not residues, never legal continuations
        if step < min_length:
            logits[:, EOS] = float("-inf")      # without this, min_length does nothing

        tokens = torch.multinomial(torch.softmax(logits, dim=-1), 1).squeeze(1)
        tokens[done] = PAD  # a sequence that has already stopped emits padding from here on
        done |= tokens == EOS
        columns.append(tokens)
        if bool(done.all()):
            break
    return torch.stack(columns, dim=1)


def save_samples(path, groups, family=None):
    """Write the sample CSV the evaluation expects, and return the frame.

    `groups` is {setting: [sequence, ...]} - one entry per lambda or per w, 256 sequences each.
    The `setting` column is always written, even for a single group, because eval.py groups on it
    and a one-group file is then the same code path as a sweep.

    `family` is the family the whole file was guided towards. eval.py carries unknown columns
    through to eval.csv untouched, so writing it here is what makes "is this sample in the family
    we asked for" answerable later, instead of having to be remembered.
    """
    frame = pd.DataFrame([{"setting": setting, "sequence": sequence}
                          for setting, sequences in groups.items() for sequence in sequences])
    if family is not None:
        frame.insert(1, "family", family)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


if __name__ == "__main__":
    # Self-check with no model behind it: uniform logits, so the loop is the only thing on trial.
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

    # Same seed, same sequences. The whole comparison between the methods rests on this.
    assert torch.equal(tokens, sample(uniform, num=8, min_length=5, seed=0)), "seed not respected"
    print(f"ok: {tokens.shape[1]} steps, lengths {[len(decode(row)) for row in tokens]}")
