"""Family membership against structural quality as guidance gets stronger.

    uv run python eval/tradeoff.py
"""

import numpy as np

import argparse
from pathlib import Path

import matplotlib
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from protgen.data import AA, FAMILIES
from protgen.models.classifier import FamilyHead
from protgen.models.rnn import ProteinGRU

ROOT = Path(__file__).resolve().parents[1]
BOS, EOS = 1, 2
VOCAB = {residue: i + EOS + 1 for i, residue in enumerate(AA)}
METHODS = {"classifier guidance": (["gru_cg", "gru_cg_hi"], "lam", r"$\lambda$"),
           "classifier-free guidance": (["gru_cfg_null", "gru_cfg", "gru_cfg_hi"], "w", "$w$")}


@torch.no_grad()
def membership(gru, head, sequences, family, device):
    hits = 0
    for seq in sequences:
        if not seq:
            continue
        x = torch.tensor([[BOS] + [VOCAB[r] for r in seq]], device=device)
        hits += int(head(gru.encode(x))[0, -1].argmax() == family)
    return hits / max(len(sequences), 1)


def plddt_by_setting(name):
    path = ROOT / "results/eval" / name / "summary.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path).set_index("setting")
    if "mean_plddt" not in table:
        return {}
    return table["mean_plddt"].to_dict()


def control_plddt(name):
    values = plddt_by_setting(name)
    return next(iter(values.values()), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="runs/gru/model.pt")
    parser.add_argument("--head", default="runs/classifier/head.pt")
    parser.add_argument("--family", default="HU", choices=FAMILIES)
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

    rows = []
    for label, (names, prefix, _axis) in METHODS.items():
        for name in names:
            samples = ROOT / "results/sequences" / f"{name}.csv"
            if not samples.exists():
                print(f"skipping {name}: no {samples.name}")
                continue
            plddt = plddt_by_setting(name)
            for setting, group in pd.read_csv(samples).groupby("setting", sort=False):
                rows.append({"method": label, "setting": setting,
                             "strength": float(setting[len(prefix):]),
                             "membership": membership(gru, head, group["sequence"].tolist(),
                                                      family, device),
                             "mean_plddt": plddt.get(setting, float("nan"))})
    table = pd.DataFrame(rows).sort_values(["method", "strength"])

    out_csv = ROOT / "results/eval/tradeoff.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    print(table.to_string(index=False))

    real, shuffled = control_plddt("control_real"), control_plddt("control_shuffled")
    fig, axes = plt.subplots(1, len(METHODS), figsize=(9.5, 3.8), sharey=True)
    for ax, (label, (_names, _prefix, axis)) in zip(axes, METHODS.items()):
        part = table[table["method"] == label]
        if part.empty:
            continue
        x = np.arange(len(part))
        blue = ax.plot(x, part["membership"], "o-", color="tab:blue",
                label=f"P({args.family})")
        ax.set(xlabel=f"guidance strength {axis}", ylim=(0, 1.05), title=label)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s:g}" for s in part["strength"]])
        twin = ax.twinx()
        red = twin.plot(x, part["mean_plddt"], "s--", color="tab:red", label="mean pLDDT")
        twin.set_ylim(0, 100)
        for value, text in ((real, "natural pLDDT"), (shuffled, "shuffled pLDDT")):
            if value is not None:
                twin.axhline(value, ls=":", lw=1, color="tab:red", alpha=0.5)
                twin.text(x.max(), value + 1.5, text, fontsize=7, ha="right",
                          color="tab:red", alpha=0.8)
        if ax is axes[-1]:
            twin.set_ylabel("mean pLDDT", color="tab:red")
            ax.legend(blue + red, [line.get_label() for line in blue + red],
                      loc="lower right", fontsize=8)
        else:
            twin.set_yticklabels([])
    axes[0].set_ylabel(f"fraction classified {args.family}", color="tab:blue")
    fig.tight_layout()
    out = ROOT / "results/figures/tradeoff.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"wrote {out.relative_to(ROOT)} and {out_csv.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
