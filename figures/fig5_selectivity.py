"""Figure 5: predicting measured selectivity, against the baselines.

Only the pairs where the shared model beat every baseline under the
scaffold-grouped split are shown, which is the set the pre-registered decision
rule selected. The baselines are what makes this readable: a Spearman of 0.5
means little on its own, and a great deal next to what a nearest-neighbour
lookup of the same data achieves.

The constant baseline is absent by necessity rather than by choice. It predicts
one value for every molecule, so it has no rank correlation at all; it is
compared on mean absolute error instead, and the caption says so.

Run from the project root (after analysis.e6_selectivity):
    python -m figures.fig5_selectivity
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

import matplotlib.pyplot as plt

from analysis import ledger
from figures import style

SERIES = [
    ("shared", "shared model", style.BLUE, "o"),
    ("per_isoform", "independent per-isoform models", style.GREEN, "s"),
    ("neighbour", "nearest training neighbour", style.ORANGE, "^"),
]


def main():
    style.apply_style()
    e6 = ledger.read("e6_selectivity")["values"]
    survivors = e6["verdicts"]["pairs_where_shared_beats_all_baselines_scaffold_split"]
    if not survivors:
        print("no pair survived the decision rule; figure 5 is not drawn")
        return

    pairs = sorted(survivors,
                   key=lambda k: -e6["pairs"][k]["n_test_shared_mean"])
    labels = [k.split("|")[0].replace(" minus ", " vs ") for k in pairs]
    y = np.arange(len(pairs))[::-1]

    fig, ax = plt.subplots(figsize=(style.SINGLE, 0.42 * len(pairs) + 1.15))

    for name, pretty, colour, marker in SERIES:
        values, rows = [], []
        for yi, key in zip(y, pairs):
            entry = e6["pairs"][key]["spearman"].get(name)
            if entry is None:
                continue
            values.append(entry["mean"])
            rows.append(yi)
        ax.scatter(values, rows, s=18, color=colour, marker=marker,
                   label=pretty, zorder=3, linewidths=0)

    # A line joining each pair's baselines to the shared model, so the gap is
    # read as a gap rather than as three unrelated points.
    for yi, key in zip(y, pairs):
        entry = e6["pairs"][key]["spearman"]
        present = [entry[n]["mean"] for n, _, _, _ in SERIES if n in entry]
        if len(present) > 1:
            ax.plot([min(present), max(present)], [yi, yi], color=style.GREY,
                    lw=0.7, alpha=0.6, zorder=2)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlabel("Spearman, predicted vs measured difference in pAffinity")
    ax.set_xlim(0, 0.72)
    ax.set_ylim(-0.8, len(pairs) - 0.2)
    ax.grid(axis="x", color=style.GREY, alpha=0.25, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6.2,
              ncol=1, handletextpad=0.3)

    # The number of shared held-out molecules each row rests on.
    for yi, key in zip(y, pairs):
        n = e6["pairs"][key]["n_test_shared_mean"]
        ax.annotate(f"n={n:,.0f}", (0.705, yi), ha="right", va="center",
                    fontsize=5.6, color=style.GREY)

    style.save(fig, "fig5_selectivity")


if __name__ == "__main__":
    main()
