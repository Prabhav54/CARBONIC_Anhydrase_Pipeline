"""Figure 4: the paper's main figure. Is a per-isoform verdict stable?

One row per isoform. Each row shows the distribution of test R2 across repeated
molecule-grouped splits as a strip of points with a box, against the 0.30 bar
the deployed gate uses. An isoform whose distribution straddles that line has a
verdict decided by which split happened to be drawn, which is the finding the
paper rests on.

The right-hand axis prints the median number of held-out molecules each R2 was
computed from, because that is the quantity the deployed rule ignores and the
reason an isoform can pass on very thin evidence.

Isoforms whose verdict changes under the chosen replacement rule are marked.

Run from the project root (after analysis.e4_gate_stability):
    python -m figures.fig4_gate
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

import matplotlib.pyplot as plt

from analysis import ledger
from figures import style


def main():
    style.apply_style()
    e4 = ledger.read("e4_gate_stability")["values"]

    draws = e4["draws_molecule"]
    dist = e4["distribution_molecule"]
    bar = e4["r2_bar"]
    chosen_name = e4.get("chosen_rule")
    chosen = e4["rules_molecule"].get(chosen_name, {}).get("per_isoform", {})
    deployed = e4.get("deployed_single_split_verdicts", {})

    labels = [l for l in style.ISOFORM_ORDER if l in dist]
    # Weakest mean R2 at the bottom, so the unstable isoforms group together.
    labels.sort(key=lambda l: dist[l]["r2_mean"])

    fig, ax = plt.subplots(figsize=(style.DOUBLE, 3.6))
    rng = np.random.default_rng(0)

    for i, label in enumerate(labels):
        values = np.array([d["r2"] for d in draws[label] if d["r2"] is not None])
        straddles = dist[label]["straddles_the_bar"]
        colour = style.VERMILLION if straddles else style.BLUE

        jitter = rng.uniform(-0.17, 0.17, size=len(values))
        ax.scatter(values, np.full(len(values), i) + jitter, s=7,
                   color=colour, alpha=0.55, linewidths=0, zorder=3)

        box = ax.boxplot([values], positions=[i], vert=False, widths=0.52,
                         showfliers=False, patch_artist=True, zorder=2)
        for patch in box["boxes"]:
            patch.set(facecolor="white", edgecolor=colour, linewidth=0.9, alpha=0.9)
        for part in ("whiskers", "caps", "medians"):
            for item in box[part]:
                item.set(color=colour, linewidth=0.9)

    ax.axvline(bar, color="black", lw=1.0, ls="--", zorder=4)
    ax.text(bar + 0.012, len(labels) - 0.35, f"deployed bar $R^2$ = {bar:.2f}",
            fontsize=6.5, va="top")

    ax.set_yticks(range(len(labels)))
    ticklabels = []
    for label in labels:
        was = deployed.get(label, {}).get("verdict")
        now = chosen.get(label, {}).get("majority_verdict")
        mark = " +" if (was and now and was != now) else ""
        ticklabels.append(label + mark)
    ax.set_yticklabels(ticklabels)
    ax.set_xlabel("test $R^2$ over "
                  f"{e4['n_splits_molecule']} repeated molecule-grouped splits")
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.grid(axis="x", color=style.GREY, alpha=0.25, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    # Right-hand axis: the held-out size each verdict rests on.
    right = ax.twinx()
    right.set_ylim(ax.get_ylim())
    right.set_yticks(range(len(labels)))
    right.set_yticklabels([f"{dist[l]['n_test_molecules_mean']:,.0f}" for l in labels],
                          fontsize=6.5)
    right.set_ylabel("held-out molecules (mean)", fontsize=7)
    right.spines["top"].set_visible(False)
    right.tick_params(length=0)

    handles = [
        plt.Line2D([], [], marker="o", ls="", color=style.VERMILLION, markersize=4,
                   label="verdict depends on the split"),
        plt.Line2D([], [], marker="o", ls="", color=style.BLUE, markersize=4,
                   label="verdict stable across splits"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=6.5)

    if any(t.endswith(" +") for t in ticklabels):
        ax.text(0.0, -0.13, "+ verdict changes under the chosen rule "
                            f"({chosen_name})", transform=ax.transAxes,
                fontsize=6, color=style.GREY)

    style.save(fig, "fig4_gate")


if __name__ == "__main__":
    main()
