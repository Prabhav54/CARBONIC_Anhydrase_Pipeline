"""Figure 3: how the reported accuracy depends on the split and on novelty.

(a) Per-isoform R2 under the molecule-grouped and scaffold-grouped splits, as
    mean across seeds with the spread shown. The isoforms are ordered by the
    amount of data behind them, so the reader can see that the thin isoforms
    are both lower and far more variable.

(b) R2 by tier of each test molecule's maximum Tanimoto similarity to the
    training set, with the number of test rows per tier printed. This is the
    per-molecule half of the reliability story: a per-isoform verdict says
    nothing about how novel the query is.

Run from the project root (after analysis.e2_splits_novelty):
    python -m figures.fig3_evaluation
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

import matplotlib.pyplot as plt

from analysis import common, ledger
from figures import style


def main():
    style.apply_style()
    e2 = ledger.read("e2_splits_novelty")["values"]
    e1 = ledger.read("e1_data_audit")["values"]

    regimes = e2["regimes"]
    if "molecule" not in regimes or "scaffold" not in regimes:
        print("E2 has not been run for both splits yet")
        return

    # Order isoforms by how much data stands behind them, largest first.
    labels = [l for l in style.ISOFORM_ORDER if l in regimes["molecule"]["per_isoform"]]
    labels.sort(key=lambda l: -e1["per_isoform"][l]["pairs"])

    fig = plt.figure(figsize=(style.DOUBLE, 2.8))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.3)

    # --- panel a ---------------------------------------------------------
    ax = fig.add_subplot(grid[0, 0])
    x = np.arange(len(labels))
    width = 0.38

    for offset, regime in ((-width / 2, "molecule"), (width / 2, "scaffold")):
        rows = regimes[regime]["per_isoform"]
        means = np.array([rows[l]["r2_mean"] if l in rows else np.nan for l in labels],
                         dtype=float)
        lows = np.array([rows[l]["r2_min"] if l in rows else np.nan for l in labels],
                        dtype=float)
        highs = np.array([rows[l]["r2_max"] if l in rows else np.nan for l in labels],
                         dtype=float)
        err = np.vstack([means - lows, highs - means])
        ax.bar(x + offset, means, width, color=style.REGIME_COLOUR[regime],
               label=style.REGIME_LABEL[regime], zorder=3)
        ax.errorbar(x + offset, means, yerr=err, fmt="none", ecolor="black",
                    elinewidth=0.7, capsize=1.8, zorder=4)

    ax.axhline(0.30, color=style.VERMILLION, lw=0.9, ls="--", zorder=2)
    ax.axhline(0, color="black", lw=0.6)

    # CA III's scaffold-split range reaches below -3, which would flatten every
    # other isoform into a band a few pixels tall. The axis is cut and the
    # isoforms that run past it are labelled with their actual minimum, so the
    # cut hides nothing.
    bottom = -0.65
    ax.set_ylim(bottom, 0.92)

    for offset, regime in ((-width / 2, "molecule"), (width / 2, "scaffold")):
        rows = regimes[regime]["per_isoform"]
        for xi, label in zip(x, labels):
            if label not in rows:
                continue
            low = rows[label]["r2_min"]
            if low < bottom:
                # The bar is drawn across this whole region, so the value needs
                # to sit on an opaque patch and above the bar in z-order, or it
                # is overprinted by the bar and unreadable (which it was).
                ax.plot([xi + offset], [bottom + 0.035], marker="v",
                        markersize=3.4, color=style.REGIME_COLOUR[regime],
                        markeredgecolor="white", markeredgewidth=0.4, zorder=7)
                ax.annotate(f"{low:.2f}", (xi + offset, bottom + 0.035),
                            textcoords="offset points", xytext=(0, 6),
                            fontsize=5.4, color=style.REGIME_COLOUR[regime],
                            ha="center", va="bottom", zorder=7,
                            bbox=dict(facecolor="white", edgecolor="none",
                                      pad=0.8, alpha=0.95))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90)
    ax.set_ylabel("test $R^2$")
    style.panel(ax, "a", "Accuracy by split")
    # The gate bar goes in the legend rather than as text on the panel, where
    # it landed on top of the bars.
    handles, legend_labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=style.VERMILLION, ls="--", lw=0.9))
    legend_labels.append("gate bar $R^2$ = 0.30")
    ax.legend(handles, legend_labels, loc="lower left", ncol=1)
    ax.grid(axis="y", color=style.GREY, alpha=0.25, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    # --- panel b ---------------------------------------------------------
    ax = fig.add_subplot(grid[0, 1])
    novelty = e2.get("novelty")
    if novelty:
        tiers = [t for t in common.TIER_LABELS if novelty["tiers"].get(t, {}).get("n_pooled")]
        values = [novelty["tiers"][t]["r2_pooled"] for t in tiers]
        los = [novelty["tiers"][t]["r2_ci"][0] for t in tiers]
        his = [novelty["tiers"][t]["r2_ci"][1] for t in tiers]
        counts = [novelty["tiers"][t]["n_pooled"] for t in tiers]

        xs = np.arange(len(tiers))
        err = np.vstack([np.array(values) - np.array(los),
                         np.array(his) - np.array(values)])
        ax.errorbar(xs, values, yerr=err, fmt="o", color=style.BLUE,
                    ecolor=style.BLUE, elinewidth=0.9, capsize=2.2,
                    markersize=3.4, zorder=3)
        ax.plot(xs, values, color=style.BLUE, lw=0.9, zorder=2)

        # Counts sit above each point, clear of both the line and the rotated
        # tick labels below.
        for xi, value, upper, n in zip(xs, values, his, counts):
            ax.annotate(f"n={n:,}", (xi, upper), textcoords="offset points",
                        xytext=(0, 4), ha="center", fontsize=5.8,
                        color=style.GREY)

        ax.set_xticks(xs)
        ax.set_xticklabels(tiers, rotation=45, ha="right")
        ax.set_xlabel("maximum Tanimoto similarity to training")
        ax.margins(y=0.14)
        ax.set_ylabel("test $R^2$")
        style.panel(ax, "b", "Accuracy by novelty")
        ax.grid(axis="y", color=style.GREY, alpha=0.25, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.axhline(0.30, color=style.VERMILLION, lw=0.9, ls="--", zorder=1)

    style.save(fig, "fig3_evaluation")


if __name__ == "__main__":
    main()
