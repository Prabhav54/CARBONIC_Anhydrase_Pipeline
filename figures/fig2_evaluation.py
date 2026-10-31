"""Figure 2: how the reported accuracy depends on the split and on novelty.

(a) Per-isoform R2 under the molecule-grouped and scaffold-grouped splits, as
    mean across seeds with the spread shown. The isoforms are ordered by the
    amount of data behind them, so the reader can see that the thin isoforms
    are both lower and far more variable.

(b) R2 by tier of each test molecule's maximum Tanimoto similarity to the
    training set, with the number of test rows per tier printed. This is the
    per-molecule half of the reliability story: a per-isoform verdict says
    nothing about how novel the query is.

Run from the project root (after analysis.e2_splits_novelty):
    python -m figures.fig2_evaluation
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

    fig = plt.figure(figsize=(style.DOUBLE, 3.3))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.3)

    # --- panel a ---------------------------------------------------------
    # One row per isoform, the two splits as the two ends of a line. The claim
    # the panel exists to make is about the paired difference within an
    # isoform, and a dumbbell draws that difference as the one long mark on
    # the row. Grouped bars, which this panel used, put the two values side by
    # side and leave the reader to subtract twelve times by eye.
    ax = fig.add_subplot(grid[0, 0])
    y = np.arange(len(labels))[::-1]
    left = -0.75

    for yi, label in zip(y, labels):
        ends = {}
        for regime in ("molecule", "scaffold"):
            rows = regimes[regime]["per_isoform"]
            if label in rows:
                ends[regime] = rows[label]
        if len(ends) < 2:
            continue

        a, b = ends["molecule"]["r2_mean"], ends["scaffold"]["r2_mean"]
        ax.plot([max(a, left), max(b, left)], [yi, yi], color=style.GREY,
                alpha=0.6, lw=1.1, zorder=2)
        for regime, value in (("molecule", a), ("scaffold", b)):
            row = ends[regime]
            # The spread over seeds, drawn as a thin rule behind the marker.
            ax.plot([max(row["r2_min"], left), max(row["r2_max"], left)],
                    [yi, yi], color=style.REGIME_COLOUR[regime], alpha=0.35,
                    lw=3.0, solid_capstyle="butt", zorder=3)
            ax.plot([max(value, left)], [yi], marker="o", markersize=4.4,
                    color=style.REGIME_COLOUR[regime], markeredgecolor="white",
                    markeredgewidth=0.5, zorder=5)

    # CA III's scaffold split reaches below -3, which on a shared axis would
    # squeeze every other isoform into a band a few pixels wide. The axis stops
    # at -0.75 and anything beyond it is marked and labelled with its real
    # value, so the cut hides nothing.
    for yi, label in zip(y, labels):
        for regime in ("molecule", "scaffold"):
            rows = regimes[regime]["per_isoform"]
            if label not in rows or rows[label]["r2_min"] >= left:
                continue
            ax.plot([left + 0.03], [yi], marker="<", markersize=3.6,
                    color=style.REGIME_COLOUR[regime], markeredgecolor="white",
                    markeredgewidth=0.4, zorder=7)
            # Pushed clear of the arrowhead and of the -0.6 gridline, which
            # otherwise runs straight through the digits, and given an opaque
            # white pad so the grid stops at the text.
            ax.annotate(f"{rows[label]['r2_min']:.2f}", (left + 0.05, yi),
                        textcoords="offset points", xytext=(9, 5.5),
                        fontsize=5.4, color=style.REGIME_COLOUR[regime],
                        ha="left", va="bottom", zorder=7,
                        bbox=dict(facecolor="white", edgecolor="none",
                                  pad=1.0, alpha=1.0))

    ax.axvline(0.30, color=style.VERMILLION, lw=0.9, ls="--", zorder=1)
    ax.axvline(0, color="black", lw=0.6, zorder=1)
    ax.set_xlim(left, 0.92)
    ax.set_ylim(-0.8, len(labels) - 0.2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("test $R^2$")
    style.panel(ax, "a", "Accuracy by split")

    handles = [plt.Line2D([], [], ls="", marker="o", ms=4.4,
                          color=style.REGIME_COLOUR[r],
                          label=style.REGIME_LABEL[r])
               for r in ("molecule", "scaffold")]
    handles.append(plt.Line2D([], [], color=style.VERMILLION, ls="--", lw=0.9,
                              label="gate bar $R^2$ = 0.30"))
    # Below the axes: inside, it covered the three thin isoforms, which are
    # the rows the panel is about.
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22),
              ncol=3, handletextpad=0.3, columnspacing=1.0, labelspacing=0.3)
    ax.grid(axis="x", color=style.GREY, alpha=0.25, lw=0.5, zorder=0)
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

        # Counts sit above the upper error-bar cap, clear of both the line and
        # the rotated tick labels below, with a white halo so a gridline does
        # not run through them. The leftmost tier is nudged right as well: its
        # interval is the widest in the panel, so its cap sits against the
        # y-axis spine and the label would straddle it.
        for xi, value, upper, n in zip(xs, values, his, counts):
            ax.annotate(f"n={n:,}", (xi, upper), textcoords="offset points",
                        xytext=(7 if xi == xs[0] else 0, 7),
                        ha="center", fontsize=6.2, color="#333333", zorder=6,
                        bbox=dict(facecolor="white", edgecolor="none",
                                  alpha=0.85, pad=0.8))

        ax.set_xticks(xs)
        ax.set_xticklabels(tiers, rotation=45, ha="right")
        ax.set_xlabel("maximum Tanimoto similarity to training")
        ax.margins(y=0.18)
        ax.set_ylabel("test $R^2$")
        style.panel(ax, "b", "Accuracy by novelty")
        ax.grid(axis="y", color=style.GREY, alpha=0.25, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.axhline(0.30, color=style.VERMILLION, lw=0.9, ls="--", zorder=1)

    style.save(fig, "fig2_evaluation")


if __name__ == "__main__":
    main()
