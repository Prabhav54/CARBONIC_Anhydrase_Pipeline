"""Figure 6: the docking protocol check.

The point of the figure is the difference between the two bars within each
group, not their absolute height. Without the zinc force field a near-native
pose is still produced, so the "closest of five poses" bars look similar; the
rank-one bars, which are what a user actually sees, do not. Showing both makes
the distinction between sampling and ranking visible in one panel.

A horizontal line marks 2.0 A, the threshold conventionally used to call a
re-docked pose near-native.

Run from the project root (after analysis.e7_docking_check):
    python -m figures.fig6_docking
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

import matplotlib.pyplot as plt

from analysis import ledger
from figures import style

STRUCTURES = [("3HS4", "acetazolamide\nin CA II"),
               ("3MDZ", "ethoxzolamide\nin CA VII")]
NEAR_NATIVE = 2.0


def main():
    style.apply_style()
    e7 = ledger.read("e7_docking_check")["values"]

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(style.SINGLE, 2.5), width_ratios=[1.35, 1.0],
        gridspec_kw={"wspace": 0.52})

    # --- left: RMSD with and without the zinc force field ----------------
    groups, width = np.arange(len(STRUCTURES)), 0.2
    series = [
        ("AutoDock4Zn, rank 1", "redocking", "rank1_rmsd_A", style.BLUE, -1.5),
        ("AutoDock4Zn, closest", "redocking", "closest_pose_rmsd_A", "#9CC3E0", -0.5),
        ("Vina, rank 1", "no_zinc_control", "rank1_rmsd_A", style.VERMILLION, 0.5),
        ("Vina, closest", "no_zinc_control", "closest_pose_rmsd_A", "#F0B189", 1.5),
    ]
    for label, block, key, colour, offset in series:
        values = [e7[block][pdb][key] for pdb, _ in STRUCTURES]
        bars = ax.bar(groups + offset * width, values, width, color=colour,
                      label=label, zorder=3)
        for rect, value in zip(bars, values):
            ax.annotate(f"{value:.2f}", (rect.get_x() + rect.get_width() / 2, value),
                        textcoords="offset points", xytext=(0, 1.5),
                        ha="center", fontsize=5.2)

    ax.axhline(NEAR_NATIVE, color="black", ls="--", lw=0.8, zorder=4)
    ax.annotate("2.0 A, near-native", (1.42, NEAR_NATIVE), fontsize=5.4,
                va="bottom", ha="right")
    ax.set_xticks(groups)
    ax.set_xticklabels([name for _, name in STRUCTURES], fontsize=6.2)
    ax.set_ylabel("RMSD to crystal ligand (A)")
    ax.set_ylim(0, 6.3)
    ax.set_title("(a) pose recovery", loc="left", fontweight="bold", fontsize=7)
    ax.legend(fontsize=5.4, loc="upper left", handlelength=1.0,
              handletextpad=0.35, borderaxespad=0.25, labelspacing=0.25)
    ax.grid(axis="y", color=style.GREY, alpha=0.25, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    # --- right: does the top pose reach the zinc -------------------------
    sweep = {k: v for k, v in e7["zinc_coordination"].items() if "error" not in v}
    names = list(sweep)
    distances = [sweep[k]["min_zinc_distance_A"] for k in names]
    y = np.arange(len(names))[::-1]

    ax2.barh(y, distances, height=0.6, color=style.GREEN, zorder=3)
    ax2.axvline(e7["protocol"]["zinc_contact_cutoff_A"], color="black",
                ls="--", lw=0.8, zorder=4)
    for yi, value in zip(y, distances):
        ax2.annotate(f"{value:.2f}", (value, yi), textcoords="offset points",
                     xytext=(3, 0), va="center", fontsize=5.4)

    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{k}\n{sweep[k]['isoform']}" for k in names],
                        fontsize=5.6)
    ax2.set_xlabel("shortest N to Zn (A)")
    ax2.set_xlim(0, 3.4)
    ax2.set_title("(b) zinc contact", loc="left", fontweight="bold", fontsize=7)
    ax2.annotate(f"{e7['protocol']['zinc_contact_cutoff_A']} A cutoff",
                 (e7["protocol"]["zinc_contact_cutoff_A"], len(names) - 0.4),
                 fontsize=5.2, ha="center", va="bottom")
    ax2.grid(axis="x", color=style.GREY, alpha=0.25, lw=0.5, zorder=0)
    ax2.set_axisbelow(True)

    style.save(fig, "fig6_docking")


if __name__ == "__main__":
    main()
