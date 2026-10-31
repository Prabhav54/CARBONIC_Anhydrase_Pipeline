"""Figure 1: what the training set contains, and how much it shares.

Two panels, both from E1 in the ledger.

(a) Pairs per isoform, as a dot plot on a log x axis. The counts span 103 to
    8,353, so a linear axis renders the eight smaller isoforms as invisible
    stubs; but a bar on a log axis encodes the value in a length whose zero is
    arbitrary and whose proportions are wrong, and this panel used to stack a
    second quantity inside that length, which compounds the error. A dot has no
    length to misread, and the measurement-type split it used to carry is in
    Table 1, where the counts can be read exactly. The two isoforms the
    deployed gate withholds are marked, so the reader can see that withholding
    tracks data volume only partly: CA XIII is thinner than CA VI yet is
    scored.

(b) The matched-molecule matrix: how many molecules are measured against both
    isoforms of a pair. A heatmap is the right form here, because the quantity
    is indexed by two categorical axes at once and the reader is looking for
    which blocks are dense rather than for exact counts. This is the structure
    that makes a molecule-grouped split weaker than it sounds, and the
    structure E6 exploits.

Run from the project root:
    python -m figures.fig1_data
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from analysis import ledger
from figures import style

WITHHELD = {"CA III", "CA VI"}


def main():
    style.apply_style()
    e1 = ledger.read("e1_data_audit")["values"]
    labels = [l for l in style.ISOFORM_ORDER if l in e1["per_isoform"]]
    pairs = np.array([e1["per_isoform"][l]["pairs"] for l in labels], float)

    fig = plt.figure(figsize=(style.DOUBLE, 2.9))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.42)

    # --- panel a: pairs per isoform -------------------------------------
    ax = fig.add_subplot(grid[0, 0])
    y = np.arange(len(labels))[::-1]

    # A guide rule to the dot, drawn in the grid's own grey so it reads as part
    # of the axis furniture rather than as a bar whose length means something.
    ax.hlines(y, 60, pairs, color=style.GREY, alpha=0.35, lw=0.6, zorder=2)
    for yi, n, label in zip(y, pairs, labels):
        withheld = label in WITHHELD
        ax.plot([n], [yi], marker="o", markersize=5,
                color=style.BLUE if not withheld else "white",
                markeredgecolor=style.BLUE, markeredgewidth=1.1, zorder=4)
        ax.text(n * 1.16, yi, f"{int(n):,}", va="center", ha="left", fontsize=6)

    ax.set_yticks(y)
    ax.set_yticklabels([f"{l}*" if l in WITHHELD else l for l in labels])
    ax.set_xscale("log")
    ax.set_xlim(60, 26000)
    ax.set_xlabel("ligand-isoform pairs (log scale)")
    ax.grid(axis="x", color=style.GREY, alpha=0.25, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    handles = [plt.Line2D([], [], ls="", marker="o", ms=5, color=style.BLUE,
                          label="scored"),
               plt.Line2D([], [], ls="", marker="o", ms=5, mfc="white",
                          mec=style.BLUE, mew=1.1, label="potency withheld*")]
    # Upper left is the only corner with no data in it: the two best-measured
    # isoforms are the top rows, so the space to the left of them is empty.
    ax.legend(handles=handles, loc="upper left", handlelength=1.0,
              borderaxespad=0.3, handletextpad=0.3)
    style.panel(ax, "a", "Data per isoform")
    # Dark slate at 7 pt: the grey this used to be set in is a reference-line
    # colour, and at 6 pt it dropped out of the page in print.
    ax.text(0.0, -0.215, "* withheld by the deployed reliability gate",
            transform=ax.transAxes, fontsize=7, color="#333333")

    # --- panel b: matched-molecule matrix -------------------------------
    ax = fig.add_subplot(grid[0, 1])
    n = len(labels)
    matrix = np.full((n, n), np.nan)
    index = {l: i for i, l in enumerate(labels)}
    for key, shared in e1["matched_molecule_matrix"].items():
        a, b = key.split("|")
        if a in index and b in index and shared > 0:
            matrix[index[a], index[b]] = shared
            matrix[index[b], index[a]] = shared
    for i, label in enumerate(labels):
        matrix[i, i] = e1["per_isoform"][label]["molecules"]

    norm = LogNorm(vmin=10, vmax=np.nanmax(matrix))
    cmap = plt.get_cmap("viridis")
    image = ax.imshow(matrix, cmap=cmap, norm=norm)

    # The colour scale is logarithmic over two and a half decades, which is the
    # right encoding for seeing which blocks are dense but leaves a reader
    # unable to recover a count from a hue. The cells that carry the claim --
    # the ones with a thousand molecules or more behind them -- are therefore
    # also printed, in k notation so the number fits the cell. Smaller cells
    # are left to the colour: printing all 144 would turn the panel into a
    # table, which is what Table 1 is for.
    for i in range(n):
        for j in range(n):
            value = matrix[i, j]
            if not np.isfinite(value) or value < 1000:
                continue
            red, green, blue, _ = cmap(norm(value))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            ax.text(j, i, f"{value / 1000:.1f}k", ha="center", va="center",
                    fontsize=5.2, color="black" if luminance > 0.5 else "white")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticklabels(labels)
    style.panel(ax, "b", "Molecules measured against both")

    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    bar.set_label("shared molecules", fontsize=7)
    bar.ax.tick_params(labelsize=6)

    # The diagonal is a different quantity, so it is marked rather than left to
    # be misread as a shared count.
    for i in range(n):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor="white", lw=0.8))

    style.save(fig, "fig1_data")


if __name__ == "__main__":
    main()
