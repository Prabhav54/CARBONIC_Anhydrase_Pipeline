"""Figure 2: what the training set contains, and how much it shares.

Two panels, both from E1 in the ledger.

(a) Pairs per isoform with the Ki and IC50 shares, on a log x axis because the
    counts span 103 to 8,353 and a linear axis would render the eight smaller
    isoforms as invisible stubs. The two isoforms the deployed gate withholds
    are marked, so the reader can see immediately that withholding tracks data
    volume only partly: CA XIII is thinner than CA VI yet is scored.

(b) The matched-molecule matrix: how many molecules are measured against both
    isoforms of a pair. This is the structure that makes a molecule-grouped
    split weaker than it sounds, and the structure E6 exploits.

Run from the project root:
    python -m figures.fig2_data
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from analysis import ledger
from figures import style

SUMMARY = os.path.join("artifacts", "data", "bioactivity_summary.json")
WITHHELD = {"CA III", "CA VI"}


def main():
    style.apply_style()
    e1 = ledger.read("e1_data_audit")["values"]
    with open(SUMMARY) as f:
        summary = json.load(f)

    labels = [l for l in style.ISOFORM_ORDER if l in e1["per_isoform"]]
    pairs = np.array([e1["per_isoform"][l]["pairs"] for l in labels], float)
    ki = np.array([summary[l]["types"].get("Ki", 0) for l in labels], float)
    ic50 = np.array([summary[l]["types"].get("IC50", 0) for l in labels], float)
    measurements = ki + ic50
    ki_share = np.divide(ki, measurements, out=np.zeros_like(ki),
                         where=measurements > 0)

    fig = plt.figure(figsize=(style.DOUBLE, 2.9))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.42)

    # --- panel a: pairs per isoform -------------------------------------
    ax = fig.add_subplot(grid[0, 0])
    y = np.arange(len(labels))[::-1]
    ki_pairs = pairs * ki_share
    ax.barh(y, ki_pairs, height=0.68, color=style.BLUE, label="$K_\\mathrm{i}$",
            zorder=3)
    ax.barh(y, pairs - ki_pairs, left=ki_pairs, height=0.68,
            color=style.ORANGE, label="IC$_{50}$", zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels([f"{l}*" if l in WITHHELD else l for l in labels])
    ax.set_xscale("log")
    ax.set_xlim(60, 20000)
    ax.set_xlabel("ligand-isoform pairs (log scale)")
    ax.grid(axis="x", color=style.GREY, alpha=0.25, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    for yi, n in zip(y, pairs):
        ax.text(n * 1.12, yi, f"{int(n):,}", va="center", ha="left", fontsize=6)

    ax.legend(loc="lower right", handlelength=1.1, borderaxespad=0.3)
    ax.set_title("(a) data per isoform", loc="left", fontweight="bold")
    ax.text(0.0, -0.215, "* potency withheld by the deployed gate",
            transform=ax.transAxes, fontsize=6, color=style.GREY)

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

    image = ax.imshow(matrix, cmap="viridis",
                      norm=LogNorm(vmin=10, vmax=np.nanmax(matrix)))
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticklabels(labels)
    ax.set_title("(b) molecules measured against both", loc="left",
                 fontweight="bold")

    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    bar.set_label("shared molecules", fontsize=7)
    bar.ax.tick_params(labelsize=6)

    # The diagonal is a different quantity, so it is marked rather than left to
    # be misread as a shared count.
    for i in range(n):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor="white", lw=0.8))

    style.save(fig, "fig2_data")


if __name__ == "__main__":
    main()
