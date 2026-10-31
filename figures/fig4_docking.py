"""Figure 4: the docking protocol check.

Three panels, each answering a different question about the same protocol.

(a) What the protocol produces: the CA II active site with the co-crystallised
    acetazolamide and the top-ranked AutoDock4Zn pose. Rendered by
    `figures/render_3hs4.py` from the pose `analysis/e7_export_pose.py`
    exports, which refuses to export a pose whose RMSD and zinc distance do
    not reproduce the ledger.

(b) Whether the zinc force field improves sampling or ranking. For each
    structure and each scoring function, the closest of the retained poses and
    the top-ranked one are drawn as the two ends of one line. A long line means
    the near-native pose was found but not ranked first, which is the paper's
    claim; grouped bars put those two quantities side by side instead of
    showing the gap between them, and the gap is the result.

(c) Whether a user reading only the first pose sees a coordinated zinc. Every
    retained pose is a dot, so the reader sees the spread rather than a summary
    of it, with the rank-one pose marked. Bars were wrong here twice over: the
    quantity has no meaningful zero, and all five structures have some pose
    near 2 A, so five bars of equal length hid the finding.

Run from the project root, after `figures/render_3hs4.py`:
    python -m figures.fig4_docking
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from analysis import ledger
from figures import style

#: The rendered panel (a). Built separately because it needs PyMOL, which only
#: imports under WSL, while the plots here build anywhere.
RENDER = os.path.join("paper", "figures", "fig4a_site.png")

#: Where render_3hs4.py says each labelled atom landed in that render.
ANCHORS = os.path.join("paper", "figures", "fig4a_anchors.json")

#: The crop applied to the render, as fractions of its width and height. The
#: camera leaves white cartoon around the site, which would otherwise shrink
#: the part of the panel a reader is looking at.
CROP_X = (0.02, 1.00)
CROP_Y = (0.06, 0.92)

REDOCK = [("3HS4", "3HS4"), ("3MDZ", "3MDZ")]
NEAR_NATIVE = 2.0


def load_anchors():
    """The label anchors, moved from render coordinates into the cropped axes."""
    if not os.path.exists(ANCHORS):
        raise SystemExit(f"{ANCHORS} is missing. Run figures/render_3hs4.py "
                         f"under WSL first.")
    with open(ANCHORS) as f:
        anchors = json.load(f)["anchors"]
    return {name: ((a["x"] - CROP_X[0]) / (CROP_X[1] - CROP_X[0]),
                   (a["y"] - CROP_Y[0]) / (CROP_Y[1] - CROP_Y[0]))
            for name, a in anchors.items()}


def panel_site(ax, values):
    """The rendered active site, annotated in the manuscript's own type."""
    ax.axis("off")
    if not os.path.exists(RENDER):
        raise SystemExit(f"{RENDER} is missing. Run figures/render_3hs4.py "
                         f"under WSL first.")

    image = mpimg.imread(RENDER)
    height, width = image.shape[:2]
    # Rows run from the top of the image, so the y crop is flipped.
    ax.imshow(image[int((1 - CROP_Y[1]) * height):int((1 - CROP_Y[0]) * height),
                    int(CROP_X[0] * width):int(CROP_X[1] * width)])

    azm = values["redocking"]["3HS4"]
    anchors = load_anchors()

    # Each label is pushed off its atom so the text does not cover the thing it
    # names. The offsets are the only hand-set numbers in the panel; where the
    # atoms themselves are is computed from the camera.
    offsets = {"His94": (0.08, -0.10), "His96": (0.02, -0.09),
               "His119": (-0.17, 0.07), "Zn": (-0.06, -0.08)}
    for name, (dx, dy) in offsets.items():
        x, y = anchors[name]
        ax.text(x + dx, y + dy, name, transform=ax.transAxes, ha="center",
                va="center", fontsize=7, color="0.15",
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none",
                          alpha=0.78))

    # The coordination distance is set directly beside the dashed bond it
    # measures. It used to be parked in the top-left corner with a leader line
    # most of the panel's width, which crossed the cartoon and the triad on its
    # way and was harder to follow than the label was to find.
    nx, ny = anchors["N to Zn"]
    ax.text(nx + 0.11, ny + 0.075,
            f"{azm['rank1_zinc_distance_A']:.2f} " + r"$\mathrm{\AA}$",
            transform=ax.transAxes, fontsize=7.5, color="0.1",
            ha="left", va="center", zorder=6,
            bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="none",
                      alpha=0.85))

    # The RMSD panel (b) quantifies, printed here too so panel (a) states what
    # the superposition it draws is worth.
    ax.text(0.03, 0.965,
            f"RMSD {azm['rank1_rmsd_A']:.2f} " + r"$\mathrm{\AA}$",
            transform=ax.transAxes, fontsize=7.5, color="0.1",
            ha="left", va="top", zorder=6,
            bbox=dict(boxstyle="square,pad=0.16", fc="white", ec="0.75",
                      lw=0.4, alpha=0.9))

    handles = [plt.Line2D([], [], color=c, lw=2.2, label=l) for c, l in
               ((style.GREY, "crystal pose"), (style.BLUE, "rank-one AD4Zn pose"))]
    ax.legend(handles=handles, loc="lower center", ncol=2, handlelength=1.1,
              columnspacing=0.9, handletextpad=0.5,
              bbox_to_anchor=(0.5, -0.10))


def panel_recovery(ax, values):
    """Closest pose against top-ranked pose, one line per structure-scoring."""
    rows, labels = [], []
    for pdb_id, what in REDOCK:
        for key, scoring in (("redocking", "AD4Zn"), ("no_zinc_control", "Vina")):
            d = values[key][pdb_id]
            rows.append((d["closest_pose_rmsd_A"], d["rank1_rmsd_A"],
                         d["closest_pose_rank"]))
            labels.append(f"{what}  {scoring}")

    y = np.arange(len(rows))[::-1]
    for yi, (closest, rank1, rank) in zip(y, rows):
        ax.plot([closest, rank1], [yi, yi], color="0.65", lw=1.0, zorder=1)
        ax.scatter(closest, yi, s=26, color=style.GREY, zorder=3,
                   label="closest of the retained poses" if yi == y[0] else None)
        ax.scatter(rank1, yi, s=26, color=style.BLUE, marker="D", zorder=3,
                   label="top-ranked pose" if yi == y[0] else None)
        if abs(rank1 - closest) > 0.3:
            ax.annotate(f"rank {rank}", xy=(closest, yi), xytext=(0, 6),
                        textcoords="offset points", fontsize=6, color="0.25",
                        ha="center", zorder=5,
                        bbox=dict(facecolor="white", edgecolor="none",
                                  alpha=0.85, pad=0.8))

    ax.axvline(NEAR_NATIVE, color=style.VERMILLION, ls="--", lw=0.9, zorder=0)
    ax.text(NEAR_NATIVE, y[0] + 0.62, f" {NEAR_NATIVE:.1f} " + r"$\mathrm{\AA}$,"
            " near-native", fontsize=6, color=style.VERMILLION, va="center",
            zorder=5, bbox=dict(facecolor="white", edgecolor="none",
                                alpha=0.85, pad=0.8))

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(r"RMSD to the crystal ligand ($\mathrm{\AA}$)")
    ax.set_xlim(0.6, 5.9)
    ax.set_ylim(-0.7, len(rows) - 0.1)
    # Below the axes: inside, the legend lands on the 5.24 A point, which is
    # the single most important mark in the panel.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2,
              handletextpad=0.3, borderpad=0.2, columnspacing=1.0)
    ax.grid(axis="x", color="0.9", lw=0.5)
    ax.set_axisbelow(True)


def panel_contact(ax, values):
    """Every retained pose's zinc distance, with the rank-one pose marked."""
    sweep = values["zinc_coordination"]
    cutoff = values["protocol"]["zinc_contact_cutoff_A"]

    ids = sorted(sweep, key=lambda k: sweep[k]["rank1_zinc_distance_A"])
    y = np.arange(len(ids))[::-1]
    for yi, pdb_id in zip(y, ids):
        d = sweep[pdb_id]
        ax.scatter(d["zinc_distances_A"], [yi] * len(d["zinc_distances_A"]),
                   s=18, facecolor="none", edgecolor="0.55", lw=0.7, zorder=2)
        rank1 = d["rank1_zinc_distance_A"]
        coordinating = rank1 <= cutoff
        ax.scatter(rank1, yi, s=30, zorder=3,
                   color=style.BLUE if coordinating else style.VERMILLION,
                   marker="D" if coordinating else "X")

    ax.axvline(cutoff, color="0.3", ls="--", lw=0.9, zorder=0)
    ax.text(cutoff, y[0] + 0.62, f" {cutoff:.1f} " + r"$\mathrm{\AA}$ contact cutoff",
            fontsize=6, color="0.3", va="center", zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85,
                      pad=0.8))

    ax.set_yticks(y)
    ax.set_yticklabels([f"{p}  {sweep[p]['isoform']}" for p in ids])
    ax.set_xlabel(r"sulfonamide N to Zn distance ($\mathrm{\AA}$)")
    ax.set_xlim(1.4, 6.9)
    ax.set_ylim(-0.7, len(ids) - 0.1)
    handles = [
        plt.Line2D([], [], ls="", marker="o", mfc="none", mec="0.55",
                   ms=4, label="a retained pose"),
        plt.Line2D([], [], ls="", marker="D", color=style.BLUE, ms=4.5,
                   label="rank one, coordinating"),
        plt.Line2D([], [], ls="", marker="X", color=style.VERMILLION, ms=5,
                   label="rank one, not coordinating"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.34),
              ncol=2, handletextpad=0.3, borderpad=0.2, columnspacing=1.0,
              labelspacing=0.3)
    ax.grid(axis="x", color="0.9", lw=0.5)
    ax.set_axisbelow(True)


def main():
    style.apply_style()
    values = ledger.read("e7_docking_check")["values"]

    fig = plt.figure(figsize=(style.DOUBLE, 4.3))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.02, 1.0],
                            height_ratios=[1.0, 1.12],
                            wspace=0.26, hspace=1.05)
    ax_site = fig.add_subplot(grid[:, 0])
    ax_recovery = fig.add_subplot(grid[0, 1])
    ax_contact = fig.add_subplot(grid[1, 1])

    ax_site.set_anchor("N")
    panel_site(ax_site, values)
    panel_recovery(ax_recovery, values)
    panel_contact(ax_contact, values)

    style.panel(ax_site, "a", "CA II active site, 3HS4")
    style.panel(ax_recovery, "b", "Pose recovery")
    style.panel(ax_contact, "c", "Zinc contact across isoforms")

    style.save(fig, "fig4_docking")


if __name__ == "__main__":
    main()
