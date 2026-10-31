"""Render the CA II active site with the docked and crystallographic poses.

Draws what Figure 4a shows: the catalytic zinc of human CA II (PDB 3HS4), the
histidine triad holding it, the co-crystallised acetazolamide, and the
top-ranked AutoDock4Zn pose from the re-docking, with the sulfonamide
nitrogen-to-zinc distance measured on the docked pose.

The two ligands are the files `analysis.e7_export_pose` writes, so the pose
drawn here is the one whose RMSD and zinc distance the ledger records: the
export refuses to write a pose that does not reproduce those numbers.

Colour carries which pose is which, and so does position, since the whole point
of the panel is that the two nearly superpose. The caption gives the RMSD, so
the figure is still readable in greyscale.

Must run under WSL, where pymol imports:
    python -m figures.render_3hs4
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

import pymol

IN_DIR = os.path.join("artifacts", "figures")
OUT = os.path.join("paper", "figures", "fig4a_site.png")
#: Where each labelled atom lands in the render, for the annotating script.
ANCHORS = os.path.join("paper", "figures", "fig4a_anchors.json")

WIDTH, HEIGHT = 1500, 1750

#: The chain `receptor_prep` selects for 3HS4, the one whose zinc is held by
#: three histidines. Rendering the whole entry would draw a second copy of the
#: site behind the first.
CHAIN = "A"
#: The zinc triad of CA II, which is also what the ledger records as the
#: rank-one pose's protein contacts.
TRIAD = (94, 96, 119)

# Okabe-Ito, matching figures/style.py so the panel sits in the same palette as
# the plots beside it.
BLUE = "0x0072B2"
GREY = "0x999999"
ZINC = "0x7F7F7F"
TEAL = "0x009E73"

#: The cutoff the paper calls a canonical sulfonamide-zinc contact.
CONTACT = 2.5


def write_anchors(cmd, width, height):
    """Where each labelled atom lands in the rendered image, as a fraction.

    The alternative was to read the positions off the picture by eye, which is
    how a figure ends up naming the wrong histidine. Projecting PyMOL's own
    camera means the labels follow the structure whenever the view changes.

    The fractions are of the full render, measured from its left and bottom
    edges, so matplotlib can place text in axes coordinates after cropping.

    Two details of `get_view` decide whether this works, and both were settled
    by measuring the rendered zinc sphere rather than by reading the docs. The
    rotation is stored so that its transpose takes a world point into camera
    space, and a negative field of view means the camera is orthoscopic: used
    with its sign, the half-height comes out negative and every label lands
    reflected through the centre of the picture. The check below keeps that
    from silently returning: the zinc of this view renders at (0.42, 0.54), so
    a convention error moves it by more than any camera tweak would.
    """
    view = cmd.get_view()
    rotation = np.array(view[0:9]).reshape(3, 3).T
    camera = np.array(view[9:12])
    origin = np.array(view[12:15])
    # Orthoscopic: the scale is set by the camera's distance, one value for the
    # whole picture, not by how deep each atom sits.
    half_height = abs(camera[2]) * np.tan(np.radians(abs(view[17])) / 2.0)
    half_width = half_height * (width / height)

    anchors = {}
        # The coordinating nitrogen alone, not every nitrogen in the ligand:
    # the leader line for the distance has to point at the bond it measures.
    targets = {"Zn": "zn",
               "N to Zn": f"docked and elem N within {CONTACT} of zn"}
    for resi in TRIAD:
        targets[f"His{resi}"] = f"rec and resi {resi} and name CG"

    for name, selection in targets.items():
        coords = cmd.get_coords(selection)
        if coords is None or not len(coords):
            raise SystemExit(f"no atom matched {selection!r} for label {name}")
        in_camera = rotation @ (coords.mean(axis=0) - origin) + camera
        anchors[name] = {
            "x": float(0.5 + in_camera[0] / (2.0 * half_width)),
            "y": float(0.5 + in_camera[1] / (2.0 * half_height)),
        }

    zinc = anchors["Zn"]
    if abs(zinc["x"] - 0.424) > 0.02 or abs(zinc["y"] - 0.543) > 0.02:
        raise SystemExit(
            f"the zinc projects to ({zinc['x']:.3f}, {zinc['y']:.3f}), not the "
            f"(0.424, 0.543) it renders at. Either the camera moved, in which "
            f"case update this check and the label offsets in "
            f"figures/fig4_docking.py, or the projection is wrong.")

    with open(ANCHORS, "w") as f:
        json.dump({"width": width, "height": height, "anchors": anchors}, f,
                  indent=1, sort_keys=True)
    print(f"  wrote {ANCHORS}")


def main():
    pymol.finish_launching(["pymol", "-qc"])
    cmd = pymol.cmd

    cmd.load(os.path.join(IN_DIR, "3HS4_receptor.pdb"), "rec")
    cmd.load(os.path.join(IN_DIR, "3HS4_crystal.sdf"), "xtal")
    cmd.load(os.path.join(IN_DIR, "3HS4_rank1.sdf"), "docked")

    cmd.remove("rec and not chain " + CHAIN)
    cmd.remove("rec and (solvent or resn AZM)")
    cmd.create("zn", f"rec and resn ZN and chain {CHAIN}")
    cmd.remove("rec and resn ZN")

    cmd.hide("everything")
    cmd.bg_color("white")

    # The fold, kept pale so the site reads as the subject rather than the
    # secondary structure.
    cmd.show("cartoon", "rec")
    cmd.color("grey80", "rec")
    cmd.set("cartoon_transparency", 0.55, "rec")

    # The triad takes its own colour: drawn in the same grey as the crystal
    # ligand it reads as part of it, which is the one thing the panel must not
    # suggest.
    triad = " or ".join(f"resi {n}" for n in TRIAD)
    cmd.select("triad", f"rec and ({triad}) and (sidechain or name CA)")
    cmd.show("sticks", "triad")
    cmd.color(TEAL, "triad")
    cmd.set("stick_radius", 0.09, "triad")

    cmd.show("spheres", "zn")
    cmd.color(ZINC, "zn")
    # Slightly larger than the 0.30 it was, and at full sphere quality, so the
    # metal reads as the centre of the site at the size the panel prints.
    cmd.set("sphere_scale", 0.34, "zn")
    cmd.set("sphere_quality", 3)

    for name, colour in (("xtal", GREY), ("docked", BLUE)):
        cmd.show("sticks", name)
        cmd.color(colour, name)
        # 0.19 against the 0.14 this started at: the two ligand poses are the
        # subject of the panel, and at the old radius they were thinner than
        # the histidine side chains behind them.
        cmd.set("stick_radius", 0.19, name)
    cmd.set("valence", 0)

    # The three coordinating bonds, so the tetrahedral site is visible as a
    # site rather than as a lone sphere.
    cmd.distance("triad_bonds", "zn", "triad and elem N", mode=0, cutoff=2.6)
    cmd.hide("labels", "triad_bonds")
    cmd.color("grey50", "triad_bonds")

    # The coordinating distance, measured on the docked pose: the sulfonamide
    # nitrogen is the ligand nitrogen closest to the zinc.
    cmd.distance("coord", "zn", "docked and elem N", mode=0, cutoff=3.0)
    cmd.hide("labels", "coord")
    cmd.color("black", "coord")
    cmd.set("dash_width", 2.6)
    cmd.set("dash_gap", 0.26)

    # No labels are drawn here. PyMOL sets them in its own face at its own
    # size and places them in three dimensions, so they collide with the sticks
    # and do not match the 8 pt Times of the panels beside this one.
    # `figures/fig4_docking.py` annotates the rendered image instead, using the
    # anchor positions this script writes out below.

    cmd.orient("docked or triad or zn")
    cmd.zoom("docked or triad or zn", 1.5)
    cmd.turn("y", -18)
    cmd.turn("x", 6)

    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    # Mode 0, not 1. Mode 1 draws an outline around every object, which is the
    # obvious way to give the sticks an edge against the pale cartoon, but at
    # the 0.09 radius the histidine side chains are drawn at it turns them
    # into hollow rings: the outlines meet in the middle and the stick loses
    # its body. The depth comes from the specular highlight instead, which is
    # also what puts a rim on the zinc sphere.
    cmd.set("ray_trace_mode", 0)
    cmd.set("specular", 0.34)
    cmd.set("shininess", 55)
    cmd.set("ambient", 0.26)
    cmd.set("depth_cue", 0)
    cmd.set("ray_shadows", 0)

    write_anchors(cmd, WIDTH, HEIGHT)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    cmd.ray(WIDTH, HEIGHT)
    cmd.png(OUT, dpi=600)
    print(f"  wrote {OUT}")


if __name__ == "__main__":
    main()
