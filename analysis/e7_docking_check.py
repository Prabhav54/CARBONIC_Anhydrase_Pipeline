"""E7: does the zinc-aware protocol recover known crystallographic poses.

The test suite asserts that re-docking lands within 2.0 A but never records the
value it measured, and it has no control for what happens without the zinc
force field. So the numbers the earlier audit quotes (1.75 A, an N-Zn distance
of 1.94 A, about 1.0 A for 3MDZ, 5.5 A without the zinc maps) do not trace to
any execution. This script measures them and writes them to the ledger.

Three parts:

1. **Re-docking.** Acetazolamide into 3HS4 (human CA II, holding AZM) and
   ethoxzolamide into 3MDZ (CA VII, holding EZL). Reported as symmetry-aware
   RMSD of the closest pose, the rank that pose came in at, the RMSD of the
   top-ranked pose, and the shortest sulfonamide N to zinc distance.

2. **The no-zinc control.** The same re-docking scored by stock Vina on maps
   computed without the AutoDock4Zn pseudo-atoms and pair potentials, in the
   same box. This isolates the zinc force field: everything else is held fixed.

3. **Zinc coordination across isoforms.** 3HS4, 1JCZ, 3D0N, 1ZNC and 2CAB.

Nothing here is a binding free energy, and five structures are a protocol
check, not a validation of docking accuracy in general. Both statements are
carried into the manuscript.

Run from the project root (slow, roughly 25 s of receptor preparation per
structure plus 30 to 50 s per docking):
    python -m analysis.e7_docking_check
"""
import os
import sys
import time

import numpy as np
from rdkit import Chem
from vina import Vina

sys.path.insert(0, os.getcwd())

from analysis import ledger
from src.pipeline import rcsb, zn_maps
from src.pipeline.docking_engine import (CONTACT_CUTOFF, EXHAUSTIVENESS, N_POSES,
                                         ZINC_CONTACT_CUTOFF, get_engine)
from src.pipeline.ligand_prep import prepare_ligand
from src.pipeline.receptor_prep import BOX_SIZE

# Reuse the test suite's helpers rather than reimplementing RMSD, so the paper
# and the tests cannot disagree about what was measured. `tests/` is not a
# package and should not become one, because that would change how pytest
# collects it, so the module is loaded by path.
def _test_docking_module():
    import importlib.util
    path = os.path.join("tests", "test_docking.py")
    spec = importlib.util.spec_from_file_location("ca_test_docking", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_helpers = _test_docking_module()
best_rmsd_to_crystal = _helpers.best_rmsd_to_crystal
crystal_pose = _helpers.crystal_pose

ACETAZOLAMIDE = "CC(=O)Nc1nnc(s1)S(=O)(=O)N"
ETHOXZOLAMIDE = "CCOc1ccc2nc(sc2c1)S(=O)(=O)N"

REDOCKING = [
    # pdb_id, ligand resname, SMILES, what the structure is
    ("3HS4", "AZM", ACETAZOLAMIDE, "human CA II with acetazolamide"),
    ("3MDZ", "EZL", ETHOXZOLAMIDE, "human CA VII with ethoxzolamide"),
]

ZINC_SWEEP = ["3HS4", "1JCZ", "3D0N", "1ZNC", "2CAB"]


def rmsd_of_rank_one(result, smiles, xtal):
    """RMSD of the top-ranked pose alone, which is what a user would act on."""
    top = {"poses": result["poses"][:1]}
    rmsd, _ = best_rmsd_to_crystal(top, smiles, xtal)
    return rmsd


def redock_with_zinc(pdb_id, resname, smiles):
    """The deployed protocol: AutoDock4Zn maps through the app's own engine."""
    engine = get_engine(pdb_id)
    started = time.time()
    result = engine.dock(smiles, exhaustiveness=EXHAUSTIVENESS, n_poses=N_POSES)
    elapsed = time.time() - started
    if "error" in result:
        return {"error": result["error"]}

    xtal = crystal_pose(pdb_id, resname, engine.receptor.chain, smiles)
    best, rank = best_rmsd_to_crystal(result, smiles, xtal)
    top = result["poses"][0]
    return {
        "scoring_function": "ad4 with AutoDock4Zn maps",
        "closest_pose_rmsd_A": round(float(best), 3),
        "closest_pose_rank": rank,
        "rank1_rmsd_A": round(float(rmsd_of_rank_one(result, smiles, xtal)), 3),
        "rank1_score": top["score"],
        "rank1_zinc_distance_A": top["zinc_distance"],
        "rank1_zinc_contact": top["zinc_contact"],
        "min_zinc_distance_any_pose_A": min(
            (p["zinc_distance"] for p in result["poses"]
             if p["zinc_distance"] is not None), default=None),
        "n_poses": len(result["poses"]),
        "any_pose_coordinates_zinc": any(p["zinc_contact"] for p in result["poses"]),
        "rank1_contacts": [c["name"] + c["number"] for c in top["contacts"][:6]],
        "seconds": round(elapsed, 1),
    }


#: AutoDock4 writes metal types in upper case; stock Vina wants them in the
#: element's own capitalisation and rejects the file otherwise.
_METAL_TYPES = {"ZN": "Zn", "MG": "Mg", "MN": "Mn", "CA": "Ca", "FE": "Fe",
                "CU": "Cu", "NI": "Ni", "CO": "Co", "CD": "Cd", "HG": "Hg"}


def _vina_typed_receptor(path):
    """A copy of the receptor PDBQT whose metal atom types stock Vina accepts.

    Only columns 77 to 79, the AutoDock atom type, are touched. Coordinates,
    occupancies and partial charges are copied through unchanged, so the only
    difference between this receptor and the one the deployed path docks into
    is how the metal is named.
    """
    out = os.path.join(os.path.dirname(path) or ".",
                       os.path.basename(path).replace(".pdbqt", "") + "_vinatype.pdbqt")
    changed = 0
    with open(path) as src, open(out, "w") as dst:
        for line in src:
            if line.startswith(("ATOM", "HETATM")) and len(line) >= 79:
                kind = line[77:79].strip().upper()
                if kind in _METAL_TYPES:
                    line = line[:77] + _METAL_TYPES[kind].ljust(2) + line[79:]
                    changed += 1
            dst.write(line)
    if not changed:
        raise RuntimeError(f"no metal atom type found to retype in {path}")
    return out


def redock_without_zinc(pdb_id, resname, smiles):
    """The control: stock Vina scoring, no zinc pseudo-atoms, same box.

    Built directly on a Vina handle rather than through the app's engine,
    because the engine exists to load AutoDock4Zn maps and that is exactly the
    thing being removed. The receptor PDBQT and the box are the same objects the
    deployed path uses, so the zinc force field is the only difference.
    """
    engine = get_engine(pdb_id)
    centre = list(engine.receptor.box_centre)

    # The receptor PDBQT types its metal as `ZN`, which is what AutoDock4 and
    # the AD4Zn maps expect. Stock Vina's parser is case-sensitive and wants
    # `Zn`, so it refuses the same file. Only the two type characters are
    # rewritten: the zinc stays exactly where it is, with the same charge, so
    # the control removes the zinc *force field* and not the zinc.
    receptor_path = _vina_typed_receptor(engine.receptor.path)

    vina = Vina(sf_name="vina", cpu=1, seed=42, verbosity=0)
    vina.set_receptor(receptor_path)
    vina.compute_vina_maps(center=centre, box_size=[BOX_SIZE] * 3)

    ligand, serial_to_idx, sulfonamide_n = prepare_ligand(smiles)
    started = time.time()
    vina.set_ligand_from_string(ligand)
    vina.dock(exhaustiveness=EXHAUSTIVENESS, n_poses=N_POSES)
    energies = vina.energies(n_poses=N_POSES)
    blocks = [b for b in vina.poses(n_poses=N_POSES).split("ENDMDL") if "ATOM" in b]
    elapsed = time.time() - started

    zinc = np.array(engine.receptor.zinc)
    poses = []
    for rank, block in enumerate(blocks[: len(energies)]):
        coords = {serial_to_idx[int(l[6:11])]:
                  np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
                  for l in block.splitlines() if l.startswith(("ATOM", "HETATM"))}
        distances = [float(np.linalg.norm(coords[i] - zinc))
                     for i in sulfonamide_n if i in coords]
        poses.append({
            "rank": rank + 1,
            "score": round(float(energies[rank][0]), 2),
            "zinc_distance": round(min(distances), 2) if distances else None,
            "zinc_contact": bool(distances) and min(distances) <= ZINC_CONTACT_CUTOFF,
            "pose_pdbqt": block.strip() + "\n",
        })

    xtal = crystal_pose(pdb_id, resname, engine.receptor.chain, smiles)
    best, rank = best_rmsd_to_crystal({"poses": poses}, smiles, xtal)
    return {
        "scoring_function": "stock vina, no zinc force field",
        "closest_pose_rmsd_A": round(float(best), 3),
        "closest_pose_rank": rank,
        "rank1_rmsd_A": round(float(rmsd_of_rank_one({"poses": poses}, smiles, xtal)), 3),
        "rank1_score": poses[0]["score"],
        "rank1_zinc_distance_A": poses[0]["zinc_distance"],
        "rank1_zinc_contact": poses[0]["zinc_contact"],
        "min_zinc_distance_any_pose_A": min(
            (p["zinc_distance"] for p in poses if p["zinc_distance"] is not None),
            default=None),
        "n_poses": len(poses),
        "any_pose_coordinates_zinc": any(p["zinc_contact"] for p in poses),
        "seconds": round(elapsed, 1),
    }


def zinc_coordination(pdb_id):
    """Does acetazolamide reach the zinc in this structure."""
    engine = get_engine(pdb_id)
    result = engine.dock(ACETAZOLAMIDE, exhaustiveness=EXHAUSTIVENESS, n_poses=N_POSES)
    if "error" in result:
        return {"error": result["error"]}
    site = engine.site()
    distances = [p["zinc_distance"] for p in result["poses"]]
    return {
        "isoform": engine.structure["isoform"].label,
        "chain": engine.receptor.chain,
        "zinc_distances_A": distances,
        "min_zinc_distance_A": min((d for d in distances if d is not None), default=None),
        "any_pose_coordinates_zinc": any(p["zinc_contact"] for p in result["poses"]),
        "rank1_score": result["poses"][0]["score"],
        "rank1_zinc_distance_A": result["poses"][0]["zinc_distance"],
        "coordinating_residues": site.get("coordinating_residues"),
        "zinc_coordinates": site.get("zinc"),
    }


def main():
    if zn_maps.autogrid_binary() is None:
        print("no AutoGrid binary for this platform; E7 cannot run here")
        return

    values = {
        "protocol": {
            "engine": "AutoDock Vina 1.2.7 python API",
            "scoring": "ad4 with AutoDock4Zn maps built per structure",
            "box_size_A": BOX_SIZE,
            "box_centre": "the catalytic zinc",
            "grid_spacing_A": zn_maps.SPACING,
            "exhaustiveness": EXHAUSTIVENESS,
            "n_poses": N_POSES,
            "zinc_contact_cutoff_A": ZINC_CONTACT_CUTOFF,
            "residue_contact_cutoff_A": CONTACT_CUTOFF,
            "cpu": 1,
            "seed": 42,
        },
        "redocking": {},
        "no_zinc_control": {},
        "zinc_coordination": {},
        "caveats": [
            "AutoDock4Zn scores are not binding free energies and are never "
            "reported as such.",
            "Five structures are a protocol check, not a validation of docking "
            "accuracy in general.",
            "Receptors are rigid and solvation is implicit.",
            "Structures are used as deposited.",
        ],
    }

    for pdb_id, resname, smiles, description in REDOCKING:
        print(f"re-docking {pdb_id} ({description}) with the zinc force field",
              flush=True)
        with_zinc = redock_with_zinc(pdb_id, resname, smiles)
        values["redocking"][pdb_id] = {"description": description, **with_zinc}
        print(f"  closest {with_zinc.get('closest_pose_rmsd_A')} A at rank "
              f"{with_zinc.get('closest_pose_rank')}, rank-1 "
              f"{with_zinc.get('rank1_rmsd_A')} A, N-Zn "
              f"{with_zinc.get('rank1_zinc_distance_A')} A", flush=True)

        print(f"re-docking {pdb_id} without the zinc force field", flush=True)
        without = redock_without_zinc(pdb_id, resname, smiles)
        values["no_zinc_control"][pdb_id] = {"description": description, **without}
        print(f"  closest {without.get('closest_pose_rmsd_A')} A at rank "
              f"{without.get('closest_pose_rank')}, rank-1 "
              f"{without.get('rank1_rmsd_A')} A, N-Zn "
              f"{without.get('rank1_zinc_distance_A')} A", flush=True)

    for pdb_id in ZINC_SWEEP:
        print(f"zinc coordination check: {pdb_id}", flush=True)
        values["zinc_coordination"][pdb_id] = zinc_coordination(pdb_id)
        row = values["zinc_coordination"][pdb_id]
        print(f"  {row.get('isoform')}: min N-Zn {row.get('min_zinc_distance_A')} A, "
              f"coordinates = {row.get('any_pose_coordinates_zinc')}", flush=True)

    # The comparison the control exists to make.
    deltas = {}
    for pdb_id in values["redocking"]:
        a = values["redocking"][pdb_id].get("closest_pose_rmsd_A")
        b = values["no_zinc_control"][pdb_id].get("closest_pose_rmsd_A")
        if a is not None and b is not None:
            deltas[pdb_id] = {
                "with_zinc_A": a,
                "without_zinc_A": b,
                "difference_A": round(b - a, 3),
                "zinc_force_field_helps": b > a,
            }
    values["zinc_force_field_effect"] = deltas

    ledger.record(
        key="e7_docking_check",
        script="analysis/e7_docking_check.py",
        values=values,
        inputs=[],
        seed=42,
        notes="Re-docking, the no-zinc control and the zinc-coordination sweep, "
              "all measured in this run. RMSD is symmetry-aware, computed by "
              "the same helper the test suite uses.",
    )

    print("\neffect of the zinc force field on the closest recovered pose:")
    for pdb_id, d in deltas.items():
        print(f"  {pdb_id}: {d['with_zinc_A']} A with, {d['without_zinc_A']} A "
              f"without (difference {d['difference_A']:+} A)")


if __name__ == "__main__":
    main()
