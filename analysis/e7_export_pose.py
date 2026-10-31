"""Export the 3HS4 re-docking pose that Figure 4a draws.

E7 measures the re-docking but keeps its poses only in memory, so the figure
had nothing to draw. This script re-runs the same docking through the same
engine, with the same structure, box, maps, exhaustiveness and seed, and writes
three files for the renderer:

    artifacts/figures/3HS4_receptor.pdb   the prepared receptor, as docked into
    artifacts/figures/3HS4_crystal.sdf    the co-crystallised acetazolamide
    artifacts/figures/3HS4_rank1.sdf      the top-ranked AutoDock4Zn pose

Before writing anything it checks the re-run against what the ledger already
records for 3HS4: the rank-one RMSD, the rank-one zinc distance and the pose
count. If the docking does not reproduce, the script fails rather than
exporting a pose that disagrees with the published number, because the figure
would then show something no result in the paper supports.

Must run under WSL, where `vina` imports:
    python -m analysis.e7_export_pose
"""
import os
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

sys.path.insert(0, os.getcwd())

from analysis import ledger
from analysis.e7_docking_check import (ACETAZOLAMIDE, best_rmsd_to_crystal,
                                       crystal_pose, rmsd_of_rank_one)
from src.pipeline import rcsb
from src.pipeline.docking_engine import EXHAUSTIVENESS, N_POSES, get_engine
from src.pipeline.ligand_prep import prepare_ligand

OUT_DIR = os.path.join("artifacts", "figures")
PDB_ID, RESNAME = "3HS4", "AZM"

#: The docking is seeded, so a re-run should land on the same pose. Allow a
#: hair of movement for platform float differences, but not enough to let a
#: different pose through.
TOLERANCE_A = 0.05


def pose_to_mol(pose, smiles):
    """The pose as an RDKit molecule, with bond orders from the SMILES.

    Mirrors how `best_rmsd_to_crystal` reads a pose, so the molecule written
    here holds exactly the coordinates that the reported RMSD was measured on.
    """
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=0xf00d)
    _, serial_to_idx, _ = prepare_ligand(smiles)

    conf = mol.GetConformer()
    placed = set()
    for line in pose["pose_pdbqt"].splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        idx = serial_to_idx[int(line[6:11])]
        conf.SetAtomPosition(idx, (float(line[30:38]), float(line[38:46]),
                                   float(line[46:54])))
        placed.add(idx)

    # Hydrogens that the PDBQT merged into their heavy atom have no coordinate
    # of their own. Drawing them at the origin would put stray atoms across the
    # render, and the figure shows heavy atoms only, so they go.
    strip = [a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in placed]
    editable = Chem.RWMol(mol)
    for idx in sorted(strip, reverse=True):
        editable.RemoveAtom(idx)
    return editable.GetMol()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    recorded = ledger.read("e7_docking_check")["values"]["redocking"][PDB_ID]

    engine = get_engine(PDB_ID)
    result = engine.dock(ACETAZOLAMIDE, exhaustiveness=EXHAUSTIVENESS,
                         n_poses=N_POSES)
    assert "error" not in result, result.get("error")

    xtal = crystal_pose(PDB_ID, RESNAME, engine.receptor.chain, ACETAZOLAMIDE)
    rank1 = result["poses"][0]
    rank1_rmsd = float(rmsd_of_rank_one(result, ACETAZOLAMIDE, xtal))

    checks = {
        "rank1_rmsd_A": (rank1_rmsd, recorded["rank1_rmsd_A"]),
        "rank1_zinc_distance_A": (rank1["zinc_distance"],
                                  recorded["rank1_zinc_distance_A"]),
    }
    for name, (got, want) in checks.items():
        if abs(got - want) > TOLERANCE_A:
            raise SystemExit(
                f"{name}: re-run gives {got:.3f}, ledger records {want:.3f}. "
                f"The figure would not match the paper. Not exporting.")
    if len(result["poses"]) != recorded["n_poses"]:
        raise SystemExit(
            f"pose count: re-run gives {len(result['poses'])}, ledger records "
            f"{recorded['n_poses']}. Not exporting.")

    # The deposited coordinates, not the prepared PDBQT: the renderer wants
    # real residue and element names, and the docked chain is selected there.
    with open(os.path.join(OUT_DIR, f"{PDB_ID}_receptor.pdb"), "w") as f:
        f.write(rcsb.coordinates(PDB_ID))

    Chem.MolToMolFile(Chem.RemoveHs(xtal),
                      os.path.join(OUT_DIR, f"{PDB_ID}_crystal.sdf"))
    Chem.MolToMolFile(pose_to_mol(rank1, ACETAZOLAMIDE),
                      os.path.join(OUT_DIR, f"{PDB_ID}_rank1.sdf"))

    print(f"  rank-one RMSD {rank1_rmsd:.3f} A, ledger {recorded['rank1_rmsd_A']:.3f} A")
    print(f"  rank-one N to Zn {rank1['zinc_distance']:.2f} A, "
          f"ledger {recorded['rank1_zinc_distance_A']:.2f} A")
    print(f"  zinc at {np.round(engine.zinc, 2).tolist()}")
    print(f"  wrote receptor, crystal ligand and rank-one pose to {OUT_DIR}")


if __name__ == "__main__":
    main()
