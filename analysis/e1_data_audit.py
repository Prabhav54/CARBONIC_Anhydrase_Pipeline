"""E1: what is in the training set, and how much of it is shared across isoforms.

Descriptive only, by pre-registration: no hypothesis is tested here, so no
comparison can be declared better than another. The matched-molecule structure
is measured because it is what makes E2 and E6 possible, and because it is the
reason a molecule-grouped split is not as strict as it sounds: the same compound
series recurs across isoforms, and analogues of a held-out molecule can sit in
training under a different isoform.

Run from the project root:
    python -m analysis.e1_data_audit
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import stats

sys.path.insert(0, os.getcwd())

from analysis import ledger

RDLogger.DisableLog("rdApp.*")

DATA = os.path.join("artifacts", "data", "clean_training_data.csv")
TRAIN = os.path.join("artifacts", "train.csv")
TEST = os.path.join("artifacts", "test.csv")
SUMMARY = os.path.join("artifacts", "data", "bioactivity_summary.json")
OUT_DIR = "results"

ISOFORM_ORDER = ["CA I", "CA II", "CA III", "CA IV", "CA VA", "CA VB",
                 "CA VI", "CA VII", "CA IX", "CA XII", "CA XIII", "CA XIV"]

# Pairs with at least this many shared molecules qualify for E6.
E6_MIN_SHARED = 200


def scaffold(smiles):
    """Bemis-Murcko scaffold as canonical SMILES, or None if it does not parse.

    Chirality is stripped (`includeChirality=False`), which is the convention
    scaffold splitters use. The reason is the purpose: two stereoisomers share a
    scaffold in every sense that matters to a split, and separating them across
    train and test would leak a near-identical structure while appearing to be
    a strict split. Keeping chirality gives 2,757 scaffolds on this dataset
    instead of 2,657, and the 100 extra groups are stereoisomer pairs of an
    existing scaffold.

    A molecule with no ring system yields the empty string, which is kept as a
    single distinct group ("acyclic") rather than dropped, because dropping it
    would silently shrink the scaffold-split test set. There are 164 such
    molecules here.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        smi = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return None
    return smi if smi else "acyclic"


def main():
    df = pd.read_csv(DATA)
    train = pd.read_csv(TRAIN)
    test = pd.read_csv(TEST)

    # One scaffold lookup for every distinct molecule, reused everywhere below.
    molecules = sorted(df["clean_smiles"].unique())
    scaffolds = {s: scaffold(s) for s in molecules}
    unparsed = [s for s, v in scaffolds.items() if v is None]
    df["scaffold"] = df["clean_smiles"].map(scaffolds)

    per_isoform = {}
    for label in ISOFORM_ORDER:
        sub = df[df["target_name"] == label]
        p = sub["pAffinity"].to_numpy(float)
        per_isoform[label] = {
            "pairs": int(len(sub)),
            "molecules": int(sub["clean_smiles"].nunique()),
            "scaffolds": int(sub["scaffold"].nunique()),
            "pAffinity_min": round(float(p.min()), 3),
            "pAffinity_q25": round(float(np.percentile(p, 25)), 3),
            "pAffinity_median": round(float(np.median(p)), 3),
            "pAffinity_q75": round(float(np.percentile(p, 75)), 3),
            "pAffinity_max": round(float(p.max()), 3),
            "pAffinity_mean": round(float(p.mean()), 3),
            "pAffinity_sd": round(float(p.std(ddof=1)), 3),
            "pAffinity_iqr": round(float(np.percentile(p, 75) - np.percentile(p, 25)), 3),
        }

    # Matched-molecule matrix: how many molecules are measured against both
    # isoforms of a pair, and how their affinities correlate over those
    # molecules. The correlation is the honest, measurement-only version of a
    # selectivity signal; nothing here involves the model.
    sets = {label: set(df.loc[df["target_name"] == label, "clean_smiles"])
            for label in ISOFORM_ORDER}
    affinity = {label: df[df["target_name"] == label]
                .set_index("clean_smiles")["pAffinity"]
                for label in ISOFORM_ORDER}

    matrix, correlations = {}, {}
    for a, b in itertools.combinations(ISOFORM_ORDER, 2):
        shared = sorted(sets[a] & sets[b])
        matrix[f"{a}|{b}"] = len(shared)
        if len(shared) < 3:
            continue
        x = affinity[a].loc[shared].to_numpy(float)
        y = affinity[b].loc[shared].to_numpy(float)
        diff = y - x
        entry = {
            "n_shared": len(shared),
            "pearson_r": round(float(stats.pearsonr(x, y).statistic), 4),
            "spearman_rho": round(float(stats.spearmanr(x, y).statistic), 4),
            "mean_difference": round(float(diff.mean()), 4),
            "sd_difference": round(float(diff.std(ddof=1)), 4),
            "frac_selective_above_1_log": round(float((np.abs(diff) > 1.0).mean()), 4),
            "qualifies_for_e6": len(shared) >= E6_MIN_SHARED,
        }
        correlations[f"{b} minus {a}"] = entry

    # How many isoforms is each molecule measured against.
    per_molecule = df.groupby("clean_smiles")["target_name"].nunique()
    breadth = {str(k): int(v) for k, v in per_molecule.value_counts().sort_index().items()}

    # Scaffold overlap across the deployed split. The molecule-grouped split
    # guarantees no shared molecule; it says nothing about shared scaffolds,
    # and that gap is what E2 quantifies.
    train_mols = set(train["clean_smiles"])
    test_mols = set(test["clean_smiles"])
    train_scaffolds = {scaffolds.get(s) for s in train_mols} - {None}
    test_scaffolds = {scaffolds.get(s) for s in test_mols} - {None}
    shared_scaffolds = train_scaffolds & test_scaffolds
    test_rows_on_shared_scaffold = int(
        test["clean_smiles"].map(scaffolds).isin(shared_scaffolds).sum())
    test_mols_on_shared_scaffold = sum(
        1 for s in test_mols if scaffolds.get(s) in shared_scaffolds)

    values = {
        "n_pairs": int(len(df)),
        "n_molecules": int(len(molecules)),
        "n_scaffolds": int(len({v for v in scaffolds.values() if v is not None})),
        "n_molecules_unparsed": len(unparsed),
        "n_acyclic_molecules": sum(1 for v in scaffolds.values() if v == "acyclic"),
        "per_isoform": per_isoform,
        "matched_molecule_matrix": matrix,
        "cross_isoform_correlations": correlations,
        "molecules_by_number_of_isoforms": breadth,
        "molecules_on_two_or_more_isoforms": int((per_molecule >= 2).sum()),
        "frac_molecules_on_two_or_more_isoforms": round(float((per_molecule >= 2).mean()), 4),
        "mean_isoforms_per_molecule": round(float(per_molecule.mean()), 4),
        "deployed_split": {
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_molecules": len(train_mols),
            "test_molecules": len(test_mols),
            "shared_molecules": len(train_mols & test_mols),
            "train_scaffolds": len(train_scaffolds),
            "test_scaffolds": len(test_scaffolds),
            "shared_scaffolds": len(shared_scaffolds),
            "frac_test_scaffolds_seen_in_train": round(
                len(shared_scaffolds) / len(test_scaffolds), 4),
            "frac_test_rows_on_a_training_scaffold": round(
                test_rows_on_shared_scaffold / len(test), 4),
            "frac_test_molecules_on_a_training_scaffold": round(
                test_mols_on_shared_scaffold / len(test_mols), 4),
        },
        "e6_qualifying_pairs": sorted(
            [k for k, v in correlations.items() if v["qualifies_for_e6"]],
            key=lambda k: -correlations[k]["n_shared"]),
    }

    ledger.record(
        key="e1_data_audit",
        script="analysis/e1_data_audit.py",
        values=values,
        inputs=[DATA, TRAIN, TEST, SUMMARY],
        seed=None,
        notes="Descriptive audit of the curated training set. Scaffolds are "
              "Bemis-Murcko via RDKit MurckoScaffold, with ring-free molecules "
              "grouped as 'acyclic'. Correlations are over molecules measured "
              "against both isoforms of a pair, from measurements only.",
    )

    # Tables also written as CSV so the figure scripts do not re-derive them.
    pd.DataFrame(per_isoform).T.to_csv(os.path.join(OUT_DIR, "e1_per_isoform.csv"))
    pd.DataFrame(correlations).T.to_csv(os.path.join(OUT_DIR, "e1_cross_isoform.csv"))

    print(f"pairs {values['n_pairs']}  molecules {values['n_molecules']}  "
          f"scaffolds {values['n_scaffolds']}  unparsed {values['n_molecules_unparsed']}")
    print(f"molecules on 2+ isoforms: {values['molecules_on_two_or_more_isoforms']} "
          f"({100 * values['frac_molecules_on_two_or_more_isoforms']:.1f}%)")
    print(f"\n{'isoform':9s} {'pairs':>6s} {'scaff':>6s} {'median':>7s} {'IQR':>6s} {'sd':>6s}")
    for label, row in per_isoform.items():
        print(f"{label:9s} {row['pairs']:6d} {row['scaffolds']:6d} "
              f"{row['pAffinity_median']:7.2f} {row['pAffinity_iqr']:6.2f} {row['pAffinity_sd']:6.2f}")

    print(f"\nE6-qualifying pairs (>= {E6_MIN_SHARED} shared molecules):")
    for key in values["e6_qualifying_pairs"]:
        c = correlations[key]
        print(f"  {key:22s} n={c['n_shared']:5d}  r={c['pearson_r']:+.3f}  "
              f"rho={c['spearman_rho']:+.3f}  mean diff={c['mean_difference']:+.3f}  "
              f"|diff|>1 in {100 * c['frac_selective_above_1_log']:.0f}%")

    d = values["deployed_split"]
    print(f"\ndeployed split: {d['train_molecules']} train / {d['test_molecules']} test "
          f"molecules, {d['shared_molecules']} shared")
    print(f"  test scaffolds already seen in training: "
          f"{d['shared_scaffolds']}/{d['test_scaffolds']} "
          f"({100 * d['frac_test_scaffolds_seen_in_train']:.1f}%)")
    print(f"  test rows whose scaffold is in training: "
          f"{100 * d['frac_test_rows_on_a_training_scaffold']:.1f}%")


if __name__ == "__main__":
    main()
