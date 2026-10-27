"""Fits every (configuration, split regime, seed) the experiments need, once.

E2, E3 and E4 all want predictions from overlapping sets of fits. Fitting them
separately would repeat the same forest several times, so this driver owns the
run matrix and writes one prediction file per run to `results/preds/`. The
analysis scripts then read those files and never fit anything, which also means
a table can be rebuilt without touching the models.

Resumable on purpose: a run whose prediction file already exists is skipped, so
an interrupted session costs at most the fit it was in the middle of. One fit is
about 80 s and peaks near 1 GB.

Run from the project root:
    python -m analysis.run_experiments            # everything still missing
    python -m analysis.run_experiments --list     # show what would run
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())

from analysis import common

PREDS_DIR = os.path.join("results", "preds")

# Seeds. The first five are shared by every regime and configuration; E4 needs
# twenty molecule-grouped repeats and ten scaffold repeats for the gate.
SEEDS_MAIN = [42, 43, 44, 45, 46]
SEEDS_GATE_MOLECULE = list(range(42, 62))      # 20
SEEDS_GATE_SCAFFOLD = list(range(42, 52))      # 10

CONFIGS = ["fp", "onehot", "descriptors", "shuffled"]
REGIMES = ["random", "molecule", "scaffold"]

# Butina is the most expensive split to prepare: the pairwise distance list over
# 9,536 molecules is 45.4 M entries. It is kept out of the default matrix and
# requested explicitly, so a memory failure there cannot cost the rest.
BUTINA_CUTOFF = 0.6


def run_name(config, regime, seed):
    return f"{config}__{regime}__seed{seed}.csv.gz"


def path_for(config, regime, seed):
    return os.path.join(PREDS_DIR, run_name(config, regime, seed))


def planned_runs(include_butina=False):
    """The run matrix, in the order it will be executed.

    Ordered so that the runs the paper's core argument needs come first: if the
    session is cut short, E2 and E4 still have what they need.
    """
    runs = []

    # E2 and E4 core: the deployed configuration across regimes.
    for regime in REGIMES:
        for seed in SEEDS_MAIN:
            runs.append(("descriptors", regime, seed))

    # E4: the extra gate repeats.
    for seed in SEEDS_GATE_MOLECULE:
        runs.append(("descriptors", "molecule", seed))
    for seed in SEEDS_GATE_SCAFFOLD:
        runs.append(("descriptors", "scaffold", seed))

    # E3: the target-information control, on both informative regimes.
    for config in CONFIGS:
        if config == "descriptors":
            continue
        for regime in ("molecule", "scaffold"):
            for seed in SEEDS_MAIN:
                runs.append((config, regime, seed))

    # E3 also wants fingerprint-only under the random split, to show what the
    # old protocol would have reported without any target information.
    for seed in SEEDS_MAIN:
        runs.append(("fp", "random", seed))

    if include_butina:
        for config in ("descriptors", "fp"):
            for seed in SEEDS_MAIN:
                runs.append((config, "butina", seed))

    # Deduplicate, keeping first appearance.
    seen, ordered = set(), []
    for run in runs:
        if run not in seen:
            seen.add(run)
            ordered.append(run)
    return ordered


def per_isoform_run(data, regime, seed):
    """E3's twelve independent models: one forest per isoform, no target block.

    Each isoform's forest sees only fingerprints, trained and tested on that
    isoform's own rows under the same split. This is the configuration that
    cannot share anything across isoforms, so it bounds what the shared model
    buys.
    """
    train_rows, test_rows = common.split_indices(data, regime, seed)
    X = common.feature_matrix(data, "fp")

    pred = np.full(len(test_rows), np.nan)
    for label in common.ISOFORM_ORDER:
        mask_train = train_rows[data.isoform[train_rows] == label]
        mask_test = data.isoform[test_rows] == label
        if len(mask_train) < 10 or not mask_test.any():
            continue
        model = common.fit_forest(X[mask_train], data.y[mask_train], seed)
        pred[mask_test] = model.predict(X[test_rows[mask_test]])
        del model

    keep = ~np.isnan(pred)
    return {
        "config": "per_isoform",
        "regime": regime,
        "seed": int(seed),
        "test_rows": test_rows[keep],
        "y_true": data.y[test_rows[keep]],
        "y_pred": pred[keep],
        "isoform": data.isoform[test_rows[keep]],
        "mol_index": data.mol_index[test_rows[keep]],
        "scaffold": data.scaffold[test_rows[keep]],
        "n_train": int(len(train_rows)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true", help="show the matrix and exit")
    parser.add_argument("--butina", action="store_true", help="include the Butina split")
    parser.add_argument("--per-isoform", action="store_true",
                        help="also fit the twelve independent models")
    args = parser.parse_args()

    os.makedirs(PREDS_DIR, exist_ok=True)
    runs = planned_runs(include_butina=args.butina)

    if args.per_isoform:
        for regime in ("molecule", "scaffold"):
            for seed in SEEDS_MAIN:
                runs.append(("per_isoform", regime, seed))

    todo = [r for r in runs if not os.path.exists(path_for(*r))]
    print(f"{len(runs)} runs planned, {len(runs) - len(todo)} already on disk, "
          f"{len(todo)} to fit (~{len(todo) * 80 / 60:.0f} min)")
    if args.list:
        for config, regime, seed in todo:
            print(f"  {config:12s} {regime:9s} seed {seed}")
        return

    if not todo:
        print("nothing to do")
        return

    data = common.Dataset()
    print(f"dataset: {len(data)} rows, {len(data.molecules)} molecules, "
          f"{len(set(data.scaffold_of_molecule))} scaffolds")

    for i, (config, regime, seed) in enumerate(todo, 1):
        started = time.time()
        if config == "per_isoform":
            run = per_isoform_run(data, regime, seed)
        else:
            run = common.run_fit(data, config, regime, seed,
                                 want_similarity=(regime != "random"),
                                 butina_cutoff=BUTINA_CUTOFF)
        frame = common.predictions_frame(run)
        frame.to_csv(path_for(config, regime, seed), index=False, compression="gzip")

        value = common.r2(run["y_true"], run["y_pred"])
        print(f"[{i}/{len(todo)}] {config:12s} {regime:9s} seed {seed:3d}  "
              f"n_test={len(frame):5d}  R2={value:.4f}  ({time.time() - started:.0f}s)",
              flush=True)

    print("done")


if __name__ == "__main__":
    main()
