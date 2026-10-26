"""Re-runs the deployed model's held-out evaluation in this session.

Phase 0, step 3 of the paper plan. The point is not to discover anything new:
it is to make artifacts/models/isoform_metrics.json reproducible, so the
per-isoform table in the manuscript comes from an execution rather than from a
file somebody wrote once.

What this uses, deliberately:
  * artifacts/test.csv  -- the saved split (GroupShuffleSplit by molecule,
    test_size 0.2, seed 42), not a fresh split;
  * artifacts/models/ensemble.npz through src.pipeline.potency_model -- the
    NumPy inference path the Vercel function actually runs, so the numbers
    describe the deployed predictor and not a re-fit of it.

R2 is the coefficient of determination computed on the test set as
1 - SS_res / SS_tot, with SS_tot taken about the mean of that same test subset.
For a per-isoform row the subset is that isoform's test rows, so each row's R2
is relative to that isoform's own variance.

Run from the project root:
    python -m analysis.phase0_reproduce_eval
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())

from analysis import ledger
from src.components.data_transformation import PROTEIN_FEATURE_COLUMNS
from src.pipeline.potency_model import fingerprints, get_model

TEST_PATH = os.path.join("artifacts", "test.csv")
TRAIN_PATH = os.path.join("artifacts", "train.csv")
ENSEMBLE_PATH = os.path.join("artifacts", "models", "ensemble.npz")
DEPLOYED_METRICS_PATH = os.path.join("artifacts", "models", "isoform_metrics.json")
PREDS_PATH = os.path.join("results", "preds", "phase0_deployed_test.csv")

# Roman-numeral order, as the isoform table and every table in the paper use.
ISOFORM_ORDER = ["CA I", "CA II", "CA III", "CA IV", "CA VA", "CA VB",
                 "CA VI", "CA VII", "CA IX", "CA XII", "CA XIII", "CA XIV"]


def r2(y, yhat):
    """1 - SS_res / SS_tot about the mean of y. None when y has no variance."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    if ss_tot == 0.0:
        return None
    return 1.0 - float(((y - yhat) ** 2).sum()) / ss_tot


def mae(y, yhat):
    return float(np.abs(np.asarray(y, float) - np.asarray(yhat, float)).mean())


def build_features(df):
    """Fingerprint bits then the four protein descriptors, in training order.

    Mirrors src.components.data_transformation.build_features. The descriptors
    are read from the split CSV rather than from isoforms.json, so this does not
    depend on the shipped table being in step with the training data.
    """
    X_fp, valid = fingerprints(df["clean_smiles"].tolist())
    protein = df.iloc[valid][PROTEIN_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    if np.isnan(protein).any():
        raise ValueError("protein descriptors are missing for some test rows")
    return np.hstack([X_fp, protein]), valid


def main():
    test = pd.read_csv(TEST_PATH)
    train = pd.read_csv(TRAIN_PATH)

    X, valid = build_features(test)
    kept = test.iloc[valid].reset_index(drop=True)
    dropped = len(test) - len(kept)

    model = get_model()
    pred = model.predict(X)

    os.makedirs(os.path.dirname(PREDS_PATH), exist_ok=True)
    pd.DataFrame({
        "clean_smiles": kept["clean_smiles"],
        "target_name": kept["target_name"],
        "y_true": kept["pAffinity"].to_numpy(float),
        "y_pred": pred,
    }).to_csv(PREDS_PATH, index=False)

    y = kept["pAffinity"].to_numpy(float)
    overall = {"n_test": int(len(y)), "r2": round(r2(y, pred), 4), "mae": round(mae(y, pred), 4)}

    per_isoform = {}
    for label in ISOFORM_ORDER:
        m = (kept["target_name"] == label).to_numpy()
        if not m.any():
            continue
        row_r2 = r2(y[m], pred[m])
        per_isoform[label] = {
            "n_test": int(m.sum()),
            "r2": None if row_r2 is None else round(row_r2, 4),
            "mae": round(mae(y[m], pred[m]), 4),
        }

    # Compare with the shipped file, which is what the live site and the audit
    # quote. A mismatch is a finding, not something to quietly overwrite.
    with open(DEPLOYED_METRICS_PATH) as f:
        deployed = json.load(f)
    diffs = []
    if deployed["overall"]["n_test"] != overall["n_test"]:
        diffs.append(f"overall n_test {deployed['overall']['n_test']} shipped "
                     f"vs {overall['n_test']} reproduced")
    for metric in ("r2", "mae"):
        delta = abs(deployed["overall"][metric] - overall[metric])
        if delta > 5e-4:
            diffs.append(f"overall {metric} {deployed['overall'][metric]} shipped "
                         f"vs {overall[metric]} reproduced (delta {delta:.4f})")
    for label, row in per_isoform.items():
        shipped = deployed["per_isoform"].get(label)
        if shipped is None:
            diffs.append(f"{label} absent from the shipped metrics")
            continue
        if shipped["n_test"] != row["n_test"]:
            diffs.append(f"{label} n_test {shipped['n_test']} shipped vs {row['n_test']} reproduced")
        for metric in ("r2", "mae"):
            if row[metric] is None or shipped.get(metric) is None:
                continue
            delta = abs(shipped[metric] - row[metric])
            if delta > 5e-4:
                diffs.append(f"{label} {metric} {shipped[metric]} shipped vs "
                             f"{row[metric]} reproduced (delta {delta:.4f})")

    values = {
        "overall": overall,
        "per_isoform": per_isoform,
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "n_test_smiles_unparsed": int(dropped),
        "n_features": int(X.shape[1]),
        "n_train_molecules": int(train["clean_smiles"].nunique()),
        "n_test_molecules": int(kept["clean_smiles"].nunique()),
        "train_test_molecule_overlap": int(
            len(set(train["clean_smiles"]) & set(kept["clean_smiles"]))),
        "disagreements_with_shipped_metrics": diffs,
    }

    ledger.record(
        key="phase0_deployed_eval",
        script="analysis/phase0_reproduce_eval.py",
        values=values,
        inputs=[TEST_PATH, TRAIN_PATH, ENSEMBLE_PATH],
        seed=42,
        notes="Deployed 0.7 RF + 0.3 gated-network ensemble scored through the "
              "NumPy inference path on the saved molecule-grouped test split. "
              "R2 = 1 - SS_res/SS_tot on the test subset.",
    )

    print(f"features {X.shape}  unparsed SMILES {dropped}")
    print(f"overall  n={overall['n_test']}  R2={overall['r2']}  MAE={overall['mae']}")
    print(f"{'isoform':9s} {'n_test':>7s} {'R2':>8s} {'MAE':>7s}")
    for label, row in per_isoform.items():
        print(f"{label:9s} {row['n_test']:7d} {row['r2']:8.4f} {row['mae']:7.4f}")
    print(f"molecule overlap train/test: {values['train_test_molecule_overlap']}")
    if diffs:
        print("\nDISAGREEMENTS WITH SHIPPED METRICS:")
        for d in diffs:
            print("  -", d)
    else:
        print("\nreproduced the shipped per-isoform metrics exactly (tolerance 5e-4)")


if __name__ == "__main__":
    main()
