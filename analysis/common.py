"""Shared machinery for E2, E3, E4 and E6: features, splits, metrics, intervals.

Written once so that every experiment uses the same featurisation and the same
definition of R2, and so that a split regime cannot quietly differ between two
scripts that claim to compare it.

Memory notes, because the machine running this has about 7 GB. The fingerprint
block is built once as float32 (31,253 x 1024 is 128 MB at float32 against
257 MB at float64) and the target block is appended per configuration rather
than materialising five full copies. Forests are fitted with a bounded `n_jobs`
for the same reason: scikit-learn copies the training matrix into each worker.
"""
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

sys.path.insert(0, os.getcwd())

RDLogger.DisableLog("rdApp.*")

DATA = os.path.join("artifacts", "data", "clean_training_data.csv")

FP_RADIUS, FP_BITS = 2, 1024          # must match the deployed model
N_TREES = 100                         # the deployed forest
RF_SEED_BASE = 42
TEST_SIZE = 0.2
N_JOBS = 4                            # bounded on purpose, see module docstring

ISOFORM_ORDER = ["CA I", "CA II", "CA III", "CA IV", "CA VA", "CA VB",
                 "CA VI", "CA VII", "CA IX", "CA XII", "CA XIII", "CA XIV"]

DESCRIPTOR_COLUMNS = ["Protein_Hydrophobicity", "Protein_Weight",
                      "Protein_Isoelectric", "Protein_Aromaticity"]

# Similarity tiers for the novelty analysis, fixed in PROTOCOL.md before any run.
TIER_EDGES = [0.0, 0.40, 0.55, 0.70, 0.85, 1.0001]
TIER_LABELS = ["<0.40", "0.40-0.55", "0.55-0.70", "0.70-0.85", ">=0.85"]

_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)


# ---------------------------------------------------------------- data loading

class Dataset:
    """The curated training set plus everything the splits and features need.

    Built once per process. `fp` is the per-molecule fingerprint matrix indexed
    by `mol_index`, so the 31,253 rows share 9,536 fingerprint rows rather than
    storing a fingerprint per row.
    """

    def __init__(self, path=DATA):
        df = pd.read_csv(path)
        self.df = df
        self.y = df["pAffinity"].to_numpy(np.float64)
        self.isoform = df["target_name"].to_numpy()

        # Molecule identity drives the grouping; one fingerprint per molecule.
        self.molecules = np.array(sorted(df["clean_smiles"].unique()))
        index_of = {s: i for i, s in enumerate(self.molecules)}
        self.mol_index = df["clean_smiles"].map(index_of).to_numpy()

        self.mols = [Chem.MolFromSmiles(s) for s in self.molecules]
        if any(m is None for m in self.mols):
            raise ValueError("some curated SMILES do not parse")

        self.fp_bits = [_morgan.GetFingerprint(m) for m in self.mols]   # for similarity
        self.fp = np.array([_morgan.GetFingerprintAsNumPy(m) for m in self.mols],
                           dtype=np.float32)

        # Bemis-Murcko with chirality stripped, the splitter convention. See
        # analysis/e1_data_audit.py for why.
        self.scaffold_of_molecule = np.array([
            MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) or "acyclic"
            for m in self.mols])
        self.scaffold = self.scaffold_of_molecule[self.mol_index]

        self.descriptors = df[DESCRIPTOR_COLUMNS].to_numpy(np.float32)
        self.isoform_codes = np.array([ISOFORM_ORDER.index(a) for a in self.isoform])

    def __len__(self):
        return len(self.df)


# ------------------------------------------------------------------- features

def feature_matrix(data, config, rng=None):
    """The model input for one of the pre-registered target-information configs.

    Configurations, exactly as PROTOCOL.md section 3 names them:
      `fp`          fingerprint only, so the prediction cannot depend on target
      `onehot`      fingerprint plus a 12-way one-hot isoform indicator
      `descriptors` fingerprint plus the four sequence descriptors (deployed)
      `shuffled`    fingerprint plus the four descriptors permuted across
                    isoforms, which keeps the numeric distribution and destroys
                    the mapping from isoform to vector
    """
    fp = data.fp[data.mol_index]
    if config == "fp":
        return fp

    if config == "onehot":
        block = np.zeros((len(data), len(ISOFORM_ORDER)), dtype=np.float32)
        block[np.arange(len(data)), data.isoform_codes] = 1.0
    elif config == "descriptors":
        block = data.descriptors
    elif config == "shuffled":
        if rng is None:
            raise ValueError("the shuffled control needs a seeded rng")
        # One permutation of the twelve isoform vectors, applied consistently:
        # every CA II row still gets the same vector, but it is some other
        # isoform's vector. This breaks the isoform-to-descriptor mapping while
        # leaving the descriptor values and their per-row constancy intact.
        unique = np.array([data.descriptors[data.isoform_codes == c][0]
                           for c in range(len(ISOFORM_ORDER))])
        block = unique[rng.permutation(len(ISOFORM_ORDER))][data.isoform_codes]
    else:
        raise ValueError(f"unknown configuration {config!r}")

    return np.hstack([fp, block.astype(np.float32)])


# --------------------------------------------------------------------- splits

def split_indices(data, regime, seed, test_size=TEST_SIZE, butina_cutoff=0.6):
    """Train and test row indices for one split regime and seed.

    Regimes:
      `random`    rows split at random, ignoring molecule identity. This is the
                  protocol the earlier work used and is included to show what it
                  costs, not as a recommendation.
      `molecule`  grouped on molecule, the deployed protocol.
      `scaffold`  grouped on Bemis-Murcko scaffold.
      `butina`    grouped on Butina cluster of the molecules at `butina_cutoff`
                  Tanimoto distance.
    """
    n = len(data)
    if regime == "random":
        splitter = ShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(splitter.split(np.arange(n)))

    if regime == "molecule":
        groups = data.mol_index
    elif regime == "scaffold":
        groups = data.scaffold
    elif regime == "butina":
        groups = butina_clusters(data, cutoff=butina_cutoff)[data.mol_index]
    else:
        raise ValueError(f"unknown split regime {regime!r}")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(splitter.split(np.arange(n), groups=groups))


_butina_cache = {}


def butina_clusters(data, cutoff=0.6):
    """Butina cluster id per molecule, at a Tanimoto *distance* cutoff.

    Cached per cutoff: the pairwise similarity over 9,536 molecules is the most
    expensive thing in this module and does not depend on the seed.
    """
    if cutoff in _butina_cache:
        return _butina_cache[cutoff]

    n = len(data.fp_bits)
    distances = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(data.fp_bits[i], data.fp_bits[:i])
        distances.extend(1.0 - s for s in sims)

    clusters = Butina.ClusterData(distances, n, cutoff, isDistData=True)
    labels = np.empty(n, dtype=np.int32)
    for cid, members in enumerate(clusters):
        for m in members:
            labels[m] = cid
    _butina_cache[cutoff] = labels
    return labels


# -------------------------------------------------------------------- novelty

def max_similarity_to_train(data, train_rows, test_rows, block=256):
    """Each test row's maximum Tanimoto similarity to any training molecule.

    Computed on molecules, not rows, then mapped back, because a molecule
    appears in up to twelve rows and the answer is the same for all of them.
    """
    train_mols = np.unique(data.mol_index[train_rows])
    test_mols = np.unique(data.mol_index[test_rows])
    train_fps = [data.fp_bits[i] for i in train_mols]

    best = {}
    for start in range(0, len(test_mols), block):
        for m in test_mols[start:start + block]:
            sims = DataStructs.BulkTanimotoSimilarity(data.fp_bits[m], train_fps)
            best[m] = max(sims) if sims else 0.0

    return np.array([best[m] for m in data.mol_index[test_rows]])


def tier_of(similarity):
    """Tier label per value, using the pre-registered edges."""
    idx = np.digitize(similarity, TIER_EDGES[1:-1], right=False)
    return np.array([TIER_LABELS[i] for i in idx])


# -------------------------------------------------------------------- metrics

def r2(y, yhat):
    """1 - SS_res/SS_tot about the mean of y. None when y has no variance."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    if ss_tot == 0.0:
        return None
    return 1.0 - float(((y - yhat) ** 2).sum()) / ss_tot


def rmse(y, yhat):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2)))


def mae(y, yhat):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def metrics(y, yhat):
    from scipy import stats
    out = {"n": int(len(y)), "r2": r2(y, yhat), "rmse": rmse(y, yhat), "mae": mae(y, yhat)}
    out["spearman"] = (float(stats.spearmanr(y, yhat).statistic)
                       if len(y) > 2 and np.std(y) > 0 else None)
    return out


def bootstrap_r2(y, yhat, groups, n_boot=1000, seed=0, alpha=0.05):
    """95% interval for R2, resampling *groups* (molecules or scaffolds).

    Resampling rows would treat the twelve rows of one molecule as twelve
    independent observations, which they are not. Returns (low, high), or
    (None, None) when the statistic is undefined.
    """
    y, yhat, groups = np.asarray(y, float), np.asarray(yhat, float), np.asarray(groups)
    unique = np.unique(groups)
    index_of = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)

    values = []
    for _ in range(n_boot):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([index_of[g] for g in drawn])
        value = r2(y[rows], yhat[rows])
        if value is not None:
            values.append(value)

    if not values:
        return None, None
    return (round(float(np.percentile(values, 100 * alpha / 2)), 4),
            round(float(np.percentile(values, 100 * (1 - alpha / 2))), 4))


def paired_interval(differences, n_boot=10000, seed=0, alpha=0.05):
    """Mean of paired per-seed differences with a 95% bootstrap interval.

    This is the test PROTOCOL.md requires before the word "better" may be used:
    the interval must exclude zero.
    """
    d = np.asarray(differences, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    low = float(np.percentile(means, 100 * alpha / 2))
    high = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return {
        "mean": round(float(d.mean()), 4),
        "sd": round(float(d.std(ddof=1)), 4) if len(d) > 1 else None,
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "excludes_zero": bool(low > 0 or high < 0),
        "n_pairs": int(len(d)),
    }


# --------------------------------------------------------------------- fitting

def fit_forest(X_train, y_train, seed):
    """The deployed forest, with a bounded worker count for memory headroom."""
    model = RandomForestRegressor(n_estimators=N_TREES, random_state=seed,
                                  n_jobs=N_JOBS)
    model.fit(X_train, y_train)
    return model


def run_fit(data, config, regime, seed, want_similarity=False, butina_cutoff=0.6):
    """One fit: split, featurise, fit the forest, return per-row predictions.

    Returns a dict with the test rows, their truth and predictions, the isoform
    of each, and optionally each test row's maximum similarity to training.
    Nothing is aggregated here, so one run can serve the overall table, the
    per-isoform table and the tier table without refitting.
    """
    rng = np.random.default_rng(seed)
    train_rows, test_rows = split_indices(data, regime, seed,
                                          butina_cutoff=butina_cutoff)
    X = feature_matrix(data, config, rng=rng)
    model = fit_forest(X[train_rows], data.y[train_rows], seed)
    pred = model.predict(X[test_rows])
    del X, model

    out = {
        "config": config,
        "regime": regime,
        "seed": int(seed),
        "test_rows": test_rows,
        "y_true": data.y[test_rows],
        "y_pred": pred,
        "isoform": data.isoform[test_rows],
        "mol_index": data.mol_index[test_rows],
        "scaffold": data.scaffold[test_rows],
        "n_train": int(len(train_rows)),
    }
    if want_similarity:
        out["max_similarity"] = max_similarity_to_train(data, train_rows, test_rows)
    return out


def predictions_frame(run):
    """One run as a tidy frame, for results/preds/."""
    frame = pd.DataFrame({
        "config": run["config"],
        "regime": run["regime"],
        "seed": run["seed"],
        "isoform": run["isoform"],
        "mol_index": run["mol_index"],
        "scaffold": run["scaffold"],
        "y_true": run["y_true"],
        "y_pred": run["y_pred"],
    })
    if "max_similarity" in run:
        frame["max_similarity"] = run["max_similarity"]
    return frame
