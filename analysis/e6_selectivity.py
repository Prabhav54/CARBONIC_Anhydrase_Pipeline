"""E6: can the shared model predict measured selectivity between two isoforms.

Reads saved predictions and recomputes the splits (which are deterministic
given the seed) to build the training-only baselines. Fits one thing: nothing.

The target is always a **measured** quantity: for a molecule measured against
both isoforms of a pair, the difference in its measured pAffinity. No
model-derived selectivity index appears anywhere, which is the mistake the
earlier version of this project made.

Four predictors, fixed in PROTOCOL.md before the runs:
  shared       the deployed shared model's predicted difference
  per_isoform  the difference of two independent per-isoform models
  constant     the training mean difference for that pair, which is what you
               get by knowing nothing about the molecule
  neighbour    the measured difference of the most similar training molecule
               that is itself measured against both isoforms

Metrics: Spearman rho, MAE of the difference, sign agreement, and enrichment of
truly selective molecules (measured difference above 1 log unit) in the top
predicted decile.

Pre-registered decision rule: the selectivity section survives only if the
shared model beats **every** baseline, with a paired interval excluding zero,
on at least one qualifying pair **under the scaffold split**. Beating only the
constant baseline is not enough.

Run from the project root:
    python -m analysis.e6_selectivity
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from rdkit import DataStructs
from scipy import stats

sys.path.insert(0, os.getcwd())

from analysis import common, ledger
from analysis.run_experiments import SEEDS_MAIN, path_for

MIN_SHARED_OVERALL = 200     # the qualifying bar, on the whole dataset
MIN_SHARED_IN_TEST = 30      # below this a pair's test estimate is not reported
SELECTIVE_THRESHOLD = 1.0    # log units, for "truly selective"
TOP_DECILE = 0.10
REGIMES = ["molecule", "scaffold"]


def load(config, regime, seed):
    path = path_for(config, regime, seed)
    return pd.read_csv(path) if os.path.exists(path) else None


def qualifying_pairs(data):
    """Isoform pairs with at least MIN_SHARED_OVERALL molecules measured on both."""
    sets = {label: set(data.df.loc[data.df["target_name"] == label, "clean_smiles"])
            for label in common.ISOFORM_ORDER}
    pairs = []
    for a, b in itertools.combinations(common.ISOFORM_ORDER, 2):
        shared = len(sets[a] & sets[b])
        if shared >= MIN_SHARED_OVERALL:
            pairs.append((a, b, shared))
    return sorted(pairs, key=lambda t: -t[2])


def pair_table(frame, a, b):
    """Test molecules measured against both isoforms, with truth and prediction.

    Returns a frame indexed by molecule with columns for each isoform's measured
    and predicted pAffinity. The difference is always b minus a.
    """
    sub = frame[frame["isoform"].isin([a, b])]
    wide = sub.pivot_table(index="mol_index", columns="isoform",
                           values=["y_true", "y_pred"], aggfunc="mean")
    if ("y_true", a) not in wide.columns or ("y_true", b) not in wide.columns:
        return None
    out = pd.DataFrame({
        "true_a": wide[("y_true", a)],
        "true_b": wide[("y_true", b)],
        "pred_a": wide[("y_pred", a)],
        "pred_b": wide[("y_pred", b)],
    }).dropna()
    if out.empty:
        return None
    out["measured_diff"] = out["true_b"] - out["true_a"]
    out["pred_diff"] = out["pred_b"] - out["pred_a"]
    return out


def training_difference_lookup(data, train_rows, a, b):
    """Measured differences for training molecules present in both isoforms."""
    sub = data.df.iloc[train_rows]
    sub = sub[sub["target_name"].isin([a, b])]
    wide = sub.pivot_table(index="clean_smiles", columns="target_name",
                           values="pAffinity", aggfunc="median")
    if a not in wide.columns or b not in wide.columns:
        return {}
    wide = wide[[a, b]].dropna()
    return (wide[b] - wide[a]).to_dict()


def neighbour_baseline(data, lookup, test_mol_indices):
    """Each test molecule's nearest training neighbour's measured difference.

    "Nearest" is maximum Tanimoto on the deployed fingerprint, among training
    molecules that are themselves measured against both isoforms of the pair.
    """
    if not lookup:
        return np.full(len(test_mol_indices), np.nan)

    index_of = {s: i for i, s in enumerate(data.molecules)}
    pool = [(index_of[s], d) for s, d in lookup.items() if s in index_of]
    if not pool:
        return np.full(len(test_mol_indices), np.nan)

    pool_fps = [data.fp_bits[i] for i, _ in pool]
    pool_diffs = np.array([d for _, d in pool])

    out = []
    for m in test_mol_indices:
        sims = DataStructs.BulkTanimotoSimilarity(data.fp_bits[m], pool_fps)
        out.append(pool_diffs[int(np.argmax(sims))])
    return np.array(out)


def score_predictor(measured, predicted):
    """Every metric for one predictor on one pair, or None where undefined."""
    ok = ~np.isnan(predicted)
    measured, predicted = measured[ok], predicted[ok]
    if len(measured) < 5 or np.std(predicted) == 0:
        return {"n": int(len(measured)), "spearman": None, "mae": None,
                "sign_agreement": None, "enrichment_top_decile": None}

    selective = np.abs(measured) > SELECTIVE_THRESHOLD
    k = max(1, int(round(TOP_DECILE * len(measured))))
    top = np.argsort(-np.abs(predicted))[:k]
    base = selective.mean()
    return {
        "n": int(len(measured)),
        "spearman": round(float(stats.spearmanr(measured, predicted).statistic), 4),
        "mae": round(float(np.mean(np.abs(measured - predicted))), 4),
        "sign_agreement": round(float(np.mean(
            np.sign(measured) == np.sign(predicted))), 4),
        "frac_selective": round(float(base), 4),
        "enrichment_top_decile": (round(float(selective[top].mean() / base), 4)
                                  if base > 0 else None),
    }


def run_pair(data, a, b, regime, seeds=SEEDS_MAIN):
    """All four predictors on one isoform pair, per seed."""
    per_seed = {}
    for seed in seeds:
        shared_frame = load("descriptors", regime, seed)
        if shared_frame is None:
            continue
        table = pair_table(shared_frame, a, b)
        if table is None or len(table) < MIN_SHARED_IN_TEST:
            continue

        measured = table["measured_diff"].to_numpy(float)
        mol_indices = table.index.to_numpy()

        predictors = {"shared": table["pred_diff"].to_numpy(float)}

        independent = load("per_isoform", regime, seed)
        if independent is not None:
            ind_table = pair_table(independent, a, b)
            if ind_table is not None:
                aligned = ind_table.reindex(table.index)["pred_diff"].to_numpy(float)
                predictors["per_isoform"] = aligned

        train_rows, _ = common.split_indices(data, regime, seed)
        lookup = training_difference_lookup(data, train_rows, a, b)
        if lookup:
            predictors["constant"] = np.full(
                len(measured), float(np.mean(list(lookup.values()))))
            predictors["neighbour"] = neighbour_baseline(data, lookup, mol_indices)

        per_seed[seed] = {name: score_predictor(measured, values)
                          for name, values in predictors.items()}
        per_seed[seed]["_n_test_shared"] = int(len(measured))
        per_seed[seed]["_frac_selective"] = round(
            float((np.abs(measured) > SELECTIVE_THRESHOLD).mean()), 4)
    return per_seed


def aggregate(per_seed, metric):
    """Mean and SD of one metric per predictor across seeds."""
    out = {}
    names = {n for s in per_seed.values() for n in s if not n.startswith("_")}
    for name in sorted(names):
        values = [s[name][metric] for s in per_seed.values()
                  if name in s and s[name].get(metric) is not None]
        if values:
            out[name] = {
                "mean": round(float(np.mean(values)), 4),
                "sd": round(float(np.std(values, ddof=1)), 4) if len(values) > 1 else None,
                "n_seeds": len(values),
            }
    return out


def paired_vs_baselines(per_seed, metric, higher_is_better=True):
    """Paired per-seed difference between the shared model and each baseline."""
    out = {}
    for name in ("per_isoform", "constant", "neighbour"):
        diffs = []
        for s in per_seed.values():
            if "shared" not in s or name not in s:
                continue
            x, y = s["shared"].get(metric), s[name].get(metric)
            if x is None or y is None:
                continue
            diffs.append((x - y) if higher_is_better else (y - x))
        if len(diffs) >= 2:
            out[name] = common.paired_interval(diffs)
            out[name]["per_seed"] = [round(d, 4) for d in diffs]
    return out


def main():
    data = common.Dataset()
    pairs = qualifying_pairs(data)
    print(f"{len(pairs)} isoform pairs qualify at >= {MIN_SHARED_OVERALL} shared molecules")

    results, verdicts = {}, {}
    for regime in REGIMES:
        for a, b, shared in pairs:
            per_seed = run_pair(data, a, b, regime)
            if not per_seed:
                continue
            key = f"{b} minus {a}|{regime}"
            spearman_paired = paired_vs_baselines(per_seed, "spearman", True)
            mae_paired = paired_vs_baselines(per_seed, "mae", False)

            # Which metric decides against which baseline. The constant
            # predictor has zero variance, so its Spearman correlation is
            # undefined for every dataset: that is a fact about the statistic,
            # not about these results, and comparing ranks against a predictor
            # that produces no ranking is meaningless. The constant is
            # therefore judged on MAE, where it is a real and often strong
            # baseline, and the informative baselines are judged on both.
            # Recorded in analysis/DEVIATIONS.md.
            def beaten(name):
                checks = []
                if name == "constant":
                    checks.append(mae_paired.get(name))
                else:
                    checks.append(spearman_paired.get(name))
                    checks.append(mae_paired.get(name))
                if any(c is None for c in checks):
                    return None
                return all(c["excludes_zero"] and c["mean"] > 0 for c in checks)

            outcomes = {name: beaten(name)
                        for name in ("per_isoform", "constant", "neighbour")}
            beats_all_spearman = bool(
                outcomes and all(v is True for v in outcomes.values()))
            results[key] = {
                "isoform_a": a,
                "isoform_b": b,
                "n_shared_overall": shared,
                "n_test_shared_mean": round(float(np.mean(
                    [s["_n_test_shared"] for s in per_seed.values()])), 1),
                "frac_selective_mean": round(float(np.mean(
                    [s["_frac_selective"] for s in per_seed.values()])), 4),
                "spearman": aggregate(per_seed, "spearman"),
                "mae": aggregate(per_seed, "mae"),
                "sign_agreement": aggregate(per_seed, "sign_agreement"),
                "enrichment_top_decile": aggregate(per_seed, "enrichment_top_decile"),
                "paired_spearman_vs_baselines": spearman_paired,
                "paired_mae_vs_baselines": mae_paired,
                "beaten_per_baseline": outcomes,
                "shared_beats_all_baselines_on_spearman": beats_all_spearman,
                "n_seeds": len(per_seed),
            }

    survivors = [k for k, v in results.items()
                 if k.endswith("|scaffold") and v["shared_beats_all_baselines_on_spearman"]]
    verdicts["pairs_where_shared_beats_all_baselines_scaffold_split"] = survivors
    verdicts["selectivity_section_survives"] = bool(survivors)

    ledger.record(
        key="e6_selectivity",
        script="analysis/e6_selectivity.py",
        values={"pairs": results, "verdicts": verdicts,
                "min_shared_overall": MIN_SHARED_OVERALL,
                "min_shared_in_test": MIN_SHARED_IN_TEST,
                "selective_threshold_log_units": SELECTIVE_THRESHOLD,
                "seeds": SEEDS_MAIN,
                "model": "random forest alone (100 trees), not the deployed ensemble"},
        inputs=[],
        seed=None,
        notes="Matched-molecule selectivity against three baselines. The target "
              "is the measured difference in pAffinity; no model-derived "
              "selectivity index is used. Differences are b minus a.",
    )

    for regime in REGIMES:
        rows = [(k, v) for k, v in results.items() if k.endswith(f"|{regime}")]
        if not rows:
            continue
        print(f"\n=== {regime} split: Spearman of predicted vs measured difference ===")
        print(f"{'pair':22s} {'n_test':>7s} {'shared':>7s} {'per_iso':>8s} "
              f"{'const':>7s} {'neighb':>7s}  beats all")
        for key, v in sorted(rows, key=lambda kv: -kv[1]["n_test_shared_mean"])[:12]:
            g = lambda n: v["spearman"].get(n, {}).get("mean")
            fmt = lambda x: f"{x:7.3f}" if x is not None else "      -"
            print(f"{key.split('|')[0]:22s} {v['n_test_shared_mean']:7.0f} "
                  f"{fmt(g('shared'))} {fmt(g('per_isoform'))} {fmt(g('constant'))} "
                  f"{fmt(g('neighbour'))}  "
                  f"{'YES' if v['shared_beats_all_baselines_on_spearman'] else 'no'}")

    print(f"\npre-registered verdict: selectivity section survives = "
          f"{verdicts['selectivity_section_survives']}")
    if survivors:
        print("  qualifying pairs under the scaffold split:")
        for s in survivors:
            print(f"    {s.split('|')[0]}")

    rows = []
    for key, v in results.items():
        pair, regime = key.split("|")
        row = {"pair": pair, "regime": regime,
               "n_shared_overall": v["n_shared_overall"],
               "n_test_shared": v["n_test_shared_mean"],
               "frac_selective": v["frac_selective_mean"],
               "beats_all": v["shared_beats_all_baselines_on_spearman"]}
        for name in ("shared", "per_isoform", "constant", "neighbour"):
            row[f"spearman_{name}"] = v["spearman"].get(name, {}).get("mean")
            row[f"mae_{name}"] = v["mae"].get(name, {}).get("mean")
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join("results", "e6_selectivity.csv"), index=False)


if __name__ == "__main__":
    main()
