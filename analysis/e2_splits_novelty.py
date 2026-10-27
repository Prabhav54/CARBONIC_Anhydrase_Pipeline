"""E2: how much of the reported accuracy depends on how the split was made.

Reads the prediction files written by `analysis.run_experiments`; fits nothing.

The question is whether the deployed molecule-grouped split is lenient, and if
so by how much. The pre-registered rule is that "lenient" may only be claimed
if the paired per-seed difference between the molecule and scaffold splits has
an interval excluding zero. The direction is not assumed.

The second half is novelty: under the molecule split, R2 by tier of each test
molecule's maximum Tanimoto similarity to the training set. A trend may only be
claimed if R2 rises across the ordered tiers and the intervals of the two
extreme tiers do not overlap.

Run from the project root:
    python -m analysis.e2_splits_novelty
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())

from analysis import common, ledger
from analysis.run_experiments import SEEDS_MAIN, path_for

REGIMES = ["random", "molecule", "scaffold"]
CONFIG = "descriptors"
# Resample the unit the split grouped on, so the interval reflects the right
# source of variation: molecules for a molecule split, scaffolds for a scaffold
# split. For the random split there is no grouping, so molecules are used and
# the interval is noted as optimistic.
BOOTSTRAP_GROUP = {"random": "mol_index", "molecule": "mol_index",
                   "scaffold": "scaffold", "butina": "mol_index"}


def load(config, regime, seed):
    path = path_for(config, regime, seed)
    return pd.read_csv(path) if os.path.exists(path) else None


def summarise_regime(config, regime, seeds=SEEDS_MAIN):
    """Across-seed overall and per-isoform summary for one split regime."""
    frames = {s: load(config, regime, s) for s in seeds}
    frames = {s: f for s, f in frames.items() if f is not None}
    if not frames:
        return None

    overall, per_isoform = {}, {}
    for seed, f in frames.items():
        overall[seed] = common.r2(f["y_true"], f["y_pred"])
        for label, sub in f.groupby("isoform"):
            per_isoform.setdefault(label, {})[seed] = {
                "r2": common.r2(sub["y_true"], sub["y_pred"]),
                "n_test": int(len(sub)),
                "n_molecules": int(sub["mol_index"].nunique()),
            }

    values = np.array([v for v in overall.values() if v is not None])
    # The interval is computed on the pooled predictions of the first seed, so
    # it describes sampling of molecules rather than of seeds; the across-seed
    # SD below describes seed variation. Both are reported because they answer
    # different questions.
    first = frames[sorted(frames)[0]]
    low, high = common.bootstrap_r2(first["y_true"], first["y_pred"],
                                    first[BOOTSTRAP_GROUP[regime]], seed=0)

    summary = {
        "regime": regime,
        "config": config,
        "n_seeds": len(values),
        "r2_mean": round(float(values.mean()), 4),
        "r2_sd": round(float(values.std(ddof=1)), 4) if len(values) > 1 else None,
        "r2_min": round(float(values.min()), 4),
        "r2_max": round(float(values.max()), 4),
        "r2_per_seed": {str(k): (round(v, 4) if v is not None else None)
                        for k, v in overall.items()},
        "r2_bootstrap_ci_seed_first": [low, high],
        "bootstrap_resampled": BOOTSTRAP_GROUP[regime],
        "n_test_mean": int(np.mean([len(f) for f in frames.values()])),
    }

    rows = {}
    for label, by_seed in per_isoform.items():
        r2s = np.array([d["r2"] for d in by_seed.values() if d["r2"] is not None])
        ns = np.array([d["n_test"] for d in by_seed.values()])
        rows[label] = {
            "n_seeds": len(r2s),
            "r2_mean": round(float(r2s.mean()), 4) if len(r2s) else None,
            "r2_sd": round(float(r2s.std(ddof=1)), 4) if len(r2s) > 1 else None,
            "r2_min": round(float(r2s.min()), 4) if len(r2s) else None,
            "r2_max": round(float(r2s.max()), 4) if len(r2s) else None,
            "n_test_mean": round(float(ns.mean()), 1),
            "n_test_min": int(ns.min()),
            "n_test_max": int(ns.max()),
        }
    summary["per_isoform"] = rows
    return summary


def paired_between_regimes(config, a, b, seeds=SEEDS_MAIN):
    """Paired per-seed difference in overall R2 between two split regimes."""
    diffs, used = [], []
    for seed in seeds:
        fa, fb = load(config, a, seed), load(config, b, seed)
        if fa is None or fb is None:
            continue
        ra, rb = common.r2(fa["y_true"], fa["y_pred"]), common.r2(fb["y_true"], fb["y_pred"])
        if ra is None or rb is None:
            continue
        diffs.append(ra - rb)
        used.append(seed)
    if not diffs:
        return None
    out = common.paired_interval(diffs)
    out.update({"comparison": f"{a} minus {b}", "seeds": used,
                "per_seed": [round(d, 4) for d in diffs]})
    return out


def novelty_tiers(config, regime, seeds=SEEDS_MAIN):
    """R2 by similarity tier, pooled across seeds and also per seed.

    Pooling across seeds is what makes the thin tiers reportable at all: fewer
    than a hundred test molecules fall below 0.40 similarity in any single
    split. The per-seed spread is kept so the pooled number is not mistaken for
    a tighter measurement than it is.
    """
    pooled, per_seed = [], {}
    for seed in seeds:
        f = load(config, regime, seed)
        if f is None or "max_similarity" not in f.columns:
            continue
        f = f.copy()
        f["tier"] = common.tier_of(f["max_similarity"].to_numpy())
        f["seed"] = seed
        pooled.append(f)
        per_seed[seed] = {
            tier: {"n": int(len(sub)), "r2": common.r2(sub["y_true"], sub["y_pred"])}
            for tier, sub in f.groupby("tier")
        }

    if not pooled:
        return None
    allf = pd.concat(pooled, ignore_index=True)

    tiers = {}
    for tier in common.TIER_LABELS:
        sub = allf[allf["tier"] == tier]
        if sub.empty:
            tiers[tier] = {"n_pooled": 0}
            continue
        low, high = common.bootstrap_r2(sub["y_true"], sub["y_pred"],
                                        sub["mol_index"], n_boot=1000, seed=0)
        seed_values = [per_seed[s][tier]["r2"] for s in per_seed
                       if tier in per_seed[s] and per_seed[s][tier]["r2"] is not None]
        tiers[tier] = {
            "n_pooled": int(len(sub)),
            "n_molecules_pooled": int(sub["mol_index"].nunique()),
            "n_per_seed_mean": round(float(np.mean(
                [per_seed[s][tier]["n"] for s in per_seed if tier in per_seed[s]])), 1),
            "r2_pooled": round(common.r2(sub["y_true"], sub["y_pred"]), 4),
            "r2_ci": [low, high],
            "mae_pooled": round(common.mae(sub["y_true"], sub["y_pred"]), 4),
            "r2_per_seed_mean": round(float(np.mean(seed_values)), 4) if seed_values else None,
            "r2_per_seed_sd": (round(float(np.std(seed_values, ddof=1)), 4)
                               if len(seed_values) > 1 else None),
        }

    similarity = allf["max_similarity"].to_numpy()
    return {
        "tiers": tiers,
        "median_max_similarity": round(float(np.median(similarity)), 4),
        "mean_max_similarity": round(float(np.mean(similarity)), 4),
        "frac_below_0.40": round(float((similarity < 0.40).mean()), 4),
        "frac_at_least_0.85": round(float((similarity >= 0.85).mean()), 4),
    }


def main():
    regimes = {}
    for regime in REGIMES:
        summary = summarise_regime(CONFIG, regime)
        if summary:
            regimes[regime] = summary

    if not regimes:
        print("no prediction files yet; run analysis.run_experiments first")
        return

    comparisons = {}
    for a, b in (("molecule", "scaffold"), ("random", "molecule"), ("random", "scaffold")):
        if a in regimes and b in regimes:
            result = paired_between_regimes(CONFIG, a, b)
            if result:
                comparisons[f"{a}_minus_{b}"] = result

    tiers = novelty_tiers(CONFIG, "molecule")

    # Pre-registered decision rules, evaluated here rather than in prose.
    verdicts = {}
    key = "molecule_minus_scaffold"
    if key in comparisons:
        c = comparisons[key]
        verdicts["molecule_split_is_lenient"] = bool(c["excludes_zero"] and c["mean"] > 0)
        verdicts["molecule_minus_scaffold_r2"] = c["mean"]
        verdicts["molecule_minus_scaffold_ci"] = [c["ci_low"], c["ci_high"]]
    if tiers:
        ordered = [tiers["tiers"][t].get("r2_pooled") for t in common.TIER_LABELS]
        present = [v for v in ordered if v is not None]
        monotone = all(x <= y for x, y in zip(present, present[1:]))
        lo, hi = common.TIER_LABELS[0], common.TIER_LABELS[-1]
        ci_lo = tiers["tiers"][lo].get("r2_ci") or [None, None]
        ci_hi = tiers["tiers"][hi].get("r2_ci") or [None, None]
        separated = (None not in (ci_lo[1], ci_hi[0])) and ci_lo[1] < ci_hi[0]
        verdicts["tier_trend_monotone"] = bool(monotone)
        verdicts["tier_extremes_separated"] = bool(separated)
        verdicts["tier_trend_claimable"] = bool(monotone and separated)

    values = {"regimes": regimes, "paired_comparisons": comparisons,
              "novelty": tiers, "verdicts": verdicts,
              "model": "random forest alone (100 trees), not the deployed ensemble",
              "seeds": SEEDS_MAIN}

    ledger.record(
        key="e2_splits_novelty",
        script="analysis/e2_splits_novelty.py",
        values=values,
        inputs=sorted(path_for(CONFIG, r, s) for r in regimes for s in SEEDS_MAIN
                      if os.path.exists(path_for(CONFIG, r, s))),
        seed=None,
        notes="Split sensitivity and novelty tiers from saved predictions. R2 "
              "is 1 - SS_res/SS_tot on the test subset. Paired intervals "
              "bootstrap the per-seed differences; per-regime intervals "
              "resample the unit the split grouped on.",
    )

    print(f"{'regime':10s} {'n_test':>7s} {'R2 mean':>8s} {'SD':>7s} "
          f"{'min':>7s} {'max':>7s}  bootstrap CI")
    for regime, s in regimes.items():
        ci = s["r2_bootstrap_ci_seed_first"]
        print(f"{regime:10s} {s['n_test_mean']:7d} {s['r2_mean']:8.4f} "
              f"{(s['r2_sd'] or 0):7.4f} {s['r2_min']:7.4f} {s['r2_max']:7.4f}  "
              f"[{ci[0]}, {ci[1]}] by {s['bootstrap_resampled']}")

    print("\npaired differences (95% bootstrap of per-seed differences):")
    for name, c in comparisons.items():
        flag = "excludes zero" if c["excludes_zero"] else "includes zero"
        print(f"  {c['comparison']:24s} {c['mean']:+.4f} "
              f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]  {flag}")

    if tiers:
        print(f"\nnovelty under the molecule split (median max similarity "
              f"{tiers['median_max_similarity']}):")
        print(f"  {'tier':11s} {'n pooled':>9s} {'n/seed':>7s} {'R2':>7s}  CI")
        for tier in common.TIER_LABELS:
            t = tiers["tiers"][tier]
            if not t.get("n_pooled"):
                print(f"  {tier:11s} {'0':>9s}")
                continue
            ci = t["r2_ci"]
            print(f"  {tier:11s} {t['n_pooled']:9d} {t['n_per_seed_mean']:7.0f} "
                  f"{t['r2_pooled']:7.4f}  [{ci[0]}, {ci[1]}]")

    print("\npre-registered verdicts:")
    for k, v in verdicts.items():
        print(f"  {k:36s} {v}")

    rows = []
    for regime, s in regimes.items():
        for label, r in s["per_isoform"].items():
            rows.append({"regime": regime, "isoform": label, **r})
    pd.DataFrame(rows).to_csv(os.path.join("results", "e2_per_isoform.csv"), index=False)


if __name__ == "__main__":
    main()
