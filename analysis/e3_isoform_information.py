"""E3: what the isoform input actually contributes.

Reads saved predictions; fits nothing.

The deployed model appends four sequence descriptors to the fingerprint. Those
four numbers take exactly one constant value per isoform, so they cannot encode
anything that varies within an isoform. The open question is whether their
numeric geometry helps a forest generalise across isoforms relative to a plain
12-way label.

Pre-registered decision rule: the descriptors may be described as carrying
information beyond the isoform label only if the paired interval of
(descriptors minus one-hot) excludes zero. Otherwise the paper states that the
target block functions as an isoform label, and the limitation about not being
able to extrapolate to an unseen isoform follows from that.

The shuffled control keeps the four descriptor values and their per-isoform
constancy but permutes which isoform gets which vector. If the descriptors were
only acting as a label, shuffling them should change nothing: a permuted label
is still a label.

Run from the project root:
    python -m analysis.e3_isoform_information
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())

from analysis import common, ledger
from analysis.run_experiments import SEEDS_MAIN, path_for

CONFIGS = ["fp", "onehot", "descriptors", "shuffled", "per_isoform"]
REGIMES = ["molecule", "scaffold"]

# The comparisons that carry a decision, named before the numbers were seen.
COMPARISONS = [
    ("descriptors", "onehot"),      # the pre-registered decision
    ("descriptors", "fp"),          # does target information help at all
    ("onehot", "fp"),               # how much a bare label buys
    ("descriptors", "shuffled"),    # does the identity of the mapping matter
    ("descriptors", "per_isoform"), # what sharing across isoforms buys
]


def load(config, regime, seed):
    path = path_for(config, regime, seed)
    return pd.read_csv(path) if os.path.exists(path) else None


def per_seed_r2(config, regime, seeds=SEEDS_MAIN):
    out = {}
    for seed in seeds:
        f = load(config, regime, seed)
        if f is None:
            continue
        out[seed] = common.r2(f["y_true"], f["y_pred"])
    return {k: v for k, v in out.items() if v is not None}


def summarise(config, regime, seeds=SEEDS_MAIN):
    values = per_seed_r2(config, regime, seeds)
    if not values:
        return None
    arr = np.array(list(values.values()))
    frames = [load(config, regime, s) for s in values]
    per_isoform = {}
    allf = pd.concat([f for f in frames if f is not None], ignore_index=True)
    for label, sub in allf.groupby("isoform"):
        per_isoform[label] = round(common.r2(sub["y_true"], sub["y_pred"]), 4)
    return {
        "n_seeds": len(arr),
        "r2_mean": round(float(arr.mean()), 4),
        "r2_sd": round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else None,
        "r2_per_seed": {str(k): round(v, 4) for k, v in values.items()},
        "r2_per_isoform_pooled": per_isoform,
        "n_test_mean": int(np.mean([len(f) for f in frames if f is not None])),
    }


def compare(a, b, regime, seeds=SEEDS_MAIN):
    """Paired per-seed difference in overall R2 between two configurations.

    Paired on the seed, which means paired on the split: both configurations saw
    exactly the same train and test rows, so the difference isolates the
    representation.
    """
    va, vb = per_seed_r2(a, regime, seeds), per_seed_r2(b, regime, seeds)
    shared = sorted(set(va) & set(vb))
    if not shared:
        return None
    diffs = [va[s] - vb[s] for s in shared]
    out = common.paired_interval(diffs)
    out.update({"comparison": f"{a} minus {b}", "regime": regime,
                "seeds": shared, "per_seed": [round(d, 4) for d in diffs]})
    return out


def main():
    configs, comparisons = {}, {}
    for regime in REGIMES:
        for config in CONFIGS:
            summary = summarise(config, regime)
            if summary:
                configs[f"{config}|{regime}"] = summary

    if not configs:
        print("no prediction files yet; run analysis.run_experiments first")
        return

    for regime in REGIMES:
        for a, b in COMPARISONS:
            result = compare(a, b, regime)
            if result:
                comparisons[f"{a}_minus_{b}|{regime}"] = result

    verdicts = {}
    key = "descriptors_minus_onehot|molecule"
    if key in comparisons:
        c = comparisons[key]
        verdicts["descriptors_beat_onehot_molecule_split"] = bool(c["excludes_zero"])
        verdicts["descriptors_minus_onehot_mean"] = c["mean"]
        verdicts["descriptors_minus_onehot_ci"] = [c["ci_low"], c["ci_high"]]
        verdicts["target_block_functions_as_a_label"] = bool(not c["excludes_zero"])
    key = "descriptors_minus_shuffled|molecule"
    if key in comparisons:
        c = comparisons[key]
        verdicts["shuffling_the_descriptor_mapping_matters"] = bool(c["excludes_zero"])
        verdicts["descriptors_minus_shuffled_mean"] = c["mean"]

    values = {"configurations": configs, "paired_comparisons": comparisons,
              "verdicts": verdicts, "seeds": SEEDS_MAIN,
              "model": "random forest alone (100 trees), not the deployed ensemble",
              "note": "The four descriptors take one constant 4-vector per "
                      "isoform (twelve in total), verified in "
                      "artifacts/models/isoforms.json, so they cannot encode "
                      "within-isoform variation."}

    ledger.record(
        key="e3_isoform_information",
        script="analysis/e3_isoform_information.py",
        values=values,
        inputs=sorted(p for c in CONFIGS for r in REGIMES for s in SEEDS_MAIN
                      if os.path.exists(p := path_for(c, r, s))),
        seed=None,
        notes="Target-information control. Configurations are paired on the "
              "seed, so each comparison holds the split fixed and varies only "
              "the representation.",
    )

    for regime in REGIMES:
        print(f"\n=== {regime} split ===")
        print(f"{'configuration':14s} {'R2 mean':>8s} {'SD':>7s} {'n_test':>7s}")
        for config in CONFIGS:
            s = configs.get(f"{config}|{regime}")
            if not s:
                continue
            print(f"{config:14s} {s['r2_mean']:8.4f} {(s['r2_sd'] or 0):7.4f} "
                  f"{s['n_test_mean']:7d}")
        print("  paired differences:")
        for a, b in COMPARISONS:
            c = comparisons.get(f"{a}_minus_{b}|{regime}")
            if not c:
                continue
            flag = "excludes zero" if c["excludes_zero"] else "includes zero"
            print(f"    {c['comparison']:32s} {c['mean']:+.4f} "
                  f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]  {flag}")

    print("\npre-registered verdicts:")
    for k, v in verdicts.items():
        print(f"  {k:44s} {v}")

    rows = []
    for key, s in configs.items():
        config, regime = key.split("|")
        rows.append({"config": config, "regime": regime,
                     "r2_mean": s["r2_mean"], "r2_sd": s["r2_sd"],
                     "n_seeds": s["n_seeds"], "n_test_mean": s["n_test_mean"]})
    pd.DataFrame(rows).to_csv(os.path.join("results", "e3_configurations.csv"), index=False)


if __name__ == "__main__":
    main()
