"""E5 step 2: how much of the unexplained variance is measurement noise.

Uses `results/e5_raw_activities.csv.gz`, written by `analysis.e5_refetch_documents`.

The idea. If the same molecule is measured against the same isoform in two
independent papers, the two values should agree; they do not, and the spread
between them is measurement noise rather than anything a model could learn. For
two independent measurements of one quantity, the difference has variance
2 * sigma^2, so sigma = SD(difference) / sqrt(2).

Given sigma, no model can do better than

    R2max = 1 - sigma^2 / Var(y)

on that isoform, because sigma^2 of the variance in the labels is not signal.
Comparing the observed R2 with this ceiling says whether the model is the
limiting factor or the data is.

Two estimators are reported, because the obvious one is biased by molecules
that happen to be measured many times:

  `all_pairs`  every unordered pair of distinct documents for a
               (molecule, isoform), which over-weights heavily measured
               compounds such as acetazolamide;
  `one_pair`   one randomly chosen document pair per (molecule, isoform), which
               weights every repeated compound equally. This is the headline
               number, and the seed is recorded.

Per-isoform ceilings are reported only where at least 100 repeated pairs exist,
as pre-registered; otherwise the pooled estimate is used and labelled as pooled.

Run from the project root:
    python -m analysis.e5_noise_ceiling
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())

from analysis import common, ledger

RAW = os.path.join("results", "e5_raw_activities.csv.gz")
CURATED = os.path.join("artifacts", "data", "clean_training_data.csv")
MIN_PAIRS_PER_ISOFORM = 100
SEED = 42


def document_means(raw):
    """One value per (isoform, molecule, document): the median within a document.

    Collapsing within a document first is what makes the comparison
    between-document rather than within-assay: two values in the same paper are
    usually the same assay repeated, which is not the quantity of interest.
    """
    return (raw.groupby(["target_name", "clean_smiles", "document_chembl_id"])
               ["pAffinity"].median().reset_index())


def differences(per_document, rng):
    """Between-document differences, by both estimators."""
    all_pairs, one_pair = [], []
    for (isoform, _), group in per_document.groupby(["target_name", "clean_smiles"]):
        values = group["pAffinity"].to_numpy(float)
        if len(values) < 2:
            continue
        pairs = [(a, b) for a, b in itertools.combinations(range(len(values)), 2)]
        for a, b in pairs:
            all_pairs.append((isoform, abs(values[a] - values[b]), values[a] - values[b]))
        a, b = pairs[rng.integers(len(pairs))]
        one_pair.append((isoform, abs(values[a] - values[b]), values[a] - values[b]))
    columns = ["target_name", "abs_difference", "signed_difference"]
    return (pd.DataFrame(all_pairs, columns=columns),
            pd.DataFrame(one_pair, columns=columns))


def estimate(frame, label_variance, name):
    """Noise sigma and the implied R2 ceiling, overall and per isoform."""
    def one(sub, variance):
        d = sub["signed_difference"].to_numpy(float)
        if len(d) < 2 or variance is None or variance <= 0:
            return None
        # SD of the difference about zero: the mean difference should be zero
        # for independent repeats, and forcing that is the right model here.
        sd_difference = float(np.sqrt(np.mean(d ** 2)))
        sigma = sd_difference / np.sqrt(2.0)
        return {
            "n_pairs": int(len(d)),
            "sd_of_difference": round(sd_difference, 4),
            "mean_signed_difference": round(float(d.mean()), 4),
            "noise_sigma": round(float(sigma), 4),
            "noise_variance": round(float(sigma ** 2), 4),
            "label_variance": round(float(variance), 4),
            "r2_ceiling": round(float(1.0 - sigma ** 2 / variance), 4),
            "frac_differing_above_0.3": round(float((np.abs(d) > 0.3).mean()), 4),
            "frac_differing_above_1.0": round(float((np.abs(d) > 1.0).mean()), 4),
        }

    overall = one(frame, label_variance["__all__"])
    per_isoform = {}
    for isoform, sub in frame.groupby("target_name"):
        if len(sub) < MIN_PAIRS_PER_ISOFORM:
            continue
        result = one(sub, label_variance.get(isoform))
        if result:
            per_isoform[isoform] = result

    thin = sorted(set(frame["target_name"]) - set(per_isoform))
    return {"estimator": name, "pooled": overall, "per_isoform": per_isoform,
            "isoforms_below_pair_threshold": thin}


def main():
    if not os.path.exists(RAW):
        print(f"{RAW} is missing; run analysis.e5_refetch_documents first")
        return

    raw = pd.read_csv(RAW)
    curated = pd.read_csv(CURATED)

    # The variance the ceiling is relative to is the variance of the labels the
    # model is actually scored on, which is the curated, median-aggregated set.
    label_variance = {"__all__": float(curated["pAffinity"].var(ddof=1))}
    for isoform, sub in curated.groupby("target_name"):
        label_variance[isoform] = float(sub["pAffinity"].var(ddof=1))

    per_document = document_means(raw)
    repeated = (per_document.groupby(["target_name", "clean_smiles"])
                            .size().rename("n_documents").reset_index())
    rng = np.random.default_rng(SEED)
    all_pairs, one_pair = differences(per_document, rng)

    estimates = {
        "one_pair": estimate(one_pair, label_variance, "one random document pair per compound"),
        "all_pairs": estimate(all_pairs, label_variance, "every document pair"),
    }

    # Compare with the observed R2 from the reproduced deployed evaluation.
    observed = {}
    try:
        phase0 = ledger.read("phase0_deployed_eval")["values"]
        observed = {k: v["r2"] for k, v in phase0["per_isoform"].items()}
        observed["__all__"] = phase0["overall"]["r2"]
    except Exception:
        pass

    headline = estimates["one_pair"]
    gaps = {}
    for isoform, row in headline["per_isoform"].items():
        if isoform in observed and observed[isoform] is not None:
            gaps[isoform] = {
                "observed_r2": observed[isoform],
                "r2_ceiling": row["r2_ceiling"],
                "headroom": round(row["r2_ceiling"] - observed[isoform], 4),
            }
    if headline["pooled"] and observed.get("__all__") is not None:
        gaps["__all__"] = {
            "observed_r2": observed["__all__"],
            "r2_ceiling": headline["pooled"]["r2_ceiling"],
            "headroom": round(headline["pooled"]["r2_ceiling"] - observed["__all__"], 4),
        }

    values = {
        "n_raw_measurements": int(len(raw)),
        "n_documents": int(raw["document_chembl_id"].nunique()),
        "n_molecule_isoform_pairs": int(len(repeated)),
        "n_pairs_with_2_or_more_documents": int((repeated["n_documents"] >= 2).sum()),
        "frac_pairs_repeated": round(float((repeated["n_documents"] >= 2).mean()), 4),
        "max_documents_for_one_pair": int(repeated["n_documents"].max()),
        "estimates": estimates,
        "headline_estimator": "one_pair",
        "seed": SEED,
        "observed_vs_ceiling": gaps,
    }

    ledger.record(
        key="e5_noise_ceiling",
        script="analysis/e5_noise_ceiling.py",
        values=values,
        inputs=[RAW, CURATED],
        seed=SEED,
        notes="Measurement noise from between-document repeats. sigma = "
              "SD(difference)/sqrt(2); R2max = 1 - sigma^2/Var(y) with Var(y) "
              "from the curated labels the model is scored on. The headline "
              "estimator uses one random document pair per repeated compound.",
    )

    print(f"raw measurements {values['n_raw_measurements']}, documents "
          f"{values['n_documents']}")
    print(f"(molecule, isoform) pairs: {values['n_molecule_isoform_pairs']}, of which "
          f"{values['n_pairs_with_2_or_more_documents']} "
          f"({100 * values['frac_pairs_repeated']:.1f}%) appear in 2 or more documents")
    print(f"most documents for one pair: {values['max_documents_for_one_pair']}")

    for name, est in estimates.items():
        p = est["pooled"]
        if not p:
            continue
        print(f"\n{name} ({est['estimator']}):")
        print(f"  pooled: {p['n_pairs']} pairs, SD(diff) {p['sd_of_difference']}, "
              f"sigma {p['noise_sigma']}, R2 ceiling {p['r2_ceiling']}")
        print(f"  differ by >0.3 log: {100 * p['frac_differing_above_0.3']:.0f}%, "
              f">1.0 log: {100 * p['frac_differing_above_1.0']:.0f}%")

    if headline["per_isoform"]:
        print(f"\nper isoform (headline estimator, >= {MIN_PAIRS_PER_ISOFORM} pairs):")
        print(f"  {'isoform':9s} {'pairs':>6s} {'sigma':>6s} {'ceiling':>8s} "
              f"{'observed':>9s} {'headroom':>9s}")
        for isoform in common.ISOFORM_ORDER:
            row = headline["per_isoform"].get(isoform)
            if not row:
                continue
            g = gaps.get(isoform, {})
            obs = g.get("observed_r2")
            head = g.get("headroom")
            print(f"  {isoform:9s} {row['n_pairs']:6d} {row['noise_sigma']:6.3f} "
                  f"{row['r2_ceiling']:8.3f} "
                  f"{(f'{obs:.3f}' if obs is not None else '-'):>9s} "
                  f"{(f'{head:+.3f}' if head is not None else '-'):>9s}")
        if headline["isoforms_below_pair_threshold"]:
            print(f"  below the {MIN_PAIRS_PER_ISOFORM}-pair threshold, pooled "
                  f"estimate applies: "
                  f"{', '.join(headline['isoforms_below_pair_threshold'])}")


if __name__ == "__main__":
    main()
