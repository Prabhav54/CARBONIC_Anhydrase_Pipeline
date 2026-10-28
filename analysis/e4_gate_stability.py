"""E4: is the per-isoform reliability verdict stable, and what rule replaces it.

The paper's core experiment. Reads saved predictions; fits nothing.

The deployed gate scores an isoform if it has at least 100 measured molecules
and the ensemble reaches test R2 0.30 on it, judged on a single split with seed
42. Two things are wrong with that in principle, and this script measures both:
a single split gives one draw from a distribution, and no rule that ignores the
size of the held-out set can distinguish 0.71 on 20 molecules from 0.63 on
1,200.

Candidate rules were fixed in PROTOCOL.md before any of this ran:
  (a) deployed:   R2 >= 0.30 on one split, >= 100 measured molecules
  (b) min_n_50:   (a) plus at least 50 held-out molecules
      min_n_100:  (a) plus at least 100 held-out molecules
  (c) ci_lower:   lower bound of the 95% bootstrap interval of R2 >= 0.30
  (d) majority90: passes (a) in at least 90% of repeated splits

Selection order, also fixed in advance: lowest verdict flip rate, then
coverage, then agreement between the molecule and scaffold splits, with ties
broken toward the rule that withholds more.

Run from the project root:
    python -m analysis.e4_gate_stability
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())

from analysis import common, ledger
from analysis.run_experiments import (SEEDS_GATE_MOLECULE, SEEDS_GATE_SCAFFOLD,
                                      path_for)

CONFIG = "descriptors"
R2_BAR = 0.30                 # MIN_TEST_R2 as deployed
MIN_MEASUREMENTS = 100        # MIN_MEASUREMENTS as deployed
DEPLOYED_SEED = 42            # the single split the shipped verdict rests on
MAJORITY = 0.90

DATA = os.path.join("artifacts", "data", "clean_training_data.csv")


def load(regime, seed):
    path = path_for(CONFIG, regime, seed)
    return pd.read_csv(path) if os.path.exists(path) else None


def per_isoform_draws(regime, seeds):
    """For each isoform, its test R2 and held-out size on every repeated split.

    Also records a bootstrap interval per isoform per split, because rule (c)
    needs the lower bound and computing it here keeps every rule reading the
    same numbers.
    """
    draws = {label: [] for label in common.ISOFORM_ORDER}
    for seed in seeds:
        f = load(regime, seed)
        if f is None:
            continue
        for label, sub in f.groupby("isoform"):
            value = common.r2(sub["y_true"], sub["y_pred"])
            low, high = common.bootstrap_r2(sub["y_true"], sub["y_pred"],
                                            sub["mol_index"], n_boot=500, seed=seed)
            draws[label].append({
                "seed": int(seed),
                "r2": None if value is None else round(value, 4),
                "ci_low": low,
                "ci_high": high,
                "n_test": int(len(sub)),
                "n_test_molecules": int(sub["mol_index"].nunique()),
            })
    return {k: v for k, v in draws.items() if v}


def measured_molecules():
    """Molecules measured against each isoform, which rule (a)'s count bar uses."""
    df = pd.read_csv(DATA)
    return df.groupby("target_name")["clean_smiles"].nunique().to_dict()


def apply_rules(draws, counts):
    """Each candidate rule's verdict per isoform per split, plus its stability.

    `flip_rate` is the fraction of splits whose verdict differs from the
    isoform's own majority verdict. A rule that always says the same thing for
    an isoform has flip rate 0, whatever it says.
    """
    rules = {}

    def verdicts_for(name, decide):
        per_isoform = {}
        for label, rows in draws.items():
            enough = counts.get(label, 0) >= MIN_MEASUREMENTS
            votes = [bool(enough and decide(label, r, rows)) for r in rows]
            majority = sum(votes) > len(votes) / 2
            per_isoform[label] = {
                "pass_fraction": round(sum(votes) / len(votes), 4),
                "majority_verdict": "scored" if majority else "withheld",
                "flip_rate": round(sum(v != majority for v in votes) / len(votes), 4),
                "n_splits": len(votes),
                "enough_measurements": bool(enough),
                "n_measured_molecules": counts.get(label, 0),
            }
        n = len(per_isoform)
        rules[name] = {
            "per_isoform": per_isoform,
            "mean_flip_rate": round(float(np.mean(
                [v["flip_rate"] for v in per_isoform.values()])), 4),
            "n_unstable_isoforms": sum(1 for v in per_isoform.values()
                                       if v["flip_rate"] > 0),
            "coverage": sum(1 for v in per_isoform.values()
                            if v["majority_verdict"] == "scored"),
            "coverage_fraction": round(sum(
                1 for v in per_isoform.values()
                if v["majority_verdict"] == "scored") / n, 4),
        }

    verdicts_for("a_deployed", lambda label, r, rows: r["r2"] is not None and r["r2"] >= R2_BAR)
    verdicts_for("b_min_n_50", lambda label, r, rows: (
        r["r2"] is not None and r["r2"] >= R2_BAR and r["n_test_molecules"] >= 50))
    verdicts_for("b_min_n_100", lambda label, r, rows: (
        r["r2"] is not None and r["r2"] >= R2_BAR and r["n_test_molecules"] >= 100))
    verdicts_for("c_ci_lower", lambda label, r, rows: (
        r["ci_low"] is not None and r["ci_low"] >= R2_BAR))

    # (d) is a property of the whole set of splits, not of one split, so every
    # split inherits the same verdict and the flip rate is 0 by construction.
    # That is the point of the rule, and the honest comparison is its coverage
    # and its agreement with the other rules, not its stability.
    def majority90(label, r, rows):
        passes = [x["r2"] is not None and x["r2"] >= R2_BAR for x in rows]
        return sum(passes) / len(passes) >= MAJORITY

    verdicts_for("d_majority90", majority90)
    return rules


def deployed_single_split_verdicts(draws, counts):
    """What the deployed rule says on seed 42 alone, for the random forest.

    This is NOT the verdict the server ships. The shipped table is produced by
    the 0.7/0.3 ensemble, and the two can disagree for an isoform near the bar.
    `shipped_verdicts()` reads the real thing; this exists only to show what a
    single split would have concluded for the model the repeats were run with.
    """
    out = {}
    for label, rows in draws.items():
        row = next((r for r in rows if r["seed"] == DEPLOYED_SEED), None)
        if row is None:
            continue
        enough = counts.get(label, 0) >= MIN_MEASUREMENTS
        out[label] = {
            "r2": row["r2"],
            "n_test_molecules": row["n_test_molecules"],
            "verdict": "scored" if (enough and row["r2"] is not None
                                    and row["r2"] >= R2_BAR) else "withheld",
        }
    return out


def shipped_verdicts():
    """The verdicts the deployed server actually serves, from isoforms.json.

    Produced by the deployed ensemble, not by the forest these repeats use, so
    this is the only honest answer to "what does the server currently do".
    """
    path = os.path.join("artifacts", "models", "isoforms.json")
    with open(path) as f:
        payload = json.load(f)
    out = {}
    for record in payload["isoforms"].values():
        out[record["label"]] = {
            "verdict": "scored" if record["pic50_quantiles"] else "withheld",
            "ensemble_test_r2": record.get("test_r2"),
            "ensemble_test_n": record.get("test_n"),
            "measured_molecules": record["measurements"],
        }
    return out


def distribution(draws):
    """Per isoform, the spread of R2 over repeated splits."""
    out = {}
    for label, rows in draws.items():
        values = np.array([r["r2"] for r in rows if r["r2"] is not None])
        ns = np.array([r["n_test_molecules"] for r in rows])
        if not len(values):
            continue
        out[label] = {
            "n_splits": len(values),
            "r2_mean": round(float(values.mean()), 4),
            "r2_sd": round(float(values.std(ddof=1)), 4) if len(values) > 1 else None,
            "r2_min": round(float(values.min()), 4),
            "r2_max": round(float(values.max()), 4),
            "r2_range": round(float(values.max() - values.min()), 4),
            "r2_p05": round(float(np.percentile(values, 5)), 4),
            "r2_p95": round(float(np.percentile(values, 95)), 4),
            "frac_above_bar": round(float((values >= R2_BAR).mean()), 4),
            "n_test_molecules_mean": round(float(ns.mean()), 1),
            "n_test_molecules_min": int(ns.min()),
            "n_test_molecules_max": int(ns.max()),
            "straddles_the_bar": bool((values >= R2_BAR).any() and (values < R2_BAR).any()),
        }
    return out


def choose(rules_molecule, rules_scaffold):
    """Applies the pre-registered selection order and returns the chosen rule."""
    rows = []
    for name, m in rules_molecule.items():
        s = rules_scaffold.get(name)
        agreement = None
        if s:
            shared = set(m["per_isoform"]) & set(s["per_isoform"])
            agreement = round(sum(
                m["per_isoform"][k]["majority_verdict"] == s["per_isoform"][k]["majority_verdict"]
                for k in shared) / len(shared), 4) if shared else None
        rows.append({
            "rule": name,
            "mean_flip_rate": m["mean_flip_rate"],
            "n_unstable_isoforms": m["n_unstable_isoforms"],
            "coverage": m["coverage"],
            "cross_split_agreement": agreement,
        })

    # PROTOCOL.md fixes the order as: lowest flip rate, then coverage meaning
    # how many isoforms remain scored, then molecule/scaffold agreement, with
    # ties broken toward the rule that withholds more. Coverage is therefore
    # criterion 2 and *more* coverage is better; withholding more is only the
    # last-resort tie-break. An earlier version of this function applied
    # agreement as criterion 2 and treated lower coverage as better, which is
    # not what was pre-registered and which selected a different rule.
    ranked = sorted(rows, key=lambda r: (
        r["mean_flip_rate"],
        -r["coverage"],
        -(r["cross_split_agreement"] or 0),
        r["coverage"],
    ))

    # One rule's flip rate is zero by construction rather than by measurement:
    # "passes in at least 90% of repeated splits" is a property of the whole
    # set of splits, so every split inherits the same verdict. Comparing it on
    # flip rate against rules whose flip rate is measured is not like for like,
    # and the ranking says so rather than hiding it.
    for row in ranked:
        row["flip_rate_is_degenerate"] = row["rule"] == "d_majority90"
    return ranked


def main():
    counts = measured_molecules()
    draws_molecule = per_isoform_draws("molecule", SEEDS_GATE_MOLECULE)
    draws_scaffold = per_isoform_draws("scaffold", SEEDS_GATE_SCAFFOLD)

    if not draws_molecule:
        print("no prediction files yet; run analysis.run_experiments first")
        return

    dist_molecule = distribution(draws_molecule)
    dist_scaffold = distribution(draws_scaffold)
    rules_molecule = apply_rules(draws_molecule, counts)
    rules_scaffold = apply_rules(draws_scaffold, counts) if draws_scaffold else {}
    ranked = choose(rules_molecule, rules_scaffold)
    deployed = deployed_single_split_verdicts(draws_molecule, counts)
    shipped = shipped_verdicts()

    chosen_name = ranked[0]["rule"] if ranked else None
    chosen_rows = rules_molecule.get(chosen_name, {}).get("per_isoform", {})
    deployed_rows = rules_molecule["a_deployed"]["per_isoform"]
    moved = [l for l in common.ISOFORM_ORDER
             if deployed_rows.get(l, {}).get("majority_verdict")
             != chosen_rows.get(l, {}).get("majority_verdict")]
    moved_vs_shipped = [l for l in common.ISOFORM_ORDER
                        if shipped.get(l, {}).get("verdict")
                        != chosen_rows.get(l, {}).get("majority_verdict")]

    values = {
        "isoforms_moved_vs_deployed_rule": moved,
        "isoforms_moved_vs_shipped_table": moved_vs_shipped,
        "n_splits_molecule": len(SEEDS_GATE_MOLECULE),
        "n_splits_scaffold": len(SEEDS_GATE_SCAFFOLD),
        "r2_bar": R2_BAR,
        "min_measurements": MIN_MEASUREMENTS,
        "measured_molecules": counts,
        "distribution_molecule": dist_molecule,
        "distribution_scaffold": dist_scaffold,
        "rules_molecule": rules_molecule,
        "rules_scaffold": rules_scaffold,
        "ranked_rules": ranked,
        "chosen_rule": ranked[0]["rule"] if ranked else None,
        "deployed_single_split_verdicts": deployed,
        "shipped_verdicts": shipped,
        "draws_molecule": draws_molecule,
        "draws_scaffold": draws_scaffold,
        "model": "random forest alone (100 trees), not the deployed ensemble",
    }

    ledger.record(
        key="e4_gate_stability",
        script="analysis/e4_gate_stability.py",
        values=values,
        inputs=sorted(p for s in SEEDS_GATE_MOLECULE
                      if os.path.exists(p := path_for(CONFIG, "molecule", s))),
        seed=None,
        notes=f"Gate stability over {len(SEEDS_GATE_MOLECULE)} molecule-grouped "
              f"and {len(SEEDS_GATE_SCAFFOLD)} scaffold-grouped splits. Candidate "
              "rules and the selection order were fixed in PROTOCOL.md before "
              "the runs.",
    )

    print(f"per-isoform test R2 over {len(SEEDS_GATE_MOLECULE)} molecule-grouped splits")
    print(f"{'isoform':9s} {'mean':>7s} {'SD':>6s} {'min':>7s} {'max':>7s} "
          f"{'range':>6s} {'n_mol':>6s} {'P(pass)':>8s}  straddles 0.30")
    for label in common.ISOFORM_ORDER:
        d = dist_molecule.get(label)
        if not d:
            continue
        print(f"{label:9s} {d['r2_mean']:7.3f} {(d['r2_sd'] or 0):6.3f} "
              f"{d['r2_min']:7.3f} {d['r2_max']:7.3f} {d['r2_range']:6.3f} "
              f"{d['n_test_molecules_mean']:6.0f} {d['frac_above_bar']:8.2f}  "
              f"{'YES' if d['straddles_the_bar'] else '-'}")

    print(f"\ncandidate rules, ranked by the pre-registered order")
    print(f"{'rule':14s} {'flip rate':>10s} {'unstable':>9s} {'coverage':>9s} "
          f"{'cross-split agree':>18s}")
    for r in ranked:
        print(f"{r['rule']:14s} {r['mean_flip_rate']:10.4f} "
              f"{r['n_unstable_isoforms']:9d} {r['coverage']:9d} "
              f"{str(r['cross_split_agreement']):>18s}")
    print(f"\nchosen by the selection order: {values['chosen_rule']}")

    # Three different verdicts get confused easily, so all three are printed
    # side by side: what the server ships (ensemble), what the deployed rule
    # concludes from the forest's majority over repeats, and what the selected
    # rule concludes.
    chosen = rules_molecule.get(values["chosen_rule"], {}).get("per_isoform", {})
    deployed_majority = rules_molecule["a_deployed"]["per_isoform"]
    print(f"\n{'isoform':9s} {'shipped':>9s} {'deployed':>9s} {'chosen':>9s}   change")
    for label in common.ISOFORM_ORDER:
        ship = shipped.get(label, {}).get("verdict", "-")
        dep = deployed_majority.get(label, {}).get("majority_verdict", "-")
        now = chosen.get(label, {}).get("majority_verdict", "-")
        mark = "<- moves" if dep != now else ""
        print(f"{label:9s} {ship:>9s} {dep:>9s} {now:>9s}   {mark}")

    moves = [l for l in common.ISOFORM_ORDER
             if deployed_majority.get(l, {}).get("majority_verdict")
             != chosen.get(l, {}).get("majority_verdict")]
    print(f"\nisoforms whose verdict changes, deployed rule to chosen rule: "
          f"{', '.join(moves) if moves else 'none'}")

    rows = []
    for label, d in dist_molecule.items():
        rows.append({"isoform": label, "regime": "molecule", **d})
    for label, d in dist_scaffold.items():
        rows.append({"isoform": label, "regime": "scaffold", **d})
    pd.DataFrame(rows).to_csv(os.path.join("results", "e4_gate_distribution.csv"), index=False)


if __name__ == "__main__":
    main()
