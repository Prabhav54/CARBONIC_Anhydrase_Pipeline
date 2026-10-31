"""Turns `results/ledger.json` into `paper/numbers.tex` as LaTeX macros.

Section 2.1 of the paper plan: the manuscript's prose contains no literal
figures. Every number is a macro defined here, so a number in the text cannot
drift from the result that produced it, and a number with no result behind it
cannot be written at all.

Each entry in MACROS names the macro, the ledger path it reads, and how to
format it. A path that is missing from the ledger is reported and the macro is
emitted as a loud placeholder rather than silently omitted, because a missing
macro in LaTeX is an error at compile time whereas a wrong one is not.

Run from the project root:
    python -m analysis.make_numbers
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())

from analysis import ledger

OUT = os.path.join("paper", "numbers.tex")


def integer(value):
    """Thousands-separated integer, as the manuscript sets numbers."""
    return f"{int(round(float(value))):,}"


def fixed(places):
    def formatter(value):
        return f"{float(value):.{places}f}"
    return formatter


def percent(places=1):
    """A fraction in [0, 1] rendered as a percentage without the sign."""
    def formatter(value):
        return f"{100 * float(value):.{places}f}"
    return formatter


def passthrough(value):
    return str(value)


# macro name, ledger path (dot separated, keys may contain spaces), formatter
MACROS = [
    # Test suite and environment
    ("TestsPassed", "phase0_pytest.values.passed", integer),
    ("TestsCollected", "phase0_pytest.values.collected", integer),
    ("TestsSkipped", "phase0_pytest.values.skipped", integer),

    # Dataset, from the independent re-fetch so the chain is traceable
    ("RawMeasurements", "e5_refetch.values.totals.chembl_raw_total_count", integer),
    ("DroppedSmiles", "e5_refetch.values.totals.dropped_unparsable_smiles", integer),
    ("DroppedRange", "e5_refetch.values.totals.dropped_out_of_range", integer),
    ("Measurements", "e5_refetch.values.totals.kept_measurements", integer),
    ("Pairs", "e5_refetch.values.totals.pairs_after_median_aggregation", integer),
    ("KiCount", "e5_refetch.values.totals.ki_kept", integer),
    ("IcFiftyCount", "e5_refetch.values.totals.ic50_kept", integer),
    ("Documents", "e5_refetch.values.totals.unique_documents", integer),

    # Data structure, from E1
    ("Molecules", "e1_data_audit.values.n_molecules", integer),
    ("Scaffolds", "e1_data_audit.values.n_scaffolds", integer),
    ("AcyclicMolecules", "e1_data_audit.values.n_acyclic_molecules", integer),
    ("MoleculesMultiIsoform", "e1_data_audit.values.molecules_on_two_or_more_isoforms", integer),
    ("PercentMultiIsoform", "e1_data_audit.values.frac_molecules_on_two_or_more_isoforms", percent(0)),
    ("MeanIsoformsPerMolecule", "e1_data_audit.values.mean_isoforms_per_molecule", fixed(2)),

    # The deployed split, and why a molecule split is not as strict as it sounds
    ("TrainRows", "e1_data_audit.values.deployed_split.train_rows", integer),
    ("TestRows", "e1_data_audit.values.deployed_split.test_rows", integer),
    ("TrainMolecules", "e1_data_audit.values.deployed_split.train_molecules", integer),
    ("TestMolecules", "e1_data_audit.values.deployed_split.test_molecules", integer),
    ("SharedMolecules", "e1_data_audit.values.deployed_split.shared_molecules", integer),
    ("PercentTestScaffoldsSeen", "e1_data_audit.values.deployed_split.frac_test_scaffolds_seen_in_train", percent(1)),
    ("PercentTestRowsOnTrainScaffold", "e1_data_audit.values.deployed_split.frac_test_rows_on_a_training_scaffold", percent(1)),

    # The deployed model, reproduced in this session
    ("DeployedRsq", "phase0_deployed_eval.values.overall.r2", fixed(4)),
    ("DeployedMae", "phase0_deployed_eval.values.overall.mae", fixed(4)),
    ("DeployedTestN", "phase0_deployed_eval.values.overall.n_test", integer),
    ("Features", "phase0_deployed_eval.values.n_features", integer),

    # E2, split sensitivity
    ("RandomSplitRsq", "e2_splits_novelty.values.regimes.random.r2_mean", fixed(4)),
    ("RandomSplitRsqSd", "e2_splits_novelty.values.regimes.random.r2_sd", fixed(4)),
    ("MoleculeSplitRsq", "e2_splits_novelty.values.regimes.molecule.r2_mean", fixed(4)),
    ("MoleculeSplitRsqSd", "e2_splits_novelty.values.regimes.molecule.r2_sd", fixed(4)),
    ("ScaffoldSplitRsq", "e2_splits_novelty.values.regimes.scaffold.r2_mean", fixed(4)),
    ("ScaffoldSplitRsqSd", "e2_splits_novelty.values.regimes.scaffold.r2_sd", fixed(4)),
    ("MoleculeMinusScaffold", "e2_splits_novelty.values.paired_comparisons.molecule_minus_scaffold.mean", fixed(4)),
    ("MoleculeMinusScaffoldLow", "e2_splits_novelty.values.paired_comparisons.molecule_minus_scaffold.ci_low", fixed(4)),
    ("MoleculeMinusScaffoldHigh", "e2_splits_novelty.values.paired_comparisons.molecule_minus_scaffold.ci_high", fixed(4)),
    ("MedianMaxSimilarity", "e2_splits_novelty.values.novelty.median_max_similarity", fixed(2)),

    # E3, what the target block contributes
    ("FingerprintOnlyRsq", "e3_isoform_information.values.configurations.fp|molecule.r2_mean", fixed(4)),
    ("OneHotRsq", "e3_isoform_information.values.configurations.onehot|molecule.r2_mean", fixed(4)),
    ("DescriptorsRsq", "e3_isoform_information.values.configurations.descriptors|molecule.r2_mean", fixed(4)),
    ("ShuffledRsq", "e3_isoform_information.values.configurations.shuffled|molecule.r2_mean", fixed(4)),
    ("PerIsoformRsq", "e3_isoform_information.values.configurations.per_isoform|molecule.r2_mean", fixed(4)),
    ("DescriptorsMinusOneHot", "e3_isoform_information.values.verdicts.descriptors_minus_onehot_mean", fixed(4)),
    ("DescriptorsMinusPerIsoform", "e3_isoform_information.values.paired_comparisons.descriptors_minus_per_isoform|molecule.mean", fixed(4)),
    ("DescriptorsMinusPerIsoformLow", "e3_isoform_information.values.paired_comparisons.descriptors_minus_per_isoform|molecule.ci_low", fixed(4)),
    ("DescriptorsMinusPerIsoformHigh", "e3_isoform_information.values.paired_comparisons.descriptors_minus_per_isoform|molecule.ci_high", fixed(4)),

    # E4, the gate
    ("GateSplitsMolecule", "e4_gate_stability.values.n_splits_molecule", integer),
    ("GateSplitsScaffold", "e4_gate_stability.values.n_splits_scaffold", integer),
    ("GateRsqBar", "e4_gate_stability.values.r2_bar", fixed(2)),
    ("GateMinMeasurements", "e4_gate_stability.values.min_measurements", integer),
    # The two isoforms whose verdict is decided by the draw.
    ("CaSixPassProbability", "e4_gate_stability.values.distribution_molecule.CA VI.frac_above_bar", percent(0)),
    ("CaSixRsqMin", "e4_gate_stability.values.distribution_molecule.CA VI.r2_min", fixed(2)),
    ("CaSixRsqMax", "e4_gate_stability.values.distribution_molecule.CA VI.r2_max", fixed(2)),
    ("CaSixTestMolecules", "e4_gate_stability.values.distribution_molecule.CA VI.n_test_molecules_mean", integer),
    ("CaThreePassProbability", "e4_gate_stability.values.distribution_molecule.CA III.frac_above_bar", percent(0)),
    ("CaThreeRsqMin", "e4_gate_stability.values.distribution_molecule.CA III.r2_min", fixed(2)),
    ("CaThreeRsqMax", "e4_gate_stability.values.distribution_molecule.CA III.r2_max", fixed(2)),
    ("CaThreeTestMolecules", "e4_gate_stability.values.distribution_molecule.CA III.n_test_molecules_mean", integer),
    # The single draw the deployed rule was originally read off. On it CA III
    # cleared the bar and would have been scored, which is the point
    # Figure 3's plus sign makes.
    ("CaThreeSingleSplitMolecules", "e4_gate_stability.values.deployed_single_split_verdicts.CA III.n_test_molecules", integer),
    ("CaThreeSingleSplitRsq", "e4_gate_stability.values.deployed_single_split_verdicts.CA III.r2", fixed(2)),
    ("CaThirteenTestMolecules", "e4_gate_stability.values.distribution_molecule.CA XIII.n_test_molecules_mean", integer),
    ("CaThirteenRsqSd", "e4_gate_stability.values.distribution_molecule.CA XIII.r2_sd", fixed(2)),
    ("CaTwoRsqSd", "e4_gate_stability.values.distribution_molecule.CA II.r2_sd", fixed(3)),
    ("CaTwoTestMolecules", "e4_gate_stability.values.distribution_molecule.CA II.n_test_molecules_mean", integer),
    # The deployed rule against the rule the selection order picked.
    ("DeployedFlipRate", "e4_gate_stability.values.rules_molecule.a_deployed.mean_flip_rate", fixed(3)),
    ("DeployedUnstable", "e4_gate_stability.values.rules_molecule.a_deployed.n_unstable_isoforms", integer),
    ("DeployedCoverage", "e4_gate_stability.values.rules_molecule.a_deployed.coverage", integer),
    # Read from the ranked table by the rule the selection order actually
    # picked, rather than naming a rule here, so that a change in the ranking
    # cannot leave the prose quoting the wrong rule's numbers.
    ("ChosenFlipRate", "e4_gate_stability.values.ranked_rules",
     lambda rows: fixed(3)(rows[0]["mean_flip_rate"])),
    ("ChosenCoverage", "e4_gate_stability.values.ranked_rules",
     lambda rows: integer(rows[0]["coverage"])),
    ("MinFiftyFlipRate", "e4_gate_stability.values.rules_molecule.b_min_n_50.mean_flip_rate", fixed(3)),
    ("MinFiftyCoverage", "e4_gate_stability.values.rules_molecule.b_min_n_50.coverage", integer),
    ("MinFiftyAgreement", "e4_gate_stability.values.ranked_rules", lambda rows: percent(0)(
        next(r["cross_split_agreement"] for r in rows if r["rule"] == "b_min_n_50"))),
    ("MovedByChosenRule", "e4_gate_stability.values.isoforms_moved_vs_deployed_rule",
     lambda v: str(len(v))),
    ("MovedVsShipped", "e4_gate_stability.values.isoforms_moved_vs_shipped_table",
     lambda v: str(len(v))),
    ("CiLowerFlipRate", "e4_gate_stability.values.rules_molecule.c_ci_lower.mean_flip_rate", fixed(3)),
    ("CiLowerCoverage", "e4_gate_stability.values.rules_molecule.c_ci_lower.coverage", integer),
    ("MajorityCoverage", "e4_gate_stability.values.rules_molecule.d_majority90.coverage", integer),
    # Cross-split agreement per rule, read from the ranked table so the figures
    # quoted in the prose are the ones the selection order acted on.
    ("ChosenAgreement", "e4_gate_stability.values.ranked_rules",
     lambda rows: percent(0)(rows[0]["cross_split_agreement"])),
    ("DeployedAgreement", "e4_gate_stability.values.ranked_rules", lambda rows: percent(0)(
        next(r["cross_split_agreement"] for r in rows if r["rule"] == "a_deployed"))),
    ("MajorityAgreement", "e4_gate_stability.values.ranked_rules", lambda rows: percent(0)(
        next(r["cross_split_agreement"] for r in rows if r["rule"] == "d_majority90"))),

    # E6 and E7 values quoted in the prose
    ("SelSurvivingPairs", "e6_selectivity.values.verdicts.pairs_where_shared_beats_all_baselines_scaffold_split",
     lambda v: str(len(v))),
    ("ZincSweepMin", "e7_docking_check.values.zinc_coordination",
     lambda d: f"{min(r['min_zinc_distance_A'] for r in d.values() if 'error' not in r):.2f}"),
    ("ZincSweepMax", "e7_docking_check.values.zinc_coordination",
     lambda d: f"{max(r['min_zinc_distance_A'] for r in d.values() if 'error' not in r):.2f}"),
    ("ZincSweepCount", "e7_docking_check.values.zinc_coordination",
     lambda d: str(sum(1 for r in d.values() if 'error' not in r))),

    # Median pAffinity for the two isoforms contrasted when explaining the score
    ("MedianCaTwelve", "e1_data_audit.values.per_isoform.CA XII.pAffinity_median", fixed(2)),
    ("MedianCaOne", "e1_data_audit.values.per_isoform.CA I.pAffinity_median", fixed(2)),
    ("CaThreeIqr", "e1_data_audit.values.per_isoform.CA III.pAffinity_iqr", fixed(2)),
    # Pairs, not distinct molecules. 89% of molecules are measured against more
    # than one isoform, so summing per-isoform molecule counts would double
    # count and "between them" would be wrong. Pairs are additive by
    # construction, so that is what this macro reports and what the prose says.
    ("ThinIsoformPairs", "e1_data_audit.values.per_isoform",
     lambda d: f"{sum(d[k]['pairs'] for k in ('CA III', 'CA VI', 'CA XIII')):,}"),

    # Values the prose previously carried as typed literals.
    ("RandomMinusScaffold", "e2_splits_novelty.values.paired_comparisons.random_minus_scaffold.mean", fixed(3)),
    ("CaThreeMeasured", "e4_gate_stability.values.measured_molecules.CA III", integer),
    ("TierLowMolecules", "e2_splits_novelty.values.novelty.tiers.<0.40.n_molecules_pooled", integer),
    ("TierHighMolecules", "e2_splits_novelty.values.novelty.tiers.>=0.85.n_molecules_pooled", integer),
    ("TierLowCiLow", "e2_splits_novelty.values.novelty.tiers.<0.40.r2_ci", lambda v: f"{v[0]:.2f}"),
    ("TierLowCiHigh", "e2_splits_novelty.values.novelty.tiers.<0.40.r2_ci", lambda v: f"{v[1]:.2f}"),
    # The re-docking actually returned four poses for 3HS4, not the five asked
    # for, so the prose must not say "the closest of five".
    ("RedockAzmNPoses", "e7_docking_check.values.redocking.3HS4.n_poses", integer),
    # Rank-1 zinc distances across the sweep. The minimum over all poses
    # flatters the protocol: in two structures the top-ranked pose does not
    # coordinate at all, and the paper has to say so.
    ("SweepRankOneMin", "e7_docking_check.values.zinc_coordination",
     lambda d: f"{min(r['rank1_zinc_distance_A'] for r in d.values() if 'error' not in r and r.get('rank1_zinc_distance_A') is not None):.2f}"),
    ("SweepRankOneMax", "e7_docking_check.values.zinc_coordination",
     lambda d: f"{max(r['rank1_zinc_distance_A'] for r in d.values() if 'error' not in r and r.get('rank1_zinc_distance_A') is not None):.2f}"),
    ("SweepRankOneCoordinating", "e7_docking_check.values.zinc_coordination",
     lambda d: str(sum(1 for r in d.values() if 'error' not in r
                       and r.get('rank1_zinc_distance_A') is not None
                       and r['rank1_zinc_distance_A'] <= 2.5))),

    # E2 novelty tiers, the two extremes
    ("TierLowRsq", "e2_splits_novelty.values.novelty.tiers.<0.40.r2_pooled", fixed(2)),
    ("TierLowN", "e2_splits_novelty.values.novelty.tiers.<0.40.n_pooled", integer),
    ("TierHighRsq", "e2_splits_novelty.values.novelty.tiers.>=0.85.r2_pooled", fixed(2)),
    ("TierHighN", "e2_splits_novelty.values.novelty.tiers.>=0.85.n_pooled", integer),

    # E5 headroom on the best measured isoform
    ("CaTwoCeiling", "e5_noise_ceiling.values.observed_vs_ceiling.CA II.r2_ceiling", fixed(2)),
    ("CaTwoObserved", "e5_noise_ceiling.values.observed_vs_ceiling.CA II.observed_r2", fixed(2)),
    ("CaTwoHeadroom", "e5_noise_ceiling.values.observed_vs_ceiling.CA II.headroom", fixed(2)),

    # E6, the pair that matters clinically
    ("SelIxIiShared", "e6_selectivity.values.pairs.CA IX minus CA II|scaffold.spearman.shared.mean", fixed(2)),
    ("SelIxIiPerIsoform", "e6_selectivity.values.pairs.CA IX minus CA II|scaffold.spearman.per_isoform.mean", fixed(2)),
    ("SelIxIiNeighbour", "e6_selectivity.values.pairs.CA IX minus CA II|scaffold.spearman.neighbour.mean", fixed(2)),
    ("SelIxIiN", "e6_selectivity.values.pairs.CA IX minus CA II|scaffold.n_test_shared_mean", integer),
    ("SelQualifyingPairs", "e1_data_audit.values.e6_qualifying_pairs", lambda v: str(len(v))),

    # E5, the noise ceiling
    ("RepeatedPairs", "e5_noise_ceiling.values.n_pairs_with_2_or_more_documents", integer),
    ("PercentRepeatedPairs", "e5_noise_ceiling.values.frac_pairs_repeated", percent(1)),
    ("NoiseSigma", "e5_noise_ceiling.values.estimates.one_pair.pooled.noise_sigma", fixed(3)),
    ("NoiseSdDifference", "e5_noise_ceiling.values.estimates.one_pair.pooled.sd_of_difference", fixed(3)),
    ("RsqCeiling", "e5_noise_ceiling.values.estimates.one_pair.pooled.r2_ceiling", fixed(3)),
    ("PercentDifferAbovePointThree", "e5_noise_ceiling.values.estimates.one_pair.pooled.frac_differing_above_0.3", percent(0)),
    ("PercentDifferAboveOne", "e5_noise_ceiling.values.estimates.one_pair.pooled.frac_differing_above_1.0", percent(0)),

    # E7, docking
    ("BoxSize", "e7_docking_check.values.protocol.box_size_A", fixed(0)),
    ("Exhaustiveness", "e7_docking_check.values.protocol.exhaustiveness", integer),
    ("NPoses", "e7_docking_check.values.protocol.n_poses", integer),
    ("ZincContactCutoff", "e7_docking_check.values.protocol.zinc_contact_cutoff_A", fixed(1)),
    ("GridSpacing", "e7_docking_check.values.protocol.grid_spacing_A", fixed(3)),
    ("RedockAzmRmsd", "e7_docking_check.values.redocking.3HS4.closest_pose_rmsd_A", fixed(2)),
    ("RedockAzmRankOneRmsd", "e7_docking_check.values.redocking.3HS4.rank1_rmsd_A", fixed(2)),
    ("RedockAzmZincDistance", "e7_docking_check.values.redocking.3HS4.rank1_zinc_distance_A", fixed(2)),
    ("RedockEzlRmsd", "e7_docking_check.values.redocking.3MDZ.closest_pose_rmsd_A", fixed(2)),
    ("NoZincAzmRmsd", "e7_docking_check.values.no_zinc_control.3HS4.closest_pose_rmsd_A", fixed(2)),
    ("NoZincEzlRmsd", "e7_docking_check.values.no_zinc_control.3MDZ.closest_pose_rmsd_A", fixed(2)),
    # The zinc force field's effect is on ranking, not on whether a near-native
    # pose is generated at all, so the rank-1 numbers carry the claim.
    ("NoZincAzmRankOneRmsd", "e7_docking_check.values.no_zinc_control.3HS4.rank1_rmsd_A", fixed(2)),
    ("NoZincAzmZincDistance", "e7_docking_check.values.no_zinc_control.3HS4.rank1_zinc_distance_A", fixed(2)),
    ("RedockAzmRank", "e7_docking_check.values.redocking.3HS4.closest_pose_rank", passthrough),
    ("NoZincAzmRank", "e7_docking_check.values.no_zinc_control.3HS4.closest_pose_rank", passthrough),
    ("RedockEzlRankOneRmsd", "e7_docking_check.values.redocking.3MDZ.rank1_rmsd_A", fixed(2)),
    ("RedockEzlZincDistance", "e7_docking_check.values.redocking.3MDZ.rank1_zinc_distance_A", fixed(2)),
    ("NoZincEzlZincDistance", "e7_docking_check.values.no_zinc_control.3MDZ.rank1_zinc_distance_A", fixed(2)),

    # E8, the server
    ("PredictOneSeconds", "e8_server_facts.values.predict_one_molecule.timing.median_s", fixed(1)),
    ("PredictFiveSeconds", "e8_server_facts.values.predict_five_molecules.timing.median_s", fixed(1)),
    ("DockMinSeconds", "e8_server_facts.values.dock.timing_all.min_s", fixed(0)),
    ("DockMaxSeconds", "e8_server_facts.values.dock.timing_all.max_s", fixed(0)),
    ("DockMedianSeconds", "e8_server_facts.values.dock.timing_all.median_s", fixed(0)),
]


def lookup(ledger_data, path):
    """Walks a dot-separated path, tolerating keys that contain dots or bars.

    Keys such as `frac_differing_above_0.3` and `fp|molecule` contain the
    separator or other punctuation, so at each level the longest matching key is
    tried before splitting further.
    """
    node, remaining = ledger_data, path
    while remaining:
        if not isinstance(node, dict):
            return None, f"path runs past a leaf at {remaining!r}"
        for key in sorted(node, key=len, reverse=True):
            if remaining == key:
                return node[key], None
            if remaining.startswith(key + "."):
                node, remaining = node[key], remaining[len(key) + 1:]
                break
        else:
            return None, f"no key for {remaining!r}"
    return node, None


def main():
    data = ledger.read()
    lines = [
        "% Generated by analysis/make_numbers.py from results/ledger.json.",
        "% Do not edit. Every number in the manuscript is one of these macros,",
        "% so that no figure in the prose can drift from the result behind it.",
        "",
    ]
    missing = []
    for name, path, formatter in MACROS:
        value, error = lookup(data, path)
        if error is not None or value is None:
            missing.append((name, path, error or "value is null"))
            lines.append(rf"\newcommand{{\{name}}}{{\textbf{{??{name}??}}}}")
            continue
        lines.append(rf"\newcommand{{\{name}}}{{{formatter(value)}}}")

    os.makedirs("paper", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    defined = len(MACROS) - len(missing)
    print(f"wrote {OUT}: {defined}/{len(MACROS)} macros defined")
    if missing:
        print(f"\n{len(missing)} macro(s) have no value in the ledger yet:")
        for name, path, why in missing:
            print(f"  \\{name:34s} {path}")
            print(f"  {'':34s} {why}")
        print("\nThese are emitted as ??NAME?? so they are visible in the PDF "
              "and cannot be mistaken for a real number.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
