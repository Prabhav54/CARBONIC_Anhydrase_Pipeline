# Deviations from `analysis/PROTOCOL.md`

Every departure from the pre-registered protocol is logged here with its date,
what changed, and why. An empty section means no deviation yet.

## Phase 0

No deviations. Phase 0 is the audit that precedes the protocol, so the protocol
does not constrain it.

Two observations made during Phase 0 that constrain later experiments, recorded
here because they were not foreseen when the master prompt was written:

1. **The 3D viewer exists.** The master prompt lists a 3D viewer among the
   features the live site lacks, and asks QA to treat any `3Dmol` occurrence as
   something to remove. 3Dmol.js 2.0.4 is in fact loaded and used on two panels
   (`templates/home.html:842-847, 968-971`). The QA rule in section 10 step 3 of
   the master prompt is amended: `3Dmol` is an allowed hit, and the server
   section may describe the viewer once E8 confirms it renders live. See
   `results/phase0_ground_truth.md` section 8.

2. **The docking numbers are not yet traceable.** The test suite asserts
   RMSD thresholds but does not record the measured values, and no no-zinc
   control exists in the suite. E7 is therefore a new script rather than a
   re-run of `tests/test_docking.py` alone, as section 5 E7 of the master prompt
   partly assumed. See `results/phase0_ground_truth.md` section 7.

## E1 to E8

### E1, scaffold definition (27 October 2026)

The protocol says "Bemis-Murcko scaffold" without fixing whether stereochemistry
is kept. Keeping it gives 2,757 scaffolds on this dataset, stripping it gives
2,657, and the 100 extra groups are stereoisomer pairs of a scaffold that is
already present. Chirality is **stripped**, which is the convention scaffold
splitters use, because the purpose is to keep near-identical structures on the
same side of a split. Two stereoisomers separated across train and test would
leak a near-identical structure while the split still looked strict. Fixed
before any E2 run.

### E6, which metric decides against which baseline (28 October 2026)

The protocol says the shared model must beat the baselines with a paired
interval excluding zero, and lists Spearman, MAE, sign agreement and enrichment
as the metrics. It does not say which metric settles which comparison.

The constant baseline predicts the same difference for every molecule, so it
has zero variance and its Spearman correlation is undefined, for any dataset.
That is a property of the statistic, not of these results: a rank metric cannot
score a predictor that produces no ranking. Comparing against the constant on
Spearman therefore cannot ever succeed, which would have made the
pre-registered rule unsatisfiable for a reason unrelated to the evidence.

The rule is read as: the constant baseline is judged on **MAE**, where it is a
real and often strong baseline, and the two informative baselines (independent
per-isoform models, nearest training neighbour) are judged on **both** Spearman
and MAE, each needing an interval excluding zero. The requirement that the
shared model beat every baseline is unchanged, and so is the requirement that
it do so under the scaffold split.

This was noticed after the first E6 run returned `nan` for every constant
comparison. The correction follows from the mathematics rather than from the
numbers: it would have been made the same way whichever pairs had won. Recorded
here because it was made after seeing a run.

### Not a deviation, recorded for the write-up

E4 reports the deployed rule applied to the **random forest alone** at seed 42,
because that is what the repeated-split experiment fits. The shipped verdicts in
`artifacts/models/isoforms.json` come from the deployed 0.7/0.3 ensemble. The two
can disagree for an isoform sitting near the bar: CA III is withheld in the
shipped table (ensemble R2 0.0591) but clears 0.30 for the forest at seed 42.
The manuscript must not present the E4 single-split column as the shipped
verdict, and says which model produced each number.
