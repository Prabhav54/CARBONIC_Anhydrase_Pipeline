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

### E4, the selection order was implemented wrongly at first (28 October 2026)

PROTOCOL.md section 4 fixes the selection order as: lowest verdict flip rate,
then **coverage, meaning how many isoforms remain scored**, then agreement
between the molecule-grouped and scaffold-grouped verdicts, with ties broken
toward the rule that withholds more.

The first implementation of `choose()` in `analysis/e4_gate_stability.py`
sorted by flip rate, then **agreement**, then coverage **ascending**. That
skipped criterion 2, and it applied the last-resort tie-break as though it were
criterion 2. It selected the deployed bar plus a 50-molecule minimum.

Corrected to sort by flip rate, then coverage descending, then agreement
descending, with coverage ascending only as a final tie-break. The corrected
order selects a different rule: pass in at least 90% of repeated splits. Two
rules tie on flip rate at 0.000, and the one the protocol prefers is the one
with the greater coverage, 10 isoforms against 9.

This changed a result that had already been written into a draft. The draft
said the selected rule moved CA III and CA XIII from scored to withheld. It
does neither: the selected rule reproduces every verdict the server already
serves, and CA III was already withheld under the deployed rule's majority
verdict. The manuscript now reports the corrected outcome and both candidate
rules, since the choice between them is the authors' at Checkpoint 2.

Also recorded: one candidate rule's flip rate is zero by construction rather
than by measurement, because "passes in at least 90% of repeated splits" is a
property of the whole set of splits. The ranking now carries a
`flip_rate_is_degenerate` flag and the manuscript states the point, because
comparing it on flip rate against rules judged one split at a time is not like
for like.

### E3, the decision rule's stated branch was not the one taken (28 October 2026)

PROTOCOL.md section 3 says the descriptors may be called informative only if
the paired interval excludes zero **and the authors judge the size meaningful
at Checkpoint 2**, and that otherwise, "if the interval includes zero", the
paper states that the target block functions as an isoform label.

Neither branch applies cleanly. The interval excludes zero, at
0.0091 [0.0073, 0.0113], so the "includes zero" branch was not triggered. The
conclusion that the target block functions as a label was reached instead from
the shuffled control, for which the protocol fixed no decision rule: permuting
which isoform receives which descriptor vector costs nothing detectable,
+0.0034 [-0.0011, +0.0079].

The authors were asked to make this judgement, as the protocol's first branch
requires, and approved the reading that the block functions as a label. The
reasoning is that a representation carrying information about a protein cannot
be indifferent to which protein it is attached to. Recorded here because the
route to the conclusion was not the one written down in advance.

### Splits specified and not run (28 October 2026)

**Butina cluster.** PROTOCOL.md section 2 lists a Butina-cluster split at a
stated Tanimoto cutoff. It was implemented in `analysis/common.py` and is
available behind `--butina`, but it was not run. The pairwise distance list
over 9,536 molecules is 45.4 million entries, and the machine was under memory
pressure severe enough that a background job had already been killed by the
host. The three regimes that carry the argument were all run. An earlier draft
of the manuscript said four regimes were used; corrected to three.

**Temporal.** PROTOCOL.md section 2 makes a temporal split conditional on
document years being retrievable, "which is decided in E5 and recorded either
way". E5 retrieved `document_chembl_id` but not the document year, so the
decision was never recorded. It is recorded now: a temporal split was not run,
and the document identifiers needed to add one are in
`results/e5_raw_activities.csv.gz`, so it remains straightforward to do.

### E7, the box-placement finding was not reproduced (28 October 2026)

PROTOCOL.md section 7 requires E7 to record "the box-placement finding that
five of eight earlier box centres sat 16 to 24 A from the catalytic zinc".
`analysis/e7_docking_check.py` does not compute it and the ledger does not
carry it. The claim is documented in `src/pipeline/receptor_prep.py` lines 12
to 17 as a defect already fixed, and the eight earlier box centres it refers to
are not preserved in the current `pocket_metadata.csv`, which holds the
corrected zinc-anchored boxes. The manuscript therefore does not make the
claim. Reproducing it would require recovering the superseded box definitions
from history.

### Not a deviation, recorded for the write-up

E4 reports the deployed rule applied to the **random forest alone** at seed 42,
because that is what the repeated-split experiment fits. The shipped verdicts in
`artifacts/models/isoforms.json` come from the deployed 0.7/0.3 ensemble. The two
can disagree for an isoform sitting near the bar: CA III is withheld in the
shipped table (ensemble R2 0.0591) but clears 0.30 for the forest at seed 42.
The manuscript must not present the E4 single-split column as the shipped
verdict, and says which model produced each number.
