# Pre-registration: CA-Predictor paper experiments

Written before any experiment in E1 to E8 was run, and committed before the
first result. Date: 26 October 2026. Project commit at writing: `f0db9ad`.

The purpose of this file is to fix, in advance, what each experiment measures
and what rule decides what the paper will claim, so that a result cannot be
turned into a claim after the fact. Negative results are reported as findings.
If a result contradicts the planned claim, the claim changes, not the analysis.
Every departure from this file is logged in `analysis/DEVIATIONS.md` with its
reason.

## 0. Conventions that apply to every experiment

**Label.** pAffinity: ChEMBL pChEMBL values with Ki and IC50 pooled, 94.75% Ki
on this training set. Never called pIC50 in any output.

**R2.** The coefficient of determination on the test set, computed as
1 - SS_res / SS_tot, with SS_tot taken about the mean of the test subset being
scored. For a per-isoform figure the subset is that isoform's test rows, so the
value is relative to that isoform's own variance. Stated this way in every
table caption. Other metrics: RMSE, MAE, Spearman rho, all in pAffinity units.

**Seeds.** At least 5 seeds for every split regime; at least 20 for E4. Mean
and SD across seeds are reported, plus a 95% bootstrap interval that resamples
molecules, or scaffolds under a scaffold split, never rows.

**Paired comparisons.** A claim that one configuration is better than another
requires the 95% interval of the paired per-seed difference to exclude zero.
Otherwise the text says "no detectable difference". No claim rests on a
difference of means alone.

**No test-set tuning.** Hyperparameters are the deployed ones unless an
experiment is explicitly about a hyperparameter. Nothing is selected on test
performance.

**Models.** The deployed ensemble is 0.7 random forest (100 trees, seed 42)
plus 0.3 of a Keras network declared as stacked LSTM layers but fed length-1
sequences, which makes it a gated feed-forward network; it is described that
way throughout. Compute is limited, so repeated-split experiments use the
random forest alone and every table states which model produced it. The
deployed ensemble is used where a single fit suffices.

**Provenance.** Every script writes its numbers to `results/ledger.json`
through `analysis/ledger.py`, with script name, git commit, seed, timestamp and
the SHA-256 of every input file. Per-run predictions go to `results/preds/`.
`paper/numbers.tex` is generated from the ledger, and the prose quotes only
those macros.

## 1. E1, data audit

**Question.** What is in the training set, and how much of it is shared across
isoforms.

**Measures.** Ligand-isoform pairs and raw measurements per isoform; Ki and
IC50 shares; pAffinity distribution per isoform; unique molecules; Bemis-Murcko
scaffolds; the matched-molecule matrix, meaning the number of molecules measured
against each pair of isoforms; the cross-isoform Pearson and Spearman
correlation of pAffinity over molecules shared by a pair; the scaffold overlap
between the deployed train and test sets.

**Claim rule.** Descriptive only. No hypothesis is tested, so no claim of
"better" can arise. The matched-molecule structure is reported because it is
what makes E2 and E6 possible, not as a result in itself.

## 2. E2, split sensitivity and molecular novelty

**Question.** How much of the deployed R2 is an artefact of analogue series
crossing the train and test boundary.

**Splits.** Random rows (the protocol the earlier work used); grouped by
molecule (the deployed protocol); Bemis-Murcko scaffold; Butina cluster at a
Tanimoto cutoff that is stated and fixed before the run; temporal, by ChEMBL
document year, only if document years can be retrieved for enough rows, which
is decided in E5 and recorded either way.

**Novelty tiers.** Under the molecule-grouped split, R2 is reported by tier of
each test molecule's maximum Tanimoto similarity to any training molecule, on
the deployed ECFP4 1024-bit fingerprint, in bins below 0.40, 0.40 to 0.55,
0.55 to 0.70, 0.70 to 0.85, and 0.85 and above, with n per tier.

**Model.** Random forest alone, 5 or more seeds per regime.

**Claim rule.** The paper states that the molecule-grouped split is lenient
relative to the scaffold split only if the paired per-seed difference in R2
excludes zero. The direction is not assumed: if the scaffold split is not
detectably worse, that is reported as the finding. The tier analysis is
reported as a monotone trend only if R2 increases across the ordered tiers with
non-overlapping intervals at the two extreme tiers; otherwise the tier table is
reported without a trend claim.

## 3. E3, isoform-information control

**Question.** Do the four sequence descriptors carry information about binding
beyond identifying which isoform is being predicted.

**Configurations.** Fingerprint only; fingerprint plus one-hot isoform;
fingerprint plus the four sequence descriptors (deployed); fingerprint plus the
four descriptors permuted across isoforms, as a shuffled control; one
independent random forest per isoform.

Note recorded in advance: the four descriptors take exactly one constant value
per isoform, twelve distinct 4-vectors in total, verified in
`artifacts/models/isoforms.json`. They therefore cannot encode anything that
varies within an isoform, and the only question is whether their numeric
geometry helps a tree ensemble generalise across isoforms relative to a plain
label.

**Splits.** Molecule-grouped and scaffold, 5 or more seeds each.

**Claim rule.** The descriptors are described as carrying information beyond
the isoform label only if the 95% interval of the paired difference (descriptors
minus one-hot) excludes zero and the authors judge the size meaningful at
Checkpoint 2. If the interval includes zero, the paper states that the target
block functions as an isoform label, and the limitation that a sequence-level
representation of twelve vectors cannot extrapolate to an unseen isoform is
stated as following from this result.

## 4. E4, reliability gate stability and redesign

**Question.** Is the deployed per-isoform verdict, pass if test R2 is at least
0.30 on at least 100 measured molecules, stable enough to be trusted, and if
not, what rule should replace it.

**Procedure.** At least 20 repeated molecule-grouped splits and a smaller number
of scaffold splits. For each split and isoform, record test n and test R2.
Report the distribution of R2 per isoform, the probability of passing the
deployed rule, and the flip rate of the verdict across splits.

**Candidate rules, fixed before running.**
  (a) the deployed single-split rule;
  (b) (a) plus a minimum held-out size, evaluated at 50 and at 100;
  (c) lower bound of the 95% bootstrap interval of R2 at least 0.30;
  (d) pass in at least 90% of repeated splits.
Each rule is also evaluated under the scaffold split.

**Selection rule, in this order.** Lowest verdict flip rate across repeated
splits; then coverage, meaning how many isoforms remain scored; then consistency
of verdicts between the molecule and scaffold splits. Ties are broken toward the
rule that withholds more, because a withheld score is recoverable and a
misplaced score is not.

**Per-molecule element.** The similarity tier of the query molecule to the
training data is reported alongside the per-isoform verdict, with the tier
accuracy quantified in E2.

**Constraint.** `artifacts/models/isoforms.json` is not changed and nothing is
redeployed until the authors approve the chosen rule at Checkpoint 2.

## 5. E5, noise ceiling

**Question.** How much of the unexplained variance is measurement noise rather
than model error.

**Procedure.** Re-fetch the raw ChEMBL activities behind the 40,874
measurements under the same filters, additionally retaining
`document_chembl_id`, which the current curation script does not keep. Find
(molecule, isoform) pairs measured in more than one document. Estimate the
measurement standard deviation as the SD of the between-document difference
divided by the square root of two, and compute a ceiling
R2max = 1 - noise variance / total variance per isoform. Compare with observed
R2.

**Claim rule.** Reported per isoform only where at least 100 repeated pairs are
found; otherwise pooled across isoforms and labelled as pooled. If the re-fetch
cannot be completed, E5 is dropped and replaced by two sentences citing Landrum
and Riniker (2024), and the drop is logged in `analysis/DEVIATIONS.md`.

## 6. E6, measured matched-molecule selectivity

**Question.** Can the shared model predict the measured difference in pAffinity
between two isoforms for the same molecule, better than simple baselines.

**Pairs.** Every isoform pair with at least 200 molecules measured against
both, determined in E1 rather than assumed.

**Target.** The measured difference in pAffinity for a molecule between the two
isoforms. Never a model-derived selectivity index.

**Predictors.** (a) the deployed shared model's predicted difference; (b) the
difference of two independent per-isoform models; (c) a constant, the training
mean difference; (d) the measured difference of the nearest training neighbour
present in both isoforms.

**Metrics.** Spearman rho, MAE of the difference, sign agreement, and
enrichment of truly selective molecules, meaning a measured difference above 1
log unit, in the top predicted decile. Molecule-level bootstrap intervals, under
both the molecule-grouped and the scaffold split.

**Claim rule.** The selectivity section is kept only if the shared model beats
every baseline with a paired interval excluding zero on at least one qualifying
pair under the scaffold split. Otherwise it is reduced to one sentence under
future work. Beating only the constant baseline is not sufficient.

## 7. E7, docking protocol check

**Question.** Does the zinc-aware protocol recover known crystallographic
binding modes, and does the zinc force field matter.

**Procedure.** Re-run `tests/test_docking.py` and record: re-docking of
acetazolamide into 3HS4 and of ethoxzolamide into 3MDZ, as pose RMSD to the
crystal ligand and as the nitrogen to zinc distance; the no-zinc control, which
must be executed and saved to a file rather than quoted from the README; the
zinc-coordination check across 3HS4, 1JCZ, 3D0N, 1ZNC and 2CAB; and the
box-placement finding that five of eight earlier box centres sat 16 to 24 A from
the catalytic zinc.

**Claim rule.** Reported as a protocol check on a small number of structures,
never as a validation of docking accuracy in general and never as binding free
energies. No MD, because the OpenMM code was never run.

## 8. E8, server facts

**Question.** What the deployed server does and how long it takes.

**Procedure.** Measure on the live site: prediction time, receptor preparation
and map building time, and docking time, each repeated enough times to report a
range rather than a single number. Check every statement the manuscript makes
about the interface against the live site, and capture screenshots for the
interface figure.

**Claim rule.** Only measured timings appear. Code comments are treated as
claims to confirm or replace, not as facts.

## 9. What will not be claimed, whatever the results show

De novo design or generative chemistry; molecular dynamics results; ADMET
beyond QED and Lipinski; pIC50 as the name of this label; docking scores as
binding free energies; primacy of any kind, including "the first web server";
any selectivity index derived from the model rather than from measurements; and
anything resting on the stale version-1 files.
