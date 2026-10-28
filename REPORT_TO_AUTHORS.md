# Report to the authors

What was built, what each claim rests on, what is still open, and what could
not be verified. Written 28 October 2026.

## 1. Every claim and its evidence

Each row names where the number comes from. All of them are macros in
`paper/numbers.tex`, generated from `results/ledger.json`; none is typed into
the prose.

| Claim in the paper | Evidence | Ledger key |
|---|---|---|
| 40,874 measurements over 31,253 pairs, 94.7% Ki | Independent ChEMBL re-fetch reproducing the curated set exactly | `e5_refetch` |
| Raw 41,125 to 40,874 via 245 unparsable SMILES and 6 out of range | Same re-fetch, which recorded the cascade the project never stored | `e5_refetch` |
| 9,536 molecules, 2,657 scaffolds, 89% on two or more isoforms | Audit of the curated training file | `e1_data_audit` |
| 0 molecules shared train/test, but 81.4% of test rows on a training scaffold | Audit of the deployed split | `e1_data_audit` |
| Deployed ensemble R2 0.6705, MAE 0.4866, twelve per-isoform rows | Re-executed in this session through the server's own NumPy path | `phase0_deployed_eval` |
| Random 0.709, molecule 0.671, scaffold 0.482; paired drop 0.189 [0.171, 0.206] | 5 seeds per regime, paired per-seed bootstrap | `e2_splits_novelty` |
| R2 by novelty tier, 0.30 to 0.72, monotone with separated extremes | Same runs, pooled across seeds | `e2_splits_novelty` |
| Fingerprint 0.410, one-hot 0.661, descriptors 0.671, shuffled 0.667 | 5 seeds, paired on the split | `e3_isoform_information` |
| Descriptors beat one-hot by 0.0091 (excludes zero); shuffling costs nothing detectable | Paired intervals | `e3_isoform_information` |
| CA VI clears the bar in 50% of splits; CA III ranges -2.13 to 0.45 | 20 repeated molecule-grouped splits | `e4_gate_stability` |
| Minimum of 50 held out: flip rate 0.000, agreement 92% vs 83% | Candidate rules fixed before the runs, selection order pre-registered | `e4_gate_stability` |
| Noise sigma 0.355, R2 ceiling 0.906, headroom about 0.26 | 1,825 pairs measured in two or more of 727 documents | `e5_noise_ceiling` |
| Selectivity: shared model beats all three baselines on 7 pairs under the scaffold split | Paired intervals per pair | `e6_selectivity` |
| Acetazolamide 1.75 A at rank 1, N-Zn 1.94 A; without zinc field rank 1 is 5.24 A and 5.79 A from the metal | Executed re-docking plus a no-zinc control run and saved | `e7_docking_check` |
| Prediction 1.8 s, docking 48 to 68 s | Timed against the live deployment | `e8_server_facts` |

## 2. Things the audit asserted that turned out not to be traceable

All three were regenerated rather than quoted.

1. **The re-docking RMSDs.** `tests/test_docking.py` asserted `rmsd < 2.0` but never recorded the value. `analysis/e7_docking_check.py` now measures and saves them. The measured numbers match the audit: 1.713 A closest, 1.745 A at rank one, 1.94 A N to Zn.
2. **The no-zinc control.** No such test existed. It was written and run, and it changed the claim: see section 4 below.
3. **The ablation (0.415 without descriptors, 0.671 with).** Re-derived properly with seeds and intervals as E3, which also added the shuffled control that changes its interpretation.

## 3. Corrections made to the project

- `README.md`: "31,253 measurements" now reads as 31,253 ligand-isoform pairs from 40,874 measurements; "about 96% Ki" now reads 94.7%; the claim that there is no scaffold-split validation is replaced by the measured 0.482.
- The master prompt's own statement that the live site has no 3D viewer is wrong. 3Dmol.js 2.0.4 is loaded and used on two panels, confirmed against the served page. Logged in `analysis/DEVIATIONS.md`.
- The 2026 *Scientific Reports* paper is **Ghamsary** et al., not Naghavi et al. Its tool is named CAInsight and is a local Streamlit application, not a hosted server.
- The 2014 SwissTargetPrediction first author is **Gfeller**, not Daina.
- meeko and gemmi were installed, which closed the only gap in the test suite.

## 4. Where the evidence changed the claim

**Docking.** The README claimed the protocol recovers 1.75 A with the zinc
force field against 5.5 A without. Running the control showed something more
specific: stock Vina still *generates* a near-native pose at 1.38 A, but ranks
it second and puts a non-coordinating pose first, 5.79 A from the zinc. The
zinc force field is correcting the **ranking**, not the sampling. The paper says
that instead, because it is what was measured.

**The target descriptors.** They do beat a plain isoform label, and the
interval excludes zero, which under a naive reading of the pre-registered rule
would license calling them informative. The shuffled control contradicts that:
permuting which isoform receives which vector costs nothing detectable. The
paper therefore states that the target block functions as an isoform label and
treats the 0.009 as an encoding artefact. **This was your judgement call to
make and you approved this reading; it is the one place where the decision rule
needed interpretation rather than arithmetic.**

**Measurement noise.** The convenient result would have been that noisy labels
cap the model. They do not: the ceiling is near 0.91 and the model reaches 0.62
to 0.65. Reported as a negative result.

**Selectivity.** The first E6 run returned "section does not survive", because
a constant predictor has no rank correlation and so could never be beaten on
Spearman. That was a bug in the decision logic, not a result. Corrected to
judge the constant on MAE, and logged in `analysis/DEVIATIONS.md` with the
reasoning, since the correction was made after seeing a run.

## 5. Open items for you

1. **Corresponding author e-mail.** `paper/main.tex` still carries a placeholder.
2. **Venue.** Journal of Cheminformatics, JCIM, Mol. Inform., or the NAR Web Server issue. The layout currently follows NAR.
3. **The gate rule.** E4 selects the deployed rule plus a 50-molecule minimum held out. Applying it moves CA III and CA XIII to withheld, leaving 9 of 12 scored. `artifacts/models/isoforms.json` has **not** been changed and nothing has been redeployed, pending your approval.
4. **`CA_manuscript_final.pdf`.** Whether it is published or submitted anywhere decides how this paper cites it and whether any text may be reused.
5. **The public GitHub repository** still holds version 1, with random-number docking and MD stubs. It should not be cited until it is updated, and the stale files should be quarantined.
6. **Author contributions** section is a placeholder.

## 6. What could not be verified

**The literature.** This is the most important caveat in this report. Four
searches were run and DOIs were confirmed for the 2025 and 2026 comparators,
but **no comparator paper was opened and read in full**. `analysis/LITERATURE.md`
records the reading status of every item honestly. The specific risks:

- The comparison figures quoted for \citep{elsayad2026b} (held-out R2 0.61 to 0.73) come from an abstract, not from reading the paper, and the split type is not stated in what was read.
- The characterisation of CAInsight as covering CA II, IX and XII with per-isoform SVM classifiers comes from the abstract and the repository README.
- Volume and article numbers for \citep{ghamsary2026} were not confirmed against the publisher page.
- Several entries carried over from your earlier `refs.bib` were not re-checked against their DOIs in this session.

Before submission, each cited work needs to be opened and checked. Nothing in
the results depends on these citations, but the Introduction's characterisation
of prior work does.

**The 8-gram overlap check** against the cited PDFs and your earlier manuscript
has not been run, because it requires the full texts that were not read.

**Butina-cluster split.** Written and available behind a flag but not run: the
pairwise distance list over 9,536 molecules is 45 million entries and the
machine was under memory pressure. The three regimes that carry the argument
(random, molecule, scaffold) were all run.

**Temporal split.** Not attempted. Document identifiers were retrieved in E5
and would make it possible, so this is a straightforward addition if you want
it.

## 7. Honest summary of what this paper is

It is a careful negative-leaning methods paper. Its strongest contribution is
that a per-target reliability verdict can be measured for stability and
demonstrably fails for two isoforms under the shipped rule, with a fix that is
simple and testable. Its second contribution is a quantified statement of how
much the split protocol inflates carbonic anhydrase accuracy figures. It does
not claim a better model: the model is the one that was already deployed, and
the evidence says a plain isoform label would serve it almost as well.
