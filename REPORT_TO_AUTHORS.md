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
| Selected rule (pass in >=90% of splits) changes no verdict; runner-up adds a 50-molecule minimum | Candidate rules fixed before the runs, selection order pre-registered | `e4_gate_stability` |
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

1. ~~**Corresponding author e-mail.**~~ **Done, 30 October 2026.** Set to `prabhavkhare54@gmail.com`.
2. **Venue.** Journal of Cheminformatics, JCIM, or Mol. Inform. The layout now follows `paper_context/CA_manuscript_final.pdf` rather than NAR, and the paper is no longer framed as a web-server paper, so the NAR Web Server issue is a worse fit than it was. `paper/LAYOUT_NOTES.md` keeps the NAR measurements if that decision is revisited.
2b. **AI-assistance disclosure.** The "Use of AI Assistance" section was removed from the manuscript at the authors' instruction. Several publishers (Elsevier, Springer Nature, ACS) require such a declaration at submission, so it will need to go in the cover letter or the submission form instead. This is a submission-time requirement, not an optional one.
3. **The gate rule.** Corrected after independent review. The pre-registered selection order picks the rule "passes the bar in at least 90% of repeated splits", which **changes no verdict at all**: it reproduces exactly what the server already serves, while resting on a distribution instead of one draw. The runner-up, the deployed bar plus a 50-molecule minimum held out, additionally withholds CA XIII and has much better agreement between molecule-grouped and scaffold-grouped verdicts (92% against 58%). The choice between them is a judgement about coverage versus cross-split consistency, and it is yours. `artifacts/models/isoforms.json` has **not** been changed and nothing has been redeployed.
4. **`CA_manuscript_final.pdf`.** Whether it is published or submitted anywhere decides how this paper cites it and whether any text may be reused.
5. **The public GitHub repository** still holds version 1, with random-number docking and MD stubs. It should not be cited until it is updated, and the stale files should be quarantined.
6. ~~**Author contributions**~~ **Done, 30 October 2026.** P.K. credited with the whole of the work (survey, curation, modelling, reliability analysis, docking, web server, manuscript); S.K. credited with supervision and guidance. Check the wording reads as you both want it before submission, since this is the one section a co-author is most likely to want altered.

## 5b. What the independent review changed

Section 10 of the plan asks for a review by an agent that has not seen the
writing. It was given only the PDF, `numbers.tex`, the ledger and the protocol.
It found 50 issues, and it was right about the substantive ones. The material
corrections:

1. **The gate result was wrong**, because the selection code did not implement
   the pre-registered order. It sorted by flip rate, then agreement, then
   coverage ascending; the protocol says flip rate, then coverage, then
   agreement, with "withhold more" only as a final tie-break. Corrected, the
   order selects a different rule, and that rule changes no verdict. The draft
   had claimed CA III and CA XIII move to withheld. CA III was **already**
   withheld, so even the direction of the claim was wrong.
2. **"The two thinnest isoforms are close to a coin toss" was false.** The two
   thinnest are CA III (103 molecules) and CA XIII (131). The coin toss is
   CA VI, the third thinnest, at 50%. CA XIII passes in 100% of splits.
3. **The Butina split was never run**, but the methods claimed four split
   regimes. Corrected to three, with the omission and the reason logged.
4. **The zinc-coordination sweep reported the best of five poses**, which
   flatters the protocol. On the top-ranked pose, which is what a user sees,
   only three of five structures coordinate the zinc; for 1JCZ and 1ZNC the
   rank-one nitrogen sits beyond 5 A. The paper now says so, which weakens its
   own docking section and is the correct outcome.
5. **Forest results were described as "shipped" verdicts**, which
   `DEVIATIONS.md` explicitly forbids, since the shipped table comes from the
   ensemble. Fixed in three places.
6. **A primacy claim survived as a triple negation** ("none is hosted, none
   couples"), which `LITERATURE.md` says the evidence does not support.
   Rewritten as a statement about the papers we read.
7. **Literature figures quoted from abstracts** have been removed rather than
   attributed to papers nobody opened.
8. Smaller but real: `\ThinIsoformMolecules` double-counted molecules measured
   against several isoforms; novelty-tier counts were seed-replicated rows
   presented as sample sizes; "the closest of five poses" when four were
   returned; CA XIII called the thinnest evidence when CA III is thinner;
   Table 1 mixed pre- and post-aggregation counts without saying so; Table 2
   omitted the scaffold standard deviations its caption promised; and I had
   fabricated an author initial in a new bibliography entry.

Items 1, 2 and 4 would each have been a substantive error in a published
paper. The review paid for itself.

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

## 6b. The October 2026 rewrite, and two bugs it exposed

The manuscript was rewritten to the `CA_manuscript_final.pdf` layout and cut
from 17 pages to 9. No result changed: every number still comes from the same
ledger through `numbers.tex`, and the shortening was done by removing the
standalone Web Server section, folding Limitations into the Discussion, and
dropping three of the six figures. Figure 1 (architecture), Figure 5
(selectivity) and Figure 6 (docking) are gone from the paper; their scripts
still run, and selectivity and docking are now carried by Table 4 and prose.
The "Use of AI Assistance" section was removed at the authors' instruction;
see item 2b above, which this creates a submission-time obligation for.

Two real defects surfaced while doing it, both of which predate the rewrite:

1. **The gate figure's caption was wrong.** It said the plus sign marked an
   isoform whose verdict changes under "the replacement rule selected here, a
   minimum of 50 held-out molecules". It does not. `figures/fig4_gate.py`
   compares `deployed_single_split_verdicts` against the **chosen** rule, so
   the plus marks an isoform whose verdict differs between the deployed rule
   read off **one** split and the selected rule read off all twenty. The only
   isoform it marks is CA III, and the reason is worth having in the paper
   rather than mislabelled: on the single split the deployed rule was
   originally read off, CA III reached R2 0.44 on 16 held-out molecules and
   **would have been scored**, where its majority verdict over 20 splits is to
   withhold. That is the paper's own thesis demonstrated on its own gate, and
   the caption had been describing something else. Two macros
   (`CaThreeSingleSplitRsq`, `CaThreeSingleSplitMolecules`) were added to
   `analysis/make_numbers.py` so both figures are ledger-backed, and the fact
   now appears in the Results as well as the caption.

2. **`refs.bib` had a silently corrupted entry.** The `elsayad2026b` record
   carried three `%` comment lines *inside* the entry braces. BibTeX has no
   comment syntax inside an entry, so it consumed the author, title, journal
   and year fields: the reference had been compiling as an empty stub. The
   comment has been moved above the entry, where BibTeX ignores it, and the
   bibliography now builds with zero warnings. Worth checking any other
   project `.bib` file for the same pattern.

A third, cosmetic: the figures had been built on two different machines, so
some embedded Times New Roman and others STIXGeneral, mixing two faces across
figures in one paper. `figures/style.py` now pins STIXGeneral first, which
matplotlib ships, so the figures render identically wherever they are built.

## 7. Honest summary of what this paper is

It is a careful negative-leaning methods paper. Its strongest contribution is
that a per-target reliability verdict can be measured for stability and
demonstrably fails for two isoforms under the shipped rule, with a fix that is
simple and testable. Its second contribution is a quantified statement of how
much the split protocol inflates carbonic anhydrase accuracy figures. It does
not claim a better model: the model is the one that was already deployed, and
the evidence says a plain isoform label would serve it almost as well.
