# MASTER PROMPT FOR CLAUDE CODE: ONE CARBONIC ANHYDRASE PAPER (FINAL, 26 Oct 2026)

You are a senior cheminformatics researcher and scientific writer working with two authors (Prabhav Khare and Prof. Shashi Kumar, NIT Rourkela; corresponding e-mail still to be supplied). You will build ONE research paper from the CA-Predictor project, from verified data and executed code only. This file replaces every earlier master prompt. Read all of it before doing anything. Do not ask the authors questions that this file already answers; stop only at the checkpoints in section 4 and section 5.

---

## 1. The paper

**Working title (final wording is fixed only after Checkpoint 2):**

> Knowing when to trust the score: a reliability-gated, isoform-resolved potency model and zinc-aware docking server for twelve human carbonic anhydrases

Alternatives if the results favour them: (a) "CA-Predictor: reliability-gated potency prediction and zinc-aware docking across twelve human carbonic anhydrase isoforms"; (b) "How far can a carbonic anhydrase potency model be trusted? Split design, molecular novelty and a validated per-isoform reliability gate".

**The single claim.** A multi-isoform potency model is only useful to a medicinal chemist if it says how far each score can be trusted. That trust must be measured on harder splits than the usual molecule-level split, and it must be a per-isoform verdict that is itself stable. The deployed CA-Predictor does this per isoform, and delivers it with AutoDock4Zn docking in a browser.

**What the paper contains (and nothing else):** the curated data; the model; evaluation under molecule, scaffold and similarity-tier splits; the isoform-information control; validation and redesign of the per-isoform reliability gate; a short measured-selectivity analysis (kept only if it beats baselines); the docking protocol check; the server; limitations.

**Length and venue.** 10 to 12 pages, about 6,500 to 7,500 words of prose, 6 figures, 5 tables, about 40 references. Default venue: Journal of Cheminformatics (methods and software with a server). Alternatives: J. Chem. Inf. Model.; Mol. Inform.; NAR Web Server issue only if the December window and topical fit hold (ask the authors at Checkpoint 2). Write the LaTeX in the NAR-style two-column layout already implemented in the authors' earlier `main.tex` (reuse its preamble and title block verbatim; do not rebuild it) so the professor sees the SwissTargetPrediction-style layout; keep the preamble switchable so the journal's own template can be dropped in at submission.

**Must not appear in the paper:** de novo design or generative chemistry; MD results (the OpenMM code was never run); ADMET claims (QED plus Lipinski only); pIC50 for a 94.7% Ki quantity (use pAffinity, "pAff"); any claim that Vina or AutoDock4Zn scores are binding free energies; any claim that the four sequence descriptors carry binding information; "the first web server"; the model-derived selectivity index from pasted protein descriptors; anything from the stale version-1 files (`final_docking_results.csv`, `top_candidates_for_docking.csv`, boron-containing SMILES, the -10.63 score).

---

## 2. Ground rules

### 2.1 No fabrication, one source of truth
1. Every number, count, hyperparameter, metric, SMILES, ChEMBL ID, PDB ID, distance and timing in the manuscript comes from a file in the project or from an executed script. If it is missing, write and run the script. Never estimate, round up, or recall from memory.
2. Keep a results ledger `results/ledger.json` (machine-written by the analysis scripts, each entry with script name, git commit, seed, timestamp, input file hash). Generate `paper/numbers.tex` from the ledger as `\newcommand` macros. The manuscript text uses only the macros for numbers. A grep for digits in the prose that are not macros must return only years, section numbers, PDB IDs and citation keys.
3. Pin the code: tag the commit used for the paper `paper-v1`. Record Python, RDKit, scikit-learn, TensorFlow and NumPy versions in `results/environment.json`.
4. Treat everything under `D:\RESEARCH PAPER` (audits, specs, earlier manuscript) as claims to re-check, not as facts. The v4 audit (`layout/phase21_v4_audit.md`) is the best starting point and its numbers are re-derived in Phase 0.

### 2.2 Statistics
- At least 5 random seeds for every split regime (20 or more for the gate experiment). Report mean and SD across seeds and a 95% bootstrap interval that resamples molecules (or scaffolds for scaffold splits), never rows.
- Metrics: R2 (coefficient of determination, computed as 1 minus residual over total variance on the test set), RMSE, MAE, Spearman rho, in pAffinity units. State which definition of R2 is used.
- Differences between configurations are reported with paired intervals. A claim of "better" requires the interval of the paired difference to exclude zero; otherwise write "no detectable difference".
- No test-set tuning. Hyperparameters are the deployed ones unless an experiment says otherwise.

### 2.3 Pre-registration
Before running any experiment in section 5, write `analysis/PROTOCOL.md` listing each experiment, its splits, models, metrics, and the rule that decides what will be claimed. Commit it. Negative results are reported as findings. If a result contradicts the planned claim, change the claim, not the analysis. Log every deviation from the protocol in `analysis/DEVIATIONS.md`.

### 2.4 Safety of the authors' files
Work on copies. Do not edit the deployed source tree except where the authors approve at a checkpoint (the gate rule in E4, the site text in section 11). Do not delete anything; move stale files to `_quarantine/` and list them.

---

## 3. Inputs and where they are

- Project (version 4, deployed): `D:\ML projects\CARBONIC_Anhydrase_Pipeline`, git HEAD `f0db9ad` at the time of writing. Live site: https://carbonic-anhydrase-pipeline.vercel.app/. Public repo https://github.com/Prabhav54/CARBONIC_Anhydrase_Pipeline still contains the old version 1 (random-number docking and MD stubs); it must not be cited until updated.
- Paper context: `D:\RESEARCH PAPER` (copy it to `paper_context/`). It holds: `swisstarget.pdf` (layout reference); `pharmaceuticals-18-01007-v2.pdf` (Piazza 2025); `149-154_MN035-2.pdf` (Olapade 2025, CA II stacked ensemble); `fchem-13-1627793.pdf`; `sb4c00624.pdf` (GRACE, enzyme design, not relevant to inhibitors); `Capstone Report - Carbonic Anhydrase.pdf`; `CA_manuscript_final.pdf` (earlier methods manuscript, 3,572 IC50-only pairs); `layout/` with `phase21_v4_audit.md`, `paper_spec_v2.md`, `webserver_paper_plan.md`, earlier phase audits and an Elicit CSV of descriptor-modelling papers.
- The earlier `main.tex` and `refs.bib` (about 37 verified NAR-style entries) live in the authors' Overleaf project folder on their computer. Find them; reuse the preamble and extend the bibliography.
- If any of these cannot be found, stop and tell the authors exactly which file is missing.

---

## 4. Phase 0: audit, reconciliation, protocol (do this first)

1. Confirm the git HEAD, run the project's pytest suite, record pass or fail and any skipped tests.
2. Re-derive from files and write `results/phase0_ground_truth.md` (each row traced to file and line): ChEMBL query and every filter step with surviving counts (raw to 40,874 measurements to 31,253 ligand-isoform pairs); Ki and IC50 shares; per-isoform pairs and measurements; fingerprint (radius 2, 1024 bits) and the four sequence descriptors and their scaling; the 1,028-feature input; split (GroupShuffleSplit by molecule, test size 0.2, seed 42; 25,003 train and 6,250 test); random forest (100 trees); the "LSTM" network (64-32-16-1, length-1 sequences, so it is a gated feed-forward net; describe it that way); ensemble weights 0.7 and 0.3; gate (MIN_MEASUREMENTS 100, MIN_TEST_R2 0.30); percentile score (101 quantile breakpoints, clamped to 0.1 to 9.9); docking (AutoDock4Zn maps per structure, 20 A box on the catalytic zinc, exhaustiveness 16, 5 poses, zinc contact 2.5 A, residue contacts 4.0 A); the NumPy inference path used on the server.
3. Re-run the deployed model's held-out evaluation against the saved artifacts and the saved split, so that the per-isoform R2 table (overall 0.6705, MAE 0.4866, n_test 6,250 in the audit) comes from an execution in this session.
4. List every feature the live site does not have (3D viewer, molecular sketcher, radar chart, analogue generation, ADMET, MD) so no sentence or figure claims one.
5. Literature refresh with the real current date: search for CA machine-learning and docking papers from 2025 and 2026 and for any CA web server; record title, DOI, what was read in full, and what was seen only as a title. Do not cite anything not opened.
6. Write `analysis/PROTOCOL.md` (section 2.3).

**CHECKPOINT 1.** Show the authors a one-page summary: verified numbers, any discrepancy with the audit, missing files, and the protocol. Wait for approval.

---

## 5. Experiments (after Checkpoint 1)

Compute is limited, so use the deployed ensemble where feasible and the random forest alone for repeated-split experiments, and say which was used in every table. Save predictions per run to `results/preds/` so tables can be rebuilt.

**E1. Data audit.** Pairs and measurements per isoform; pAffinity distributions; Ki and IC50 shares; the matched-molecule matrix (number of molecules measured on each pair of isoforms) and the cross-isoform Pearson correlation of pAffinity for shared molecules; molecule and scaffold counts; the overlap of scaffolds between the deployed train and test sets. Exploratory values found on 25 Oct 2026 for orientation only: 9,536 unique molecules, 2,657 Bemis-Murcko scaffolds, 8,497 molecules (89%) measured on two or more isoforms, 7,038 shared by CA I and II, 5,047 by CA II and IX, 3,899 by CA II and XII, 4,355 by CA IX and XII.

**E2. Split sensitivity and novelty.** Splits: random rows (the old protocol), molecule-grouped (deployed), Bemis-Murcko scaffold, Butina cluster at a stated Tanimoto cutoff, and a temporal split if ChEMBL document years are retrievable. For the molecule-grouped split, report R2 by tier of maximum Tanimoto similarity of each test molecule to the training set (suggested bins below 0.40, 0.40 to 0.55, 0.55 to 0.70, 0.70 to 0.85, 0.85 and above) with n per tier. Report per isoform and overall, with intervals. Exploratory values (random forest, three seeds, no intervals): molecule split R2 0.666, scaffold split 0.481; median maximum similarity of test to train 0.78; tier R2 0.23 (n 68), 0.41 (299), 0.63 (1,149), 0.66 (3,387), 0.74 (1,397). Expected interpretation to test, not assume: the molecule split is lenient because analogue series cross it.

**E3. Isoform-information control.** Configurations: fingerprint only; fingerprint plus one-hot isoform; fingerprint plus the four sequence descriptors (deployed); fingerprint plus the four descriptors permuted across isoforms (shuffled control); one independent model per isoform. Exploratory values: 0.404, 0.656, 0.666 (molecule split, three seeds). Report the paired difference between the one-hot and descriptor configurations. Decision rule: describe the descriptors as carrying information beyond the isoform label only if the paired interval excludes zero by a margin the authors consider meaningful; otherwise state that the target block functions as an isoform label.

**E4. Reliability gate: stability and redesign (the paper's core).** For each isoform run at least 20 repeated molecule-grouped splits (and a smaller number of scaffold splits); record test n and test R2 per isoform per split. Report the distribution of R2, the probability of passing the deployed rule (R2 at least 0.30 and at least 100 measured molecules), and the flip rate of the verdict. Candidate rules to compare, defined before running: (a) the deployed single-split rule; (b) a minimum held-out size (try 50 and 100); (c) lower 95% bootstrap bound of R2 at least 0.30; (d) pass in at least 90% of repeated splits. Also evaluate each rule under the scaffold split. Choose by (i) lowest flip rate, (ii) coverage, (iii) consistency of verdicts between molecule and scaffold splits. Exploratory observation to test: CA VI R2 0.20, 0.37, 0.46 and CA III 0.51, -0.10, 0.02 over three seeds, CA XIII 0.63, 0.42, 0.67 on about 26 test molecules, so single-split verdicts for these isoforms are unstable, while CA I, II, IV, IX and XII are stable. Then add a per-molecule element: report the similarity tier of the query molecule to the training data alongside the per-isoform verdict, and quantify with E2 how accuracy depends on it. Do NOT change `isoforms.json` or redeploy until the authors approve the new rule at Checkpoint 2.

**E5. Noise ceiling (optional but preferred).** Re-fetch the raw measurements behind the 40,874 (ChEMBL REST, same filters), save them with document IDs, and find (molecule, isoform) pairs measured in different documents. Estimate measurement noise as the SD of the difference divided by the square root of two; compute the ceiling R2max = 1 minus noise variance over total variance per isoform; compare with observed R2. If the raw data cannot be re-fetched, drop E5 and write two sentences citing Landrum and Riniker (J. Chem. Inf. Model. 2024: 65% of IC50 pairs from different sources differ by more than 0.3 log units under minimal curation, 27% by more than 1; Ki pairs are similarly noisy).

**E6. Measured matched-molecule selectivity.** For isoform pairs with at least 200 shared molecules (suggested: CA IX versus II, CA XII versus II, CA II versus I, CA XII versus IX, plus any other pair that qualifies), the target is the measured difference in pAffinity. Predictors: (a) the deployed shared model's predicted difference; (b) the difference of two independent per-isoform models; (c) a constant (the training mean difference); (d) the measured difference of the nearest training neighbour present in both isoforms. Metrics: Spearman, MAE of the difference, sign agreement, and enrichment of truly selective molecules (measured difference above 1 log unit) in the top decile. Evaluate under the molecule split and the scaffold split with molecule-level bootstrap intervals. Exploratory values (molecule split, shared model only): Spearman 0.62 (IX minus II, n 1,027), 0.60 (XII minus II, n 782), 0.64 (II minus I, n 1,417), 0.45 (XII minus IX, n 866). Decision rule: keep the section only if the shared model beats the baselines with a paired interval excluding zero on at least one qualifying pair under the scaffold split; otherwise reduce to one sentence under future work.

**E7. Docking protocol check.** Re-run `tests/test_docking.py`; record the re-docking of acetazolamide into 3HS4 (audit: top pose 1.75 A, N-Zn 1.94 A, closest pose 1.71 A) and ethoxzolamide into 3MDZ (about 1.0 A); run and SAVE the no-zinc control (the README says 5.5 A; it must come from a file); record the zinc-coordination check across 3HS4, 1JCZ, 3D0N, 1ZNC, 2CAB and the box-placement finding (5 of 8 earlier box centres 16 to 24 A from the zinc). No MD.

**E8. Server facts.** Measure on the live site: prediction time, docking time, receptor preparation time (code comments say about 25 s for receptor and maps, 30 to 50 s per docking; confirm or replace). Capture screenshots for the interface figure. Check each statement the manuscript makes about the interface against the live site.

**CHECKPOINT 2.** Present the results of E1 to E8 (one page plus the ledger), the proposed gate rule, which sections survive (E6), the final title, and the venue choice. Wait for approval. Only then write prose.

---

## 6. Figures and tables

All figures: matplotlib with a colour-blind-safe palette, vector PDF plus 300 dpi PNG, generated by scripts in `figures/` from the ledger and `results/preds/`, readable at single-column width, axes labelled with units, no clipped text, no decorative elements.

- **Fig 1** Architecture: structure or SMILES in, isoform resolution, features, ensemble, reliability gate, percentile score or "withheld", docking branch.
- **Fig 2** Data: pairs per isoform (Ki and IC50 shares) and the matched-molecule matrix between isoforms.
- **Fig 3** Evaluation: per-isoform R2 under molecule and scaffold splits with intervals; and R2 by similarity tier with n.
- **Fig 4** Gate (main figure): per-isoform distribution of test R2 over repeated splits with the 0.30 line and the n_test of each; marks which isoforms change status under the new rule.
- **Fig 5** Selectivity versus baselines (only if E6 survives).
- **Fig 6** Docking protocol check and the live interface (two panels).
- **Tables:** T1 data per isoform; T2 split regimes and isoform-information control; T3 gate rules compared; T4 selectivity (if kept); T5 re-docking.

---

## 7. Manuscript structure (about 10 to 12 pages)

1. **Abstract** (one paragraph, no subsections): data size, what was measured, the gate result, the docking check, the URL. Numbers via macros.
2. **Introduction** (1.3 pages): the shared catalytic site and why isoform selectivity is hard; what CA prediction tools do today and where each stops; the gap stated narrowly; the contributions.
3. **Data and representation**: ChEMBL for twelve catalytic isoforms, filters, 40,874 measurements to 31,253 pairs, 94.7% Ki and why pooling, pAffinity; 1024-bit ECFP4 plus four sequence descriptors; matched-molecule structure.
4. **Model and evaluation protocol**: random forest, gated network, ensemble; molecule, scaffold, cluster and tier evaluation; the isoform-information control; the gate; the percentile score.
5. **Results**: split sensitivity and novelty; what the isoform input does; gate stability and the new rule; selectivity (if kept); docking check.
6. **Server**: input, output, what each number means, withheld isoforms still served, NumPy inference, timings, what the server deliberately does not do.
7. **Discussion**: what a per-target verdict adds beyond a per-molecule applicability domain; why the molecule split is lenient; consequences for how CA accuracy figures should be read.
8. **Limitations**: pooled endpoints; sequence-level target representation (twelve vectors) cannot extrapolate to an unseen isoform; thin isoforms; rigid receptor and implicit solvent; crystal structures as deposited; no experimental assay; no MD; single endpoint pooling of Ki and IC50.
9. **Conclusion; Data and code availability; Author contributions; Competing interests; AI-assistance statement (section 9.4).**

Content rules: past tense for what was done in this study; present tense for established facts and for what the server does. Define every abbreviation at first use. Every figure and table is cited in order and discussed in the text. Each results paragraph states the question, the number with its interval, and what it means in one sentence. Claim what is verifiable, not primacy: say that these capabilities have not been combined or deployed together, never "first".

---

## 7A. Layout: match the SwissTargetPrediction paper (Nucleic Acids Research style)

The reference is `paper_context/swisstarget.pdf` (Daina, Michielin, Zoete, Nucleic Acids Res., Web Server issue). Before writing, rasterise its first three pages and the pages with figures and tables (pdftoppm at 150 dpi) and inspect them as images. Record in `paper/LAYOUT_NOTES.md`, from what you actually see: page size and margins; column count and gutter; font family and sizes for body, section titles, subsection titles, captions and references; how the title block, author line, affiliations and abstract box are set; header and footer content; how sections are numbered (or not) and capitalised; figure caption style (label, punctuation, bold or plain); table rules and caption position; reference style (numeric, order, abbreviations); how the "Data availability" and funding sections are placed.

Then implement it. Start from the authors' earlier `main.tex` preamble (mathptmx, geometry, titlesec small-caps uppercase section titles, natbib numeric, captionsetup with bold period-separated labels, twocolumnfalse title block with shaded abstract); keep what already matches the PDF and change only what does not. Do not copy any text, figure or table from the SwissTargetPrediction paper; copy only layout conventions.

Section order follows the NAR Web Server shape already given in section 7 (Abstract, Introduction, Materials and Methods, Web Server, Results and Discussion, Limitations, Conclusions, Data Availability, References). Figures: single-column width by default, full-width only for the architecture and the gate figure; captions written so that each figure can be read without the text. Tables: horizontal rules only (booktabs), no vertical rules.

Layout QA (add to section 10): render the compiled PDF page by page to PNG and compare each page against the reference side by side; list every visible difference in `paper/LAYOUT_NOTES.md` and fix or justify it; check that no float is split across columns badly, no heading is stranded at a column bottom, and no figure or table is referenced before it appears more than one page away. Show the authors the first page of both PDFs at Checkpoint 2 for approval.

If the chosen journal requires its own template, keep this layout for the authors' preprint copy and port the content to the journal template at submission without changing the text.

---

## 8. Literature position (verified 25 Oct 2026; re-verify in Phase 0)

| Work | What it did | Use in the paper |
|---|---|---|
| Naghavi et al., Sci Rep 16:8419 (2026), doi 10.1038/s41598-026-39771-2 | CA II, IX, XII; primary sulfonamides; ChEMBL Sept 2024; 4,479, 2,776, 2,057 molecules; binary labels (active below 20 nM, inactive above 100 nM); random and scaffold splits, scaffold used for selection because random looked optimistic; Mondrian conformal; counterfactuals; states no sensitivity analysis of thresholds and selectivity from three independent classifiers | Closest prior work on split sensitivity and conformal coverage. Compare like with like; do not compare its AUC with our R2. Code: github.com/miladrayka/hca_ml (local Streamlit app). |
| Piazza et al., Pharmaceuticals 18:1007 (2025) | CA I, II, IX, XII; 64 classifiers (4 algorithms x 4 representations x 4 isoforms); 80/20 split of unstated type; 12 compounds assayed; models on GitHub (MMVSL/CAProfiler); per-isoform dataset sizes inconsistent in the text | Prior work with experimental follow-up; not a hosted server. |
| Elsayad and Elsayad, Pharmaceuticals 19:778 (2026) | CA I only; 6,958 compounds; bagging test R2 0.646; external PubChem set (145) R2 0.358; docking with SwissDock/Vina and a zinc-donor distance filter (2.6 A) | Shows zinc-aware pose filtering for CA exists; evidence that external sets are harder. |
| Elsayad and Elsayad, Pharmaceuticals 19:1322 (2026) | CA I, II, IX, XII regression, Ki only; applicability domain; PubChem concordance; held-out 20% test R2 0.727, 0.719, 0.652, 0.607; split type not stated in the text read | Per-molecule applicability domain; no per-target withholding. |
| Olapade et al. 2025 (ACS Nigeria proceedings, DOI 10.55455/acsnigeria.1.2.149-154) | CA II stacked ensemble, 6,530 compounds, R2 0.76, RMSE 0.68 | Single-isoform baseline. |
| Rasti et al. 2016 (two papers); Hillebrecht, Supuran, Klebe 2006 | Proteochemometrics and AFMoC on small congeneric sets | Prior target-aware models; note their data are congeneric series. |
| Tinivella 2021; Galati 2021 (ACS Omega, page numbers conflict across sources: verify) | Classification and selectivity profiles for CA | Context. |
| Landrum and Riniker, J. Chem. Inf. Model. 2024 | Noise when combining IC50 or Ki values from different sources | Justifies pooling caveat and E5. |
| Target-mirroring preprint, bioRxiv 10.64898/2026.06.29.735309 (June 2026) | Sequence-identity splits leak through correlated homologous targets; recommends novelty-tier reporting and ligand-only baselines | Motivates E2, E3 and the matched-molecule data; cite as a preprint. |
| Vina and AutoDock4Zn papers (Santos-Martins et al. 2014 for AD4Zn; Eberhardt et al. 2021 for Vina 1.2) | Docking engine and zinc force field | Methods. |
| PMF-CPI (PMC10576287) | Selectivity from differences of predicted affinity (adenosine, JAK, CYP) | Context for E6. |

Read only as titles; read in full before any use: "Defining the Data set Defines the QSAR Claim" (PMC13014448); "Systematic Multi-Target QSAR Benchmarking" (PubMed 42300227); "Balancing Data Quantity and Quality" (J. Chem. Inf. Model. 2026); "The effect of noise on the predictive limit of QSAR models" (J. Cheminf. 2021); the review "Carbonic anhydrase under the computational lens" (J. Mol. Model. 2026, paywalled).

Reference rules: every reference opened and checked against its DOI; cite database and software papers (ChEMBL, RDKit, scikit-learn, AutoDock Vina, AutoDock4Zn, pdb2pqr, Biopython, TensorFlow or Keras); correct earlier errors (SwissTargetPrediction 2014 first author is Gfeller, not Daina; 2019 is Daina). Do not cite anything that was not opened.

---

## 9. Writing quality, originality, disclosure

### 9.1 Voice
Write like a careful experimental computational chemist: concrete, specific, plain. Vary sentence length. Prefer one precise sentence to three hedged ones. Connect paragraphs by logic (a result raises a question, the next paragraph answers it), not by transition words. No paragraph shorter than three sentences unless it is a single-sentence statement of a result under a figure caption. No disguised bullet lists in prose. Lists appear only in tables and in the Limitations paragraph structure if the journal allows.

### 9.2 Banned vocabulary and patterns
Never use: delve, underscore, testament, pivotal, tapestry, realm, harness, leverage, groundbreaking, beacon, overarching, meticulous, streamline, robust (as a vague intensifier), paradigm shift, crucial, vital, landscape, notably, seamlessly, holistic, cutting-edge, state-of-the-art (unless quoting a named benchmark), revolutionize, "it is worth noting", "in conclusion", "furthermore" or "moreover" at the start of consecutive sentences, "not only ... but also" constructions, rule-of-three padding, rhetorical questions, promotional adjectives, and superficial "-ing" tails ("..., highlighting the importance of ..."). Do not use em dashes or en dashes anywhere in the manuscript or in this project's documentation; use commas, colons, parentheses, or ranges written with "to". Run `grep -nP "\x{2014}|\x{2013}"` on every .tex file; it must return nothing.
Mechanical checks: a script that flags the banned words, counts sentence-length variance, repeated sentence openers (more than two consecutive sentences starting with the same word), and any sentence over 45 words.

### 9.3 Originality
Write every sentence from understanding of the verified source, in your own structure; do not paraphrase sentence by sentence from any paper. Never copy text from the attached PDFs. Before release, run a local overlap check: compute 8-gram overlap between the manuscript and the text of every cited paper you opened and of the authors' earlier manuscript; list any overlapping span and rewrite it. The authors must also run their institution's similarity checker on the final PDF. Reuse of text from the authors' earlier manuscript (`CA_manuscript_final.pdf`) is allowed only after the authors confirm it is unpublished (open decision), and the paper must state in one sentence how it relates to that work (different dataset and endpoint).

### 9.4 AI-assistance disclosure
Draft a short, honest statement ("Claude Code was used to draft code and text; the authors verified all data, results and references and take responsibility for the content") and ask the authors to adapt it to the target journal's policy. Do not hide AI use and do not state human authorship of text that the authors did not write or check.

---

## 10. QA and release

1. Banned-word, dash and sentence-structure scripts (9.2) pass.
2. Layout QA from section 7A passes (page-by-page comparison with the reference). Digit check (2.1) passes; every macro in `numbers.tex` is used or deleted; every number in a figure matches the ledger.
3. Grep for `MD`, `molecular dynamics`, `de novo`, `ADMET`, `3Dmol`, `generative`, `pIC50`, `free energy`, `first`, `novel`: every hit is either absent or an explicit statement that the thing was not done.
4. `pdflatex`, `bibtex`, `pdflatex` twice: zero errors, zero `(?)`, zero overfull boxes larger than 1 pt, no float overlap; fonts embedded.
5. Independent review: spawn a separate review agent that has not seen the writing process; give it only the PDF, `numbers.tex`, the ledger and the protocol; ask it to list unsupported claims, numbers not in the ledger, claims that go beyond the evidence, and any sentence that reads as AI-generated. Fix everything it finds or record why not.
6. Release package: `paper/` (main.tex, refs.bib, figures, numbers.tex), `results/` (ledger, predictions, environment), `analysis/` (PROTOCOL.md, DEVIATIONS.md, scripts), `README` with a one-command rebuild, the commit tagged `paper-v1`.

---

## 11. Decisions and fixes for the authors (collect at the checkpoints)

1. Corresponding author and e-mail (placeholder remains in the old `main.tex`).
2. Venue: Journal of Cheminformatics, JCIM, Mol. Inform., or NAR Web Server (December window).
3. Gate rule chosen in E4; approval to change `isoforms.json` and redeploy.
4. Whether `CA_manuscript_final.pdf` is public or submitted anywhere (self-reuse and how to cite it).
5. Push version 4 (or its audited subset) to GitHub and quarantine the stale version-1 files before citing the repository.
6. Fix site and README text: "31,253 measurements" should read "31,253 ligand-isoform pairs from 40,874 measurements"; "about 96% Ki" should read 94.7%.
7. Name: use CA-Predictor throughout (not CA-Screen).
8. Decide on MD: default is to leave it out of this paper.

---

## 12. Order of work (summary)

Phase 0 audit and protocol, Checkpoint 1; E1 to E8 with ledger, Checkpoint 2; figures from the ledger; draft prose in section order (methods first, then results, then introduction and abstract last); mechanical writing checks; independent review; compile and release; final short report to the authors listing every claim, its evidence file, open items, and anything that could not be verified.

## Appendix A: facts to verify in Phase 0 (starting values from the 25 Oct 2026 audit; never paste into the manuscript before the ledger confirms them)

- Dataset: 12 catalytic isoforms (CA VIII, X, XI excluded: no zinc triad); 40,874 measurements (38,727 Ki, 2,147 IC50); 31,253 pairs; train 25,003, test 6,250.
- Pairs per isoform: CA I 7,325; II 8,353; III 103; IV 1,489; VA 550; VB 404; VI 217; VII 1,324; IX 6,007; XII 4,730; XIII 131; XIV 620.
- Deployed per-isoform test R2 (single split, seed 42): CA I 0.6184; II 0.6448; III 0.0591 (n 16, withheld); IV 0.6536; VA 0.4571; VB 0.5365; VI 0.1645 (n 35, withheld); VII 0.5731; IX 0.6302; XII 0.6216; XIII 0.7123 (n 20); XIV 0.6584. Overall R2 0.6705, MAE 0.4866.
- README ablation (to be re-run and saved): 0.415 without target descriptors, 0.671 with.
- Docking numbers as in E7. Timings as in E8.
- Earlier manuscript (different dataset): 3,572 IC50-only pairs; Model A 0.739, Model C 0.759 random split, 0.693 scaffold; baseline pooled-endpoint figure 0.795 on 8,825 records; scaffold overlap of random test set 67.6%.
- Known defects already found: PDB 3HS4 is human CA II (not CA IX); internal key names still say pIC50 in `isoforms.json` and `predict_pipeline.py`; no minimum test-size bar in the gate (CA XIII scored on 20 molecules).

## Appendix B: exploratory probe results (25 Oct 2026; random forest only, three seeds, no intervals; reproduce with `v4_probe.py`)

- Matched data: 8,497 of 9,536 molecules measured on two or more isoforms; shared-molecule Pearson r of pAffinity: I and II 0.64, II and IX 0.57, II and XII 0.52, IX and XII 0.71, I and IX 0.41.
- Isoform information (molecule split): fingerprint only 0.404; plus one-hot 0.656; plus four descriptors 0.666.
- Scaffold split: 0.481 with descriptors, 0.279 fingerprint only.
- Per-isoform R2 across three molecule-split seeds: CA III 0.51, -0.10, 0.02; CA VI 0.20, 0.37, 0.46; CA XIII 0.63, 0.42, 0.67; CA I, II, IV, IX, XII within about 0.04 of each other.
- Selectivity (shared model, molecule split): Spearman 0.62, 0.60, 0.64, 0.45 as in E6; no baselines yet.
These numbers justify the experiments. They are not results.
