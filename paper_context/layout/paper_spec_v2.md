# Paper spec — written from scratch, 10 pages

Supersedes `webserver_paper_plan.md`. That plan assumed the finished
`main.tex` would ship as a companion methods paper; this one does not continue
from it. Ground truth is `phase21_v4_audit.md` plus the v4 README. Literature
position is section 1, established by searching rather than from memory.

---

## 1. The gap, as the literature actually stands

Five pieces of prior art matter. All were checked directly.

| Work | Isoforms | Model shape | Endpoint | Reliability | Docking | Delivered as |
|---|---|---|---|---|---|---|
| Hillebrecht 2006, Weber 2006 | I, II, IV | AFMoC / 3D-QSAR, needs aligned 3D sites | mixed | — | rescoring | method |
| Rasti 2016, 2018 | up to 9 | proteochemometrics, target descriptors in the model | mixed | Y-scrambling | — | method |
| **Piazza 2025**, *Pharmaceuticals* 18:1007 | I, II, IX, XII | 64 **classification** models, **one per isoform** | Ki | — | post-hoc docking + MD on 12 hits | method; 12 compounds bought and assayed |
| **Pharmaceuticals 19:1322, 2026** | I, II, IX, XII | regression, **one per isoform** | **Ki only** | **applicability domain, per molecule** (Morgan similarity, 5-NN distance, leverage) | **none — zinc-aware docking listed as future work** | models + supplementary tables, no URL |
| *Sci Rep* 2026, conformal + counterfactual | CA | conformal prediction, **per-molecule intervals** | — | per-molecule | — | method |
| Galati 2020, *JEIMC* 34:1 | unspecified | similarity-based selectivity analysis, no predictive model | — | — | none, explicitly needs no receptor | **KNIME workflow**, no URL |
| Olapade 2025 | **CA II only** | stacked ensemble | Ki | — | — | method |

Four patterns hold across all of it:

1. **Four isoforms is the ceiling.** Every multi-isoform study settles on
   CA I, II, IX and XII — the four with abundant data. CA III, CA VA, CA VB,
   CA VI, CA VII, CA XIII and CA XIV are absent from the modelling literature.
2. **One model per isoform.** The target is never an input. Such a model has
   nothing to say about an isoform it was not fitted for, and cannot be asked
   to.
3. **Reliability is quantified per molecule, never per target.** Applicability
   domain and conformal prediction both answer "how far is this compound from
   what I was trained on". Neither answers "is this model any good on this
   target at all". Low-confidence predictions are relabelled exploratory and
   still shown.
4. **Nothing is deployed.** The two things called platforms are a KNIME
   workflow and a set of models with supplementary tables. No CA-specific
   prediction server exists that a medicinal chemist can open in a browser.
   And where zinc-aware docking appears at all, it appears as future work.

**The gap, stated narrowly enough to defend:** no CA inhibition model puts the
target inside the model across the full catalytic family, and no CA tool
reports a per-target reliability verdict or performs zinc-aware docking;
neither capability has been delivered to users at all.

Claim what is verifiable, not primacy. Say that these capabilities have not
been combined or deployed; do not say "the first web server".

**One citation to read in full before submission:** the *Sci Rep* 2026
conformal paper (PMID 41673458) is the closest thing to this paper's
reliability argument and post-dates the available indexes. Read it and
position against it explicitly rather than around it.

## 2. Title

Preferred:

> **Knowing when not to predict: target-aware potency scoring and zinc-aware
> docking across twelve human carbonic anhydrase isoforms**

Alternatives, same claim, less load on the first clause:

- CA-Predictor: isoform-resolved potency prediction with a per-target
  reliability gate and zinc-aware docking
- Two of twelve withheld: reliability-gated carbonic anhydrase inhibitor
  screening in the browser

## 3. The claim, in one paragraph

For an enzyme family whose members share a near-identical catalytic site,
neither half of a screening pipeline survives being isoform-agnostic. Putting
four sequence descriptors of the target into the potency model moves held-out
R2 from 0.415 to 0.671 across twelve isoforms, so the target is not a label
but a load-bearing input. Giving the docking a zinc term moves re-docked
acetazolamide from 5.5 A to 1.7 A from its crystal pose, so metal coordination
is not a refinement but a precondition. And because accuracy is not uniform
across a family, the model is tested on each isoform separately and declines
to score the two it cannot rank, while still serving their structures, sites
and docking. Three results, one argument: target-awareness and an honest
refusal are what this family requires, and both are now in a browser.

That argument is what makes the paper short. It does not need a candidate
shortlist, a selectivity table or a generation step to land.

## 4. Scope discipline for 10 pages

Two-column NAR-style layout, about 900 words per page less floats, so roughly
6,500 words of prose plus 5 figures and 3 tables.

**In:** curation across twelve isoforms; representation; the ablation; the
per-isoform metrics and the gate; the re-docking validation including the
no-zinc control and the pose-ranking failures; the server; limitations.

**Out, deliberately** — each would cost a page and none carries the claim:
analogue generation and the candidate shortlist (the generation method
produces close analogues, mean max-Tanimoto 0.762, 0 of 395 below the 0.4
distinctness threshold, so it cannot support a discovery claim); the
model-based selectivity index; the nine-regressor baseline screen; the
chemical-space map; MD unless decision B below says otherwise. Say in one
sentence each that generation and selectivity were implemented and are
reported elsewhere, so a reader does not think they were missed.

**Must not appear:** any MD result (code real, never executed); anything from
`artifacts/final_docking_results.csv` or `top_candidates_for_docking.csv`
(stale v1 leftovers, including the untraceable -10.63 and boron-containing
SMILES — see defect 8); the word de novo; ADMET for what is QED plus Lipinski;
pIC50 for a 94.7% Ki quantity; any claim that Vina scores are binding free
energies.

## 5. Structure, with page budget

| Section | Pages | Content |
|---|---|---|
| Abstract + keywords | 0.4 | 31,253 pairs / 12 isoforms; 0.415 -> 0.671; 10 scored, 2 withheld; 5.5 -> 1.7 A; the URL |
| 1 Introduction | 1.3 | the catalytic site is shared and the selectivity problem follows from that; what CA models currently do (section 1); the gap; the three contributions |
| 2 Data and representation | 1.2 | ChEMBL across 12 targets, 40,874 measurements -> 31,253 pairs, 94.7% Ki, why pooled, why pAffinity; 1024-bit ECFP4 + 4 sequence descriptors = 1,028; Table 1 |
| 3 Model and evaluation | 1.5 | RF + gated network, 0.7/0.3; molecule-grouped split; the ablation; per-isoform metrics; the gate and its two bars; the percentile score; Table 2, Fig 2, Fig 3 |
| 4 Zinc-aware docking | 1.5 | AD4Zn maps per structure, runtime receptor prep, 20 A box on the zinc, triad-based chain choice; re-docking with and without the zinc term; pose-ranking failures and why several poses are shown; Table 3, Fig 4 |
| 5 Server | 1.3 | two steps, what each number means, withheld isoforms still served, measured timings, NumPy inference and why it fits a function; Fig 5 |
| 6 Discussion | 1.1 | what target-awareness is and is not here (12 vectors = isoform conditioning, cannot extrapolate to an unseen isoform); why a per-target gate differs from an applicability domain; what the box-placement finding says about reusing prepared receptors |
| 7 Limitations | 0.7 | no scaffold split; pooled endpoints; thin isoforms (CA XIII R2 0.71 on 20 test molecules); rigid receptor, implicit solvent; one chain; crystal structures as deposited; no assay, no MD |
| 8 Conclusion + availability | 0.3 | |
| References | 0.7 | ~35 entries |

## 6. Figures and tables

| Item | Content | Source |
|---|---|---|
| Fig 1 | Server architecture: PDB ID -> RCSB -> UniProt -> isoform; SMILES -> ECFP4 + target descriptors -> ensemble -> gate -> percentile or withheld; AD4Zn branch | v4 code |
| Fig 2 | Pairs per isoform and pAffinity distribution per isoform, Ki/IC50 split marked | `bioactivity_summary.json`, `clean_training_data.csv` |
| Fig 3 | **The paper's main figure.** Per-isoform held-out R2 with the 0.30 gate drawn as a line, CA III and CA VI below it and greyed, bars annotated with n_test; inset bar pair 0.415 vs 0.671 for the ablation | `isoform_metrics.json`, README ablation |
| Fig 4 | Re-docking: acetazolamide in 3HS4 with AD4Zn (1.7 A, N-Zn 1.94 A) against no-zinc control (5.5 A); ethoxzolamide in 3MDZ (1.0 A); zinc-distance per pose rank for 3HS4, 1JCZ, 1ZNC showing rank 1 failing on two of them | `tests/test_docking.py`, README |
| Fig 5 | Annotated live interface: step 1 structure and site in 3D, step 2 results with percentile, Lipinski, QED, and a withheld isoform shown withheld | live site, captured |
| Table 1 | Per isoform: UniProt, ChEMBL target, pairs, measurements, Ki/IC50, median pAffinity | `bioactivity_summary.json` |
| Table 2 | Per isoform: n_test, R2, MAE, scored or withheld with reason | `isoform_metrics.json` |
| Table 3 | Re-docking: structure, isoform, ligand, RMSD best pose, rank of best pose, N-Zn, zinc-coordinating poses out of total | `tests/test_docking.py` |

Table 1 and Fig 2 overlap; if pages run tight, Fig 2 goes and Table 1 stays.

## 7. Number inventory

Every figure the paper will state, with where it comes from. Nothing else
gets written down.

- 12 catalytic isoforms; CA VIII/X/XI excluded, no zinc triad — `build_isoform_features.py`
- 40,874 usable measurements; 31,253 ligand-isoform pairs; 25,003 / 6,250 split — `bioactivity_summary.json`, `wc -l`
- 94.7% Ki, 5.3% IC50 (38,727 / 2,147) — computed from the summary. **README says ~96%; correct it to 94.7%**
- 1024-bit Morgan radius 2, 4 target descriptors, 1,028 features — `potency_model.py`, `ensemble.npz`
- RF 100 trees seed 42; gated net 64-32-16-1, adam, mse, 50 epochs, batch 32; 0.7/0.3 — `model_trainer.py`
- GroupShuffleSplit by molecule, test_size 0.2, seed 42 — `data_ingestion.py`
- Overall R2 0.6705, MAE 0.4866, n_test 6,250 — `isoform_metrics.json`
- Ablation 0.671 -> 0.415 without target descriptors — README. **Re-run and save to a file before this is written**
- Per-isoform R2 0.0591 to 0.7123; 10 scored, 2 withheld — `isoform_metrics.json`, `isoforms.json`
- Gate: MIN_MEASUREMENTS 100, MIN_TEST_R2 0.30 — `build_isoform_features.py`
- Box 20 A on the catalytic zinc; exhaustiveness 16; 5 poses; zinc contact 2.5 A; contacts 4.0 A — `receptor_prep.py`, `docking_engine.py`
- Re-docking 3HS4 1.75 A top pose, 1.71 A best of four, N-Zn 1.94 A, 3 of 4 poses coordinate; 3MDZ 1.0 A; **no-zinc control 5.5 A** — `test_docking.py`, README
- 5 of 8 earlier box centres 16-24 A from the zinc — `receptor_prep.py`
- Timings: screening 8 s and 19 s, site 2 s, docking 58-60 s, receptor+maps ~25 s — README
- 10 of 12 scored now, 6 before — README

## 8. Two decisions that change the content

**A. MIN_TEST_N.** CA XIII is scored at R2 0.71 — the table's best — on 20
held-out molecules. The paper's argument is that a gate should be honest, and
a gate with no bound on test-set size has a visible hole. Recommend adding
`MIN_TEST_N = 50`, which withholds CA XIII and leaves 9 of 12 scored, and
reporting the gate as two bars on data and one on evidence. The alternative is
to keep 10 scored and spend a paragraph defending CA XIII, which weakens the
section that carries the paper.

**B. MD.** The implementation is real and has never been run. Either run one
trajectory on the acetazolamide-3HS4 pose already prepared in
`artifacts/md/` and add a sixth figure and about half a page, or say in
Limitations that dynamics was implemented and not run. Given the 10-page
budget and that the claim does not need it, recommend leaving it out of this
paper and keeping it for the next.

## 9. Order of work

1. Decisions A and B.
2. Re-run the ablation and write it to `results/ablation.json`; re-run the
   per-isoform evaluation so Table 2 comes from an execution in this round.
   Run the no-zinc re-docking control so the 5.5 A is in a file, not a README
   sentence.
3. If A is yes: add the bar, rebuild `isoforms.json`, re-verify the scored
   count, redeploy.
4. Delete or quarantine the stale v1 artifacts named in section 4.
5. Figures.
6. Draft in section order, prose first and floats after.
7. QA: banned-word grep; every numeral against section 7; grep for MD, de
   novo, ADMET, pIC50, free energy; pdflatex + bibtex clean.
