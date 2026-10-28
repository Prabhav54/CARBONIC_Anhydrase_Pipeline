# Plan: the web-server paper

Written after auditing, in this order: the master prompt, `C:\PAPER\*.md`
(all four phase reports), `C:\research_paper\overleaf_project\main.tex` and
its README, the GitHub repo `Prabhav54/carbonic_anhydrase_pipeline` at HEAD
`5f55d14` (8 Jun 2026), and the live site
`carbonic-anhydrase-pipeline.vercel.app`.

Read sections 1-3 before anything else. Section 1 is the finding that
changes the plan; section 3 lists the places where the master prompt's
assumed facts do not match what the code and data actually contain.

---

## DECISIONS LOCKED (20 Oct 2026)

- **Scope: Option A.** `main.tex` is submitted as the methods paper, unchanged
  in argument. A separate NAR Web Server note on deployed CA-Predictor is
  written alongside it and cites it. Sections 4B and 4C below are closed.
- **Version-4 code: connected and audited.** `D:\ML projects\CARBONIC_Anhydrase_Pipeline`,
  HEAD `f0db9ad`. Phases 0 and 1 are **done** — see
  `phase21_v4_audit.md` for the full ground truth. Section 2 below is closed.

**Phase 1 found that this build is sound.** No fabricated output remains in
`src/`. Docking is real AutoDock Vina with AutoDock4Zn and has a re-docking
benchmark (acetazolamide into 3HS4, top pose 1.75 A, N-Zn 1.94 A). MD is a
real OpenMM implementation that has never been run. Five text defects were
fixed; two decisions are open. Three items in this plan were revised as a
result and are marked REVISED below.

Next: the four decisions in section 9 of the audit, then Phase 2.

---

## 1. There are four versions of this project, not one

| # | Version | Data | Model | Potency metric | Docking | Where it lives |
|---|---|---|---|---|---|---|
| 1 | **Baseline** | 9,950 raw → 8,825 pairs, assay types pooled | RF + LSTM, weights 0.7/0.3, 1024-bit FP + **4** protein descriptors | pIC50 | **mocked** (`docking_engine.py` returns `random.uniform(-7.1,-9.8)`) | GitHub repo, HEAD `5f55d14` — unchanged since 8 Jun |
| 2 | **Corrected research build** | 3,572 ligand-isoform pairs, IC50 only | RF Model A/B/C, 2048-bit FP + **8** protein descriptors | pIC50 | real Vina, 10 candidates, PDB 3HS4 | `pipeline_updates_v1-v3.zip`, **never pushed** |
| 3 | **Existing manuscript** | writes up version 2, with version 1 as its comparison baseline | — | — | — | `C:\research_paper\overleaf_project\main.tex` — complete, 9 pp, 6 figs, 4 tables, 37 refs |
| 4 | **Deployed CA-Predictor** | **31,253 ChEMBL measurements**, split by molecule | RF + LSTM over FP + 4 protein descriptors, **per-isoform reliability gating** | **pAff** (IC50 and Ki pooled, as ChEMBL does) | **real** — AutoDock Vina with **AutoDock4Zn**, receptor protonated and zinc maps built on demand | the live Vercel site. **Source code not in any folder I can reach, and not in the GitHub repo.** |

The master prompt asks for a paper about version 4. Everything that has been
audited to publication standard is version 2. The GitHub repo is still
version 1.

Version 4 is also clearly the best piece of work of the four. It reports
held-out R-squared per isoform (CA I 0.62, CA II 0.64, CA IV 0.65, CA VA
0.46, CA VB 0.54, CA VII 0.57, CA IX 0.63, CA XII 0.62, CA XIII 0.71, CA XIV
0.66), it **withholds** the two isoforms it cannot predict rather than
reporting them (CA III at 0.06, CA VI at 0.16), it is explicit that the
score out of 10 is a percentile and not a probability, and it states that a
rigid receptor with implicit solvent makes Vina scores a ranking aid and not
binding free energies. That gating behaviour and that candour are a real
contribution and are exactly what a web-server paper should be about.

## 2. The one blocking item

**The version-4 codebase has to be recovered before Phase 1 of the master
prompt can run at all.**

The master prompt's first ground rule is that every number traces to the
codebase, saved artifacts or execution logs. Right now the version-4
numbers — 31,253 measurements, the twelve per-isoform R-squared values, the
molecule-level split, the AutoDock4Zn protocol — are sourced **only from the
live site's own descriptive text**. Self-reported numbers on a deployed page
are not a traceable source under the rule as written. They are almost
certainly right, but "almost certainly" is what the earlier draft was
rejected for.

**Chosen route: connect the version-4 project folder** to the session the way
`C:\research_paper` and `C:\PAPER` are now. Once connected I need to find, in
it: the ChEMBL curation script, the training script, the saved model
artifacts, the saved test split, and whatever file holds the twelve
per-isoform R-squared values. If the evaluation output was never written to
disk, I re-run it against the saved artifacts and the saved split so the
numbers come from an execution, not from the website's text.

Until the folder is connected, the plan stops after Phase 0.

## 3. Corrections to the master prompt's assumptions

The master prompt was written against the version-1 README, which overstates
what the code does. These are not small differences and several of them were
the reason the earlier draft read as unreliable.

| Master prompt says | What the code and data actually contain |
|---|---|
| "8,825 compounds" as the dataset | 8,825 is version 1 with IC50, Ki and Kd pooled. Version 2 is 3,572 IC50-only pairs. **Version 4 is 31,253 ligand-isoform pairs aggregated from 40,874 measurements** — and the live site's "31,253 measurements" is itself wrong wording. The label is `pAffinity` (pooled IC50 + Ki, **94.7% Ki**), never pIC50. Audit section 1. |
| "RF + DNN ensemble", "LSTM layers" | The 0.7/0.3 RF+LSTM ensemble is real code in version 1 and version 4. But the version-1 DNN (0.733) and ensemble (0.795) figures **could not be reproduced** — `02_model_trainer.ipynb` has undefined variables and a variable-shadowing bug. Version 2 dropped the neural models for that reason. Version 4's ensemble has never been audited at all. |
| "AutoDock Vina docking" as a pipeline step | **REVISED.** Fake in version 1 (`random.uniform(-7.1, -9.8)`). Version 4 is real and well specified: Vina with `sf_name="ad4"`, AutoDock4Zn maps per structure, exhaustiveness 16, 5 poses, 20 A box centred on the catalytic zinc, pdb2pqr protonation at runtime, seed 42. Validated by re-docking. Audit section 6. |
| "MD simulation wrappers", "10ns MD" | **REVISED.** True of version 1, where `md_engine.py` returned `random.uniform()` and `/download_trajectory` served a hard-coded byte string. Version 4's `src/analysis/md.py` is a real OpenMM implementation (pdbfixer, openff, gaff-2.11, Langevin, barostat, mdtraj) with honest caveats about non-bonded zinc. **But it has never been run** — `05_MD_stability.ipynb` has 6 code cells and no outputs. So no MD *result* may appear; the implementation may be described. See audit section 7 and decision 2. |
| "hCA IX" as the docking target | PDB **3HS4 is human CA II** with acetazolamide bound — its own TITLE record and the repo's own `predict_pipeline.py` (`'3HS4': 'CHEMBL205'`) both say so. The version-2 docking was run against CA II while labelled CA IX. Version 4 resolves PDB IDs correctly. |
| "RDKit de novo analog generation" | Single-atom substitution (C to N/O/F/S) and single-fragment addition (-OH, -F, -Cl, -NH2) on 50 templates. 500 attempts, 395 valid. Mean max-Tanimoto to training is 0.762; **0 of 395** fall below the 0.4 structurally-distinct threshold. This is local analogue enumeration. It is not de novo design and the paper cannot call it that. Also: the live site has **no** analogue-generation feature. |
| "real-time 2D ADMET profiling", "ADMET radar" | `admet_engine.py` computes QED and the four Lipinski counts from RDKit descriptors. That is drug-likeness, not ADMET — no absorption, distribution, metabolism, excretion or toxicity model exists. The live site shows Lipinski chips and QED, and **no radar chart**. |
| "interactive 3Dmol.js protein-ligand pose inspection" | 3Dmol.js is in the version-1 `templates/home.html`. The **live site has no 3D viewer** and no molecular sketcher. Figure 5 as specified in the master prompt cannot be produced from the deployed interface. |
| Title "CA-Screen" | The deployed product is **CA-Predictor**. Use the deployed name. |
| ">10,000 raw records filtered down to 8,825" | Raw pull is 9,950 records, not >10,000. The chain is 9,950 → 9,914 (nM only) → 9,491 (<=100 uM, positive) → 8,825 (version 1) or → 3,572 (version 2, IC50 only). |

## 4. Scope decision — RESOLVED: Option A

The existing manuscript is finished and its argument is good: curation and
split design move reported R-squared by 0.102, five times the 0.020 that the
target descriptors contribute. That is an original, defensible finding and it
should not be thrown away.

A web-server paper about version 4 is a **different paper**. Three ways to
handle the relationship:

**Option A — companion web-server note (recommended).**
Submit the existing manuscript as the methods paper. Write a short, separate
web-server paper (NAR Web Server Issue format, 4-6 pages) about deployed
CA-Predictor, which cites the methods paper for the curation analysis and
spends its own space on what only it has: per-isoform reliability gating,
withholding unpredictable isoforms, the AutoDock4Zn zinc-aware docking
protocol with on-demand receptor preparation, and the interface. Clean
division of labour, no self-plagiarism, and it is the genuine NAR Web Server
shape. Requires the version-4 codebase.

**Option B — single merged paper.**
Fold the deployment into the existing manuscript as a new "Web server
implementation" section and retitle. Keeps everything in one place, but
makes a long paper with two arguments, and the curation finding — currently
the headline — gets demoted. Also still requires the version-4 codebase,
because the deployed model is not the manuscript's Model C.

**Option C — rebuild the whole paper around version 4 from scratch.**
What the master prompt literally asks for. Discards the curation finding and
the Model A/B/C ablation, and re-does from zero work that is already audited
and written. I would not do this.

**My recommendation: Option A.** It is the only one that uses all the work
already done and produces the paper the master prompt is actually reaching
for.

Everything below assumes Option A. If you pick B or C, phases 2 onward
change; phases 0 and 1 do not.

---

## 5. Phases

### Phase 0 — recover the version-4 codebase — DONE
Connected as `D:\ML projects\CARBONIC_Anhydrase_Pipeline`.

### Phase 1 — ground-truth audit of version 4 — DONE
Delivered as `phase21_v4_audit.md`. Same standard as the version-1/2 audits in `C:\PAPER`. Produce
`phase21_v4_audit.md` recording, each traced to a file and line:

- exact ChEMBL pull: query, target IDs, raw record count, every filter step
  with its surviving count, ending at 31,253
- the endpoint decision: version 4 pools IC50 and Ki as pAff. State the
  reasoning. Note that this is the **opposite** of the version-2 decision,
  and that the existing manuscript measures the cost of pooling at ~0.036
  R-squared. The two papers must not contradict each other — this needs an
  explicit sentence in both.
- exact featurization: fingerprint radius and bit length, which 4 protein
  descriptors, how they are scaled
- exact architectures and hyperparameters: RF parameters, LSTM layers,
  activation, dropout, optimizer, loss, how 0.7/0.3 was set
- the molecule-level split: how grouping is enforced, seed, proportions
- **re-run the per-isoform evaluation** against the saved artifacts and the
  saved test split. The twelve R-squared values must come out of a script
  that is run, not out of the website's text.
- the reliability gate: the exact rule that decides an isoform is scored,
  the thresholds, and why CA III and CA VI fail it
- docking protocol: AutoDock4Zn setup, how receptors are protonated, how
  zinc pseudo-atoms are placed, box derivation, exhaustiveness, poses
- timing: median wall-clock for a prediction and for a docking run
- a list of every feature the live site **does not** have, so no figure or
  sentence claims one

Stop here and confirm the audit with me before any prose is written, exactly
as the master prompt instructs.

### Phase 2 — positioning
Working title, to be refined against the audit:

> **CA-Predictor: a web server for isoform-resolved potency prediction and
> zinc-aware docking of carbonic anhydrase inhibitors**

The contribution, stated as three things the audit can support:

1. Potency is predicted **per isoform** and the server **declines to
   predict** where held-out performance does not justify it. Most published
   CA models report one pooled figure; this one reports twelve and suppresses
   two. That is the paper's main point.
2. Docking is **zinc-aware** (AutoDock4Zn), with receptor protonation and
   zinc map construction done on demand for any user-supplied PDB ID, rather
   than from a fixed pre-prepared receptor. The interface directs the user to
   the zinc-coordination distance rather than the score alone.
3. Both are exposed through a browser with no installation, in the
   SwissTargetPrediction tradition.

What the paper must **not** claim: de novo design, generative chemistry,
ADMET prediction, MD validation, experimental validation, or that docking
scores are binding free energies.

### Phase 3 — figures
Revised from the master prompt to only what the real system supports.

| File | Content | Source |
|---|---|---|
| `fig1_architecture.pdf` | Server architecture: PDB ID / SMILES in, isoform resolution, FP + protein descriptors, RF+LSTM, reliability gate, AutoDock4Zn branch, results view | version-4 code |
| `fig2_training_data.pdf` | (a) measurements per isoform (b) pAff distribution (c) molecule-level split schematic showing no molecule crosses | version-4 dataset |
| `fig3_per_isoform_validation.pdf` | (a) per-isoform held-out R-squared bar chart with the gating threshold drawn as a line and CA III / CA VI shown below it, greyed (b) parity plot for the best and worst scored isoform (c) residuals by potency bin | re-run evaluation, Phase 1 |
| `fig4_docking_protocol.pdf` | **REVISED — data already exists.** Zinc-aware docking: prepared receptor with zinc pseudo-atoms; acetazolamide redocked into 3HS4 (top pose 1.75 A, N-Zn 1.94 A) and ethoxzolamide into 3MDZ (~1.0 A); zinc-contact recovery across 3HS4/1JCZ/3D0N/1ZNC/2CAB; and the box-placement failure of the earlier pipeline (5 of 8 box centres 16-24 A from the zinc). This is the strongest validation in the project. | `tests/test_docking.py`, `receptor_prep.py` |
| `fig6_md_stability.pdf` *(conditional)* | Ligand RMSD, backbone RMSD and N-Zn distance over one real trajectory for acetazolamide in 3HS4 | only if decision 2 is (a) — the pose file is already prepared |
| `fig5_interface.pdf` | Annotated screenshots of the live server, SwissTargetPrediction Figures 1-2 style: target entry, molecule entry, result panel with percentile / nM / pAff, Lipinski chips, QED, docking panel | live site, captured |

Dropped from the master prompt, with reasons: chemical-space t-SNE (belongs
to the methods paper, already Figure 2 there); de novo analogue figure (not a
server feature); ADMET radar (does not exist); 3Dmol.js pose panel (not on
the live site).

### Phase 4 — manuscript
New directory `C:\research_paper\webserver_paper\` with `main.tex`,
`refs.bib`, `figures/`.

**Do not rebuild the preamble.** `C:\research_paper\overleaf_project\main.tex`
already implements NAR two-column layout correctly — `mathptmx`, the
`geometry` block, `titleformat` small-caps uppercase sections, `natbib`
numeric round, the `twocolumnfalse` title block, the `\pic` and `\Rsq`
macros, `captionsetup` with bold period-separated labels. Copy the preamble
and title block verbatim and change only the title, the running head and the
abstract. `refs.bib` carries 37 verified NAR-style entries; extend it, do not
start over. `supplementary\supp\refs_with_dois.bib` is the DOI-bearing
version if the target journal wants DOIs.

Section structure, NAR Web Server shape:

1. **Abstract** — no subsections, shaded-box style already in the preamble.
   Dataset size, the per-isoform R-squared range, the gating rule, the
   docking protocol, the URL.
2. **Introduction** — CA biochemistry and isoform selectivity (reuse and
   compress the existing manuscript's section 1, which is already well
   sourced, with Supuran, Di Fiore, Alterio, Neri, Galati); the state of CA
   prediction tools; the specific gap this server fills, which is
   isoform-resolved prediction that admits where it fails.
3. **Materials and methods** — data and curation; representation; models and
   training; the reliability gate; zinc-aware docking.
4. **Web server** — input handling; the result view and what each number
   means; backend and performance; what the server deliberately does not do.
5. **Results and discussion** — per-isoform performance and what the gate
   costs in coverage; the docking protocol check; a worked example end to end;
   relation to the methods paper, including the pAff-vs-IC50 difference
   stated plainly.
6. **Limitations** — rigid receptor and implicit solvent; pooled endpoints;
   thin isoforms (CA XIII at 131 molecules, CA VB at 404); no experimental
   validation; no MD.
7. **Data availability** — repo URL and server URL.
8. **References.**

### Phase 5 — QA
Beyond the master prompt's own checks:

- grep the banned-word list across `main.tex`
- every numeral in text, tables and figure captions checked line by line
  against `phase21_v4_audit.md`
- grep for `MD`, `molecular dynamics`, `de novo`, `ADMET`, `3Dmol`,
  `generative`, `novel chemotype` and confirm each hit is either absent or
  an explicit statement that the thing was not done
- confirm no sentence contradicts the methods paper
- `pdflatex` + `bibtex` + `pdflatex` twice, zero errors, zero `(?)` citations

---

## 6. Open items needing a decision from you

1. ~~Where is the version-4 codebase?~~ Resolved: local folder, being connected.
2. ~~Option A, B or C?~~ Resolved: Option A.
3. **Push version 2 to GitHub?** The data-availability statement in the
   existing manuscript points at a repo that still contains version 1 —
   mocked docking, fabricated MD, unreproducible notebooks. A reviewer who
   clones it will find code that does not match the paper. The
   `pipeline_updates_v1-v3.zip` contents need to be merged and pushed, and
   `md_engine.py` and `docking_engine.py` deleted or clearly marked as
   non-functional, before either paper is submitted.
4. ~~Redock acetazolamide into 3HS4?~~ **Closed — already done** in version 4
   and asserted in `tests/test_docking.py`. See audit section 6.
5. **Corresponding e-mail.** `main.tex` still carries
   `[CORRESPONDING E-MAIL: DATA REQUIRED]`.
6. **Prepare a real CA IX receptor (5FL6)?** Still open from
   `phase17-20_final_audit.md`. Affects the methods paper's
   `[DATA REQUIRED]` sentence, not this one, since version 4 prepares
   receptors on demand.
