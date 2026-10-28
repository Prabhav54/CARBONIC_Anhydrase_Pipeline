# Paper outline

**Working title:** Target-Aware AI-Guided Prioritization of Carbonic Anhydrase
Inhibitor Candidates through Quantitative Potency Prediction and
Structure-Based Validation

**Research question:** Can integrating ligand structural information with
carbonic-anhydrase target-level protein descriptors improve quantitative
prediction of inhibitor potency, and support AI-guided prioritization of
candidates?

Each section below is marked:
- **[data ready]** — numbers/results already exist and just need writing up
- **[needs you]** — requires lit review, framing, or a decision only you can make
- **[needs more work]** — requires running additional experiments before it can be written

---

## Abstract
**[needs you, after everything else is drafted]**
Standard practice: write this last. ~200–250 words. One sentence each on:
motivation, method, headline result (Model C R²=0.759 vs Model A R²=0.739),
what that supports, and the honest caveat (small effect size, scaffold-split
sensitivity).

## 1. Introduction
**[needs you]**
- Why carbonic anhydrase matters as a drug target (isoform selectivity is
  the real pharmacological problem — CA IX/XII are cancer-associated,
  CA II is the "don't hit this" off-target). You'll want citations here;
  I can't supply real ones from memory without risking fabrication — see the
  note in Related Work below on how to handle this safely.
- The gap: most QSAR/ML potency models for CA inhibitors are ligand-only
  (fingerprint/descriptor → pIC50) and isoform-agnostic, or train one model
  per isoform. Neither approach uses protein-level information *within* a
  single model to generalize across isoforms.
- Your contribution stated plainly: a single model that takes ligand
  structure + isoform-level protein descriptors as joint input, tested against
  ligand-only and protein-only ablations on the same data/split.

## 2. Related work
**[needs you — do not let me draft citations from memory]**
I can search for real, current papers on request (ligand-based CA inhibitor
QSAR, protein-ligand joint embeddings, target-aware potency prediction) and
summarize them without fabricating quotes or numbers — that's a separate,
explicit task from paper-writing. Flag it when you're ready and I'll pull
real sources rather than inventing plausible-sounding ones here.

## 3. Data
**[data ready]**
- Source: ChEMBL bioactivity records for 8 human carbonic anhydrase isoforms
  (CA I, II, III, IV, VA, VI, IX, XIII, XIV in the raw pull; CA VI/XIV drop
  out or nearly drop out after IC50-only filtering).
- Curation pipeline (state this plainly, it's a real methods contribution):
  raw pull → unit filter (nM only) → **assay-type filter (IC50 only —
  the original pipeline had mixed Ki/Kd/IC50 under one pIC50 column; this
  was corrected)** → range filter (≤100 µM) → salt stripping + SMILES
  canonicalization → median pIC50 aggregation per (molecule, isoform).
- Final dataset: **3,572 unique ligand–isoform pairs.**
- Isoform distribution (report as a table): CA I 768, CA IX 734, CA IV 688,
  CA III 665, CA II 438, CA VA 161, CA XIII 117, CA XIV 1.
  **State the imbalance explicitly** — CA XIV essentially can't be evaluated
  on its own; CA VA/XIII are thin. This matters for how much weight the
  isoform-generalization claim can bear.
- pIC50 range: 4.0 (the assay-cutoff floor, not a true measurement — worth
  one sentence noting this isn't organic biological signal) to 11.77, mean
  6.61.

## 4. Methods
**[data ready]**
- **Ligand representation:** Morgan/ECFP4 fingerprint, radius 2, 2048 bits
  (RDKit).
- **Protein representation:** 8 sequence-derived descriptors per isoform via
  Biopython (`ProteinAnalysis`): molecular weight, aromaticity, instability
  index, isoelectric point, helix/turn/sheet fraction, GRAVY hydrophobicity.
  State plainly that these are constant within an isoform (9 distinct
  vectors across the dataset) — i.e., protein-level, not per-structure.
- **Models compared**, same split, same evaluator, same hyperparameters:
  - **Model A** — ligand fingerprint only → pIC50
  - **Model B** — protein descriptors only → pIC50
  - **Model C** — fingerprint + protein descriptors, concatenated → pIC50
- **Regressor:** RandomForestRegressor (200 trees, seed 42) for all three.
  State why RF and not the earlier LSTM/DNN attempts: those were dropped
  because they weren't reproducible in the prior pipeline (undefined
  variables, inconsistent preprocessing) — if you want a neural baseline in
  the paper, that's a **[needs more work]** item, flagged below.
- **Splits:**
  - Primary: random 80/20, seed 42.
  - Sensitivity check: Murcko scaffold split (80/20 by unique scaffold, not
    by row) — 1,602 distinct scaffolds across 3,572 molecules.
- **Metrics:** R², MAE, RMSE, Pearson r, Spearman ρ.

## 5. Results
**[data ready — this is the section with the most to just write up]**

**5.1 Model comparison (random split)**

| Model | R² | MAE | RMSE | Pearson r | Spearman ρ |
|---|---|---|---|---|---|
| A: ligand only | 0.739 | 0.522 | 0.758 | 0.861 | 0.865 |
| B: protein only | 0.199 | 1.091 | 1.328 | 0.448 | 0.452 |
| C: ligand + protein | **0.759** | **0.507** | **0.728** | **0.873** | **0.878** |

State the comparison plainly: C beats A by +0.020 R² (≈2.7% relative), a
real but modest improvement, not a large one. B alone is weak, consistent
with protein descriptors carrying mostly isoform-identity information rather
than rich structural signal (only 8 distinct isoforms in the data).

**5.2 Feature importance (Model C)**
~83% of total RF feature importance on fingerprint bits, ~17% on the 8
protein descriptors. Top individual protein descriptors by importance:
Protein_Isoelectric, Protein_Helix_Frac, Protein_Turn_Frac (in that order) —
list the full ranking as a table or supplementary figure.

**5.3 Split sensitivity (scaffold vs. random)**

| | R² | MAE | RMSE | Pearson r | Spearman ρ |
|---|---|---|---|---|---|
| Random split | 0.759 | 0.507 | 0.728 | 0.873 | 0.878 |
| Scaffold split | 0.693 | 0.579 | 0.771 | 0.833 | 0.833 |

Report this as evidence of some, but not catastrophic, split-driven
inflation: performance drops but the model still generalizes reasonably to
unseen scaffolds.

**5.4 Virtual screening / candidate prioritization**
**[needs more work]** — this section is not yet re-run against the corrected
IC50-only Model C. The existing Top-10 candidates, safety filtering, and
selectivity analysis were generated against a different (mixed-assay,
4-descriptor) version of the model. Before this goes in the paper, rerun:
virtual screening → drug-likeness filtering → selectivity check, all against
the current Model C artifacts, so every number in the paper traces to the
same trained model.

**5.5 Docking**
**[needs a decision from you]** — real batch AutoDock Vina results exist for
~400 PDB structures (offline pipeline), which is legitimate and can be
reported. But `04_docking_validation.ipynb` only docks 4 candidates against
one target (3HS4) and silently substitutes carbon for boron in boronic-acid
candidates to avoid a Vina crash — meaning those specific docking scores are
for a chemically different proxy molecule. Either exclude the boron-affected
candidates from the docking table, or state the substitution explicitly as a
limitation. Don't present those scores as validating the boron compounds
without that caveat.

**5.6 Molecular dynamics**
**[do not include, or reframe as future work]** — there is no real MD
implementation anywhere in the repo (`md_engine.py` returns
`random.uniform()` for RMSD/MM-PBSA/H-bonds; no OpenMM call exists). None of
these numbers can appear in the paper as results. If MD stays in the paper
at all, it has to be as "not performed / proposed future validation," not as
a results section.

## 6. Discussion
**[needs you, but grounded in real numbers above]**
- Answer the research question directly and modestly: integrating protein
  descriptors provides a small, measurable improvement over ligand-only
  prediction (0.759 vs 0.739 R²) — support for the hypothesis, but a weak
  form of it. Don't oversell this as "significantly improves" — it doesn't.
- Interpret the feature-importance split (83/17) as evidence that ligand
  structure remains the dominant signal, protein context is a secondary,
  real contributor.
- Discuss what "target-aware" can and can't mean given only 8 distinct
  protein-descriptor vectors — this is closer to isoform-conditioning than
  true structure-based target awareness (no docking-pose or binding-site
  features feed into the potency model itself).

## 7. Limitations
**[data ready — this list already exists from the audit, just needs prose]**
- Protein descriptors are sequence-level, not structure-level, and constant
  within an isoform — 9 distinct vectors is a coarse target representation.
- IC50-only filtering shrinks the dataset substantially (8,825 → 3,572
  rows); results have not yet been checked against the mixed-assay version
  for consistency.
- Severe isoform class imbalance (CA XIV: 1 row; CA VI: dropped entirely
  under IC50-only filtering).
- Scaffold-split performance (R²=0.693) is meaningfully lower than
  random-split (R²=0.759); report both.
- Docking validation covers a small subset of candidates against a single
  PDB structure, with a chemical substitution (B→C) for boronic acids.
- No real molecular dynamics validation was performed.

## 8. Conclusion
**[needs you, one paragraph, after Discussion is final]**

## References
**[needs you]** — populate once Related Work is done. I can pull real,
current sources via search on request; I won't fabricate citations here.

---

## Open items before this can go further
1. Decide whether to rerun virtual screening / safety / selectivity against
   the corrected Model C (recommended — otherwise Results and the candidate
   tables come from two different models).
2. Decide the MD section's fate: cut, or reframe as future work.
3. Decide the docking section's fate: caveat the boron substitution, or
   exclude those candidates from the table.
4. When ready, I can search for real related-work citations — separate task,
   just say the word.
