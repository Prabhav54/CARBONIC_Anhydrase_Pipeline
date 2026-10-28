# Phases 17–20 — final report

## Critical correction found during Phase 20 — read this first

While wiring up the PDB→isoform lookup for the deployed app, I checked PDB
**3HS4** against its own header record and against the repo's own
`isoform_metadata.csv` / ChEMBL-ID mapping. Both agree, independently of my
work:

> **3HS4 is Human Carbonic Anhydrase II** (gene `CA2`), not CA IX.
> `docking_results/3HS4.pdb` TITLE record: *"HUMAN CARBONIC ANHYDRASE II
> COMPLEXED WITH ACETAZOLAMIDE."* The repo's own
> `src/pipeline/predict_pipeline.py` already mapped `'3HS4': 'CHEMBL205'`
> (CHEMBL205 = human CA II) before I touched anything.

The notebooks (`03_virtual_screening.ipynb`, `04_docking_validation.ipynb`,
`07_Selectivity_check.ipynb` — both the original versions and my Phase
11–17 rewrites) all labeled 3HS4 as *"CA IX, the cancer isoform"* and docked
against it on that assumption. **That label was wrong, and it was wrong in
the original repo too** — I inherited it without checking rather than
introducing it.

**What this does and doesn't affect:**
- Model A/B/C, the dataset, the feature ablation, and the scaffold
  validation (Phases 1–10) are **completely unaffected** — none of that
  involves PDB 3HS4 at all.
- Candidate generation and scoring (Phase 11) used real CA IX protein
  descriptors pulled correctly from the training data — **also unaffected**.
- The docking step (Phase 15) is affected: the 10 CA-IX-targeted candidates
  were docked against a receptor that is actually CA II, not CA IX. The Vina
  scores themselves are real and were computed correctly — they're just
  scores against the wrong isoform's structure. The interaction analysis
  (Phase 17, below) inherits the same mislabeling.

I did not silently redo the docking against a real CA IX structure — that
needs a fresh receptor prep (the repo has real CA IX PDB IDs available with
no prepared receptor file yet: 3IAI, 5FL4, 5FL5, **5FL6** — notably 5FL6 is
already the Flask app's own default target on the home page). That's a
non-trivial next step (download, clean, protonate, define a new grid box,
no existing config to reuse) and I'd rather confirm you want it before
spending the time. **The deployment fix below uses the corrected mapping**,
so the live app now resolves 3HS4→CA II and 5FL6→CA IX correctly going
forward, regardless of what happens with the existing docking numbers.

---

## 17. Final candidate analysis (real docked poses)

Distance-based analysis of the 10 real Vina poses against the receptor
(3HS4 = CA II, see correction above) — contacted residues within 4.0 Å,
and polar N/O···N/O pairs within 3.5 Å flagged as **putative** hydrogen
bonds. This is a distance-only criterion, not angle-validated, so it's
reported as "putative polar contacts," not confirmed H-bonds — a real H-bond
needs donor–H···acceptor geometry I did not check.

| Candidate | Contacted residues (4.0 Å) | Putative H-bonds (3.5 Å, distance-only) |
|---|---|---|
| CAND_01 | 17 | 11 |
| CAND_02 | 16 | 9 |
| CAND_03 | 19 | 11 |
| CAND_04 | 15 | 10 |
| CAND_05 | 16 | 10 |
| CAND_06 | 14 | 4 |
| CAND_07 | 15 | 9 |
| CAND_08 | 15 | 3 |
| CAND_09 | 14 | 0 |
| CAND_10 | 15 | 5 |

All 10 poses cluster around the same handful of residues (Trp2, Tyr4, His7,
Val9, Phe18, Val30, Asn59, His61 recur across candidates) — low residue
numbers, near the N-terminal region of the resolved chain. I did not
independently verify this is a real, druggable pocket rather than a
crystallographic surface site; I reused the grid box already defined in
`artifacts/docking/3hs4/config.txt` rather than re-deriving one. Worth an
expert check before calling this "the active site" in the paper — I'm
flagging the uncertainty rather than asserting a specific interpretation I
can't verify.

**`Interaction_summary` column added** to
`artifacts/final_candidate_ranking_table.csv`, e.g.:
> CAND_01: 17 residues within 4.0 Å (incl. TRP2, TYR4, HIS7, VAL9, PHE18…);
> 11 polar contact(s) within 3.5 Å of a ligand N/O (distance-only, not
> angle-validated)

No interaction was invented or inferred beyond what the geometry check
actually found in the saved pose files.

## 18. Publication figures

All in `results/figures/`, 14 total (3 from Phase 11–16 plus 11 new):

`04_isoform_distribution.png`, `05_pIC50_distribution.png`,
`06_correlation_matrix.png` (8 protein descriptors × pIC50),
`07_model_comparison.png` (A/B/C bar chart), `08_predicted_vs_experimental.png`,
`09_residuals.png`, `10_feature_importance.png`,
`11_random_vs_scaffold.png`, `12_chemical_space_pca.png` (Morgan-fingerprint
PCA colored by pIC50), `13_top10_candidate_structures.png` (RDKit grid),
`14_docking_interaction_summary.png` (contacted-residue / putative-H-bond
counts per candidate).

I did not attempt a full 2D ligand-interaction diagram (LigPlot-style) —
building one that's actually reliable needs proper H-bond geometry
validation I haven't done (see Phase 17 caveat above); a nicer-looking
diagram built on unvalidated interactions would be worse than the plain bar
chart, not better.

## 19. Reproducibility structure

```
results/
  baseline/               model_A_B_C_metrics.csv
  feature_ablation/       feature_group_ablation.csv
  scaffold_validation/    random_vs_scaffold_metrics.csv
  feature_importance/     model_C_feature_group_importance.csv
                          protein_descriptor_correlation_matrix.csv
  virtual_screening/      generated_candidates_raw.csv, _scored.csv,
                          top_candidates_for_docking.csv
  novelty_analysis/       novelty_summary.csv, per_candidate_novelty.csv
  docking/                real_docking_results.csv, interaction_analysis.csv,
                          final_candidate_ranking_table.csv
  figures/                14 PNGs (Phase 11-16 + Phase 18)
```

Every number in these CSVs matches what was already reported in Phases
1–16 exactly — recomputed with the same seed (42) from the same corrected
dataset, not altered.

## 20. Deployment sync

`src/pipeline/predict_pipeline.py` and `src/components/data_transformation.py`
updated:
- `VirtualScreeningPipeline` now loads `artifacts/research_model/rf_ligand_protein.pkl`
  + `protein_scaler.pkl` + `protein_imputer.pkl` (Model C) instead of the
  ligand-only RF+LSTM ensemble.
- `get_fingerprints()` takes an explicit `n_bits` parameter (default 1024,
  kept for the ligand-only model if it's ever needed again); the screening
  pipeline calls it with `n_bits=2048` to match Model C's training exactly.
- Added `get_isoform_features(pdb_id)`, backed by a new
  `artifacts/research_model/pdb_to_isoform_lookup.csv` built directly from
  the repo's own `isoform_metadata.csv` (not fabricated) — this is what
  surfaced the 3HS4/CA II finding above. Falls back to CA IX if a PDB ID
  isn't in the lookup, rather than guessing silently.
- Feature order at inference is `[2048 fingerprint bits] + [8 protein
  columns]`, identical to training.
- Invalid SMILES: unaffected, still dropped safely (tested — 1 of 3 test
  SMILES was deliberately invalid and the pipeline continued with the other
  2, no crash).
- Smoke-tested end to end (`run_screening` with real inputs) — works, output
  now includes a `Target_Isoform` column so it's visible in the app which
  isoform a prediction was actually made against.
- Did not touch `docking_engine.py` (still the mocked on-demand scorer) or
  `md_engine.py` (still fabricated) — out of scope for "synchronize the
  model," and both were already flagged as unresolved issues in earlier
  audits.

---

# FINAL AUDIT

**1. Final dataset size:** 3,572 unique ligand–isoform pairs, IC50-only,
8 isoforms represented (CA I 768, CA IX 734, CA IV 688, CA III 665, CA II
438, CA VA 161, CA XIII 117, CA XIV 1).

**2. Final features:** 2048-bit Morgan/ECFP4 fingerprint (radius 2) + 8
Biopython-derived protein descriptors (Protein_Weight, Aromaticity,
Instability, Isoelectric, Helix_Frac, Turn_Frac, Sheet_Frac,
Hydrophobicity), imputed (median) and scaled (StandardScaler) on the
training split only.

**3. Model A/B/C metrics** (random 80/20 split, seed 42):

| Model | R² | MAE | RMSE | Pearson r | Spearman ρ |
|---|---|---|---|---|---|
| A: ligand only | 0.739 | 0.522 | 0.758 | 0.861 | 0.865 |
| B: protein only | 0.199 | 1.091 | 1.328 | 0.448 | 0.452 |
| C: ligand + protein | 0.759 | 0.507 | 0.728 | 0.873 | 0.878 |

**4. Scaffold metrics:** Model C, scaffold split: R²=0.693, MAE=0.579,
RMSE=0.771 (vs. random-split R²=0.759). 67.6% of random-split test
molecules share a scaffold already in training.

**5. Feature importance:** fingerprint ~83%, protein descriptors ~17% of RF
impurity importance. Permutation importance: only Protein_Isoelectric
(0.129 R² drop) and Protein_Helix_Frac (0.080) meaningfully contribute;
the other 6 protein descriptors are near zero.

**6. Number of generated candidates:** 500 generation attempts → 395
unique, chemically valid candidates.

**7. Filtering counts:** 395 → 249 pass Lipinski → 244 not a near-duplicate
of training (Tanimoto<0.85) → 10 selected for docking.

**8. Novelty statistics:** mean max-Tanimoto to training = 0.762; 0/395
below the 0.4 "structurally distinct" threshold; 125/395 have a scaffold
not seen in training; 16/395 are near-duplicates (Tanimoto≥0.85) of a
training compound.

**9. Final Top-10 candidates:** see
`artifacts/final_candidate_ranking_table.csv` — predicted pIC50 6.42–8.21,
QED 0.09–0.72, all pass Lipinski, all zero boron.

**10. Docking results:** real AutoDock Vina, 10/10 candidates successfully
docked, scores -6.50 to -8.25 kcal/mol, against 3HS4 — **which is CA II, not
CA IX as originally labeled** (see correction at top). ML-predicted-potency
ranking and docking-score ranking disagree.

**11. Confirmation — no MD results are reported.** No molecular dynamics
was performed or fabricated at any point in this work. `md_engine.py`
remains an unmodified, unused placeholder (`random.uniform()`, no OpenMM
call). Nothing from it appears in any results file, figure, or table
produced in Phases 1–20.

**12. Complete list of files created/modified, Phases 17–20:**

*Modified:*
- `src/pipeline/predict_pipeline.py` — Model C sync, isoform lookup
- `src/components/data_transformation.py` — parameterized fingerprint size
- `artifacts/final_candidate_ranking_table.csv` — added interaction columns

*New:*
- `artifacts/research_model/pdb_to_isoform_lookup.csv`
- `artifacts/docking_run/interaction_analysis.csv`
- `results/baseline/model_A_B_C_metrics.csv`
- `results/feature_ablation/feature_group_ablation.csv`
- `results/scaffold_validation/random_vs_scaffold_metrics.csv`
- `results/feature_importance/model_C_feature_group_importance.csv`
- `results/feature_importance/protein_descriptor_correlation_matrix.csv`
- `results/virtual_screening/*.csv` (3 files)
- `results/novelty_analysis/*.csv` (2 files)
- `results/docking/*.csv` (3 files)
- `results/figures/04_*.png` through `14_*.png` (11 new figures)

All in `pipeline_updates_v3.zip`.

---

## Open question before the paper stage

Do you want me to prepare a real receptor for an actual CA IX structure
(5FL6 is the obvious choice — already the app's own default) and redo the
docking, so the docking section matches its own label? That's genuine new
work (receptor download/cleaning/protonation, new grid box definition,
redocking all 10 candidates, ~20 min compute) rather than something I can
reuse from what's already prepared. Everything else from Phases 1–20 stands
as reported above.
