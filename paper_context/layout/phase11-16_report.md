# Phases 11–16 — final report

Everything below traces to the corrected Model C (IC50-only, 8 protein
descriptors, Morgan fingerprint) used for the Phase 7–10 experiments. No old
Top-10 candidates or old docking results were reused. No MD was performed or
reported.

## Number of generated candidates

- 50 template molecules (highest-pIC50 known inhibitors in the IC50-only
  training set)
- 10 mutation rounds → **500 generation attempts**
- **395 unique, chemically valid candidates** after removing invalid
  structures and exact duplicates-of-parent

## Number surviving each filtering stage

| Stage | Count | Cumulative survival |
|---|---|---|
| Generation attempts | 500 | 100% |
| Valid, unique candidates | 395 | 79.0% |
| Pass Lipinski Ro5 | 249 | 49.8% |
| ...and not a near-duplicate of a training compound (Tanimoto < 0.85) | 244 | 48.8% |
| Selected for docking (top by predicted pIC50) | 10 | 2.0% |

(Figure: `results/figures/01_filtering_funnel.png`)

## Novelty statistics (full pool of 395)

- Mean max-Tanimoto similarity to nearest training compound: **0.762**
- Candidates below the conventional 0.4 "structurally distinct" threshold:
  **0 / 395**
- Candidates at or above 0.85 similarity (near-duplicate of a known
  inhibitor): **16 / 395**
- Candidates with a Murcko scaffold not present in training: **125 / 395**

Read plainly: single-atom-substitution/single-fragment-addition mutation of
known actives produces close analogs, not new chemotypes. None of the 395
candidates clears the bar most QSAR papers use for "structurally distinct."
The paper can defensibly say some candidates carry a scaffold not seen in
training, or call individual molecules "close structural analogs" — it
should not claim broad novel chemical space exploration from this method.
(Figure: `results/figures/03_tanimoto_novelty_distribution.png`)

## Top candidates (final 10, selected for docking)

Selection criteria: pass Lipinski, no boron, Tanimoto < 0.85 vs. training,
ranked by Model C predicted pIC50.

| ID | Predicted pIC50 | QED | MW | LogP | Docking (kcal/mol) |
|---|---|---|---|---|---|
| CAND_01 | 8.213 | 0.134 | 420.5 | -1.29 | -7.61 |
| CAND_02 | 7.126 | 0.142 | 436.5 | -0.53 | -7.66 |
| CAND_03 | 6.721 | 0.095 | 417.5 | -1.69 | -7.94 |
| CAND_04 | 6.678 | 0.164 | 451.0 | 0.20 | -7.68 |
| CAND_05 | 6.667 | 0.120 | 451.0 | -0.24 | -7.65 |
| CAND_06 | 6.640 | 0.653 | 447.6 | 2.96 | -6.50 |
| CAND_07 | 6.632 | 0.162 | 432.5 | -1.48 | -7.22 |
| CAND_08 | 6.546 | 0.715 | 405.5 | 3.80 | -7.83 |
| CAND_09 | 6.435 | 0.606 | 421.5 | 4.56 | -6.89 |
| CAND_10 | 6.417 | 0.562 | 483.1 | 3.42 | -8.25 |

Full table with SMILES, parent molecule, and Tanimoto/scaffold-novelty
columns: `artifacts/final_candidate_ranking_table.csv`.
(Figure: `results/figures/02_predicted_pIC50_vs_docking.png`)

## Docking results

All 10 candidates docked with **real AutoDock Vina** (not the mocked
`random.uniform()` scorer `src/pipeline/docking_engine.py` uses for the live
app) against **PDB 3HS4 (carbonic anhydrase IX)**, reusing the repo's own
already-prepared receptor file and grid box
(`docking_results/3HS4.pdbqt`, `artifacts/docking/3hs4/config.txt`).
Ligands were built in RDKit (3D embed + MMFF94) and converted with Meeko.

Scores range **-6.50 to -8.25 kcal/mol** — modest and realistic for this
target/ligand class, nothing resembling the old pipeline's fabricated -10.6.

**Important finding, not smoothed over:** the ML-predicted-potency ranking
and the docking-score ranking disagree. CAND_01 has the best predicted
pIC50 but only mid-pack docking; CAND_10 has the worst predicted pIC50 in
this set of 10 but the best docking score. Report both rankings side by
side in the paper — don't collapse them into one composite score without
saying so explicitly.

Docked poses (for anyone who wants to do interaction analysis next):
`artifacts/docking_run/CAND_0X_docked.pdbqt`.

## B→C substitution issue (Phase 15)

**Does not apply to this candidate set.** Zero of the 395 generated
candidates contain boron (the generation method — atom mutation among
N/O/F/S, fragment addition of -OH/-F/-Cl/-NH2 — never introduces boron).
The substitution hack from the old `04_docking_validation.ipynb` has been
removed rather than reused, since there's nothing for it to fix here.

## Limitations

- Single receptor, single isoform (CA IX / 3HS4). No selectivity docking
  against the CA II off-target was performed — the existing
  `07_Selectivity_check.ipynb` selectivity claim is model-based (predicted
  potency under swapped protein features), not docking-based, and the paper
  should be precise about which method backs which selectivity number.
- Candidate generation is single-atom/single-fragment mutation of known
  actives — call it "AI-guided candidate generation" or "chemical-space
  exploration," not generative AI, and don't claim novel chemotypes (see
  novelty statistics above).
- ML-predicted potency and docking score disagree in their ranking of the
  10 finalists — report both, not a blended score.
- No interaction/pose analysis (which residues each pose contacts) has been
  done yet — poses are saved if that's the next step.
- No molecular dynamics. There is no real MD implementation anywhere in
  this repository (confirmed in the first audit — `md_engine.py` returns
  `random.uniform()`, no OpenMM call exists). Left out entirely rather than
  reported as future work with fabricated placeholder numbers; if the paper
  wants an MD future-work sentence, it should say "not performed," not
  imply partial results exist.
- Docking exhaustiveness was 8, consistent with what the repo's own config
  already specified — not independently re-optimized or validated (e.g., no
  redocking of a co-crystallized ligand to check the protocol reproduces a
  known binding pose).

## Files created / modified this round

**Rewritten (real code, executed, real outputs embedded):**
- `notebook/03_virtual_screening.ipynb` — candidate generation (fixed the
  dead fragment-addition stub), scoring, novelty, filtering, selection
- `notebook/04_docking_validation.ipynb` — real Vina docking against 3HS4
- `notebook/06_Safety_check.ipynb` — repointed at the new candidate file
- `notebook/07_Selectivity_check.ipynb` — re-executed against the new
  candidate set (code itself unchanged from last session's fix)

**New data/result files:**
- `artifacts/generated_candidates_raw.csv` — all 395 unique candidates,
  unscored
- `artifacts/generated_candidates_scored.csv` — scored, with novelty and
  drug-likeness columns
- `artifacts/top_candidates_for_docking.csv` — final 10
- `artifacts/final_candidate_ranking_table.csv` — final 10 + docking scores,
  publication-ready
- `artifacts/docking_run/real_docking_results.csv` — raw Vina output
- `artifacts/docking_run/CAND_0X.pdbqt` and `CAND_0X_docked.pdbqt` — ligand
  input and docked pose files
- `results/figures/01_filtering_funnel.png`
- `results/figures/02_predicted_pIC50_vs_docking.png`
- `results/figures/03_tanimoto_novelty_distribution.png`

Everything is in `pipeline_updates_v2.zip`, paths matching the repo layout.

## Still not started

Phases 17 (final candidate table — mostly done above, could use an
interaction/pose-contact analysis column), 18 (remaining publication
figures — workflow diagram, dataset composition, correlation matrix,
residual plot, chemical-space visualization), 19 (formal
`results/baseline/`, `results/feature_ablation/`, etc. directory
scaffolding), 20 (syncing the deployed Flask app to the corrected model —
right now it still uses the separate ligand-only model, deliberately, per
last session's fix).
