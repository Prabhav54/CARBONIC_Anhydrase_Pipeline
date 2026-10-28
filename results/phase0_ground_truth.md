# Phase 0 ground truth

Every value below was read from a file or produced by a script executed on
26 October 2026 in this session. Each row names its source. Nothing here is
quoted from the v4 audit (`paper_context/layout/phase21_v4_audit.md`) or from
memory; where the audit agrees, that is noted as agreement, and where it does
not, the disagreement is listed in the last section.

Project commit: `f0db9ad7f94872fff075504ad1d70f5fd37a341b`, working tree dirty
(9 modified files, 4 untracked paths, listed by `git status`).

Execution environment: `results/environment.json`. All analysis runs in the WSL
virtual environment `~/ca-venv` (Python 3.12.3, Linux 6.6.87.2 WSL2), because
the Windows interpreter cannot import rdkit, tensorflow or vina. Versions:
numpy 2.2.6, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.8.0, rdkit 2025.03.6,
tensorflow 2.20.0, vina 1.2.7, matplotlib 3.11.2 (installed this session for
the figure scripts).

## 1. Test suite

`~/ca-venv/bin/python -m pytest -v --durations=20 -rsx`, full log at
`results/phase0_pytest.log`.

| | |
|---|---|
| Collected | 126 |
| Passed | 119 |
| Failed or errored | 0 |
| Skipped | 7 |
| Exit code | 0 |
| Wall time | 507.52 s (8 m 28 s) |

The 7 skips were all `tests/test_ligand_prep.py:46`,
`test_atom_types_and_torsions_match_meeko`, parameterised over 7 drug SMILES
and skipped by `pytest.importorskip("meeko", reason="dev-only dependency")`.
They compare this project's PDBQT ligand preparation against meeko's. Nothing
else was skipped, and no test is expected-fail or xfail.

**Update, 27 October 2026.** meeko 0.8.0 was installed into the analysis
environment, together with `gemmi`, which meeko imports but does not declare in
a way pip resolved here. All 7 formerly skipped tests pass: this project's
PDBQT atom types and torsion counts match meeko's on all seven drugs, including
acetazolamide, methazolamide, dorzolamide and ethoxzolamide. The suite is now
126 passed, 0 skipped. The final run is logged at `results/final_pytest.log`.

Two passing tests matter for the methods section, because they establish that
the server's inference path is not an approximation:
`tests/test_potency_model.py::test_random_forest_matches_sklearn` and
`::test_lstm_matches_tensorflow` check the NumPy re-implementation against
scikit-learn and TensorFlow directly.

## 2. Dataset

Source of the per-isoform figures: `artifacts/data/bioactivity_summary.json`,
written by `data_curation_scripts/fetch_chembl_bioactivity.py`. Totals computed
this session by summing that file.

| | value | source |
|---|---|---|
| Catalytic isoforms | 12 | `artifacts/models/isoforms.json`, 12 entries; `tests/test_rcsb.py::test_isoform_table_covers_the_twelve_catalytic_isoforms` passes |
| Raw measurements | 40,874 | sum over the summary |
| Ligand-isoform pairs | 31,253 | sum over the summary; equals `wc -l artifacts/data/clean_training_data.csv` minus the header (31,254 lines) |
| Ki measurements | 38,727 (94.7473%) | sum over the summary |
| IC50 measurements | 2,147 (5.2527%) | sum over the summary |
| Train rows | 25,003 | `artifacts/train.csv`, 25,004 lines |
| Test rows | 6,250 | `artifacts/test.csv`, 6,251 lines |
| `family_measurements` in the shipped table | 31,253 | `artifacts/models/isoforms.json` |

The 40,874 are measurements and the 31,253 are pairs: duplicates are collapsed
by taking the **median** pAffinity per (molecule, isoform),
`fetch_chembl_bioactivity.py:171-172`.

### ChEMBL query and filters

From `data_curation_scripts/fetch_chembl_bioactivity.py`. The target for each
isoform is resolved from its UniProt accession through
`target.json?target_components__accession=<acc>` (`:79-86`), then activities are
paged from `activity.json` with these filters (`:89-100`):

| filter | value | line |
|---|---|---|
| `standard_type__in` | `IC50,Ki` | 95 |
| `standard_relation` | `=` (exact values only, no limit-of-assay censored data) | 96 |
| `standard_units` | `nM` | 97 |
| `pchembl_value__isnull` | `false` | 98 |

The label is ChEMBL's own `pchembl_value`, so no unit conversion is done in this
project. Duplicates per (molecule, isoform) are then reduced by median (`:171`).
`document_chembl_id` is **not** retained by the current `only=` list (`:99`),
which is why E5 needs a re-fetch rather than a re-read.

### Per isoform

| isoform | ChEMBL target | pairs | measurements | Ki | IC50 | median pAffinity |
|---|---|---|---|---|---|---|
| CA I | CHEMBL261 | 7,325 | 10,309 | 9,921 | 388 | 6.330 |
| CA II | CHEMBL205 | 8,353 | 12,121 | 10,945 | 1,176 | 7.305 |
| CA III | CHEMBL2885 | 103 | 119 | 117 | 2 | 5.060 |
| CA IV | CHEMBL3729 | 1,489 | 1,698 | 1,661 | 37 | 6.280 |
| CA VA | CHEMBL4789 | 550 | 681 | 639 | 42 | 6.465 |
| CA VB | CHEMBL3969 | 404 | 500 | 499 | 1 | 7.075 |
| CA VI | CHEMBL3025 | 217 | 359 | 358 | 1 | 5.790 |
| CA VII | CHEMBL2326 | 1,324 | 1,546 | 1,541 | 5 | 7.300 |
| CA IX | CHEMBL3594 | 6,007 | 7,226 | 6,882 | 344 | 7.200 |
| CA XII | CHEMBL3242 | 4,730 | 5,400 | 5,278 | 122 | 7.360 |
| CA XIII | CHEMBL3912 | 131 | 156 | 156 | 0 | 6.040 |
| CA XIV | CHEMBL3510 | 620 | 759 | 730 | 29 | 7.085 |

The Ki and IC50 columns sum to 38,727 and 2,147, and the measurement column to
40,874. CA XIII is the one isoform measured entirely by Ki. The two isoforms
the gate withholds, CA III and CA VI, are also the two with the lowest median
pAffinity (5.06 and 5.79), which E4 should keep in view: a narrow and weak
affinity range is a harder regression target as well as a thinner one.

CA VIII, X and XI are excluded because they lack the zinc-binding histidine
triad and are not catalytic;
`tests/test_rcsb.py::test_acatalytic_isoforms_are_not_offered` asserts they are
not offered.

## 3. Representation and model

| item | value | source |
|---|---|---|
| Fingerprint | Morgan, radius 2, 1024 bits | `data_transformation.py:46`, `potency_model.py:23` |
| Protein descriptors | 4, in fixed order: `Protein_Hydrophobicity`, `Protein_Weight`, `Protein_Isoelectric`, `Protein_Aromaticity` | `data_transformation.py:14-15`, `isoforms.py:142-143` |
| Descriptor definitions | Biopython `ProteinAnalysis`: `gravy()`, `molecular_weight()`, `isoelectric_point()`, `aromaticity()` | `build_isoform_features.py:152-157` |
| Input width | 1,028 | reproduced this session: feature matrix `(6250, 1028)` |
| Label | `pAffinity`, with `pIC50` accepted for the older dataset | `data_transformation.py:21` |
| Split | `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)`, grouped on `clean_smiles` | `data_ingestion.py:52-53` |
| Random forest | `RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)` | `model_trainer.py:66` |
| Network | `LSTM(64, relu, return_sequences=True)`, `Dropout(0.2)`, `LSTM(32, relu)`, `Dropout(0.2)`, `Dense(16, relu)`, `Dense(1, linear)`; adam, mse, 50 epochs, batch 32, `set_random_seed(42)` | `model_trainer.py:29-37, 49, 80` |
| Ensemble | `0.7 * RF + 0.3 * network` | `model_trainer.py:94`, `potency_model.py:22` |
| Scaling | `StandardScaler` fitted on train, applied **only** to the network input; the forest sees raw features | `model_trainer.py:53-55, 67` |

The network is declared with Keras `LSTM` layers but the input is reshaped to
`(n, 1, 1028)`, a sequence of length 1 (`model_trainer.py:74-75`). With one
timestep from a zero state each LSTM layer collapses to
`c = sigmoid(i) * relu(g)`, `h = sigmoid(o) * relu(c)`, which
`potency_model.py:91-106` implements directly. It is therefore a gated
feed-forward network, not a recurrent model, and the paper describes it that
way.

### The four descriptors take one constant value per isoform

Read from `artifacts/models/isoforms.json` this session:

| isoform | accession | hydrophobicity | weight | isoelectric | aromaticity |
|---|---|---|---|---|---|
| CA I | P00915 | -0.5364 | 28869.8371 | 6.5918 | 0.0958 |
| CA II | P00918 | -0.5788 | 29245.6681 | 6.8675 | 0.1038 |
| CA III | P07451 | -0.6031 | 29557.0647 | 6.8616 | 0.1077 |
| CA IV | P22748 | -0.3439 | 35031.9265 | 7.6848 | 0.0801 |
| CA VA | P35218 | -0.3711 | 34749.9918 | 7.1791 | 0.1180 |
| CA VB | Q9Y2D0 | -0.4041 | 36433.2671 | 7.6956 | 0.1073 |
| CA VI | P23280 | -0.4653 | 35366.3542 | 6.5131 | 0.1104 |
| CA VII | P43166 | -0.4871 | 29658.0639 | 6.9199 | 0.1061 |
| CA IX | Q16790 | -0.3566 | 49697.2476 | 4.6372 | 0.0566 |
| CA XII | O43570 | -0.2158 | 39450.4505 | 6.7287 | 0.0932 |
| CA XIII | Q8N1Q1 | -0.4546 | 29442.7519 | 6.4518 | 0.0992 |
| CA XIV | Q9ULX7 | -0.2786 | 37667.1763 | 5.9033 | 0.0920 |

Twelve distinct 4-vectors, one per isoform, constant within an isoform. This is
a fact about the representation, not a result, and it is what E3 tests: a block
that is constant per isoform cannot encode anything varying within an isoform,
so the only open question is whether its numeric geometry helps generalisation
relative to a plain label.

## 4. Reproduced held-out evaluation

`analysis/phase0_reproduce_eval.py`, run this session. It loads the saved test
split and scores it through `src.pipeline.potency_model`, the NumPy inference
path the Vercel function runs, from `artifacts/models/ensemble.npz`. Ledger key
`phase0_deployed_eval`; predictions at
`results/preds/phase0_deployed_test.csv`.

Overall: n = 6,250, R2 = 0.6705, MAE = 0.4866.

| isoform | n_test | R2 | MAE |
|---|---|---|---|
| CA I | 1,497 | 0.6184 | 0.4615 |
| CA II | 1,680 | 0.6448 | 0.5063 |
| CA III | 16 | 0.0591 | 0.3758 |
| CA IV | 298 | 0.6536 | 0.4957 |
| CA VA | 101 | 0.4571 | 0.5000 |
| CA VB | 74 | 0.5365 | 0.5099 |
| CA VI | 35 | 0.1645 | 0.5499 |
| CA VII | 252 | 0.5731 | 0.5466 |
| CA IX | 1,217 | 0.6302 | 0.4804 |
| CA XII | 950 | 0.6216 | 0.4764 |
| CA XIII | 20 | 0.7123 | 0.4376 |
| CA XIV | 110 | 0.6584 | 0.4982 |

This reproduces `artifacts/models/isoform_metrics.json` exactly, to a tolerance
of 5e-4 on every R2 and MAE and exactly on every n_test. The script checks this
automatically and reported no disagreement.

Two checks worth recording: all 6,250 test SMILES parsed (0 dropped), and the
number of molecules shared between train and test is **0**, which confirms the
grouping actually held.

R2 definition used everywhere: `1 - SS_res / SS_tot` on the test set, with
`SS_tot` about the mean of the subset being scored, so a per-isoform row is
relative to that isoform's own variance.

## 5. Reliability gate as deployed

| item | value | source |
|---|---|---|
| `MIN_MEASUREMENTS` | 100 | `build_isoform_features.py:146` |
| `MIN_TEST_R2` | 0.30 | `build_isoform_features.py:147` |
| Rule | scored if `len(pic50) >= 100` **and** `r2 >= 0.30` | `build_isoform_features.py:205-206` |
| Withheld | CA III (R2 0.0591, 103 measured) and CA VI (R2 0.1645, 217 measured) | `isoforms.json`: both have an empty quantile list |
| Scored | the other 10 | `isoforms.json`: 101 quantiles each |

There is **no minimum held-out size** in the rule. CA XIII is scored on an R2 of
0.7123 computed from 20 test molecules, and CA VA from 101, CA VB from 74. The
source code already flags this: `isoforms.py:54-58` says in its docstring that
the R2 bar does not check how many held-out molecules the R2 rests on, and that
CA XIII should not be read as the best-predicted isoform. This is the defect E4
is designed to measure and fix.

## 6. Percentile score

From `src/pipeline/scoring.py` and `build_isoform_features.py:207`:

* the reference distribution is 101 quantile breakpoints, `np.percentile(x, np.arange(101))`, computed per isoform over that isoform's measured pAffinity values;
* a prediction is converted to a percentile by `np.interp` through those breakpoints, clamped to 0 and 100 at the ends (`scoring.py:42-43`);
* the score is `percentile / 10`, clamped to `FLOOR = 0.1` and `CEILING = 9.9` (`scoring.py:27, 44`), so neither 0.0 nor 10.0 is ever shown;
* isoforms that fail the gate have no quantiles and raise rather than return a number (`isoforms.py:79-84`).

A family-level distribution also exists (`family_pic50_quantiles`, 101 points
over all 31,253 pairs) and is used only to describe where an isoform sits
relative to the family, never as a substitute for an isoform with no data
(`isoforms.py:125-132`).

## 7. Docking protocol as implemented

| item | value | source |
|---|---|---|
| Engine | AutoDock Vina 1.2.7 Python API, `Vina(sf_name="ad4", cpu=1, seed=42, verbosity=0)` | `docking_engine.py:74` |
| Force field | AutoDock4Zn, through precomputed autogrid maps built per structure at request time | `zn_maps.py:1-14` |
| Zinc chemistry | tetrahedral TZ pseudo-atoms plus zinc-specific pair potentials | `zn_maps.py:7-8, 51, 193-226` |
| Box | 20.0 A cube, centred on the catalytic zinc | `receptor_prep.py:35, 397-401` |
| Grid spacing | 0.375 A, so 53 points per side | `zn_maps.py:37, 158` |
| Ligand map types | A, C, N, NA, OA, S, SA, HD, F, Cl, Br, I, P | `zn_maps.py:49` |
| Exhaustiveness | 16 (`VINA_EXHAUSTIVENESS`) | `docking_engine.py:38` |
| Poses | 5 (`VINA_N_POSES`) | `docking_engine.py:39` |
| Zinc contact cutoff | 2.5 A, to a ligand sulfonamide nitrogen | `docking_engine.py:42` |
| Residue contact cutoff | 4.0 A | `docking_engine.py:44` |
| Earlier box defect | 5 of 8 committed box centres sat 16 to 24 A from the zinc, outside the box | `receptor_prep.py:12-17` |

**What the test suite does not record.** `tests/test_docking.py` asserts
`rmsd < 2.0` for acetazolamide into 3HS4 (`:74`) and for ethoxzolamide into
3MDZ (`:92`) but does not save the measured values, and there is **no no-zinc
control test at all**. So the audit's 1.75 A, 1.94 A N-Zn, 1.71 A closest pose,
the roughly 1.0 A for 3MDZ, and the README's 5.5 A without the zinc force field
are **not currently traceable to any execution**. E7 must be a dedicated script
that measures and saves them.

The zinc-coordination check does run, parameterised over 3HS4, 1JCZ, 3D0N,
1ZNC and 2CAB (`:95`), asserting that at least one pose coordinates the zinc;
all five passed. `3HS4` resolves to **CA II**, confirmed by
`tests/test_rcsb.py::test_structures_resolve_to_the_right_isoform[3HS4-CA II]`.

## 8. What the live site does and does not have

Checked against `app.py` and `templates/home.html`.

**Present** (so the paper may describe these, after E8 confirms them live):

* a 3D structure viewer: 3Dmol.js 2.0.4, used both for the binding site before screening (`home.html:842-847`) and for the docked pose afterwards (`home.html:968-971`);
* 2D depiction of each candidate molecule, SmilesDrawer onto a canvas (`home.html:594, 765-772`);
* drug-likeness: Lipinski's four rules with measured value, limit and pass or fail per rule, tolerating one violation, plus QED (`src/pipeline/admet_engine.py:1-19`);
* structure context kept in three separately labelled kinds: curated isoform role, ChEMBL-annotated drugs with phases, and UniProt genetic disease annotations (`structure_view.py:8-15`);
* routes: `/`, `/structure`, `/predict`, `/structure/<pdb_id>`, `/dock`, `/site/<pdb_id>` (`app.py`).

**Absent** (no sentence or figure may claim these):

* molecular sketcher: no ketcher, JSME or equivalent; molecules are entered as SMILES text only;
* radar or spider chart, and no charting library at all (no Chart.js, no Plotly);
* analogue or de novo generation of any kind;
* ADMET beyond Lipinski and QED: no absorption, distribution, metabolism, excretion or toxicity model;
* molecular dynamics: `src/analysis/md.py` and `tests/test_md_analysis.py` exist and the helpers are unit-tested without OpenMM, but no simulation has ever been run and no trajectory exists.

**Correction to the master prompt.** Section 4 step 4 lists the 3D viewer among
the features the live site does not have, and section 10 step 3 asks that every
`3Dmol` hit be absent or be a statement that the thing was not done. Both are
wrong: 3Dmol.js is loaded and used on two panels. The QA rule needs amending,
and the server section may describe the viewer once E8 confirms it renders on
the live deployment.

## 9. Disagreements with the v4 audit

None found. Every value in Appendix A of the master prompt that Phase 0 could
check was reproduced exactly: the 12 isoforms, 40,874 measurements, 38,727 Ki
and 2,147 IC50, 31,253 pairs, 25,003 train and 6,250 test rows, all twelve
per-isoform pair counts, all twelve per-isoform R2 and the overall 0.6705 and
MAE 0.4866, the 1,028-feature width, the split definition and seed, the forest
and network hyperparameters, the ensemble weights, the gate thresholds, the 101
quantile breakpoints with the 0.1 to 9.9 clamp, and every docking parameter.

The only numeric refinement: the Ki share is 94.7473%, which the project rounds
to 94.7% in `scoring.py:4` and `potency_model.py:3`. The site and README text
reportedly say "about 96% Ki" and "31,253 measurements"; both are wrong and are
listed for correction in section 11 of the master prompt.

Three things the audit asserts that Phase 0 could **not** confirm, because no
execution produces them:

1. the re-docking RMSDs and the N-Zn distance (section 7 above);
2. the no-zinc control value of 5.5 A;
3. the README ablation, 0.415 without target descriptors versus 0.671 with. E3 re-derives this properly with seeds and intervals.

## 10. Known defects carried forward

1. Internal key names still say pIC50 where the quantity is pAffinity: `pic50_quantiles` and `family_pic50_quantiles` in `isoforms.json`, read at `isoforms.py:39` and `:132`. Cosmetic in the data, but the paper must not inherit the name.
2. No minimum held-out size in the gate (section 5).
3. `document_chembl_id` is not retained by the curation script, so E5 needs a re-fetch (section 2).
4. ~~Seven ligand-preparation tests are skipped for a missing dev-only dependency (meeko)~~. Resolved on 27 October 2026: meeko and gemmi were installed and all seven now pass.
5. The 205 MB `artifacts/best_ml_model.pkl` is deliberately outside the repository (commit `f0db9ad`), so a rebuild from a clean clone needs retraining or the exported `ensemble.npz`.
