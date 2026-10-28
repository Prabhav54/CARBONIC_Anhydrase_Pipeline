# Phase 21 — ground-truth audit of the deployed codebase

Source: `D:\ML projects\CARBONIC_Anhydrase_Pipeline`, git HEAD `f0db9ad`
("Keep the 205 MB training pickle out of the repository", 14 Oct 2026).
Every number below was read out of a file in that tree or computed from one;
the derivation is named in each row. Nothing is taken from the live site's
own descriptive text.

**Headline: this build is sound.** No fabricated output remains anywhere in
`src/`. A grep for `random.uniform`, `np.random`, `dummy`, `stub`, `mock`,
`fake`, `TODO` and `FIXME` across the whole package returns two hits, both of
them an AutoDock atom-type lookup table in `pose_io.py`. The mocked docking
scorer and the fabricated MD engine that the earlier audits found are gone.
Docking is real AutoDock Vina with the AutoDock4Zn force field, and it has a
re-docking benchmark. MD is a real OpenMM implementation. Seven defects are
listed in section 8; five were text-only and are fixed, two need a decision.

---

## 1. Provenance and curation

`data_curation_scripts/fetch_chembl_bioactivity.py`, against the ChEMBL REST
API, for twelve single-protein targets resolved by UniProt accession.

| Step | Value | Source |
|---|---|---|
| Isoforms queried | 12 catalytically active human CAs | `ISOFORMS` dict, lines 48-56 |
| Query filter | `standard_type__in=IC50,Ki`, `standard_relation='='`, `standard_units=nM`, `pchembl_value__isnull=false` | `fetch_activities()` |
| Affinity window kept | 3.0 <= pAffinity <= 12.5 | `MIN_PAFFINITY, MAX_PAFFINITY` |
| Structure cleaning | largest fragment kept (desalting), canonical SMILES, fragments under 4 heavy atoms dropped | `clean_smiles()` |
| Usable measurements after cleaning | **40,874** | sum of `measurements` over `artifacts/data/bioactivity_summary.json` |
| of which Ki | **38,727 (94.7%)** | sum of `types.Ki` |
| of which IC50 | **2,147 (5.3%)** | sum of `types.IC50` |
| Aggregation | median per (molecule, isoform) | `frame.groupby("clean_smiles")...median()` |
| **Final training table** | **31,253 ligand-isoform pairs** | `wc -l artifacts/data/clean_training_data.csv` = 31,254 incl. header; equals sum of `molecules` over the summary |
| Train / test | **25,003 / 6,250** | `wc -l` on `artifacts/train.csv`, `artifacts/test.csv` |

**The label is `pAffinity`, not pIC50.** It is ChEMBL's pChEMBL value with
IC50 and Ki pooled, and it is 94.7% Ki. `src/components/data_transformation.py`
states this and gives the reason: most CA inhibition in the literature is
reported as Ki from stopped-flow assays, so an IC50-only filter would discard
the majority of the data. The web UI labels it `pAff` and says it pools IC50
and Ki. This is the single most important fact for the paper and section 7
explains why.

**31,253 is pairs, not measurements.** The live site says "trained on 31,253
measurements". It is 31,253 ligand-isoform pairs aggregated from 40,874
measurements. Both numbers belong in the paper; the site text needs fixing.

Per isoform (`artifacts/data/bioactivity_summary.json`):

| Isoform | ChEMBL target | Pairs | Measurements | Ki | IC50 | Median pAffinity |
|---|---|---|---|---|---|---|
| CA I | CHEMBL261 | 7,325 | 10,309 | 9,921 | 388 | 6.33 |
| CA II | CHEMBL205 | 8,353 | 12,121 | 10,945 | 1,176 | 7.31 |
| CA III | CHEMBL2885 | 103 | 119 | 117 | 2 | 5.06 |
| CA IV | CHEMBL3729 | 1,489 | 1,698 | 1,661 | 37 | 6.28 |
| CA VA | CHEMBL4789 | 550 | 681 | 639 | 42 | 6.47 |
| CA VB | CHEMBL3969 | 404 | 500 | 499 | 1 | 7.08 |
| CA VI | CHEMBL3025 | 217 | 359 | 358 | 1 | 5.79 |
| CA VII | CHEMBL2326 | 1,324 | 1,546 | 1,541 | 5 | 7.30 |
| CA IX | CHEMBL3594 | 6,007 | 7,226 | 6,882 | 344 | 7.20 |
| CA XII | CHEMBL3242 | 4,730 | 5,400 | 5,278 | 122 | 7.36 |
| CA XIII | CHEMBL3912 | 131 | 156 | 156 | 0 | 6.04 |
| CA XIV | CHEMBL3510 | 620 | 759 | 730 | 29 | 7.09 |

All twelve isoforms now carry data. The previous build had none for CA VB,
CA VII or CA XII; CA XII alone contributes 4,730 pairs here. The script's own
docstring says the gap was in the curation step, not in the literature.

## 2. Representation

`src/components/data_transformation.py` and `src/pipeline/potency_model.py`,
which must agree bit for bit.

- Ligand: Morgan fingerprint, **radius 2, 1024 bits** (`FP_RADIUS, FP_BITS`).
  Note this is 1024, not the 2048 used in the Model C research build.
- Target: **four** Biopython `ProteinAnalysis` descriptors of the full UniProt
  sequence, in fixed order — `Protein_Hydrophobicity` (GRAVY),
  `Protein_Weight`, `Protein_Isoelectric`, `Protein_Aromaticity`.
- Input width: **1,028** features, fingerprint first then the four
  descriptors. Confirmed from `artifacts/models/ensemble.npz`
  (`n_features = 1028`, `protein_features` in that order).
- The descriptors take one fixed value per isoform, so there are twelve
  distinct target vectors. As in the methods paper, this conditions the model
  on isoform identity rather than on binding-site structure.
- `build_isoform_features.py` asserts the recomputed descriptors match the
  training values to `atol=1e-9` for every isoform present in training. Any
  drift fails the build rather than shipping silently.

## 3. Models and training

`src/components/model_trainer.py`, `src/components/data_ingestion.py`.

| Item | Value |
|---|---|
| Split | `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)`, **grouped by molecule** |
| Random forest | `RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)` |
| Neural net | `LSTM(64, relu, return_sequences=True)` -> `Dropout(0.2)` -> `LSTM(32, relu)` -> `Dropout(0.2)` -> `Dense(16, relu)` -> `Dense(1, linear)` |
| Compile | `adam`, loss `mse`, metric `mae` |
| Fit | `epochs=50`, `batch_size=32` |
| Seeding | `tf.keras.utils.set_random_seed(42)` |
| Ensemble | fixed weights **0.7 RF + 0.3 LSTM** |

The grouped split is the real improvement over both earlier builds: no
molecule appears on both sides, so the scaffold-redundancy inflation the
methods paper measures (67.6% of a random test set sharing a training
scaffold) cannot occur in this form.

**The LSTM has no recurrence.** The input is a length-1 sequence, so each
layer reduces to a gated feedforward block. `potency_model.py` says so
explicitly and its NumPy re-implementation exploits it:
`c = sigmoid(i) * relu(g); h = sigmoid(o) * relu(c)`. A fingerprint has no
sequential axis, so this is correct, but the paper must not describe it as
sequence modelling. Call it a gated feedforward network trained through
Keras LSTM layers, and say why that is what it degenerates to. A reviewer
will otherwise ask, and the honest answer is already in the code.

Inference carries no scikit-learn or TensorFlow. `model_exporter` flattens
the forest to index arrays and the network to weight matrices in
`ensemble.npz` (`rf_roots` 100 trees, `rf_max_depth` 165), and
`potency_model.py` scores both with NumPy, which is what fits the model in a
Vercel function. Worth a sentence in the implementation section: it is the
engineering reason the server can be serverless at all.

## 4. Measured performance

`artifacts/models/isoform_metrics.json`, written by the training run.
Split: grouped by molecule, `test_size=0.2`, seed 42. 1,028 features.

**Overall: R2 0.6705, MAE 0.4866, n_test 6,250.**

| Isoform | n_test | R2 | MAE | Scored? |
|---|---|---|---|---|
| CA I | 1,497 | 0.6184 | 0.4615 | yes |
| CA II | 1,680 | 0.6448 | 0.5063 | yes |
| CA III | 16 | **0.0591** | 0.3758 | **withheld** |
| CA IV | 298 | 0.6536 | 0.4957 | yes |
| CA VA | 101 | 0.4571 | 0.5000 | yes |
| CA VB | 74 | 0.5365 | 0.5099 | yes |
| CA VI | 35 | **0.1645** | 0.5499 | **withheld** |
| CA VII | 252 | 0.5731 | 0.5466 | yes |
| CA IX | 1,217 | 0.6302 | 0.4804 | yes |
| CA XII | 950 | 0.6216 | 0.4764 | yes |
| CA XIII | 20 | 0.7123 | 0.4376 | yes |
| CA XIV | 110 | 0.6584 | 0.4982 | yes |

Ten scored, two withheld. Verified by loading `isoforms.json`: CA III and
CA VI are the only two with `pic50_quantiles: null`.

These R2 values are lower than the methods paper's 0.759 and 0.693, and that
is expected rather than a regression — a molecule-grouped split over twelve
isoforms and 31,253 pairs is a harder test than either of those. The paper
should say so plainly and point at the methods paper for the demonstration.

## 5. The reliability gate

`data_curation_scripts/build_isoform_features.py`. An isoform is scored only
if it clears **both** bars:

- `MIN_MEASUREMENTS = 100` — molecules measured against that isoform
- `MIN_TEST_R2 = 0.30` — held-out R2 from the training metrics

On the current data the count bar binds on nothing: the smallest isoform,
CA III, has 103. Both withheld isoforms fail on accuracy alone. When an
isoform is withheld, `isoforms.py` still serves the structure for docking and
site inspection and returns a `withheld_reason` string; only the number out
of 10 is suppressed. Verified by running the module: CA III returns "The
model scores R2 0.06 on held-out CA III molecules, so it cannot rank them
reliably."

The score itself is a **percentile**, not a probability or a rescaled
affinity: `scoring.py` interpolates the prediction through 101 measured
quantile breakpoints for that isoform, clamped to [0.1, 9.9] so neither end
reads as "no data" or "perfect". 5.0/10 means as potent as the median
measured inhibitor of that isoform. This is checkable and is the cleanest
thing in the build.

**The gate has one gap** (section 8, item 6): it bounds R2 but not the number
of held-out molecules the R2 rests on. CA XIII is scored at R2 0.71 — the
highest in the table — on **20** test molecules. CA VB has 74 and CA VA 101.
Those three figures are far less certain than CA I's and CA II's, and the
paper must not present CA XIII as the best-predicted isoform without saying
what it rests on.

## 6. Docking

`src/pipeline/docking_engine.py`, `receptor_prep.py`, `zn_maps.py`,
`ad4zn/zinc_pseudo.py`, `ligand_prep.py`, `pose_io.py`.

Real, and better specified than either earlier build.

| Item | Value |
|---|---|
| Engine | AutoDock Vina Python bindings, `Vina(sf_name="ad4", cpu=1, seed=42)` |
| Scoring | **AutoDock4Zn** via grid maps built per structure with AutoGrid |
| Why | Vina's own function has no metal-coordination term, so it cannot reproduce sulfonamide-zinc binding |
| Exhaustiveness | **16** (`VINA_EXHAUSTIVENESS`), raised from Vina's default 8 because 8 often returned a single non-coordinating pose |
| Poses | **5** (`VINA_N_POSES`) |
| Box | **20 A cube centred on the catalytic zinc** (`BOX_SIZE = 20.0`) |
| Chain choice | the zinc actually held by three histidines, not the one nearest a stored box centre |
| Protonation | pdb2pqr at runtime; zinc stripped first and re-attached after, typed ZN with zero charge |
| Zinc contact | sulfonamide N within **2.5 A** flagged as the canonical contact |
| Residue contacts | any residue atom within **4.0 A**, nearest eight reported |
| Cost | ~25 s to prepare a receptor and build maps, 30-50 s per docking run; both cached on disk and in memory |

`receptor_prep.py` records what was wrong before: the committed boxes came
from a separate pocket search, and **for five of the eight prepared targets
the box centre sat 16-24 A from the zinc, outside the box entirely**, so no
pose could ever have made the contact the scoring depends on. That is a
concrete, publishable finding about the earlier pipeline and it belongs in
the paper.

**The protocol check exists.** `tests/test_docking.py`:

- Re-docking crystal acetazolamide into **3HS4**: top-ranked pose **1.75 A**
  from the crystal pose with a **1.94 A** N-Zn contact; closest of the four
  poses **1.71 A**. The top-ranked pose coordinates the zinc. The docstring
  records that the previous pipeline reached 1.6 A but ranked the near-native
  pose second, behind one 4.2 A away.
- Re-docking ethoxzolamide into **3MDZ** (CA VII): recovered to about **1.0 A**.
- A sulfonamide coordinates the zinc in all of 3HS4, 1JCZ, 3D0N, 1ZNC, 2CAB.
  The test names 1JCZ, 3D0N and 1ZNC as cases that previously failed outright,
  the first two because the box did not contain the zinc, all three because
  insertion codes broke the zinc pseudo-atom step.
- The histidine triad is asserted to be exactly HIS94, HIS96, HIS119, and the
  top pose is asserted to contact THR199.
- Caffeine, with no sulfonamide, correctly returns no zinc distance.

This closes open item 4 of the plan: the redocking benchmark I flagged as
missing has been done. It is Figure 4 and it is the strongest single piece of
validation in the project.

## 7. Molecular dynamics

`src/analysis/md.py` is a **real OpenMM implementation**. pdbfixer
protonation at pH 7.4, openff-toolkit ligand, `SystemGenerator` with
amber14-all plus amber14/tip3p and gaff-2.11, TIP3P solvation with 1.0 nm
padding and 0.15 M ionic strength, `LangevinMiddleIntegrator` at 300 K,
4 fs timestep with 3 amu hydrogen masses, 2,500 equilibration steps, then a
`MonteCarloBarostat` for production, DCD and state reporters, and mdtraj
analysis of ligand RMSD, backbone RMSD, shortest sulfonamide N-Zn distance
and per-frame ligand-protein hydrogen bonds by `wernet_nilsson`.

The code is careful in ways worth citing: ligand drift is computed on
backbone-superposed coordinates rather than through `md.rmsd()`, because the
latter would re-superpose on the ligand and report its internal conformational
change instead. Hydrogen bonds are counted on a protein-plus-ligand slice to
keep ~12,000 waters out of the search. The module docstring states that zinc
is modelled as a non-bonded Amber Zn(2+) ion, that sulfonamide-zinc binding
has real covalent character, and that the force field therefore
systematically under-binds that contact — so a lengthening N-Zn distance is a
limitation of the model, not evidence the pose is wrong.

**But it has never been run.** `notebook/05_MD_stability.ipynb` has 6 code
cells and **6 of them have no outputs**. The only artifact is
`artifacts/md/3HS4_acetazolamide_pose.sdf`, an input pose. There is no
trajectory, no log, no summary anywhere in the tree.

So: no MD result exists, and none may appear in the paper. The correct
statement, which is now true and was not true of the earlier builds, is that
the analysis is implemented and not yet run. That is decision 2 in section 9.
By contrast, `notebook/04_docking_validation.ipynb` is fully executed — 8 of
8 code cells carry outputs.

## 8. Defects found

**Fixed (text only, no behaviour change; all five files recompile and the
isoform/scoring modules were re-run to confirm 10 scored / 2 withheld):**

1. `src/pipeline/isoforms.py`, `is_scored` docstring — was wrong on every
   example it gave. It claimed CA VB, CA VII and CA XII have no data at all,
   CA VI has 8 molecules, CA XIV one, and CA XIII 117 molecules at R2 about
   0.0. Actual: 404, 1,324 and 4,730 pairs; CA VI 217; CA XIV 620; CA XIII
   131 pairs and R2 0.71, and it is scored. Rewritten against the shipped
   data. **This mattered beyond hygiene** — it is the file that explains the
   gate, so a methods section written from it would have stated six false
   facts.
2. `data_curation_scripts/build_isoform_features.py`, the `MIN_TEST_R2`
   comment — justified the R2 bar with the CA XIII example, which now passes
   the bar. Replaced with CA III and CA VI, which are what the bar actually
   catches.
3. `src/pipeline/scoring.py` — gave the measured median for CA IV as 7.6 and
   CA VA as 5.5. Actual: 6.28 and 6.47, which no longer illustrate the point.
   Replaced with CA XII 7.36 against CA I 6.33.
4. pIC50 naming for a 94.7%-Ki quantity, in `scoring.py` (module docstring,
   the `pic50` parameter, the `describe_scale` output string),
   `potency_model.py` (module docstring) and `isoforms.py` (error message and
   `family_quantiles` docstring). All now say affinity or pAffinity. The
   `score_out_of_ten` caller in `predict_pipeline.py` passes positionally, so
   the parameter rename is safe.
5. `src/components/data_transformation.py`, `build_features` docstring — one
   remaining "pIC50". Fixed.

**Left alone, needing your decision:**

6. **No `MIN_TEST_N` bar on the reliability gate.** CA XIII is scored at
   R2 0.71 on 20 held-out molecules. Adding the bar would withhold CA XIII
   and possibly CA VB (74). That changes what the deployed server reports and
   what the paper's headline table says, so it is a product decision, not a
   bug fix. Recorded as a known gap in both files rather than changed
   silently.
7. **Internal keys still say pIC50 where the data is pAffinity:**
   `isoforms.json` keys `pic50_quantiles` and `family_pic50_quantiles`;
   `predict_pipeline.py` dict keys `Predicted_pIC50` and `IC50_nM`, which
   `templates/home.html` reads. Renaming these touches the shipped JSON
   schema and the template together, and I cannot test the Vercel deployment
   from here, so I have not. **No user-facing text is wrong** — the UI labels
   the column `pAff` and says it pools IC50 and Ki as ChEMBL does, and
   `data_transformation.py` explains the choice. This is internal naming
   only, and the paper is unaffected as long as it uses pAffinity throughout.

## 9. Decisions needed before drafting

1. **MIN_TEST_N.** Add the bar, or keep CA XIII scored and caveat it in the
   paper? Either is defensible; the paper reads better with the bar, since
   the gate is the contribution and a gate that admits an R2 from 20
   molecules has a visible hole in it.
2. **MD.** Three options: (a) run `05_MD_stability.ipynb` on the
   acetazolamide-3HS4 pose already prepared and report one real trajectory,
   which would make a strong Figure 6 and is the only dynamics evidence in
   any version of this project; (b) describe it as implemented and not run,
   in future work; (c) leave it out. (a) is a few hours of compute and is
   worth it. (c) wastes real work.
3. **Isoform naming for 31,253.** The site says "measurements" where it means
   pairs. Fix the site text, or leave it and state both numbers correctly in
   the paper? Recommend fixing it, since a reviewer who visits the server
   will compare.
4. **Timing numbers.** The paper's performance section needs measured
   wall-clock for a prediction and a docking run. The code records ~25 s for
   receptor preparation plus maps and 30-50 s per dock, from comments and
   test assertions. Confirm by timing the live server, or cite the figures in
   the code?

## 10. What changes in the plan

Three things in `webserver_paper_plan.md` are now out of date and the plan
has been revised:

- **MD is no longer forbidden.** The blanket prohibition applied to version 1,
  where `md_engine.py` returned random numbers. Here the implementation is
  real; only the results are missing.
- **The redocking protocol check is done**, not an open item. Plan open item 4
  is closed.
- **The methods paper and this one differ on the endpoint**, and that must be
  stated in both. The methods paper's argument is that pooling IC50, Ki and Kd
  costs about 0.036 in R2. This build deliberately pools IC50 and Ki, because
  94.7% of CA affinity data is Ki and an IC50-only filter would discard it —
  which is also why the methods paper's corrected dataset is 3,572 pairs and
  this one is 31,253. The two are not in conflict, but a reviewer reading both
  will notice, and one sentence in each paper settles it. Left unstated it
  looks like the authors changed their minds without saying so.
