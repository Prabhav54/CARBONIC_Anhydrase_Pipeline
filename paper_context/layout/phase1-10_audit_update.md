# Audit update — Phases 1–10

I re-cloned the repo fresh from GitHub to confirm nothing has changed since
the first audit (it hasn't — none of the fixes from last session have been
pushed yet). Everything below is checked against that fresh clone plus the
corrected pipeline delivered previously. Two result sets appear throughout;
they are kept separate on purpose.

- **BASELINE** = what the unmodified repo on GitHub actually produces right now.
- **UPDATED** = the corrected pipeline (IC50-only, 8 protein descriptors,
  rewritten notebook) from last session. Not yet merged into your repo.

## Phase 1–4: repo map, dataset audit, bioactivity processing, feature representation

No changes from the first audit — those findings stand:
- Two incompatible pipelines sharing artifact filenames (`src/` ligand-only
  LSTM vs. `notebook/` ligand+protein DNN).
- `clean_training_data.csv` as currently on GitHub mixes IC50/Ki/Kd under one
  pIC50 column and drops 4 of 8 protein descriptors for an undocumented reason.
- Full detail is in the first audit report — not repeating it here.

**Resolving the outline's numbers against the repo (Phase 2 ask):** the
outline's isoform counts and 3,572-row total are from the *corrected*
(IC50-only) dataset, not from what's currently in your GitHub repo (which has
8,825 rows under the old mixed-assay cleaning). That's not an inconsistency
in the outline — it's describing the fixed version. Flagging it so it's
explicit rather than assumed.

## Phase 5: data leakage, quantified

| Check | Result |
|---|---|
| Exact (molecule, isoform) duplicates across train/test | **0** — the within-isoform dedup step works correctly |
| Same ligand tested against a *different* isoform, split across train/test | 1 of 715 test rows (0.1%) — negligible |
| Test-set molecules sharing a Murcko scaffold already in training set (random 80/20 split) | **483 of 715 (67.6%)** |

The first two are non-issues. The third is real and substantial: two-thirds
of the test set isn't chemically novel relative to training, which is
exactly why the scaffold-split result below is lower than the random-split
result — the random split is measuring something closer to interpolation
within known scaffolds than extrapolation to new ones. Report both numbers,
not just the flattering one.

## Phase 6: baseline reproduction

| | R² | MAE |
|---|---|---|
| Your reported RF (mixed-assay, 4 descriptors) | 0.7823 | 0.4628 |
| **BASELINE** — reproduced on the repo's actual `clean_training_data.csv` as it exists on GitHub today | 0.7809–0.7815 | 0.4655–0.4670 |

This reproduces closely (small differences are RDKit/sklearn version drift,
not a real discrepancy). The RF baseline is real. I still can't independently
verify the DNN (0.7330) or ensemble (0.7948) figures — `02_model_trainer.ipynb`
as it exists on GitHub has the reproducibility problems described in the
first audit (undefined variables, a variable-shadowing bug), so there's no
clean code path to re-run for those two specific numbers.

## Phase 7: Model A / B / C (UPDATED, IC50-only, 8 protein descriptors)

Same as reported last session — repeating here for continuity:

| Model | R² | MAE | RMSE | Pearson r | Spearman ρ |
|---|---|---|---|---|---|
| A: ligand only | 0.739 | 0.522 | 0.758 | 0.861 | 0.865 |
| B: protein only | 0.199 | 1.091 | 1.328 | 0.448 | 0.452 |
| C: ligand + protein | **0.759** | **0.507** | **0.728** | **0.873** | **0.878** |

**Answer to the Phase 7 question, stated plainly:** yes, target-level protein
information adds *measurable* predictive value (+0.020 R², a ~2.7% relative
gain) — but it is a small effect, not a large one. The paper should say
exactly that, not round it up to "significantly improves."

## Phase 8: feature-group ablation (new this round)

Added a molecular-descriptor block (10 RDKit physicochemical descriptors:
MW, LogP, TPSA, HBD, HBA, rotatable bonds, aromatic rings, ring count, heavy
atom count, fraction Csp3) to test all scientifically sensible combinations:

| Feature set | R² | MAE | RMSE | Pearson r | Spearman ρ |
|---|---|---|---|---|---|
| A: Morgan FP only | 0.739 | 0.522 | 0.758 | 0.861 | 0.865 |
| Molecular descriptors only | 0.563 | 0.735 | 0.981 | 0.753 | 0.755 |
| Morgan + molecular descriptors | 0.745 | 0.517 | 0.749 | 0.866 | 0.870 |
| B: protein only | 0.199 | 1.091 | 1.328 | 0.448 | 0.452 |
| C: Morgan + protein | **0.759** | **0.507** | **0.728** | **0.873** | **0.878** |
| F: Morgan + molecular descriptors + protein | 0.758 | 0.506 | 0.730 | 0.873 | 0.878 |

Two findings worth having in the paper:
1. **10 simple physicochemical descriptors alone (R²=0.563) clearly outperform 8 isoform-level protein descriptors alone (R²=0.199).** Global molecular properties carry more standalone signal than the protein block does — worth stating directly, since it puts the protein block's contribution in perspective.
2. **Adding molecular descriptors on top of Morgan+protein (Model F) does not improve on Model C** (0.758 vs 0.759 — within noise). The fingerprint already encodes most of what the descriptors capture, so Model C is the right one to use going forward rather than the full six-feature-group combination — simpler and equally good.

## Phase 9: generalization (random vs. scaffold split)

| | R² | MAE | RMSE | Pearson r | Spearman ρ |
|---|---|---|---|---|---|
| Random split | 0.759 | 0.507 | 0.728 | 0.873 | 0.878 |
| Scaffold split | 0.693 | 0.579 | 0.771 | 0.833 | 0.833 |

R² drops by 0.066 (≈8.7% relative). Given the 67.6% scaffold-overlap figure
from Phase 5, this is the expected, honest generalization gap, not a sign
the model is broken — but it should be reported as the more realistic
estimate of how the model performs on genuinely new chemistry, with the
random-split number reported alongside it, not in its place.

## Phase 10: interpretability

RF impurity importance (Model C): fingerprint bits carry ~83% of total
importance, the 8 protein descriptors ~17%.

Permutation importance, individual protein descriptors (R² drop when each is
shuffled, holding everything else fixed):

| Descriptor | R² drop |
|---|---|
| Protein_Isoelectric | 0.129 |
| Protein_Helix_Frac | 0.080 |
| Protein_Instability | 0.015 |
| Protein_Turn_Frac | 0.014 |
| Protein_Weight | 0.002 |
| Protein_Sheet_Frac | 0.002 |
| Protein_Aromaticity | 0.001 |
| Protein_Hydrophobicity | 0.001 |

Isoelectric point and helix fraction carry essentially all of the protein
block's usable signal; the other six are close to dead weight for this
model. That's a legitimate, citable finding — "only 2 of 8 protein
descriptors materially contribute" is more precise and more defensible than
"protein descriptors help."

One honest caveat on methodology: I also tried permuting the fingerprint
block and the protein block *as whole groups* rather than one column at a
time, and the protein-block group-permutation result is not usable —
shuffling all 8 protein columns together drops R² to 0.16, *worse* than
Model B alone (0.199, no fingerprint at all). That's a known artifact of
permutation importance under correlated/interacting features, not evidence
that protein information is actively harmful — permuting breaks the
correlation between the correct isoform and the correct ligand, which feeds
the model actively wrong pairings rather than merely "no protein info."
Recommend reporting the individual-descriptor permutation table above, not
this group-level number, in the paper.

## Status against the requested phases

Done, with real numbers, in this update or the previous one: Phases 1–10.

Not yet started: **Phases 11–20** (virtual screening rerun against the
corrected Model C, novelty/similarity analysis, drug-likeness filtering,
docking table with the boron-substitution caveat resolved, MD
decision, final candidate table, figures, reproducibility scaffolding,
deployment sync). These are a distinct, large unit of work — rerunning
virtual screening against the corrected model in particular needs to happen
before anything downstream of it (novelty, docking, final ranking) can be
trusted, since right now the existing Top-10 candidates trace back to the
old mixed-assay, 4-descriptor model.

Given the size of what's left, I'd rather confirm scope with you before
plowing ahead: do you want me to go straight into Phase 11–12 (rerun virtual
screening + candidate generation against the corrected model) next, or is
there anything in Phases 1–10 above you want changed first?
