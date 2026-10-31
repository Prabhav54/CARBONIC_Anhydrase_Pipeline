# Rebuilding the paper from scratch

Everything in the manuscript is generated. No number, table or figure is typed
by hand, so the whole paper can be rebuilt from the curated data and the code
in this repository.

## What you need

Analysis and docking run under Linux. On Windows, use WSL: the Windows
interpreter cannot import rdkit, tensorflow or vina. The environment used for
the published numbers is recorded in `results/environment.json`.

```
python 3.12   numpy 2.2.6    pandas 3.0.6   scipy 1.18.1
scikit-learn 1.8.0   rdkit 2025.03.6   tensorflow 2.20.0
vina 1.2.7    matplotlib 3.11.2   meeko 0.8.0 (with gemmi)   pymupdf
```

LaTeX: any TeX distribution with `pdflatex` and `bibtex`. MiKTeX with
on-the-fly package installation works.

## One command

From the project root:

```sh
make paper
```

If `make` is not available, run the steps in order:

```sh
# 0. the environment and the deployed model's held-out evaluation
python -m analysis.ledger
python -m analysis.phase0_reproduce_eval

# 1. data audit
python -m analysis.e1_data_audit

# 2. fit every (configuration, split, seed) the experiments need.
#    About 80 fits at roughly 80 s each. Resumable: a run whose prediction
#    file already exists is skipped, so an interruption costs one fit.
python -m analysis.run_experiments --per-isoform

# 3. the experiments that read those predictions
python -m analysis.e2_splits_novelty
python -m analysis.e3_isoform_information
python -m analysis.e4_gate_stability
python -m analysis.e6_selectivity

# 4. the noise ceiling. The re-fetch needs network access and caches
#    per isoform under results/e5_cache/, so a failed run resumes.
python -m analysis.e5_refetch_documents
python -m analysis.e5_noise_ceiling

# 5. docking. Needs the AutoGrid binary in src/bin/ and network access
#    for the structures. About 10 minutes.
python -m analysis.e7_docking_check

# 6. the live server. Hits the public deployment, so it needs network
#    access and it costs the deployment some compute.
python -m analysis.e8_server_facts

# 7. macros, tables and figures, all from results/ledger.json
python -m analysis.make_numbers
python -m analysis.make_tables
python -m figures.fig1_data
python -m figures.fig2_evaluation
python -m figures.fig3_gate

# 7b. figure 4 needs the docked pose rendered first, which needs PyMOL and
#     Vina, so both of these run under Linux. e7_export_pose re-runs the 3HS4
#     re-docking and refuses to write a pose that does not reproduce the
#     ledger; render_3hs4 ray-traces panel (a) and writes its label anchors.
python -m analysis.e7_export_pose
python -m figures.render_3hs4
python -m figures.fig4_docking

# 8. quality checks and compile
python -m analysis.qa_prose paper/main.tex
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## How the pieces fit

`results/ledger.json` is the single source of truth. Each experiment writes one
entry recording the script that produced it, the git commit, the seed, the
timestamp and the SHA-256 of every input file it read.

`analysis/make_numbers.py` turns that ledger into `paper/numbers.tex`, a set of
LaTeX macros. `paper/main.tex` uses only those macros for numbers. A macro
whose ledger path is missing is emitted as `??NAME??`, which is visible in the
compiled PDF, so a number with no result behind it cannot pass unnoticed.

`analysis/make_tables.py` writes the five tables into `paper/tables/` as bare
`tabular` blocks. The scripts in `figures/` write both a vector PDF and a 300
dpi PNG into `paper/figures/`.

`analysis/PROTOCOL.md` was committed before any experiment ran and fixes what
each one measures and which rule decides what gets claimed.
`analysis/DEVIATIONS.md` records every departure from it.

## Checks that gate a release

```sh
python -m pytest                        # the project's own suite
python -m analysis.qa_prose paper/main.tex
```

`qa_prose` fails the build on an em or en dash (including a LaTeX `--`, which
sets one), on any banned word, on a sentence over 45 words, and on more than
two consecutive sentences opening with the same word. It also reports, for a
human to judge, any literal digit in the prose and any sentence touching a
claim the paper must not make.

The compile must finish with no undefined reference, no overfull box larger
than 1 pt, and no `??` in the output.

## What is not regenerated

The trained scikit-learn and Keras artefacts are not in the repository: the
pickle is 205 MB, above GitHub's limit, and nothing at runtime reads it. The
server scores from `artifacts/models/ensemble.npz`, which is committed, and the
test suite checks that the NumPy inference path matches scikit-learn and
TensorFlow exactly. To rebuild the pickle, run the training pipeline.
