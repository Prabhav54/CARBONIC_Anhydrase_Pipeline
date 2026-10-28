# Rebuilds the paper from the curated data. See REPRODUCE.md.
#
# PY points at the interpreter that can import rdkit, tensorflow and vina. On
# Windows that is the WSL virtual environment, not the Windows interpreter.

PY ?= python
LATEX ?= pdflatex
BIBTEX ?= bibtex

FIGURES := fig1_architecture fig2_data fig3_evaluation fig4_gate \
           fig5_selectivity fig6_docking

.PHONY: paper analysis experiments figures tables numbers check clean compile

paper: check compile

## Everything that writes to the ledger, in dependency order.
analysis:
	$(PY) -m analysis.ledger
	$(PY) -m analysis.phase0_reproduce_eval
	$(PY) -m analysis.e1_data_audit

## The 80 model fits. Resumable: an existing prediction file is skipped.
experiments: analysis
	$(PY) -m analysis.run_experiments --per-isoform
	$(PY) -m analysis.e2_splits_novelty
	$(PY) -m analysis.e3_isoform_information
	$(PY) -m analysis.e4_gate_stability
	$(PY) -m analysis.e6_selectivity

## Needs network access. e7 also needs the AutoGrid binary in src/bin/.
external:
	$(PY) -m analysis.e5_refetch_documents
	$(PY) -m analysis.e5_noise_ceiling
	$(PY) -m analysis.e7_docking_check
	$(PY) -m analysis.e8_server_facts

numbers:
	$(PY) -m analysis.make_numbers

tables:
	$(PY) -m analysis.make_tables

figures:
	@for f in $(FIGURES); do $(PY) -m figures.$$f; done

## Fails on a dash, a banned word, an over-long sentence or a repeated opener.
check: numbers tables figures
	$(PY) -m analysis.qa_prose paper/main.tex

compile:
	cd paper && $(LATEX) -interaction=nonstopmode main.tex >/dev/null
	cd paper && $(BIBTEX) main >/dev/null
	cd paper && $(LATEX) -interaction=nonstopmode main.tex >/dev/null
	cd paper && $(LATEX) -interaction=nonstopmode main.tex >/dev/null
	@echo "built paper/main.pdf"

clean:
	rm -f paper/main.aux paper/main.log paper/main.out paper/main.bbl paper/main.blg
