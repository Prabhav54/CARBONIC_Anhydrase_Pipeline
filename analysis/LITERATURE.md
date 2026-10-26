# Literature refresh, 26 October 2026

Reading status is recorded per item and is binding: nothing moves to `refs.bib`
or into the prose until its status is "read in full" and its DOI has been
checked against the publisher page. Searches were run on the real current date
(26 October 2026), not on a remembered cutoff.

**Status of this file.** Four web searches were run this session. Nothing has
been opened in full yet. Every item below is therefore at best
"abstract or summary seen", and the full reading pass happens before the
manuscript cites anything. This is stated plainly so that no later step mistakes
a search snippet for a read paper.

## Confirmed this session

| item | what was confirmed | status |
|---|---|---|
| Ghamsary, Rayka, Naghavi, *Sci. Rep.* 2026, doi 10.1038/s41598-026-39771-2, PubMed 41673458, PMC12972061 | DOI and identifiers resolve. CA II, IX and XII; per-isoform SVM classifiers on ECFP; conformal prediction for uncertainty; counterfactual explanations via `exmol`. Software is named **CAInsight**, a Streamlit GUI (`streamlit run gui.py`) at github.com/miladrayka/hca_ml, MIT licence, installed via Mamba. The GUI also offers generative design. | abstract and repository summary seen |
| Elsayad and Elsayad, *Pharmaceuticals* 2026, 19:778, doi 10.3390/ph19050778, PMC13210430 | DOI resolves; title is "Interpretable QSAR, External PubChem Validation, and Coordination-Aware Docking Enable Tiered Prioritization of Carbonic Anhydrase I Inhibitors". Uses SwissDock/Vina plus SwissADME. | title and abstract seen |
| Elsayad and Elsayad, *Pharmaceuticals* 2026, 19:1322, doi 10.3390/ph19081322 | DOI resolves; title is "Explainable Multi-Isoform QSAR, PubChem Concordance, and Applicability-Domain-Guided Prioritization of Selective Human Carbonic Anhydrase I, II, IX, and XII Inhibitors". Random forest, gradient boosting, GLM and neural network regressors for pKi; the linear GLM was worst. | title and abstract seen |
| Piazza et al., *Pharmaceuticals* 2025, 18:1007, doi 10.3390/ph18071007, PMC12300992 | DOI resolves. hCA I, II, IX, XII; 12 compounds assayed, some low-nanomolar, one hCA II selective. PDF is in `paper_context/pharmaceuticals-18-01007-v2.pdf`. | PDF held locally, not yet read |
| Review: "Carbonic anhydrase under the computational lens: a review of advances, challenges, and future directions", *J. Mol. Model.* 2026, doi 10.1007/s00894-026-06760-1 | DOI resolves. | title only, paywalled |

## Corrections to the master prompt's literature table

1. **First author.** The master prompt cites the *Sci. Rep.* paper as "Naghavi et al." The author order is Ghamsary, Rayka, Naghavi, so it is **Ghamsary et al.** Fix before citing.
2. **Volume and pages.** The master prompt gives "Sci Rep 16:8419 (2026)". Not confirmed this session; the DOI and PubMed ID are confirmed. Volume and article number must be read off the publisher page before citing.
3. **Software name.** The master prompt describes the code only as "github.com/miladrayka/hca_ml (local Streamlit app)". It is named CAInsight in the paper, and it includes generative design as well as screening. Worth naming explicitly, because it is the closest thing to a CA prediction application and the paper should say precisely how this work differs: CAInsight is three isoforms, classification, local install; CA-Predictor is twelve isoforms, regression with a per-isoform reliability verdict, hosted, with docking.

## New, not in the master prompt's table

| item | why it matters | status |
|---|---|---|
| MM/GBSA versus AutoDock4Zn for CA inhibitors, PMC10050039 (2023) | Reports a moderate correlation for binding affinity (R2 about 0.64) and, more importantly, that docked poses deviate substantially from crystal structures. Directly relevant to E7 and to the rule that AD4Zn scores are not binding free energies. Likely worth citing in Methods and Limitations. | abstract and snippet seen |
| "Computational Approaches and Structure-Based Drug Design of CAIs", Springer book chapter 2026, doi 10.1007/978-3-032-23172-7_4 | 2026 overview covering AI-driven predictive modelling for CA. Check whether it already states the gap this paper claims. | title only |
| Fingerprint-based scoring function for CA II binding modes, doi 10.3390/ijms19071851, PMC6073570 | Reports outperforming the AutoDock4 scoring function at picking native-like CA II poses. Relevant prior art on CA-specific pose scoring. | title and abstract seen |

## No hosted CA server found

A dedicated search for a carbonic anhydrase web server returned none. What it
returned instead were general-purpose services applied to CA (SwissDock with
Vina, SwissADME) and desktop or commercial packages (Glide, GOLD, Discovery
Studio), plus CAInsight, which is a local Streamlit install. This supports a
narrow, checkable statement, that these capabilities have not been combined and
deployed together for the catalytic CA family, and it does **not** support a
primacy claim. The paper will not say "first".

## Still to read in full before any citation

Held locally in `paper_context/`, not yet opened: `swisstarget.pdf` (layout
reference, and the 2014 versus 2019 authorship correction, Gfeller 2014 and
Daina 2019), `pharmaceuticals-18-01007-v2.pdf` (Piazza 2025),
`149-154_MN035-2.pdf` (Olapade 2025), `fchem-13-1627793.pdf`, `sb4c00624.pdf`
(GRACE, enzyme design, expected not relevant to inhibitors),
`CA_manuscript_final.pdf` (the authors' earlier manuscript),
`Capstone Report - Carbonic Anhydrase.pdf`.

Title-only per the master prompt, to read before any use: "Defining the Data
set Defines the QSAR Claim" (PMC13014448); "Systematic Multi-Target QSAR
Benchmarking" (PubMed 42300227); "Balancing Data Quantity and Quality"
(*JCIM* 2026); "The effect of noise on the predictive limit of QSAR models"
(*J. Cheminf.* 2021); Landrum and Riniker (*JCIM* 2024), which E5 depends on;
the target-mirroring preprint (bioRxiv 10.64898/2026.06.29.735309); Rasti 2016;
Hillebrecht, Supuran and Klebe 2006; Tinivella 2021 (PMC7937250); Poli/Galati
*ACS Omega* 2021 (doi 10.1021/acsomega.0c06153, PMC7876851, page numbers
conflict across sources and must be verified); PMF-CPI (PMC10576287);
Santos-Martins 2014 (AD4Zn); Eberhardt 2021 (Vina 1.2).

Software and database papers still to add: ChEMBL, RDKit, scikit-learn,
AutoDock Vina, AutoDock4Zn, pdb2pqr, Biopython, TensorFlow or Keras.
