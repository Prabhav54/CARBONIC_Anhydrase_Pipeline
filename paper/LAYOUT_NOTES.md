# Layout notes

## Current layout (what `main.tex` actually sets)

As of 29 October 2026 the manuscript follows
`paper_context/CA_manuscript_final.pdf`, the authors' own earlier paper, not
the NAR Web Server style recorded below. The change came with a rewrite that
cut the paper from 17 pages to 9 and stopped framing it as a web-server paper.

What that means in the preamble:

- US Letter, two columns, 10 pt Times (`mathptmx`), 0.62 cm column separation.
- Full-width title block, then the abstract as the first element of the
  two-column flow, followed by a keywords line.
- Section headings bold **serif** uppercase, subsections bold serif sentence
  case. The NAR style below sets these in sans; that is the main visible
  difference.
- A running head: "Computational Drug Discovery" left, "Research Article"
  right, page number centred at the foot.
- Floats are placed in the source next to the text that needs them, rather
  than collected at the end, so a reader meets each figure where it is
  discussed.
- Four figures and four tables, numbered so that the script name, the output
  PDF and the float in the manuscript all agree: `fig1_data`, `fig2_evaluation`,
  `fig3_gate`, `fig4_docking`. Figure 4's first panel is a ray-traced render
  rather than a plot, built by `figures/render_3hs4.py` under WSL; it writes
  `fig4a_anchors.json` alongside the image so the label positions are projected
  from PyMOL's camera instead of being placed by eye.
- Selectivity is carried by prose alone. The figure and table it once had were
  cut: the result is one paragraph, and neither float earned its space.

House style the prose must keep (enforced by `analysis/qa_prose.py`): no en or
em dashes anywhere, including LaTeX `--` and `---`; sentences under 45 words;
no more than two consecutive sentences opening with the same word; and no
number in the prose that is not a macro from `numbers.tex`, apart from years,
PDB IDs and protocol constants fixed in advance.

## Reference measurements: Nucleic Acids Research Web Server style

Kept because the measurements are real and may be wanted if the paper is ever
retargeted at that journal. **These no longer describe `main.tex`.**

Reference: `paper_context/swisstarget.pdf` (Gfeller, Grosdidier, Wirth, Daina,
Michielin, Zoete, *Nucleic Acids Research* 2014, 42, W32 to W38, Web Server
issue, doi 10.1093/nar/gku293).

Everything below was read off the file on 27 October 2026, either by rendering
pages at 110 dpi and looking at them, or by extracting font and geometry data
with PyMuPDF. Nothing is recalled. Only layout conventions are taken; no text,
figure or table from that paper is reused.

Note on authorship, which the paper plan asks to correct: the first author of
the 2014 SwissTargetPrediction paper is **Gfeller**, not Daina. Daina is the
fourth author here and the first author of the 2019 update.

## Page and columns

| property | measured | note |
|---|---|---|
| Page size | 612.3 x 790.9 pt (216.0 x 279.0 mm) | **US Letter**, not A4 |
| Text block | x from about 42 to 596 pt, y from 33 to 736 pt | |
| Top margin | about 33 pt to the running head | |
| Bottom margin | about 55 pt | |
| Columns | 2 | left column starts about x=42, right about x=300 to 320 |
| Column width | about 258 pt | |
| Gutter | about 20 pt | |
| Body alignment | justified, hyphenated | |

The authors' earlier `main.tex` uses `a4paper` with 1.8 cm side margins and a
0.62 cm column separation. The side margins are close; the paper size is not.

## Type

| element | font | size | observed |
|---|---|---|---|
| Body | TimesNewRomanMTStd | 10.0 pt | 15,145 characters over the first four pages, the dominant face |
| Captions, references, footnotes | TimesNewRomanMTStd | 8.0 pt | |
| Title | Helvetica-Bold | 19.9 pt | sentence case, left aligned, wraps to two lines |
| Author line | Helvetica-Bold | 12.0 pt | superscript numerals and asterisks for affiliations |
| Affiliations | ArialMT / Helvetica | 8.0 to 10.0 pt | numbered, left aligned, one per line |
| Section headings | Helvetica-Bold | 10.0 pt | **uppercase, unnumbered, justified across the column** |
| Abstract body | Helvetica-Bold | 10.0 pt | the whole abstract is bold sans-serif |
| Running head | TimesNewRomanMTStd-Italic | 8.0 to 10.0 pt | with a bold roman page number |

The single biggest difference from the authors' earlier preamble: NAR sets
headings, the title, the author line and the entire abstract in **Helvetica**
(sans-serif), while the earlier `main.tex` sets all of them in bold Times via
`\titleformat{\section}{\normalfont\bfseries}`. Matching the reference means
adding `\sffamily` to those elements.

## Title block and front matter

Order on page 1, all left aligned and spanning the full width before the
columns begin:

1. Running head, full width: journal, year, volume, issue on the left and the
   publication date on the right, in italic Times, with the page range
   ("W32 to W38") in bold at the left. A `doi:` line in italic follows.
2. Title, Helvetica-Bold, about 20 pt.
3. Authors, Helvetica-Bold, about 12 pt, with superscript affiliation markers.
4. Affiliations, smaller sans, one numbered line each.
5. "Received ...; Revised ...; Accepted ..." in small sans.
6. Then two columns begin. The abstract is the first thing in the left column,
   under an uppercase "ABSTRACT" heading, set in bold sans.

There is **no shaded abstract box**. The earlier `main.tex` draws grey rules
and a `Computational Drug Discovery / Research Article` banner; NAR has neither.
Those should go.

Page 1 footer: a short rule, then the correspondence block (telephone, fax,
email) in 8 pt Times, then the copyright and licence paragraph in the same size.

## Headings

Unnumbered throughout. Uppercase. Examples seen: `ABSTRACT`, `INTRODUCTION`,
`THE SWISSTARGETPREDICTION METHOD AND DATASET`, `THE SWISSTARGETPREDICTION WEB
INTERFACE`. A heading that runs past one line is justified, so the word spacing
stretches to fill the column.

This matters for the section order in the manuscript: NAR Web Server papers do
not number sections, so the plan's "Materials and Methods, Web Server, Results
and Discussion" structure is carried as unnumbered uppercase headings.

## References and citations

Numeric, in parentheses, in order of first appearance: `(1,5)`, `(9-11)`,
`(24-29)`. Ranges use an en dash in the rendered output. Multiple citations are
comma separated with no space. Citations are hyperlinked and coloured.

This is `natbib` with `[numbers,sort&compress]` and `\setcitestyle{round}`,
which the earlier `main.tex` already has. That part needs no change.

Note for the house style of this manuscript: the no-dash rule applies to the
prose that is written here. Reference page ranges produced by BibTeX are the
journal's own formatting and are left alone; `analysis/qa_prose.py` checks prose
lines and skips the bibliography environment for that reason.

## Figures and tables

- Figures are referred to as `Figure 1`, tables as `Table 1`, both hyperlinked.
- Captions in 8 pt Times, below figures and above tables.
- Tables use horizontal rules only. No vertical rules anywhere.
- Single-column floats are the default; full width is used only where a figure
  needs it.

The earlier `main.tex` already loads `booktabs` and sets
`\captionsetup{font=small,labelfont=bf,labelsep=period}`, which matches the
label style ("Figure 1." in bold followed by the caption).

## What to change in the earlier preamble

Keep: `mathptmx` for the Times body, `geometry` with similar side margins,
`natbib` numeric with `sort&compress` and round brackets, `booktabs`,
`captionsetup` with bold period-separated labels, `microtype`, the
`twocolumnfalse` title block mechanism, `hyperref` with coloured links.

Change:
1. `a4paper` to `letterpaper`, to match 216 x 279 mm.
2. Section titles to sans-serif bold uppercase: add `\sffamily` to the
   `\titleformat{\section}` spec.
3. Title and author line to `\sffamily\bfseries` at about 20 pt and 12 pt.
4. Abstract body to `\sffamily\bfseries`, and remove the shaded box.
5. Remove the grey rules and the "Research Article" banner.
6. Add a running head carrying the journal line and page number.
7. Keep the preamble switchable, so a journal template can replace it at
   submission without touching the body text.

## Outstanding layout checks

To be done once the manuscript compiles, as section 7A requires:

- render every page of the compiled PDF to PNG and compare against the
  reference page by page, listing each visible difference here;
- confirm no float is badly split across columns;
- confirm no heading is stranded at the foot of a column;
- confirm no figure or table is referenced more than one page before it appears;
- confirm fonts are embedded and no overfull box exceeds 1 pt.
