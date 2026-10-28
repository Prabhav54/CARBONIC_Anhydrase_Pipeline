"""Mechanical checks on the manuscript text, from section 9.2 and section 10.

Checks, each reported with file and line so it can be fixed:

  dashes        em dash and en dash anywhere, which this project does not use
  banned        the banned vocabulary list, matched on word boundaries
  openers       more than two consecutive sentences starting with the same word
  long          sentences over 45 words
  variance      sentence-length variance, reported rather than failed
  forbidden     claims the paper must not make (MD, de novo, ADMET, pIC50,
                free energy, primacy), each hit needing a human decision
  digits        numbers in prose that are not LaTeX macros, which section 2.1
                requires to be only years, section numbers, PDB IDs and keys

Exit code is 1 if any hard check fails, so this can gate a release.

Run from the project root:
    python -m analysis.qa_prose paper/*.tex
"""
import argparse
import collections
import glob
import os
import re
import sys

BANNED = [
    "delve", "underscore", "underscores", "underscoring", "testament", "pivotal",
    "tapestry", "realm", "harness", "harnesses", "harnessing", "leverage",
    "leverages", "leveraging", "groundbreaking", "beacon", "overarching",
    "meticulous", "meticulously", "streamline", "streamlines", "streamlining",
    "paradigm shift", "crucial", "crucially", "vital", "vitally", "landscape",
    "notably", "seamlessly", "seamless", "holistic", "cutting-edge",
    "revolutionize", "revolutionise", "it is worth noting", "in conclusion",
]
# "robust" and "state-of-the-art" are allowed only in specific senses, so they
# are warned about rather than banned outright.
WARN_WORDS = ["robust", "robustly", "state-of-the-art"]

# Claims the paper must not make. Each hit is printed for a human to confirm it
# is an explicit statement that the thing was *not* done.
FORBIDDEN_CLAIMS = {
    "molecular dynamics": r"\bmolecular dynamics\b|\bMD simulation",
    "de novo design": r"\bde novo\b",
    "generative chemistry": r"\bgenerative\b",
    "ADMET": r"\bADMET\b",
    "pIC50 as our label": r"\bpIC50\b",
    "binding free energy": r"\bbinding free energ|\bfree energy of binding\b",
    "primacy": r"\bthe first\b|\bfirst (?:ever |web )?(?:server|tool|model|platform)\b",
    "novelty claim": r"\bnovel\b",
}

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

# LaTeX that is not prose: skip these before counting words or digits.
SKIP_ENVIRONMENTS = ("tabular", "table", "figure", "equation", "align",
                     "lstlisting", "verbatim", "thebibliography")

# Preamble and layout commands are not prose: a margin of 2.0 cm is not a claim
# about chemistry, so counting its digits only buries the real hits.
SETUP_COMMANDS = re.compile(
    r"^\s*\\(documentclass|usepackage|definecolor|setlength|renewcommand|"
    r"newcommand|captionsetup|titleformat|titlespacing|setcitestyle|"
    r"bibliographystyle|bibliography|geometry|hypersetup|input|include|"
    r"includegraphics|rule|vspace|hspace|columnsep|arraystretch|pagestyle|"
    r"thispagestyle|footnotesize|normalsize|small|large|LARGE|clearpage|"
    r"newpage|twocolumn|onecolumn|maketitle|tableofcontents)")


def strip_latex(text):
    """Remove comments, maths, and non-prose environments, keeping line numbers.

    Lines are blanked rather than deleted so that a reported line number still
    points at the right line of the source file. Everything before
    \\begin{document} is dropped, and layout commands are dropped wherever they
    appear.
    """
    lines = text.split("\n")
    started = not any(r"\begin{document}" in l for l in lines)
    out, skipping = [], None
    for line in lines:
        if not started:
            out.append("")
            if r"\begin{document}" in line:
                started = True
            continue

        bare = re.sub(r"(?<!\\)%.*$", "", line)
        if SETUP_COMMANDS.match(bare):
            out.append("")
            continue
        # Affiliation and footnote markers carry digits that are not claims.
        bare = re.sub(r"\\textsuperscript\{[^}]*\}", " ", bare)
        bare = re.sub(r"\\(?:url|texttt|href)\{[^}]*\}", " ", bare)

        begin = re.search(r"\\begin\{(\w+)\*?\}", bare)
        if begin and begin.group(1) in SKIP_ENVIRONMENTS:
            skipping = begin.group(1)
        if skipping:
            end = re.search(r"\\end\{(\w+)\*?\}", bare)
            out.append("")
            if end and end.group(1) == skipping:
                skipping = None
            continue

        bare = re.sub(r"\$[^$]*\$", " ", bare)
        bare = re.sub(r"\\cite[tp]?\*?\{[^}]*\}", " ", bare)
        bare = re.sub(r"\\(?:label|ref|eqref|autoref)\{[^}]*\}", " ", bare)
        out.append(bare)
    return "\n".join(out)


def sentences_of(text):
    """Prose sentences with the line each starts on.

    Lines are joined into paragraphs before splitting, because LaTeX source
    wraps a sentence across several lines and splitting per line would measure
    line length rather than sentence length. Paragraphs break on a blank line
    or on a sectioning command.
    """
    paragraphs, current, start = [], [], 1
    for lineno, line in enumerate(text.split("\n"), 1):
        stripped = line.strip()
        breaks = not stripped or stripped.startswith("\\")
        if breaks:
            if current:
                paragraphs.append((start, " ".join(current)))
                current = []
            continue
        if not current:
            start = lineno
        current.append(stripped)
    if current:
        paragraphs.append((start, " ".join(current)))

    found = []
    for index, (lineno, paragraph) in enumerate(paragraphs):
        for sentence in SENTENCE_END.split(paragraph):
            sentence = sentence.strip()
            if len(sentence.split()) >= 3:
                found.append((lineno, sentence, index))
    return found


def check_file(path):
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    prose = strip_latex(raw)
    problems = collections.defaultdict(list)

    for lineno, line in enumerate(raw.split("\n"), 1):
        for match in re.finditer("[\u2014\u2013]", line):
            problems["dashes"].append(
                (lineno, f"{'em' if match.group() == chr(0x2014) else 'en'} dash: "
                         f"{line.strip()[:90]}"))

    # LaTeX source dashes matter as much as literal ones: `--` sets an en dash
    # and `---` an em dash in the output, which is exactly what the style rule
    # forbids. Checked on the prose, so bibliography page ranges are exempt.
    for lineno, line in enumerate(prose.split("\n"), 1):
        for match in re.finditer(r"(?<!-)---?(?!-)", line):
            kind = "em" if match.group() == "---" else "en"
            problems["dashes"].append(
                (lineno, f"LaTeX '{match.group()}' sets an {kind} dash: "
                         f"{line.strip()[:90]}"))

    for lineno, line in enumerate(prose.split("\n"), 1):
        lowered = line.lower()
        for word in BANNED:
            for _ in re.finditer(rf"\b{re.escape(word)}\b", lowered):
                problems["banned"].append((lineno, f"'{word}': {line.strip()[:90]}"))
        for word in WARN_WORDS:
            if re.search(rf"\b{re.escape(word)}\b", lowered):
                problems["warn_words"].append((lineno, f"'{word}': {line.strip()[:90]}"))
        for name, pattern in FORBIDDEN_CLAIMS.items():
            if re.search(pattern, line, re.IGNORECASE):
                problems["forbidden_claims"].append(
                    (lineno, f"{name}: {line.strip()[:90]}"))

        # Digits in prose that are not macros. A macro call is \something, so
        # blank those out first, then anything numeric left is a literal.
        without_macros = re.sub(r"\\[A-Za-z@]+", " ", line)
        for match in re.finditer(r"\b\d[\d,.]*\b", without_macros):
            token = match.group()
            # Allowed: years, section numbers, and short identifiers.
            if re.fullmatch(r"(19|20)\d\d", token):
                continue
            problems["literal_digits"].append(
                (lineno, f"'{token}': {line.strip()[:90]}"))

    sentences = sentences_of(prose)
    lengths = [len(s.split()) for _, s, _ in sentences]
    for lineno, sentence, _ in sentences:
        n = len(sentence.split())
        if n > 45:
            problems["long_sentences"].append(
                (lineno, f"{n} words: {sentence[:90]}"))

    # A run of openers is counted within a paragraph. Two paragraphs that
    # happen to start the same way are not the pattern this check is for.
    run, previous, previous_para = 1, None, None
    for lineno, sentence, para in sentences:
        first = re.sub(r"[^\w]", "", sentence.split()[0]).lower()
        if para != previous_para:
            run, previous = 1, None
        if first and first == previous:
            run += 1
            if run > 2:
                problems["repeated_openers"].append(
                    (lineno, f"'{first}' starts {run} consecutive sentences"))
        else:
            run = 1
        previous, previous_para = first, para

    stats = {
        "n_sentences": len(lengths),
        "mean_sentence_words": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "sd_sentence_words": round(
            (sum((x - sum(lengths) / len(lengths)) ** 2 for x in lengths)
             / (len(lengths) - 1)) ** 0.5, 1) if len(lengths) > 1 else 0,
        "longest_sentence_words": max(lengths) if lengths else 0,
    }
    return problems, stats


# Checks that fail the run. `forbidden_claims`, `warn_words` and
# `literal_digits` need a human to look at each hit, so they are reported but
# do not by themselves fail.
HARD = ("dashes", "banned", "long_sentences", "repeated_openers")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", default=None)
    args = parser.parse_args()

    paths = args.paths or sorted(glob.glob(os.path.join("paper", "*.tex")))
    if not paths:
        print("no .tex files found; pass paths explicitly")
        return 0

    failed = False
    for path in paths:
        problems, stats = check_file(path)
        print(f"\n=== {path} ===")
        print(f"  {stats['n_sentences']} sentences, mean "
              f"{stats['mean_sentence_words']} words, SD "
              f"{stats['sd_sentence_words']}, longest "
              f"{stats['longest_sentence_words']}")
        if not problems:
            print("  all checks clean")
            continue
        for name in ("dashes", "banned", "long_sentences", "repeated_openers",
                     "warn_words", "forbidden_claims", "literal_digits"):
            hits = problems.get(name)
            if not hits:
                continue
            mark = "FAIL" if name in HARD else "look"
            print(f"  [{mark}] {name}: {len(hits)}")
            for lineno, detail in hits[:12]:
                print(f"        line {lineno}: {detail}")
            if len(hits) > 12:
                print(f"        ... and {len(hits) - 12} more")
            if name in HARD:
                failed = True

    print("\n" + ("FAILED" if failed else "PASSED"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
