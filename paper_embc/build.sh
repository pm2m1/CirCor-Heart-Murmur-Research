#!/bin/sh
# Build paper_embc/main.pdf. Run get_ieee_template.sh once first. BibTeX runs only when the text cites something.
set -eu
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
if grep -q '^\\citation' main.aux; then bibtex main; else rm -f main.bbl; echo "no citations yet: bibtex skipped"; fi
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
grep -E "^(Overfull|LaTeX Warning|Package .* Warning|Output written)" main.log || true
