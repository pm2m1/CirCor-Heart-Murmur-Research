#!/bin/sh
# Build paper/main.pdf. Run get_cinc_template.sh once first.
set -eu
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
grep -E "^(Overfull|LaTeX Warning|Package .* Warning|Output written)" main.log || true
