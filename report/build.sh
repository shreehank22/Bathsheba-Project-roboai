#!/usr/bin/env bash
# Build the report: two pdflatex passes resolve references. Output: main.pdf
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
grep -E "Overfull|Underfull|Warning" main.log || true
echo "built main.pdf"
