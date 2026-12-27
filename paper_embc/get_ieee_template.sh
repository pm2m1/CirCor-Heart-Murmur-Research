#!/bin/sh
# Copy the IEEE conference class IEEEtran.cls (V1.8b, 2015/08/26, Michael Shell) and IEEEtran.bst (1.14, 2015/08/26) into
# paper_embc/. Source: the CTAN package macros/latex/contrib/IEEEtran, because the IEEE template page
# (https://www.ieee.org/conferences/publishing/templates) refuses automated downloads. The IEEE conference template ships the
# same V1.8b class. The two files are checked against fixed SHA-256 values and are not committed.
set -eu
cd "$(dirname "$0")"
cls=da751920a317ed318b7b5cd7fa585a6cc7d28502d457856382e9be24b10a3bd7
bst=314f0ece704568faf827011bac498650691b2b5ee06320720830e782416d5a5f
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL -m 120 -o "$tmp/IEEEtran.zip" https://mirrors.ctan.org/macros/latex/contrib/IEEEtran.zip
unzip -q -j "$tmp/IEEEtran.zip" IEEEtran/IEEEtran.cls IEEEtran/bibtex/IEEEtran.bst -d "$tmp/kit"
[ "$(shasum -a 256 "$tmp/kit/IEEEtran.cls" | cut -d' ' -f1)" = "$cls" ] || { echo "IEEEtran.cls changed" >&2; exit 1; }
[ "$(shasum -a 256 "$tmp/kit/IEEEtran.bst" | cut -d' ' -f1)" = "$bst" ] || { echo "IEEEtran.bst changed" >&2; exit 1; }
cp "$tmp/kit/IEEEtran.cls" "$tmp/kit/IEEEtran.bst" .
echo "IEEEtran V1.8b copied"
