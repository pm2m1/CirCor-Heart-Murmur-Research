#!/bin/sh
# Download the official CinC LaTeX kit and copy the files main.tex needs into paper/. They are not committed: cinc.cls has no licence text.
set -eu
cd "$(dirname "$0")"
want=c2e674417984e2a3d01aac75bab6c854b9b0549bfac1d6bfa412c6429120e213
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL -m 60 -o "$tmp/latex.zip" https://cinc.org/authors_kit/papers/latex.zip
got=$(shasum -a 256 "$tmp/latex.zip" | cut -d' ' -f1)
[ "$got" = "$want" ] || { echo "latex.zip changed: $got" >&2; exit 1; }
unzip -q -j "$tmp/latex.zip" Latex/cinc.cls Latex/cinc.bst Latex/balance.sty -d "$tmp/kit"
cp "$tmp/kit/cinc.cls" "$tmp/kit/cinc.bst" "$tmp/kit/balance.sty" .
echo "CinC template files copied"
