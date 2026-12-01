#!/bin/sh
# Phase 7B full run (docs/PROTOCOL_PHASE7B.md section 8 + P7B-A1): build -> R1 (LOSO, training-b, G-REPRO) -> R2 -> analysis.
# Stops at the first non-zero exit. usage: sh scripts/p7b_run_all.sh [NJVM]
set -e
J=${1:-12}
export PYTHONPATH=src
run() { log=$1; shift; .venv/bin/python "$@" > "$log" 2>&1 || { echo "rc $?" >> "$log"; exit 1; }; echo "rc 0" >> "$log"; }
NPROC=12 run results/logs/p7b_build.log scripts/p7b_run.py
for m in loso trainingb repro; do run results/logs/run_p7b_${m}_r1.log scripts/p7b_weka.py $m $J; done
for d in loso trainingb; do run results/logs/run_p7b_${d}_r2.log scripts/p7b_weka_cross.py $d $J; done
run results/logs/p7b_analysis.log scripts/p7b_analyze.py
