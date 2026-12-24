"""Phase 7E Part 1: compute estimate from committed Phase 6 / 7A / 7C logs (outcome-blind; reads timings only).

Sources: results/logs/p6_build_folds.csv and p7_build_folds.csv (seconds per fold build), results/logs/run_p6_r1.log,
run_p6_r2.log, run_p7_r1.log, run_p7_r2.log ("WEKA: N jobs in S s"), configs/protocol_v5.json (sets and classifiers per
Phase-6 run), results/tables/p7c/task_memory.csv (7C fresh-process scoring tasks).
New work (RF, stft only, as registered):
  E2: 2 fixed-ms levels x 5 shift seeds = 10 sets; E3: 2 graded levels (0.3, 0.5) x 5 seeds = 10 sets; each retrained (R1:
      WEKA jobs per set and classifier as Phase 6) and deployed (R2: Arm-A models, jobs per set and classifier as Phase 6);
  E1: 2 retrained sets (A on high-agreement recordings; quality-signal model);
  build: one pass over the 25 (repeat, fold) pairs (HSMMs, detectors, stft maps, the new arms' features, E1 measures);
  E5: 125 REF scoring tasks (5 seeds x 25 folds), one fresh process each, 8 slots (P7C-A3);
  E6: linear models only (not estimated from logs).
Output: results/tables/p7e/compute_estimate.csv; stdout -> results/logs/p7e_compute_estimate.log.
usage: .venv/bin/python scripts/p7e_00_compute_estimate.py
"""
import json
import re

import pandas as pd

V5 = json.load(open("configs/protocol_v5.json"))
rows = []


def add(item, value, source):
    rows.append(dict(item=item, value=value, source=source))


def weka(path):
    m = [re.search(r"WEKA: (\d+) jobs in (\d+)s", ln) for ln in open(path)]
    m = [x for x in m if x]
    if len(m) != 1:
        raise RuntimeError(f"expected one WEKA timing line in {path}")
    return int(m[0].group(1)), int(m[0].group(2))


set_clf = V5["weka"]["sets_total"] * 2                      # Phase 6: 66 sets x RF and SMO
j1, s1 = weka("results/logs/run_p6_r1.log")
j2, s2 = weka("results/logs/run_p6_r2.log")
j7r1, s7r1 = weka("results/logs/run_p7_r1.log")
j7r2, s7r2 = weka("results/logs/run_p7_r2.log")
if j1 % set_clf or j2 % set_clf:
    raise RuntimeError("Phase-6 job counts are not a multiple of sets x classifiers")
per_set_r1, per_set_r2 = j1 // set_clf, j2 // set_clf
rate_r1 = min(j1 / s1, j7r1 / s7r1)                         # jobs per second, slower of Phase 6 / 7A
rate_r2 = min(j2 / s2, j7r2 / s7r2)
add("Phase-6 R1 WEKA jobs per set and classifier", per_set_r1, "run_p6_r1.log, protocol_v5.json")
add("Phase-6 R2 WEKA jobs per set and classifier", per_set_r2, "run_p6_r2.log, protocol_v5.json")
add("R1 jobs per second (slower of Phase 6 / 7A)", round(rate_r1, 2), "run_p6_r1.log, run_p7_r1.log")
add("R2 jobs per second (slower of Phase 6 / 7A)", round(rate_r2, 2), "run_p6_r2.log, run_p7_r2.log")

new_sets = {"E2 fixed-ms (2 levels x 5 seeds)": 10, "E3 graded f 0.3, 0.5 (2 levels x 5 seeds)": 10}
e1_sets = 2
r1_jobs = (sum(new_sets.values()) + e1_sets) * per_set_r1
r2_jobs = sum(new_sets.values()) * per_set_r2
add("new R1 sets (E2 10, E3 10, E1 2), RF stft", sum(new_sets.values()) + e1_sets, "registered design")
add("new R2 sets (E2 10, E3 10), RF stft", sum(new_sets.values()), "registered design")
add("fold-level units, E2: 2 levels x 2 regimes x 5 seeds x 25 folds", 2 * 2 * 5 * 25, "prompt")
add("fold-level units, E3: 2 levels x 2 regimes x 5 seeds x 25 folds", 2 * 2 * 5 * 25, "prompt")
add("new R1 WEKA jobs", r1_jobs, "derived")
add("new R2 WEKA jobs", r2_jobs, "derived")
add("R1 WEKA estimate (s)", round(r1_jobs / rate_r1), "derived")
add("R2 WEKA estimate (s)", round(r2_jobs / rate_r2), "derived")

b6 = pd.read_csv("results/logs/p6_build_folds.csv").seconds
b7 = pd.read_csv("results/logs/p7_build_folds.csv").seconds
add("Phase-6 build, sum of fold seconds (33 arms x 2 representations)", round(float(b6.sum())), "p6_build_folds.csv")
add("Phase-7A build, sum of fold seconds", round(float(b7.sum())), "p7_build_folds.csv")
add("Phase-6/7A build, max fold seconds", round(float(max(b6.max(), b7.max()))), "p6/p7_build_folds.csv")
nproc = 10
build_wall = max(b6.sum(), b7.sum()) / nproc
add("7E build wall estimate at NPROC=10, upper bound (s)", round(float(build_wall)), "derived (fewer arms than 6/7A)")

tm = pd.read_csv("results/tables/p7c/task_memory.csv")
ref = tm[tm.task.str.startswith("score_REF_")]
add("7C REF scoring task seconds, median (11 variants each)", round(float(ref.seconds.median()), 1), "task_memory.csv")
add("7C REF scoring task seconds, max", round(float(ref.seconds.max()), 1), "task_memory.csv")
add("7C REF scoring tasks", len(ref), "task_memory.csv")
e5_wall = len(ref) * float(ref.seconds.max()) / 8
add("E5 scoring wall estimate, 125 tasks x max seconds / 8 slots (s)", round(e5_wall), "derived")

total = build_wall + r1_jobs / rate_r1 + r2_jobs / rate_r2 + e5_wall
add("total estimate excluding E6 and the analysis (s)", round(float(total)), "derived")
add("total estimate excluding E6 and the analysis (h)", round(float(total) / 3600, 2), "derived")
out = pd.DataFrame(rows)
out.to_csv("results/tables/p7e/compute_estimate.csv", index=False)
print(out.to_string(index=False))
