"""Phase 7C compute summary (descriptive; no outcome). Reads the saved run outputs and writes
results/tables/p7c/compute_summary.csv for docs/P7C_RESULTS.md section 7.

Inputs: results/tables/p7c/{task_memory,fits}.csv (P7C-A3 orchestrator and fit log), results/logs/p7c_run.log,
results/logs/p7c_run_resumes.log, results/predictions/p7c_predictions.csv.gz, results/tables/p7c/checkpoint_hashes.sha256.
usage: .venv/bin/python scripts/p7c_compute_summary.py
"""
import gzip
import hashlib
import re

import pandas as pd

OUT = "results/tables/p7c/compute_summary.csv"
TM = pd.read_csv("results/tables/p7c/task_memory.csv")
FI = pd.read_csv("results/tables/p7c/fits.csv")
LOG = open("results/logs/p7c_run.log").read().splitlines()
RES = open("results/logs/p7c_run_resumes.log").read().splitlines()
rows = []


def add(item, value, source):
    rows.append(dict(item=item, value=value, source=source))


for kind, g in TM.groupby("kind"):
    add(f"A3 {kind} tasks", len(g), "task_memory.csv")
    add(f"A3 {kind} tasks with nonzero exit", int((g["exit"] != 0).sum()), "task_memory.csv")
    add(f"A3 {kind} task seconds total", round(float(g.seconds.sum()), 1), "task_memory.csv")
    add(f"A3 {kind} peak footprint max (GB)", round(float(g.peak_footprint.max()) / 1e9, 2), "task_memory.csv")
    add(f"A3 {kind} peak footprint median (GB)", round(float(g.peak_footprint.median()) / 1e9, 2), "task_memory.csv")
add("A3 swap used at task end, max (GB)", round(float(TM.swap_used_at_end.max()) / 1e9, 2), "task_memory.csv")
add("A3 available memory at task end, min (GB)", round(float(TM.available_at_end.min()) / 1e9, 2), "task_memory.csv")

add("fits in fits.csv", len(FI), "fits.csv")
add("distinct fit state checksums", int(FI.state_sha256.nunique()), "fits.csv")
for dev, n in FI.device.value_counts().items():
    add(f"fits on device {dev}", int(n), "fits.csv")
add("fit training seconds total (all fits, as recorded at fit time)", round(float(FI.seconds.sum()), 1), "fits.csv")
add("fits that reached the 30-epoch cap", int((FI.epochs_run == 30).sum()), "fits.csv")
add("epochs run, total over all fits", int(FI.epochs_run.sum()), "fits.csv")
add("fit seconds per epoch run (total seconds / total epochs)", round(float(FI.seconds.sum() / FI.epochs_run.sum()), 2),
    "fits.csv")

done = [ln for ln in LOG if ln.startswith("all jobs done in")]
if len(done) != 1:
    raise SystemExit(f"expected exactly one 'all jobs done' line in the run log, found {len(done)}")
add("final segment (P7C-A3, resume 4) jobs-done elapsed (s)", int(re.findall(r"in (\d+) s", done[0])[0]), "p7c_run.log")
start = [ln for ln in LOG if "RESUME 4 under P7C-A3" in ln]
add("final segment start", start[0].split()[1] if start else "missing", "p7c_run.log")
exits = [ln for ln in LOG if ln.startswith("exit ")]
add("final exit line", exits[-1] if exits else "missing", "p7c_run.log")
add("memory-guard lines in run log", sum("memory guard" in ln.lower() for ln in LOG), "p7c_run.log")
add("interruption markers in run log", sum(ln.startswith("=== ") and "INTERRUPTION" in ln for ln in LOG), "p7c_run.log")
add("resume markers in run log", sum(ln.startswith("=== ") and "RESUME" in ln for ln in LOG), "p7c_run.log")
add("resume-log lines 'fit reused' (checksum-verified)", sum(" fit reused" in ln for ln in RES), "p7c_run_resumes.log")
add("resume-log lines 'job result' (reused job files)", sum(" job result" in ln for ln in RES), "p7c_run_resumes.log")
add("resume-log lines total", len(RES), "p7c_run_resumes.log")

P = "results/predictions/p7c_predictions.csv.gz"
with gzip.open(P, "rt") as fh:
    n = sum(1 for _ in fh) - 1
add("prediction rows", n, P)
add("prediction file sha256", hashlib.sha256(open(P, "rb").read()).hexdigest(), P)
add("checkpoint hash lines", sum(1 for ln in open("results/tables/p7c/checkpoint_hashes.sha256") if ln.strip()),
    "checkpoint_hashes.sha256")

pd.DataFrame(rows).to_csv(OUT, index=False)
print(pd.DataFrame(rows).to_string(index=False))
