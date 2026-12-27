"""Phase 7D-1 Part 1: frozen-input manifest and the existence check of everything a gate refers to (no score is compared
with any label here). Requires the Phase-7E manifests to hold (they are inherited, not copied).
Outputs: configs/protocol_phase7d1_inputs.sha256, results/tables/p7d/gate_entries.csv; log results/logs/p7d_manifest.log.
usage: .venv/bin/python scripts/p7d_00_manifest.py
"""
import glob

import numpy as np
import pandas as pd

import p7d_common as D7
from p7d_common import C7E, check, sha

n7e = C7E.verify_frozen()
G = {"data/interim/p7c/checkpoints/PF/*": 750, "data/interim/p7/features/r*_f*/rec_features_P7PF_stft.csv": 25,
     "data/interim/p7/features/r*_f*/rec_features_P7A_stft.csv": 25, "data/interim/p7e/lab0/r*_f*.npz": 25}
paths = ["configs/protocol_phase7e_inputs.sha256", "configs/protocol_phase7e_inputs_a1.sha256", "configs/protocol_phase7e_lock_a1.sha256",
         "results/predictions/p6_r1_predictions.csv", "results/predictions/p6_r2_predictions.csv", "results/predictions/p7_r1_predictions.csv",
         "results/predictions/p7c_predictions.csv.gz", "results/predictions/p7e_e5_predictions.csv.gz", "results/predictions/p7e_e6_predictions.csv.gz",
         "results/tables/p7c/checkpoint_hashes.sha256", "results/tables/p7c/task_memory.csv", "results/tables/p7/p7_feature_hashes.sha256",
         "results/tables/p7e/deployed_arms.csv", "results/tables/p7e/design_overlap.csv", "results/tables/p7e/design_hr_patients.csv",
         "data/interim/p7d/cincseg_labels.npz"]
paths += [f"{D7.OUT}/{f}" for f in ["cincseg_model.json", "seg_training_list.csv", "seg_files_read.csv", "seg_check_summary.csv", "decode_summary.json",
          "agreement.csv", "agreement_onsets.csv", "agreement_rows.csv.gz", "support_eligibility.csv", "support_folds.csv", "support_columns.csv",
          "evaluation_sets.csv", "heart_rate_limit.csv", "disagreement_bands.csv", "forecast.csv", "forecast_curves.csv"]]
for g, n in G.items():
    m = sorted(glob.glob(g))
    check(len(m) == n, g, "files expected", n, "found", len(m))
    paths += m
rec = {ln.split()[1]: ln.split()[0] for ln in open("results/tables/p7/p7_feature_hashes.sha256")}
for p in paths:
    if p in rec:
        check(sha(p) == rec[p], p, "differs from the committed Phase-7A feature hash")

rows = []


def entry(gate, file, what, n, want):
    rows.append(dict(gate=gate, file=file, entry=what, found=n, expected=want, ok=n == want))


r1, r2, p7 = (pd.read_csv(f"results/predictions/{f}") for f in ["p6_r1_predictions.csv", "p6_r2_predictions.csv", "p7_r1_predictions.csv"])
for d, f, s in [(r1, "p6_r1_predictions.csv", "P6A_stft"), (r2, "p6_r2_predictions.csv", "P6A_stft"), (p7, "p7_r1_predictions.csv", "P7PF_stft")]:
    g = d[(d.set == s) & (d.clf == "RF")]
    entry("G-ZERO", f, f"RF {s}, 874 patients x 5 repeats, with both thresholds", int(g[["score", "thr_spec80", "thr_wacc"]].notna().all(axis=1).sum()), 4370)
c = pd.read_csv("results/predictions/p7c_predictions.csv.gz")
for a in ["REF", "PF"]:
    entry("G-ZERO", "p7c_predictions.csv.gz", f"CNN {a}, 874 x 5 repeats x 5 seeds, input SHA-256", int(c[c.arm == a].input_sha256.notna().sum()), 21850)
e = pd.read_csv("results/predictions/p7e_e6_predictions.csv.gz")
for m in ["linear", "contrast"]:
    entry("G-ZERO", "p7e_e6_predictions.csv.gz", f"{m} A, 874 x 5 repeats", int(((e.model == m) & (e.arm == "A")).sum()), 4370)
h = open("results/tables/p7c/checkpoint_hashes.sha256").read()
for a in ["REF", "PF"]:
    entry("G-ZERO", "checkpoint_hashes.sha256", f"{a} state hashes", h.count(f"/checkpoints/{a}/"), 375)
    entry("G-ZERO", f"data/interim/p7c/checkpoints/{a}", "checkpoint files", len(glob.glob(f"data/interim/p7c/checkpoints/{a}/*.pt")), 375)
z = np.load("data/interim/p7d/cincseg_labels.npz")
entry("G-LABELS", "cincseg_labels.npz", "recordings with CinC-seg, expert and validity columns", len(z["rec_id"]), 3007)
E = pd.DataFrame(rows)
E.to_csv(f"{D7.OUT}/gate_entries.csv", index=False)
print(E.to_string(index=False))
check(bool(E.ok.all()), "a gate entry is missing")
paths.append(f"{D7.OUT}/gate_entries.csv")
check(len(set(paths)) == len(paths) and not any(" " in p for p in paths), "path list")
with open("configs/protocol_phase7d1_inputs.sha256", "w") as fh:
    for p in sorted(paths):
        fh.write(f"{sha(p)}  {p}\n")
print(f"Phase-7E manifests hold ({n7e} files); {len(paths)} further files hashed")
