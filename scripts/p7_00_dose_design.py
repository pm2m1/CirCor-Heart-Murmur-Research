"""Phase-7A Part 1 (outcome-blind): dose assignment, realized swap fractions, patient mix composition, reference hashes
for the reproduction gates, and the compute estimate (docs/PROTOCOL_PHASE7A.md 2 and 7).

Reads metadata, the frozen folds, the committed Phase-6 shift log (swap flags only), the Phase-6 Arm-A eligibility of
every recording-fold row (support_audit.csv.gz) and the Phase-6 run logs (timings). Murmur status is used only to
describe the balance of the outcome-independent assignment. No feature value, score or AUROC is read.
usage: .venv/bin/python scripts/p7_00_dose_design.py -> results/tables/p7/{dose_design,patient_mix}.csv,
       results/tables/p7/p6_feature_reference.sha256, results/logs/p7_dose_design.json
"""
import hashlib
import json
import re

import numpy as np
import pandas as pd

from ec418.data.circor import load_patients, recording_table
from ec418.features import convention_mix_p7 as C
from ec418.features import phase_shift_p6 as P6

V5 = json.load(open("configs/protocol_v5.json"))
SEEDS = [101, 202, 303, 404, 505]
DOSES = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
OUT = "results/tables/p7"
log = {}


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


RT = recording_table(load_patients(V5["data"]["raw"]))
FT = pd.read_csv(V5["data"]["folds"])
R = RT[RT.patient_id.isin(FT.patient_id)].reset_index(drop=True)
check(len(R) == 3007, "binary-task recordings")
U = pd.DataFrame({s: [C.draw_u(s, r) for r in R.rec_id] for s in SEEDS})
U.index = R.rec_id
for s in SEEDS:
    check(U[s].is_unique and ((U[s] >= 0) & (U[s] < 1)).all(), s, "u ties or out of range")
    check(all((U.at[r, s] < 0.5) == P6.half_swap_selected(s, r) for r in R.rec_id), s, "u differs from P6 SW_half draw")
log["u_unique_per_seed"] = True
log["min_gap_between_sorted_u"] = {s: float(np.diff(np.sort(U[s].values)).min()) for s in SEEDS}
log["doses_vs_nearest_u"] = {s: {p: float(np.abs(U[s].values - p).min()) for p in DOSES[1:-1]} for s in SEEDS}

# Phase-6 shift log: the dose-0.5 subset must equal SW_half_k in every recording-fold row
SL = pd.read_csv(V5["outputs"]["shift_log"], usecols=["rec_id", "repeat", "fold"] + [f"swapped_SWhalfk{s}" for s in SEEDS])
for s in SEEDS:
    check((SL[f"swapped_SWhalfk{s}"].values == (SL.rec_id.map(U[s]) < 0.5).values).all(), s, "P6 SW_half flags differ")
log["p6_shift_log_rows_checked"] = len(SL)

# eligibility of outer-test recording-fold rows (Phase-6 Arm A, stft = wpd)
S = pd.read_csv(V5["outputs"]["support_audit"] + ".gz", usecols=["rec_id", "repeat", "fold", "role", "rep", "A_has_features"])
SA = S[S.rep == "stft"].merge(S[S.rep == "wpd"], on=["rec_id", "repeat", "fold", "role"], suffixes=("", "_w"))
check((SA.A_has_features == SA.A_has_features_w).all(), "eligibility differs between stft and wpd")
TE = SA[(SA.role == "test") & SA.A_has_features].merge(RT[["rec_id", "patient_id", "murmur"]], on="rec_id")

rows, mix = [], []
for s in SEEDS:
    for p in DOSES:
        sw = U[s] < p
        r_all = sw.mean()
        by = R.assign(sw=R.rec_id.map(sw)).groupby("murmur").sw.mean()
        t = TE.assign(sw=TE.rec_id.map(sw))
        per_fold = t.groupby(["repeat", "fold"]).sw.mean()
        rows.append(dict(seed=s, dose=p, realized_all_3007=r_all, realized_present_recordings=by["Present"],
                         realized_absent_recordings=by["Absent"], realized_eligible_outer_test=t.sw.mean(),
                         per_fold_min=per_fold.min(), per_fold_max=per_fold.max()))
        # patient status from eligible outer-test recordings (identical in every repeat: eligibility can differ by fold)
        for (rep_, ), g in t.groupby(["repeat"]):
            st = g.groupby("patient_id").sw.mean()
            cls = g.groupby("patient_id").murmur.first()
            status = np.where(st == 0, "unswapped", np.where(st == 1, "swapped", "mixed"))
            for c in ("Present", "Absent"):
                m = (cls == c).values
                mix.append(dict(seed=s, dose=p, repeat=rep_, murmur=c, n_patients=int(m.sum()),
                                unswapped=float(np.mean(status[m] == "unswapped")),
                                mixed=float(np.mean(status[m] == "mixed")),
                                swapped=float(np.mean(status[m] == "swapped"))))
DD = pd.DataFrame(rows)
DD.to_csv(f"{OUT}/dose_design.csv", index=False, float_format="%.6g")
MX = pd.DataFrame(mix).groupby(["seed", "dose", "murmur"], as_index=False).mean(numeric_only=True).drop(columns="repeat")
MX.to_csv(f"{OUT}/patient_mix.csv", index=False, float_format="%.6g")
for s in SEEDS:
    prev = pd.Series(False, index=U.index)
    for p in DOSES:
        cur = U[s] < p
        check((cur | ~prev).all(), s, p, "not nested")
        prev = cur
    check(not (U[s] < 0).any() and (U[s] < 1).all(), s, "endpoints")

# reference hashes of the Phase-6 feature files the reproduction gates compare against
lines = []
for r in range(5):
    for k in range(5):
        for rep in ["stft", "wpd"]:
            for arm in ["P6A", "P6SWsd", "P6SWfull"] + [f"P6SWhalfk{s}" for s in SEEDS]:
                pth = V5["outputs"]["features"].format(r=r, k=k, SET=f"{arm}_{rep}")
                lines.append(f"{hashlib.sha256(open(pth, 'rb').read()).hexdigest()}  {pth}")
open(f"{OUT}/p6_feature_reference.sha256", "w").write("\n".join(lines) + "\n")
log["p6_feature_reference_files"] = len(lines)

# compute estimate from Phase-6 logs (8 JVMs; build NPROC=10)
def secs(path, pat):
    m = re.search(pat, open(path).read())
    return int(m.group(1)), int(m.group(2))
j1, t1 = secs("results/logs/run_p6_r1.log", r"WEKA: (\d+) jobs in (\d+)s")
j2, t2 = secs("results/logs/run_p6_r2.log", r"WEKA: (\d+) jobs in (\d+)s")
bf = pd.read_csv(V5["outputs"]["build_folds"])
new_sets_per_rep = 4 * 5 + 5 * 5 + 1                 # F at 0.1/0.25/0.75/0.9; D at 0.1/0.25/0.5/0.75/0.9; PF
r1_jobs = new_sets_per_rep * 2 * (2 * 25 * 4) + 1 * 2 * 25 * 4     # + reproducibility rerun of one P6 set (stft)
r2_jobs = (new_sets_per_rep - 1) * 2 * (2 * 25) + 2 * (2 * 25) + 2 * 25   # + G-R2 arm A per rep + repro set
log["compute"] = dict(p6_r1=dict(jobs=j1, seconds=t1, per_job=t1 / j1), p6_r2=dict(jobs=j2, seconds=t2, per_job=t2 / j2),
                      p6_build_fold_seconds=dict(sum=float(bf.seconds.sum()), max=float(bf.seconds.max()), folds=len(bf)),
                      p7_new_sets=new_sets_per_rep * 2, p7_r1_jobs=r1_jobs, p7_r2_jobs=r2_jobs,
                      p7_r1_estimate_s=round(r1_jobs * t1 / j1), p7_r2_estimate_s=round(r2_jobs * t2 / j2),
                      model_fits_r1=r1_jobs, model_fits_r2=r2_jobs)
json.dump(log, open("results/logs/p7_dose_design.json", "w"), indent=1, default=str)
pd.set_option("display.width", 200)
print(DD.to_string(index=False))
print(MX[MX.seed == 101].to_string(index=False))
print(json.dumps(log, indent=1, default=str))
