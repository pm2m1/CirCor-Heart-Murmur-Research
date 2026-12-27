"""Phase 7D-1 amendment A1, outcome-blind: heart-rate groups, eligibility of the exclusion-free deployment, gate check.

1. a1_hr_groups.csv: patients <= 125 bpm / > 125 bpm (7E patient-level heart rate, design_hr_patients.csv): class counts
   and column disagreement. Replaces heart_rate_limit.csv, whose cut 60 / 0.4800000000000004 = 124.9999999999999 put the
   patients at exactly 125 bpm into "above".
2. a1_eligibility.csv: recordings and patients per repeat eligible under Arm A, under the primary common support, and
   under CinC-seg labels alone in the Arm-A window (exclusion-free deployment), by class.
3. a1_gate_check.csv: every registered gate, what it needs, and whether that exists (no score is computed).
No model, score or AUROC is read. usage: .venv/bin/python scripts/p7d_a1_design.py
"""
import os
import subprocess
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import p7d_common as D7
from p7d_common import C7E, check, sha
from ec418.data.circor import load_patients, recording_table
from ec418.evaluation import p7d_a1 as A1
from ec418.evaluation import p7d_estimands as E

FT = pd.read_csv("configs/folds_patient_level.csv")
RT = recording_table(load_patients(C7E.V5["data"]["raw"])).set_index("rec_id")


def fold(rk):
    r, k = rk
    z, q = np.load(f"data/interim/p7c/folds/r{r}_f{k}.npz"), np.load(f"{C7E.LAB_ROOT}/r{r}_f{k}.npz")
    L = np.load(f"{D7.INTERIM}/cincseg_labels.npz")
    Z = {n: z[n] for n in ("sel", "eligible", "rec_id", "n_cols")} | {"a": q["lab0"], "b": L["lab"], "v": L["valid"]}
    check(np.array_equal(Z["rec_id"], L["rec_id"]) and np.array_equal(q["rec_id"], L["rec_id"]), "order")
    off = np.r_[0, np.cumsum(Z["n_cols"])]
    te = set(FT[(FT.repeat == r) & (FT.outer_fold == k) & (FT.role == "test")].patient_id)
    out = []
    for i, rid in enumerate(Z["rec_id"]):
        pid = int(RT.at[str(rid), "patient_id"])
        if pid not in te:
            continue
        s = slice(off[i], off[i + 1])
        sel, a, b, v = Z["sel"][s], Z["a"][s], Z["b"][s], Z["v"][s]
        out.append(dict(rec_id=str(rid), patient_id=pid, repeat=r, arm_A=bool(Z["eligible"][i]), primary_common_support=E.eligible_both(a, b, E.common_support(sel, a, b), v),
                        cincseg_alone=E.eligible(A1.deployment_labels(sel, b), v)))
    return out


def main():
    HR = pd.read_csv("results/tables/p7e/design_hr_patients.csv")
    HR["group"] = A1.hr_group(HR.hr_bpm)
    T = pd.read_csv(f"{D7.OUT}/agreement_rows.csv.gz")
    T["dis"] = T.n_disagree / T.n_cs
    T["group"] = HR.set_index("patient_id").group.reindex(T.patient_id).values
    g = HR.groupby("group").agg(patients=("patient_id", "size"), present=("murmur", lambda s: int((s == "Present").sum())), absent=("murmur", lambda s: int((s == "Absent").sum())),
                                hr_min=("hr_bpm", "min"), hr_max=("hr_bpm", "max"))
    d = T.groupby("group").dis
    g["disagreement_mean"], g["disagreement_median"], g["share_rows_above_half"] = d.mean(), d.median(), T.assign(x=T.dis > .5).groupby("group").x.mean()
    g.loc[["within", "above"]].reset_index().to_csv(f"{D7.OUT}/a1_hr_groups.csv", index=False)
    with Pool(10) as p:
        R = pd.DataFrame([x for f in p.map(fold, [(r, k) for r in range(5) for k in range(5)], chunksize=1) for x in f])
    check(len(R) == 15035, "rows")
    R["cls"] = RT.murmur.reindex(R.rec_id).values
    rows = []
    for c in ["Present", "Absent"]:
        for n in ["arm_A", "primary_common_support", "cincseg_alone"]:
            s = R[(R.cls == c) & R[n]]
            rows.append(dict(cls=c, rule=n, recordings_mean=len(s) / 5, patients_mean=s.groupby("repeat").patient_id.nunique().mean(),
                             recordings_total=R[R.cls == c].rec_id.nunique()))
    pd.DataFrame(rows).to_csv(f"{D7.OUT}/a1_eligibility.csv", index=False)
    G = []

    def ok(gate, what, cond):
        G.append(dict(gate=gate, checked=what, ok=bool(cond)))
    anc = subprocess.run(["git", "merge-base", "--is-ancestor", "phase7e-closed", "HEAD"]).returncode == 0
    ok("G-LOCK", "phase7e-closed is an ancestor; 7E locks verified on import", anc)
    lk = [ln.split() for ln in open("configs/protocol_phase7d1_lock.sha256")]
    ok("G-LOCK", "original 7D-1 lock holds", all(sha(p) == h for h, p in lk))
    man = [ln.split() for ln in open("configs/protocol_phase7d1_inputs.sha256")]
    ok("G-FROZEN", f"7E manifests ({C7E.verify_frozen()} files) and 7D-1 manifest ({len(man)} files) hold", all(sha(p) == h for h, p in man))
    F = pd.read_csv(f"{D7.OUT}/seg_files_read.csv")
    ok("G-CINC", f"{len(F)} files under the CinC 2016 folder, hashes unchanged", F.path.str.startswith("data/external/cinc2016/extracted/").all() and all(sha(p) == h for p, h in zip(F.path, F.sha256)))
    ok("G-ZERO", "committed scores, thresholds and checkpoints present (gate_entries.csv); one-fold trial exact (gate_trial.csv)",
       pd.read_csv(f"{D7.OUT}/gate_entries.csv").ok.all() and pd.read_csv(f"{D7.OUT}/gate_trial.csv").identical.all())
    p6 = {ln.split()[1] for ln in open("configs/protocol_phase7e_inputs.sha256")} | {ln.split()[1] for ln in open("results/tables/p7/p6_feature_reference.sha256")}
    ok("G-LABELS", "reference hashes of the 25 Arm-A feature files exist (audio check for the RF)", sum(p.endswith("rec_features_P6A_stft.csv") for p in p6) == 25)
    c = pd.read_csv("results/predictions/p7c_predictions.csv.gz", usecols=["arm", "frames_sha256"])
    ok("G-LABELS", "committed encoder-input hashes (frames_sha256) exist for the CNN", c[c.arm == "REF"].frames_sha256.notna().sum() == 21850)
    ok("G-KEYS", "folds file gives 874 patients x 5 repeats", len(FT[FT.role == "test"]) == 4370)
    from ec418.deep.frames import pf_mask
    ok("G-PF", "the phase-free mask depends only on zero / non-zero labels", np.array_equal(pf_mask(np.array([1, 2, 0, 3]), np.ones(4, bool)), pf_mask(np.array([4, 1, 0, 2]), np.ones(4, bool))))
    ok("G-REPRO", "needs no frozen input", True)
    G = pd.DataFrame(G)
    G.to_csv(f"{D7.OUT}/a1_gate_check.csv", index=False)
    for f in ["a1_hr_groups", "a1_eligibility", "a1_gate_check"]:
        print(pd.read_csv(f"{D7.OUT}/{f}.csv").round(4).to_string(index=False), "\n")
    check(bool(G.ok.all()), "a gate cannot be checked as written")


if __name__ == "__main__":
    main()
