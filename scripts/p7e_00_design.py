"""Phase 7E Part 1, outcome-blind design measurements (no energy map, feature, score, prediction or AUROC is read).

For every (repeat r, outer fold k), each outer-test recording is decoded once with that fold's outer LR-HSMM, trained
exactly as scripts/p6_run.py (training patients of (r, k), seed 1000 r + 10 k). Checks (explicit errors):
  - the masked labels apply_mask(lab0, sel) equal the frozen Phase-7C fold cache lab_A exactly (sel = the cached E4q mask,
    gated against Phase 7A by G-A7 at build time); n_cols equals the cache;
  - T_r (median complete-cycle length, >= 2 cycles; else the Phase-6 fallback value) equals the Phase-6 shift log;
  - for the Phase-6 levels 0.02, 0.05, 0.1, 0.2, 0.4 the graded offsets equal the shift log, and the residual agreement
    with A equals the shift log's res_ columns (|diff| <= 1e-5, the log is written with %.6g).
Measured:
  1. E1 reference coverage per class: columns with a CirCor reference label (.tsv, column_labels on the 8 ms grid) and
     columns labelled by both the reference and the automatic lab0. No disagreement between them is computed here.
  2. E3 swap overlap per graded level f in {0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5} and Phase-6 seed k in 101..505:
     share of the selected-and-labelled columns of A (lab_A != 0) where the shifted label (p6g:{f}:{k}:{rec_id},
     shift_labels on lab0, then the mask) equals the SW_sd label (2 <-> 4 on lab0, then the mask). Also the overlap with
     SW_full and the residual agreement with A (descriptive), and "sd24": the same share restricted to the columns where
     A is systole or diastole (the only columns where SW_sd differs from A).
  3. E2 heart-rate strata: patient heart rate = 60 / (median over the patient's outer-test rows, all 5 repeats, of
     T_r x 8 ms); tertile boundaries over the 874 patients (numpy quantile 1/3, 2/3, linear); class balance and age mix
     per tertile; 28 ms and 56 ms as a fraction of the median cycle per tertile.
Outputs: results/tables/p7e/design_rows.csv.gz (per recording x repeat), design_coverage.csv, design_overlap.csv,
design_hr_tertiles.csv, design_hr_patients.csv, design_summary.json; stdout -> results/logs/p7e_design.log.
usage: NPROC=10 .venv/bin/python scripts/p7e_00_design.py
"""
import hashlib
import json
import os
import subprocess
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from ec418.data.circor import load_patients, load_segmentation, recording_table
from ec418.features import phase_shift as P
from ec418.features import phase_shift_p6 as P6
from ec418.segmentation import lr_hsmm as H
from ec418.wavelets.bands import column_labels

V5 = json.load(open("configs/protocol_v5.json"))
D, PL = V5["data"], V5["pipeline"]
FS2, HOP, MS_COL = PL["fs"], PL["hop_columns"], PL["ms_per_column"]
MINC = V5["T_r"]["min_complete_cycles"]
P6_LEVELS, KSEEDS = V5["arms"]["G"]["levels"], V5["arms"]["G"]["seeds"]
LEVELS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
MS_SHIFTS = [28, 56]
CACHE = "data/interim/p7c/folds/r{r}_f{k}.npz"
SHIFT_LOG = "results/tables/p6/shift_log.csv"
OUT = "results/tables/p7e"
RES_TOL = 1e-5


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


_fs = hashlib.sha256(open(D["folds"], "rb").read()).hexdigest()
check(_fs.startswith(D["folds_sha256_prefix"]), "folds file hash differs", _fs[:8])
check(np.isclose(MS_COL, 1000.0 * HOP / FS2), "ms_per_column inconsistent")
PAT = load_patients(D["raw"])
RT = recording_table(PAT)
FT = pd.read_csv(D["folds"])
RTB = RT[RT.patient_id.isin(FT.patient_id)].set_index("rec_id")
SL = pd.read_csv(SHIFT_LOG)


def load_h(rec_id):
    z = np.load(f"{D['hsmm_cache']}/{rec_id}.npz")
    return z["F"], z["ac"]


def train_hsmm(patients, seed):                    # identical to scripts/p6_run.py
    r = RT[RT.patient_id.isin(patients)]
    return H.train([load_h(x)[0] for x in r.rec_id], [load_segmentation(t) for t in r.tsv], seed=seed)


def fold_job(rk):
    r, k = rk
    g = FT[(FT.repeat == r) & (FT.outer_fold == k)]
    tr, te = g[g.role == "train"], g[g.role == "test"]
    m = train_hsmm(set(tr.patient_id), 1000 * r + 10 * k)
    z = np.load(CACHE.format(r=r, k=k))
    ids, ncols = z["rec_id"], z["n_cols"]
    offs = np.r_[0, np.cumsum(ncols)]
    pos = {rid: i for i, rid in enumerate(ids)}
    sl = SL[(SL.repeat == r) & (SL.fold == k)].set_index("rec_id")
    test_ids = [x for x in RTB.index if RTB.at[x, "patient_id"] in set(te.patient_id)]
    out, n_checks = [], 0
    for rec_id in test_ids:
        i = pos[rec_id]
        sel = z["sel"][offs[i]:offs[i + 1]]
        labA_c = z["lab_A"][offs[i]:offs[i + 1]].astype(int)
        F, ac = load_h(rec_id)
        n_samples = int(np.load(f"{D['window_cache']}/{rec_id}.npz")["n_samples"])
        try:
            seg = H.states_to_segments(H.decode(m, F, ac)[0], n_samples / FS2)
            failed = False
        except Exception:
            seg, failed = np.zeros((0, 3)), True
        n_cols = int(np.ceil(n_samples / HOP))
        check(n_cols == int(ncols[i]), r, k, rec_id, "n_cols differs from the 7C cache")
        lab0 = column_labels(seg, n_cols, HOP, FS2)
        labA = P.apply_mask(lab0, sel)
        check(np.array_equal(labA, labA_c), r, k, rec_id, "decoded masked labels differ from the 7C cache lab_A")
        row_sl = sl.loc[rec_id]
        check(row_sl.role == "test", r, k, rec_id, "shift log role differs")
        T = P.median_cycle_cols(lab0, MINC)
        fb = T is None
        if fb:
            T = float(row_sl.T_r)
        check(bool(row_sl.fallback) == fb and abs(float(row_sl.T_r) - T) < 1e-9, r, k, rec_id, "T_r differs from shift log")
        n_checks += 3
        ref = column_labels(load_segmentation(RTB.at[rec_id, "tsv"]), n_cols, HOP, FS2)
        row = dict(rec_id=rec_id, patient_id=int(RTB.at[rec_id, "patient_id"]), murmur=RTB.at[rec_id, "murmur"],
                   repeat=r, fold=k, decode_failed=failed, T_r=T, fallback=fb, n_cols=n_cols,
                   n_auto=int((lab0 != 0).sum()), n_ref=int((ref != 0).sum()),
                   n_joint=int(((ref != 0) & (lab0 != 0)).sum()), n_sel=int(sel.sum()),
                   n_ref_sel=int(((ref != 0) & sel).sum()), n_joint_sel=int(((ref != 0) & (labA != 0)).sum()))
        sup = labA != 0
        sup24 = np.isin(labA, (2, 4))
        row["n_support"] = int(sup.sum())
        row["n_support24"] = int(sup24.sum())
        sd = P.apply_mask(P6.swap_labels(lab0, P6.SWAP_SD), sel)
        full = P.apply_mask(P6.swap_labels(lab0, P6.SWAP_FULL), sel)
        for f in LEVELS:
            for s in KSEEDS:
                d = P6.graded_offset(f, s, rec_id, T)
                sh = P.apply_mask(P.shift_labels(lab0, d), sel)
                c = f"{P6.level_code(f)}k{s}"
                if f in P6_LEVELS:
                    check(int(row_sl[f"d_G{c}"]) == d, r, k, rec_id, c, "graded offset differs from the shift log")
                    res = P.agreement(labA, sh)[0]
                    check((np.isnan(res) and np.isnan(row_sl[f"res_G{c}"])) or abs(res - row_sl[f"res_G{c}"]) <= RES_TOL,
                          r, k, rec_id, c, "residual agreement differs from the shift log")
                    n_checks += 2
                a = sh[sup]
                row[f"eq_sd_{c}"] = int((a == sd[sup]).sum())
                row[f"eq_full_{c}"] = int((a == full[sup]).sum())
                row[f"eq_A_{c}"] = int((a == labA[sup]).sum())
                row[f"eq_sd24_{c}"] = int((sh[sup24] == sd[sup24]).sum())
        out.append(row)
    return out, n_checks


def summarize(R):
    cov = []
    for cls, g in [("Present", R[R.murmur == "Present"]), ("Absent", R[R.murmur == "Absent"]), ("all", R)]:
        rec = g.groupby("rec_id")[["n_cols", "n_ref", "n_joint", "n_sel", "n_ref_sel", "n_joint_sel"]].mean()
        cov.append(dict(cls=cls, recordings=int(g.rec_id.nunique()), patients=int(g.patient_id.nunique()),
                        rows=len(g),
                        recordings_with_ref_label=int((rec.n_ref > 0).sum()),
                        recordings_with_joint_label=int((rec.n_joint > 0).sum()),
                        rows_decode_failed=int(g.decode_failed.sum()),
                        ref_share_of_columns_pooled=float(g.n_ref.sum() / g.n_cols.sum()),
                        joint_share_of_columns_pooled=float(g.n_joint.sum() / g.n_cols.sum()),
                        ref_share_per_recording_median=float((rec.n_ref / rec.n_cols).median()),
                        ref_share_per_recording_q1=float((rec.n_ref / rec.n_cols).quantile(0.25)),
                        ref_share_per_recording_q3=float((rec.n_ref / rec.n_cols).quantile(0.75)),
                        joint_cols_per_recording_median=float(rec.n_joint.median()),
                        joint_seconds_per_recording_median=float(rec.n_joint.median() * MS_COL / 1000),
                        joint_share_within_selection_pooled=float(g.n_joint_sel.sum() / g.n_sel.sum())))
    ov = []
    for f in LEVELS:
        for kind in ["sd", "sd24", "full", "A"]:
            cs = [f"eq_{kind}_{P6.level_code(f)}k{s}" for s in KSEEDS]
            n = "n_support24" if kind == "sd24" else "n_support"
            ok = R[n] > 0
            per_rec = np.column_stack([R.loc[ok, c] / R.loc[ok, n] for c in cs])
            pooled = [float(R.loc[ok, c].sum() / R.loc[ok, n].sum()) for c in cs]
            ov.append(dict(f=f, overlap_with=kind, mean_per_row=float(per_rec.mean()),
                           mean_per_row_seed_min=float(per_rec.mean(axis=0).min()),
                           mean_per_row_seed_max=float(per_rec.mean(axis=0).max()),
                           pooled=float(np.mean(pooled)), rows=int(ok.sum())))
    pt = (R.groupby("patient_id").agg(T_med=("T_r", "median"), murmur=("murmur", "first"), n_rows=("T_r", "size"),
                                      n_fallback=("fallback", "sum")).reset_index())
    pt["hr_bpm"] = 60000.0 / (pt.T_med * MS_COL)
    q1, q2 = np.quantile(pt.hr_bpm, [1 / 3, 2 / 3])
    pt["tertile"] = np.where(pt.hr_bpm <= q1, "low", np.where(pt.hr_bpm <= q2, "mid", "high"))
    pt["age"] = [PAT[int(p)].age if PAT[int(p)].age is not None else "missing" for p in pt.patient_id]
    tt = []
    for t in ["low", "mid", "high"]:
        g = pt[pt.tertile == t]
        d = dict(tertile=t, patients=len(g), present=int((g.murmur == "Present").sum()),
                 absent=int((g.murmur == "Absent").sum()), present_share=float((g.murmur == "Present").mean()),
                 hr_min=float(g.hr_bpm.min()), hr_median=float(g.hr_bpm.median()), hr_max=float(g.hr_bpm.max()),
                 cycle_ms_median=float(g.T_med.median() * MS_COL))
        for ms in MS_SHIFTS:
            d[f"ms{ms}_as_fraction_of_median_cycle"] = ms / d["cycle_ms_median"]
        for a, n in g.age.value_counts().items():
            d[f"age_{a}"] = int(n)
        tt.append(d)
    return pd.DataFrame(cov), pd.DataFrame(ov), pt, pd.DataFrame(tt).fillna(0), (q1, q2)


if __name__ == "__main__":
    jobs = [(r, k) for r in range(5) for k in range(5)]
    with Pool(int(os.environ.get("NPROC", "10"))) as p:
        res = p.map(fold_job, jobs, chunksize=1)
    R = pd.DataFrame([row for part, _ in res for row in part]).sort_values(["repeat", "rec_id"]).reset_index(drop=True)
    n_checks = sum(n for _, n in res)
    check(len(R) == len(RTB) * 5 and not R.duplicated(["rec_id", "repeat"]).any(), "not every recording once per repeat")
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/design_rows.csv"
    R.to_csv(path, index=False)
    subprocess.run(["gzip", "-n", "-9", "-f", path], check=True)
    cov, ov, pt, tt, (q1, q2) = summarize(R)
    cov.to_csv(f"{OUT}/design_coverage.csv", index=False)
    ov.to_csv(f"{OUT}/design_overlap.csv", index=False)
    pt.to_csv(f"{OUT}/design_hr_patients.csv", index=False)
    tt.to_csv(f"{OUT}/design_hr_tertiles.csv", index=False)
    sd = ov[ov.overlap_with == "sd"].set_index("f")
    summ = dict(rows=len(R), explicit_checks=n_checks, hr_tertile_boundaries_bpm=[float(q1), float(q2)],
                overlap_sd_mean_per_row={str(f): float(v) for f, v in sd.mean_per_row.items()},
                overlap_sd_argmax_f=float(sd.mean_per_row.idxmax()),
                overlap_sd24_argmax_f=float(ov[ov.overlap_with == "sd24"].set_index("f").mean_per_row.idxmax()),
                overlap_full_argmax_f=float(ov[ov.overlap_with == "full"].set_index("f").mean_per_row.idxmax()),
                T_r_fallback_rows=int(R.fallback.sum()), decode_failed_rows=int(R.decode_failed.sum()))
    json.dump(summ, open(f"{OUT}/design_summary.json", "w"), indent=1, sort_keys=True)
    pd.set_option("display.width", 250)
    print(f"{len(R)} recording x repeat rows; {n_checks} explicit checks passed "
          "(masked labels = 7C cache lab_A; T_r, offsets and residual agreement = Phase-6 shift log)")
    print("\nE1 reference coverage per class\n", cov.round(4).to_string(index=False))
    print("\nE3 overlap per level (share of selected-and-labelled A columns)\n", ov.round(4).to_string(index=False))
    print(f"\nE2 patient heart-rate tertile boundaries (bpm): {q1:.2f}, {q2:.2f}\n", tt.round(3).to_string(index=False))
    print("\nsummary", json.dumps(summ, indent=1, sort_keys=True))
    sys.exit(0)
