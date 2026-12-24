"""Phase 7E E6 (docs/PROTOCOL_PHASE7E.md section 6): EXPLORATORY, POST HOC simple baselines on the frozen 7C log-mel cache.

Per recording and arm label: phase masks = ec418.deep.frames.phase_masks(masked labels, valid) (S1, systole, diastole;
the same masks the CNN pools over); per-phase mean log-mel (32 bands each). Arm-A eligibility (7C fold cache).
  contrast: recording = mean over the 32 bands of (systole mean - diastole mean), raw log-mel; patient = mean over
            eligible recordings; sign positive a priori; nothing fitted (retrained = deployed by construction).
            Patients without an eligible recording: the mean contrast of the fold's eligible training patients.
  linear:   recording = the 96 per-phase means; patient = [mean, max] over eligible recordings (192); standardised on the
            training patients; L2 logistic regression (lbfgs, max_iter 5000), C in {0.001, 0.01, 0.1, 1, 10} by mean AUROC
            over the registered inner folds (ties -> the smaller C), refitted on the outer training patients. Patients
            without an eligible recording: training prevalence. A missing patient feature (empty phase) -> 0 after
            standardisation (the training mean).
Arms: A (correct phases); SWsd, SWfull, F050k{101..505} (7C cache labels) retrained (R1) and deployed (R2);
deployed graded shifts G{02,05,10,20,30,40,50}k{seed} and fixed ms28 (realised 32 ms) / ms56 k{seed} (Phase-7E labels,
all five shift seeds).
Output: results/predictions/p7e_e6_predictions.csv.gz; stdout -> results/logs/p7e_e6.log.
usage: NPROC=10 .venv/bin/python scripts/p7e_e6.py
"""
import os
import sys
import time
import warnings
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import p7e_common as C
from p7e_common import check

from ec418.data.circor import load_patients, recording_table
from ec418.deep import frames as FR

C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
CACHE = "data/interim/p7c/logmel_mmap"
FT = pd.read_csv(C.CFG["data"]["folds"])
RT = recording_table(load_patients(C.CFG["data"]["raw"]))
RTB = RT[RT.patient_id.isin(FT.patient_id)]
RECS_OF = {p: list(g.rec_id) for p, g in RTB.groupby("patient_id", sort=False)}
CACHE_ARMS = ["SWsd", "SWfull"] + [f"F050k{s}" for s in C.KSEEDS]
SHIFT_ARMS = [f"G{c}k{s}" for c in ["02", "05", "10", "20", "30", "40", "50"] for s in C.KSEEDS] + \
             [f"ms{d}k{s}" for d in C.MS for s in C.KSEEDS]


def rec_feats(lm, valid, lab):
    m = FR.phase_masks(lab, valid)
    means = np.full((3, lm.shape[1]), np.nan)
    for i in range(3):
        if m[i].any():
            means[i] = lm[m[i]].mean(axis=0)
    return means


def patient_tables(rf, pids):
    """rf: rec_id -> (3, 32) or None (ineligible). Returns contrast (Series) and linear (DataFrame, 192 columns)."""
    con, lin = {}, {}
    for p in pids:
        arr = [rf[r] for r in RECS_OF[p] if rf.get(r) is not None]
        if not arr:
            continue
        A = np.stack(arr)                                         # (n_rec, 3, 32)
        c = np.nanmean(A[:, 1, :] - A[:, 2, :], axis=1)           # per recording, mean over bands
        if np.isfinite(c).any():
            con[p] = float(np.nanmean(c))
        flat = A.reshape(A.shape[0], -1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lin[p] = np.r_[np.nanmean(flat, axis=0), np.nanmax(flat, axis=0)]
    return pd.Series(con, dtype=float), pd.DataFrame.from_dict(lin, orient="index")


def fit_lr(Xtr, ytr, Cc):
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.nan_to_num((Xtr - mu) / sd)
    m = LogisticRegression(penalty="l2", C=Cc, solver="lbfgs", max_iter=5000).fit(Z, ytr)
    return lambda X: m.predict_proba(np.nan_to_num((X - mu) / sd))[:, 1]


def fold_job(rk):
    r, k = rk
    t0 = time.time()
    lm_all = np.load(f"{CACHE}/lm.npy", mmap_mode="r")
    valid_all = np.load(f"{CACHE}/valid.npy", mmap_mode="r")
    idx = pd.read_csv(CACHE + "/index.csv").set_index("rec_id")
    z = np.load(f"data/interim/p7c/folds/r{r}_f{k}.npz")
    off = np.r_[0, np.cumsum(z["n_cols"])]
    labs0 = C.load_lab0(r, k)
    g = FT[(FT.repeat == r) & (FT.outer_fold == k)].sort_values("patient_id")
    tr, te = g[g.role == "train"], g[g.role == "test"]
    te_set = set(te.patient_id)
    yof = dict(zip(g.patient_id, g.y))
    subj = dict(zip(g.patient_id, g.subject_id))
    F = {a: {} for a in ["A"] + CACHE_ARMS + SHIFT_ARMS}
    for i, rid in enumerate(z["rec_id"]):
        rid = str(rid)
        sl = slice(off[i], off[i + 1])
        o, n = int(idx.at[rid, "offset"]), int(idx.at[rid, "n_cols"])
        check(n == int(z["n_cols"][i]), rid, "log-mel cache column count")
        if not bool(z["eligible"][i]):
            continue
        lm, valid = np.asarray(lm_all[o:o + n], float), np.asarray(valid_all[o:o + n])
        for a in ["A"] + CACHE_ARMS:
            F[a][rid] = rec_feats(lm, valid, z[f"lab_{a}"][sl].astype(int))
        pid = int(RTB.loc[RTB.rec_id == rid, "patient_id"].iloc[0])
        if pid in te_set:
            lab0, T = labs0[rid]
            sel = np.asarray(z["sel"][sl])
            check(np.array_equal(C.variant_label("A", lab0, sel, rid, T), z["lab_A"][sl].astype(int)), rid, "lab0 vs cache lab_A")
            for a in SHIFT_ARMS:
                F[a][rid] = rec_feats(lm, valid, C.variant_label(a, lab0, sel, rid, T))
    trp, tep = list(tr.patient_id), list(te.patient_id)
    tabs = {a: patient_tables(F[a], tep if a in SHIFT_ARMS else trp + tep) for a in F}
    rows = []

    def emit(model, arm, regime, seed, scores, Csel):
        for p in tep:
            rows.append(dict(model=model, arm=arm, regime=regime, seed=seed, repeat=r, fold=k, patient_id=p, subject_id=subj[p],
                             y=yof[p], score=float(scores[p]), C=Csel))

    def seed_of(a):
        return int(a.split("k")[1]) if "k" in a else 0

    for a in F:                                                       # contrast (unfitted)
        con = tabs[a][0]
        fill = float(tabs["A" if a in SHIFT_ARMS else a][0].reindex(trp).dropna().mean())
        emit("contrast", a, "R1=R2", seed_of(a), {p: con.get(p, fill) for p in tep}, np.nan)

    def train_select(lin):
        Xp = lin.reindex(trp)
        ok = Xp.notna().any(axis=1).values
        pids = np.array(trp)[ok]
        X, y = Xp.values[ok], np.array([yof[p] for p in pids])
        inner = dict(zip(tr.patient_id, tr.inner_fold))
        iv = np.array([inner[p] for p in pids])
        best, bestC = -np.inf, None
        for Cc in C_GRID:
            aucs = []
            for v in sorted(set(iv)):
                f = fit_lr(X[iv != v], y[iv != v], Cc)
                aucs.append(roc_auc_score(y[iv == v], f(X[iv == v])))
            if np.mean(aucs) > best + 1e-12:
                best, bestC = float(np.mean(aucs)), Cc
        return fit_lr(X, y, bestC), bestC, float(np.mean(y))

    def score_lr(f, prev, lin):
        Xt = lin.reindex(tep)
        s = {}
        for p, row in zip(tep, Xt.values):
            s[p] = prev if np.all(np.isnan(row)) else float(f(row[None, :])[0])
        return s

    fA, CA, prevA = train_select(tabs["A"][1])
    emit("linear", "A", "R1", 0, score_lr(fA, prevA, tabs["A"][1]), CA)
    for a in CACHE_ARMS:
        f1, C1, prev1 = train_select(tabs[a][1])
        emit("linear", a, "R1", seed_of(a), score_lr(f1, prev1, tabs[a][1]), C1)
        emit("linear", a, "R2", seed_of(a), score_lr(fA, prevA, tabs[a][1]), CA)
    for a in SHIFT_ARMS:
        emit("linear", a, "R2", seed_of(a), score_lr(fA, prevA, tabs[a][1]), CA)
    print(f"r{r} f{k}: {len(rows)} rows, C(A) = {CA}, {time.time() - t0:.0f} s", flush=True)
    return rows


def main():
    C.verify_frozen(["data/interim/p7c/folds", "data/interim/p7c/logmel_mmap"])
    with Pool(int(os.environ.get("NPROC", "10"))) as p:
        res = p.map(fold_job, [(r, k) for r in range(5) for k in range(5)], chunksize=1)
    P = pd.DataFrame([row for x in res for row in x])
    n_pat = FT.patient_id.nunique()
    blocks = P.groupby(["model", "arm", "regime", "repeat"]).patient_id.nunique()
    check(bool((blocks == n_pat).all()), "E6: not one score per patient and repeat in every block")
    P.sort_values(["model", "arm", "regime", "repeat", "patient_id"]).to_csv(
        "results/predictions/p7e_e6_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0, "compresslevel": 9})
    print("saved", P.shape, flush=True)


if __name__ == "__main__":
    main()
