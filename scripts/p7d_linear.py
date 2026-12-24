"""Phase 7D-1 run, 7E linear model and contrast (secondary). Functions and settings of scripts/p7e_e6.py.
Frozen models: refitted deterministically on the frozen Arm-A training features (they were never saved); G-ZERO requires
the refit to reproduce the committed 7E scores exactly. Patients without an eligible recording: the frozen treatment (linear:
training prevalence; contrast: mean contrast of the fold's eligible training patients under Arm A). RETcs: linear model selected and
trained on CinC-seg labels on cs; the contrast has no fit. G-REPRO: repeat 0, fold 0 in a second fresh process.
Outputs: results/predictions/p7d_linear_predictions.csv.gz, results/tables/p7d/run_gates_linear.csv.
usage: .venv/bin/python scripts/p7d_linear.py
"""
import os
import sys
import warnings
from multiprocessing import get_context

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import p7d_run_common as R
import p7e_e6 as E6
from p7d_run_common import check

GF = "run_gates_linear.csv"


def select(lin, tr, yof):
    """Identical to train_select in scripts/p7e_e6.py."""
    trp = list(tr.patient_id)
    X = lin.reindex(trp)
    ok = X.notna().any(axis=1).values
    pids = np.array(trp)[ok]
    X, y = X.values[ok], np.array([yof[p] for p in pids])
    inner = dict(zip(tr.patient_id, tr.inner_fold))
    iv = np.array([inner[p] for p in pids])
    best, bc = -np.inf, None
    for c in E6.C_GRID:
        a = []
        for v in sorted(set(iv)):
            f = E6.fit_lr(X[iv != v], y[iv != v], c)
            a.append(roc_auc_score(y[iv == v], f(X[iv == v])))
        if np.mean(a) > best + 1e-12:
            best, bc = float(np.mean(a)), c
    return E6.fit_lr(X, y, bc), bc, float(np.mean(y))


def fold_job(rk):
    r, k = rk
    lm, idx = np.load(f"{E6.CACHE}/lm.npy", mmap_mode="r"), pd.read_csv(f"{E6.CACHE}/index.csv").set_index("rec_id")
    F = R.fold_labels(r, k)
    g = R.FT[(R.FT.repeat == r) & (R.FT.outer_fold == k)].sort_values("patient_id")
    tr, te = g[g.role == "train"], g[g.role == "test"]
    tep, yof, subj = list(te.patient_id), dict(zip(g.patient_id, g.y)), dict(zip(g.patient_id, g.subject_id))
    tab = {}
    for arm, (ln, en) in R.ARMS.items():
        rf = {}
        for rid, d in F.items():
            if d["el"][en]:
                o, n = int(idx.at[rid, "offset"]), int(idx.at[rid, "n_cols"])
                rf[rid] = E6.rec_feats(np.asarray(lm[o:o + n], float), d["valid"], d["lab"][ln])
        tab[arm] = E6.patient_tables(rf, list(tr.patient_id) + tep)
    fA, CA, pA = select(tab["REFfull"][1], tr, yof)
    fR, CR, pR = select(tab["DEPcs"][1], tr, yof)
    fill = float(tab["REFfull"][0].reindex(list(tr.patient_id)).dropna().mean())
    rows = []

    def emit(model, arm, s, c):
        rows.extend(dict(model=model, arm=arm, repeat=r, fold=k, patient_id=p, subject_id=subj[p], y=yof[p], score=float(s[p]), C=c) for p in tep)

    def score(f, prev, lin):
        X = lin.reindex(tep).values
        return {p: prev if np.all(np.isnan(x)) else float(f(x[None, :])[0]) for p, x in zip(tep, X)}
    for arm in R.ARMS:
        emit("contrast", arm, {p: tab[arm][0].get(p, fill) for p in tep}, np.nan)
        emit("linear", arm, score(fA, pA, tab[arm][1]), CA)
    emit("linear", "RETcs", score(fR, pR, tab["DEPcs"][1]), CR)
    return rows


def main():
    R.verify_inputs(["data/interim/p7c/folds", "data/interim/p7c/logmel_mmap", "data/interim/p7d", "data/interim/p7e/lab0", "results/predictions"])
    ctx = get_context("spawn")
    with ctx.Pool(10, maxtasksperchild=1) as p:
        res = p.map(fold_job, [(r, k) for r in range(5) for k in range(5)] + [(0, 0)], chunksize=1)
    P, rep = pd.DataFrame([x for f in res[:25] for x in f]), pd.DataFrame(res[25])
    ref = pd.read_csv("results/predictions/p7e_e6_predictions.csv.gz")
    ref = ref[ref.arm == "A"]
    for m in ["linear", "contrast"]:
        q = P[(P.arm == "REFfull") & (P.model == m)].merge(ref[ref.model == m], on=["repeat", "fold", "patient_id"], suffixes=("", "_r"), validate="one_to_one")
        R.gate(f"G-ZERO ({m})", len(q) == 4370 and (q.score == q.score_r).all(), f"{int((q.score == q.score_r).sum())}/{len(q)} scores equal the committed 7E scores exactly", GF)
    a = P[(P["repeat"] == 0) & (P.fold == 0)].reset_index(drop=True)
    R.gate("G-REPRO (linear)", a.equals(rep), f"repeat 0, fold 0 in a second fresh process: {len(rep)} rows identical", GF)
    check(P.groupby(["model", "arm"]).size().eq(4370).all(), "output size")
    P.to_csv("results/predictions/p7d_linear_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0, "compresslevel": 9})
    print("saved", len(P))


if __name__ == "__main__":
    main()
