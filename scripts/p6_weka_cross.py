"""Phase-6 regime R2 ("deployed"; docs/PROTOCOL_V5_PREREG.md 1.3 + P6-A1): per (repeat, outer fold, classifier,
representation) the WEKA model trained on Arm A's outer training rows scores every arm's outer test rows, with Arm A's
inner-fold thresholds.

The training ARFF is built with scripts/06_run_patient_level_weka.py's own patient_matrix (same patient matrix, row
order, feature order and relation name as R1's P6A_<rep> outer training ARFF), so the fitted model is A's R1 model.
Test arms: A (gate G-R2), every G_f,k, SW_sd, SW_full, every SW_half_k. Core helpers: ec418.weka.cross (locked).
Requires results/predictions/p6_r1_predictions.csv (A's thresholds). Verifies the governing lock first.
usage: .venv/bin/python scripts/p6_weka_cross.py [NJVM] -> results/predictions/p6_r2_predictions.csv
"""
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time

import pandas as pd

CONFIG = "configs/protocol_v5.json"
_c = json.load(open(CONFIG))
for _line in open(_c["governing"]["lock_file"]):
    _h, _p = _line.split()
    if hashlib.sha256(open(_p, "rb").read()).hexdigest() != _h:
        raise SystemExit(f"protocol lock mismatch: {_p}")
CFG = json.load(open(CONFIG))

from ec418.weka import cross as X
from ec418.weka.arff import CLASSIFIERS, build_runner, classpath

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
W06 = importlib.import_module("06_run_patient_level_weka")

AR = CFG["arms"]
REPS = [CFG["representations"]["primary"]] + CFG["representations"]["secondary"]
CLFS = [CFG["classifiers"]["decides"]] + CFG["classifiers"]["descriptive"]
ARMS = (["P6A"] + [f"P6G{int(round(f * 100)):02d}k{s}" for f in AR["G"]["levels"] for s in AR["G"]["seeds"]]
        + ["P6SWsd", "P6SWfull"] + [f"P6SWhalfk{s}" for s in AR["SW_half"]["seeds"]])
if len(ARMS) != CFG["weka"]["sets_per_rep"]:
    raise RuntimeError("arm count differs from the JSON")
TAG = CFG["weka"]["r2_tag"]


def main():
    njvm = int(sys.argv[1]) if len(sys.argv) > 1 else CFG["weka"]["njvm"]
    ft = pd.read_csv(CFG["data"]["folds"])
    patients = ft[["patient_id", "subject_id", "y"]].drop_duplicates().sort_values("patient_id").reset_index(drop=True)
    r1 = pd.read_csv(CFG["outputs"]["r1_predictions"])
    wdir = f"experiments/{TAG}/arff"
    os.makedirs(wdir, exist_ok=True)
    jobs, meta = [], []
    for rep in REPS:
        train_set = f"P6A_{rep}"
        thr = r1[r1.set == train_set]
        for (r, k), g in ft.groupby(["repeat", "outer_fold"]):
            tr, te = g[g.role == "train"], g[g.role == "test"]
            PA = W06.patient_matrix(train_set, patients, r, k)
            feats = list(PA.columns)
            for arm in ARMS:
                test_set = f"{arm}_{rep}"
                PT = PA if arm == "P6A" else W06.patient_matrix(test_set, patients, r, k)
                base = f"{wdir}/{test_set}_r{r}_f{k}"
                trf, tef = X.write_cross_pair(base, PA.loc[tr.patient_id.values], tr.y.values, PT.loc[te.patient_id.values],
                                              te.y.values, feats, f"{train_set}_train", f"{test_set}_test")
                ids = f"{base}_test.ids.csv"
                te[["patient_id", "subject_id", "y"]].to_csv(ids, index=False)
                for C in CLFS:
                    cls, opts = CLASSIFIERS[C]
                    out = f"{base}_{C}.pred.csv"
                    jobs.append(X.job_line(f"{test_set}|{C}|{r}|{k}|outer", trf, tef, out, cls, opts))
                    meta.append(dict(set=test_set, train_set=train_set, clf=C, repeat=r, fold=k, pred=out, ids=ids))
    print(f"R2 jobs: {len(jobs)}", flush=True)
    build_runner()
    procs, t0 = [], time.time()
    for j in range(njvm):
        jf = f"experiments/{TAG}/jobs_{j}.tsv"
        with open(jf, "w") as f:
            f.write("\n".join(line for i, line in enumerate(jobs) if i % njvm == j) + "\n")
        log = open(f"results/logs/weka_{TAG}_jvm{j}.log", "w")
        cmd = ["java", "-Xmx2g", "-cp", classpath(), "WekaBatchRunner", jf]
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
    for p, log in procs:
        rc = p.wait()
        log.close()
        if rc != 0:
            raise RuntimeError(f"WEKA JVM failed (rc={rc}); see results/logs/weka_{TAG}_jvm*.log")
    print(f"WEKA: {len(jobs)} jobs in {time.time() - t0:.0f}s", flush=True)
    rows = []
    for m in meta:
        s = X.read_scores(m["pred"], pd.read_csv(m["ids"]))
        thr = r1[r1.set == m["train_set"]]
        rows.append(X.attach_thresholds(s, thr, m["repeat"], m["fold"], m["clf"]).assign(
            set=m["set"], clf=m["clf"], repeat=m["repeat"], fold=m["fold"], train_set=m["train_set"], regime="R2"))
    pred = pd.concat(rows, ignore_index=True)[["patient_id", "subject_id", "y", "score", "set", "clf", "repeat", "fold",
                                               "thr_spec80", "thr_wacc", "train_set", "regime"]]
    pred.to_csv(CFG["outputs"]["r2_predictions"], index=False)
    print("saved", pred.shape)


if __name__ == "__main__":
    main()
