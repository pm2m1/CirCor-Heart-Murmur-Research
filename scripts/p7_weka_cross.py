"""Phase-7A regime R2 ("deployed"; docs/PROTOCOL_PHASE7A.md 2.6): per (repeat, outer fold, classifier, representation)
the WEKA model trained on Arm A's outer training rows (P7A_<rep> = P6A_<rep>, byte-identical by gate G-F0) scores the
outer test rows of every new phase set (families F and D at the intermediate doses; F at dose 0.5 for gate G-HALF) and
of A itself (gate G-R2), with Arm A's inner-fold thresholds from the committed Phase-6 R1 predictions (P6A_<rep>).

Same structure as scripts/p6_weka_cross.py; core helpers ec418.weka.cross (locked in Phase 6). PF is not scored in R2
(its features are identical in every set; its R2 equals R1). Verifies the governing Phase-7A lock first.
usage: .venv/bin/python scripts/p7_weka_cross.py [NJVM] -> results/predictions/p7_r2_predictions.csv
"""
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time

import pandas as pd

CONFIG = "configs/protocol_phase7a.json"
_c = json.load(open(CONFIG))
for _line in open(_c["governing"]["lock_file"]):
    _h, _p = _line.split()
    if hashlib.sha256(open(_p, "rb").read()).hexdigest() != _h:
        raise SystemExit(f"protocol lock mismatch: {_p}")
CFG = json.load(open(CONFIG))

from ec418.features import convention_mix_p7 as C
from ec418.weka import cross as X
from ec418.weka.arff import CLASSIFIERS, build_runner, classpath

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
W06 = importlib.import_module("06_run_patient_level_weka")

AS = CFG["assignment"]
REPS = [CFG["representations"]["primary"]] + CFG["representations"]["secondary"]
CLFS = [CFG["classifiers"]["decides"]] + CFG["classifiers"]["descriptive"]
ARMS = (["P7A"] + [C.set_name("F", p, s) for p in AS["intermediate_doses"] for s in AS["seeds"]]
        + [C.set_name("D", p, s) for p in AS["intermediate_doses"] for s in AS["seeds"]])
if len(ARMS) != 1 + 50:
    raise RuntimeError("arm count")
TAG = CFG["weka"]["r2_tag"]


def main():
    njvm = int(sys.argv[1]) if len(sys.argv) > 1 else CFG["weka"]["njvm"]
    ft = pd.read_csv(CFG["data"]["folds"])
    patients = ft[["patient_id", "subject_id", "y"]].drop_duplicates().sort_values("patient_id").reset_index(drop=True)
    r1 = pd.read_csv(CFG["data"]["p6_r1_predictions"])
    wdir = f"experiments/{TAG}/arff"
    os.makedirs(wdir, exist_ok=True)
    jobs, meta = [], []
    for rep in REPS:
        train_set = f"P7A_{rep}"
        for (r, k), g in ft.groupby(["repeat", "outer_fold"]):
            tr, te = g[g.role == "train"], g[g.role == "test"]
            PA = W06.patient_matrix(train_set, patients, r, k)
            feats = list(PA.columns)
            for arm in ARMS:
                test_set = f"{arm}_{rep}"
                PT = PA if arm == "P7A" else W06.patient_matrix(test_set, patients, r, k)
                if list(PT.columns) != feats:
                    raise RuntimeError(f"{test_set}: feature columns differ from A")
                base = f"{wdir}/{test_set}_r{r}_f{k}"
                trf, tef = X.write_cross_pair(base, PA.loc[tr.patient_id.values], tr.y.values, PT.loc[te.patient_id.values],
                                              te.y.values, feats, f"{train_set}_train", f"{test_set}_test")
                ids = f"{base}_test.ids.csv"
                te[["patient_id", "subject_id", "y"]].to_csv(ids, index=False)
                for Cl in CLFS:
                    cls, opts = CLASSIFIERS[Cl]
                    out = f"{base}_{Cl}.pred.csv"
                    jobs.append(X.job_line(f"{test_set}|{Cl}|{r}|{k}|outer", trf, tef, out, cls, opts))
                    meta.append(dict(set=test_set, train_set=train_set, clf=Cl, repeat=r, fold=k, pred=out, ids=ids,
                                     thr_set=f"P6A_{rep}"))
    print(f"R2 jobs: {len(jobs)}", flush=True)
    if len(jobs) != CFG["weka"]["r2_jobs"]:
        raise RuntimeError(f"R2 job count {len(jobs)} differs from the protocol ({CFG['weka']['r2_jobs']})")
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
        thr = r1[r1.set == m["thr_set"]]
        rows.append(X.attach_thresholds(s, thr, m["repeat"], m["fold"], m["clf"]).assign(
            set=m["set"], clf=m["clf"], repeat=m["repeat"], fold=m["fold"], train_set=m["train_set"], regime="R2"))
    pred = pd.concat(rows, ignore_index=True)[["patient_id", "subject_id", "y", "score", "set", "clf", "repeat", "fold",
                                               "thr_spec80", "thr_wacc", "train_set", "regime"]]
    pred.to_csv(CFG["outputs"]["r2_predictions"], index=False)
    print("saved", pred.shape)


if __name__ == "__main__":
    main()
