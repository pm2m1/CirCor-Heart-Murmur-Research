"""Phase 7E WEKA runs (docs/PROTOCOL_PHASE7E.md + P7E-A1). R1 = scripts/06_run_patient_level_weka.py's procedure (same
patient matrix, ARFF layout, relation names, outer + 3 inner pairs, inner-fold thresholds); R2 = scripts/p6_weka_cross.py's
procedure (Arm A's outer model and Arm A's committed R1 thresholds score another arm's outer-test rows; ec418.weka.cross).
Neither script is modified: their functions are imported and the Phase-7E feature files are registered at run time.

Steps (each verifies the A1 lock first; any failed gate raises and stops):
  gates   G-CODEPATH parts 2 and 3 (RF and SMO; P7E-A1 units) and G-R2ZERO (RF, 25 folds): exact equality with the
          committed results/predictions/p6_r1_predictions.csv (scores, thr_spec80, thr_wacc; bound by patient ID)
  r1      RF R1 on all 25 folds of P7EG30k*, P7EG50k*, P7Ems28k*, P7Ems56k*, P7EQ, P7EQnoHR (descriptive), P7EAhq
  repro   G-REPRO: P7Ems28k101_stft, repeat 0, fold 0, rerun in a separate directory == the r1 output exactly
  r2      RF R2 of the 20 new shift sets (training arm P6A_stft rebuilt byte-identically, part 4 of G-CODEPATH)
Outputs: results/predictions/p7e_r1_predictions.csv.gz, p7e_r2_predictions.csv.gz; results/tables/p7e/gate_weka.csv;
stdout -> results/logs/p7e_weka.log.
usage: .venv/bin/python scripts/p7e_weka.py gates|r1|repro|r2 [NJVM]
"""
import importlib
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import p7e_common as C
from p7e_common import check

from ec418.evaluation.metrics import threshold_for_specificity, threshold_max_weighted_accuracy
from ec418.weka import cross as X
from ec418.weka.arff import CLASSIFIERS, build_runner, classpath, read_arff_header, write_arff

W06 = importlib.import_module("06_run_patient_level_weka")
SHIFT = [f"P7EG{c}k{s}_stft" for c in ["30", "50"] for s in C.KSEEDS] + [f"P7Ems{d}k{s}_stft" for d in C.MS for s in C.KSEEDS]
R1_SETS = SHIFT + ["P7EQ_stft", "P7EQnoHR_stft", "P7EAhq_stft"]
GATE_SETS = [u[0] for u in C.A1["G-CODEPATH"]["retrain"]["units"]]
for _s in R1_SETS + GATE_SETS + ["P6A_stft"]:
    W06.SETFILE[_s] = C.FEAT_ROOT + "/r{r}_f{k}/rec_features_" + _s + ".csv"
FT = pd.read_csv(C.CFG["data"]["folds"])
PATIENTS = FT[["patient_id", "subject_id", "y"]].drop_duplicates().sort_values("patient_id").reset_index(drop=True)
GZ = {"method": "gzip", "mtime": 0, "compresslevel": 9}
P6R1 = "results/predictions/p6_r1_predictions.csv"


def run_jobs(tag, lines, njvm):
    """lines: list of (pair_index, job_line). One JVM per job list, pairs kept together (as scripts/06)."""
    build_runner()
    procs, t0 = [], time.time()
    for j in range(njvm):
        jf = f"experiments/{tag}/jobs_{j}.tsv"
        with open(jf, "w") as f:
            f.write("\n".join(line for pi, line in lines if pi % njvm == j) + "\n")
        log = open(f"results/logs/weka_{tag}_jvm{j}.log", "w")
        cmd = ["java", "-Xmx2g", "-cp", classpath(), "WekaBatchRunner", jf]
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
    for p, log in procs:
        rc = p.wait()
        log.close()
        check(rc == 0, f"WEKA JVM failed (rc={rc}); see results/logs/weka_{tag}_jvm*.log")
    print(f"{tag}: WEKA {len(lines)} jobs in {time.time() - t0:.0f} s", flush=True)


def r1(tag, units, clfs, njvm):
    """R1 of (set, repeat, fold) units exactly as scripts/06_run_patient_level_weka.py main()."""
    wdir = f"experiments/{tag}/arff"
    os.makedirs(wdir, exist_ok=True)
    lines, meta, pi = [], [], 0
    for S, r, k in units:
        g = FT[(FT.repeat == r) & (FT.outer_fold == k)]
        P = W06.patient_matrix(S, PATIENTS, r, k)
        feats = list(P.columns)
        tr, te = g[g.role == "train"], g[g.role == "test"]
        pairs = [("outer", tr, te)] + [(f"inner{ik}", tr[tr.inner_fold != ik], tr[tr.inner_fold == ik]) for ik in sorted(tr.inner_fold.unique())]
        for name, a, b in pairs:
            check(not set(a.subject_id) & set(b.subject_id), S, r, k, name, "subject overlap")
            base = f"{wdir}/{S}_r{r}_f{k}_{name}"
            for part, df in (("train", a), ("test", b)):
                write_arff(f"{base}_{part}.arff", P.loc[df.patient_id.values], df.y.values, f"{S}_{part}", feats)
                df[["patient_id", "subject_id", "y"]].to_csv(f"{base}_{part}.ids.csv", index=False)
            check(read_arff_header(f"{base}_train.arff") == read_arff_header(f"{base}_test.arff"), base, "ARFF headers differ")
            pi += 1
            for Cl in clfs:
                cls, opts = CLASSIFIERS[Cl]
                out = f"{base}_{Cl}.pred.csv"
                meta.append(dict(set=S, clf=Cl, repeat=r, fold=k, part=name, pred=out, ids=f"{base}_test.ids.csv"))
                lines.append((pi, "\t".join([f"{S}|{Cl}|{r}|{k}|{name}", f"{base}_train.arff", f"{base}_test.arff", out, cls, opts])))
    run_jobs(tag, lines, njvm)
    M = pd.DataFrame(meta)
    rows = []
    for (S, Cl, r, k), g in M.groupby(["set", "clf", "repeat", "fold"], sort=False):
        parts = {}
        for m in g.itertuples():
            parts[m.part] = X.read_scores(m.pred, pd.read_csv(m.ids))
        inner = pd.concat([v for n, v in parts.items() if n.startswith("inner")])
        check(inner.patient_id.is_unique, S, r, k, "inner OOF not unique")
        t_spec = threshold_for_specificity(inner.y.values, inner.score.values, 0.80)
        t_wacc = threshold_max_weighted_accuracy(inner.y.values, inner.score.values)
        rows.append(parts["outer"].assign(set=S, clf=Cl, repeat=r, fold=k, thr_spec80=t_spec, thr_wacc=t_wacc))
    return pd.concat(rows, ignore_index=True)


def r2(tag, sets, njvm, folds=None):
    """R2 exactly as scripts/p6_weka_cross.py (training arm P6A_stft, Arm A's committed R1 thresholds), RF."""
    thr = pd.read_csv(P6R1)
    thr = thr[(thr.set == "P6A_stft") & (thr.clf == "RF")]
    wdir = f"experiments/{tag}/arff"
    os.makedirs(wdir, exist_ok=True)
    lines, meta = [], []
    for (r, k), g in FT.groupby(["repeat", "outer_fold"]):
        if folds is not None and (r, k) not in folds:
            continue
        tr, te = g[g.role == "train"], g[g.role == "test"]
        PA = W06.patient_matrix("P6A_stft", PATIENTS, r, k)
        feats = list(PA.columns)
        for S in sets:
            PT = PA if S == "P6A_stft" else W06.patient_matrix(S, PATIENTS, r, k)
            base = f"{wdir}/{S}_r{r}_f{k}"
            trf, tef = X.write_cross_pair(base, PA.loc[tr.patient_id.values], tr.y.values, PT.loc[te.patient_id.values],
                                          te.y.values, feats, "P6A_stft_train", f"{S}_test")
            ids = f"{base}_test.ids.csv"
            te[["patient_id", "subject_id", "y"]].to_csv(ids, index=False)
            cls, opts = CLASSIFIERS["RF"]
            out = f"{base}_RF.pred.csv"
            lines.append((len(lines), X.job_line(f"{S}|RF|{r}|{k}|outer", trf, tef, out, cls, opts)))
            meta.append(dict(set=S, repeat=r, fold=k, pred=out, ids=ids))
    run_jobs(tag, lines, njvm)
    rows = []
    for m in meta:
        s = X.read_scores(m["pred"], pd.read_csv(m["ids"]))
        rows.append(X.attach_thresholds(s, thr, m["repeat"], m["fold"], "RF").assign(
            set=m["set"], clf="RF", repeat=m["repeat"], fold=m["fold"], train_set="P6A_stft", regime="R2"))
    return pd.concat(rows, ignore_index=True)


def exact(new, ref, keys=("set", "clf", "repeat", "fold")):
    """Exact equality of score and both thresholds, bound by patient ID within each unit."""
    out = []
    for kv, g in new.groupby(list(keys)):
        q = ref
        for c, v in zip(keys, kv):
            q = q[q[c] == v]
        a = g.set_index("patient_id").sort_index()
        b = q.set_index("patient_id").sort_index()
        same = (a.index.equals(b.index) and np.array_equal(a.score.values, b.score.values)
                and np.array_equal(a.thr_spec80.values, b.thr_spec80.values) and np.array_equal(a.thr_wacc.values, b.thr_wacc.values)
                and np.array_equal(a.y.values, b.y.values))
        out.append(dict(zip(keys, kv), n_new=len(a), n_ref=len(b), identical=bool(same),
                        max_abs_score_diff=float(np.max(np.abs(a.score.values - b.score.values))) if a.index.equals(b.index) else np.nan))
    return pd.DataFrame(out)


def gate_log(rows):
    p = f"{C.OUT}/gate_weka.csv"
    old = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(p, index=False)


def main():
    step = sys.argv[1]
    njvm = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    if step == "gates":
        ref = pd.read_csv(P6R1)
        units = [tuple(u) for u in C.A1["G-CODEPATH"]["retrain"]["units"]]
        new = r1("p7e_gate_r1", units, C.A1["G-CODEPATH"]["retrain"]["classifiers"], njvm)
        g2 = exact(new, ref)
        print(g2.to_string(index=False), flush=True)
        z = r2("p7e_gate_r2zero", ["P6A_stft"], njvm)
        g0 = exact(z.drop(columns=["train_set", "regime"]), ref)
        print(f"G-R2ZERO: {int(g0.identical.sum())}/{len(g0)} folds identical", flush=True)
        ok2 = bool(g2.identical.all()) and len(g2) == 12
        ok0 = bool(g0.identical.all()) and len(g0) == 25
        gate_log([dict(gate="G-CODEPATH parts 2-3", passed=ok2, detail=f"{int(g2.identical.sum())}/{len(g2)} set x classifier units identical "
                       "(scores, thr_spec80, thr_wacc) to committed p6_r1_predictions"),
                  dict(gate="G-R2ZERO", passed=ok0, detail=f"{int(g0.identical.sum())}/{len(g0)} folds: R2 with test arm A == committed R1 Arm A (RF)")])
        g2.assign(gate="G-CODEPATH").to_csv(f"{C.OUT}/gate_codepath_retrain.csv", index=False)
        check(ok2, "G-CODEPATH parts 2-3 failed")
        check(ok0, "G-R2ZERO failed")
        print("G-CODEPATH parts 2-3 passed; G-R2ZERO passed", flush=True)
    elif step == "r1":
        units = [(S, r, k) for S in R1_SETS for r in range(5) for k in range(5)]
        pred = r1("p7e_r1", units, ["RF"], njvm)
        check(len(pred) == len(R1_SETS) * 5 * len(PATIENTS) and not pred.duplicated(["set", "repeat", "patient_id"]).any(), "R1 output size")
        pred.to_csv("results/predictions/p7e_r1_predictions.csv.gz", index=False, compression=GZ)
        print("saved R1", pred.shape, flush=True)
    elif step == "repro":
        new = r1("p7e_repro", [("P7Ems28k101_stft", 0, 0)], ["RF"], njvm)
        ref = pd.read_csv("results/predictions/p7e_r1_predictions.csv.gz")
        g = exact(new, ref)
        ok = bool(g.identical.all()) and len(g) == 1
        gate_log([dict(gate="G-REPRO", passed=ok, detail="P7Ems28k101_stft r0 f0 rerun in experiments/p7e_repro == r1 output (scores, thresholds)")])
        check(ok, "G-REPRO failed")
        print("G-REPRO passed", flush=True)
    elif step == "r2":
        pred = r2("p7e_r2", SHIFT, njvm)
        check(len(pred) == len(SHIFT) * 5 * len(PATIENTS) and not pred.duplicated(["set", "repeat", "patient_id"]).any(), "R2 output size")
        pred.to_csv("results/predictions/p7e_r2_predictions.csv.gz", index=False, compression=GZ)
        print("saved R2", pred.shape, flush=True)
    else:
        raise SystemExit("usage: p7e_weka.py gates|r1|repro|r2 [NJVM]")


if __name__ == "__main__":
    main()
