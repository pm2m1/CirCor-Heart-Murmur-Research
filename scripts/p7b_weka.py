"""Phase 7B regime R1 (retrained; docs/PROTOCOL_PHASE7B.md section 4/8): per design x set x representation x classifier x
(repeat, outer fold): WEKA trains on the outer training rows and scores the outer test rows; the inner splits (LOSO:
leave-one-training-source-out; training-b: 3 subject-grouped inner folds) give out-of-fold scores from which the
thresholds thr_spec80 and thr_wacc are derived (ec418.evaluation.metrics) and attached to the outer predictions.
Recording-level rows (eligible recordings only; ids sidecars hold rec_id, source, group, y; no identifier is an attribute).
Designs: loso (35 sets) and trainingb (H, S, PF); 'repro' = H, LOSO, stft, RF and SMO trained a second time (G-REPRO).
usage: .venv/bin/python scripts/p7b_weka.py {loso|trainingb|repro} [NJVM]
       -> results/predictions/p7b_{design}_r1_predictions.csv.gz (repro: p7b_loso_repro_predictions.csv.gz)
"""
import glob
import gzip
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p7b_common as K  # noqa: E402  (G-LOCK on import)

import pandas as pd  # noqa: E402

from ec418.evaluation.metrics import threshold_for_specificity, threshold_max_weighted_accuracy  # noqa: E402
from ec418.weka.arff import CLASSIFIERS, build_runner, classpath, read_arff_header, write_arff  # noqa: E402

check = K.check
IDS = ["rec_id", "source", "group", "y"]


def matrix(design, set_name, rep):
    df = pd.read_csv(K.feat_path(design, set_name, rep)).set_index("rec_id")
    return df, [c for c in df.columns if c not in K.META]


def write_gz_csv(df, path):
    raw = path[:-3]
    df.to_csv(raw, index=False, float_format="%.17g")
    subprocess.run(["gzip", "-n", "-9", "-f", raw], check=True)


def run_jobs(tag, jobs, njvm):
    build_runner()
    procs, t0 = [], time.time()
    for j in range(njvm):
        jf = f"experiments/{tag}/jobs_{j}.tsv"
        with open(jf, "w") as f:
            f.write("\n".join(line for pi, line in jobs if pi % njvm == j) + "\n")
        log = open(f"results/logs/weka_{tag}_jvm{j}.log", "w")
        cmd = ["java", "-Xmx2g", "-cp", classpath(), "WekaBatchRunner", jf]
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
    for p, log in procs:
        rc = p.wait()
        log.close()
        check(rc == 0, f"WEKA JVM failed (rc={rc}); see results/logs/weka_{tag}_jvm*.log")
    print(f"WEKA: {len(jobs)} jobs in {time.time() - t0:.0f}s", flush=True)


def main():
    mode = sys.argv[1]
    njvm = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    check(mode in ("loso", "trainingb", "repro"), "mode")
    design = "trainingb" if mode == "trainingb" else "loso"
    if mode == "loso":
        plan, clfs, tag, n_exp = [(s, r) for s in K.LOSO_R1_SETS for r in K.REPS], K.CLFS, "p7b_loso_r1", 35 * 2 * 2 * 6 * 6
    elif mode == "trainingb":
        plan, clfs, tag, n_exp = [(s, r) for s in K.TB_R1_SETS for r in K.REPS], K.CLFS, "p7b_trainingb_r1", 3 * 2 * 2 * 25 * 4
    else:
        plan, clfs, tag, n_exp = [("H", "stft")], K.CLFS, "p7b_loso_repro", 72
    w = CFG_W = K.CFG["compute_estimate"]["weka_jobs"]
    exp_cfg = {"loso": w["loso_r1"] - 72, "trainingb": w["trainingb_r1"], "repro": 72}[mode]
    check(n_exp == exp_cfg, "job count differs from the protocol", n_exp, exp_cfg, CFG_W)
    ft = K.folds(design)
    if "source" not in ft.columns:
        ft = ft.assign(source="training-b")
    wdir = f"experiments/{tag}/arff"
    os.makedirs(wdir, exist_ok=True)
    jobs, meta, pair_idx = [], [], 0
    for set_name, rep in plan:
        S = f"{set_name}_{rep}"
        X, feats = matrix(design, set_name, rep)
        for r, k, pairs in K.splits(ft):
            for part, a, b in pairs:
                check(not set(a.group) & set(b.group), "G-GROUP", S, r, k, part)
                base = f"{wdir}/{S}_r{r}_f{k}_{part}"
                for nm, df in (("train", a), ("test", b)):
                    write_arff(f"{base}_{nm}.arff", X.loc[df.rec_id.values], df.y.values, f"{S}_{nm}", feats)
                    df[IDS].to_csv(f"{base}_{nm}.ids.csv", index=False)
                check(read_arff_header(f"{base}_train.arff") == read_arff_header(f"{base}_test.arff"), "ARFF headers", base)
                pair_idx += 1
                for Cl in clfs:
                    cls, opts = CLASSIFIERS[Cl]
                    out = f"{base}_{Cl}.pred.csv"
                    meta.append(dict(set=S, clf=Cl, repeat=r, fold=k, part=part, pred=out, ids=f"{base}_test.ids.csv"))
                    jobs.append((pair_idx, "\t".join([f"{S}|{Cl}|{r}|{k}|{part}", f"{base}_train.arff", f"{base}_test.arff", out, cls, opts])))
    check(len(jobs) == n_exp, "job count", len(jobs), n_exp)
    print(f"{tag}: {len(jobs)} jobs", flush=True)
    for p in glob.glob(f"{wdir}/*.pred.csv"):
        os.remove(p)                                       # no resume: every prediction comes from this run
    run_jobs(tag, jobs, njvm)
    M = pd.DataFrame(meta)
    rows = []
    for (S, Cl, r, k), g in M.groupby(["set", "clf", "repeat", "fold"], sort=True):
        parts = {}
        for m in g.itertuples():
            pr, ids = pd.read_csv(m.pred), pd.read_csv(m.ids)
            check(len(pr) == len(ids) and (pr.actual.map({"Present": 1, "Absent": 0}).values == ids.y.values).all()
                  and pr.p_present.notna().all(), "row/ID misalignment or missing score", m.pred)
            parts[m.part] = ids.assign(score=pr.p_present.values)
        inner = pd.concat([v for n, v in parts.items() if n.startswith("inner")])
        check(inner.rec_id.is_unique, "inner OOF not unique", S, Cl, r, k)
        t_spec = threshold_for_specificity(inner.y.values, inner.score.values, 0.80)
        t_wacc = threshold_max_weighted_accuracy(inner.y.values, inner.score.values)
        rows.append(parts["outer"].assign(set=S, clf=Cl, repeat=r, fold=k, thr_spec80=t_spec, thr_wacc=t_wacc, regime="R1"))
    pred = pd.concat(rows, ignore_index=True)
    out = ("results/predictions/p7b_loso_repro_predictions.csv.gz" if mode == "repro"
           else K.CFG["outputs"]["predictions"].replace("{design}", design).replace("{regime}", "r1"))
    write_gz_csv(pred, out)
    tim = []
    for lf in sorted(glob.glob(f"results/logs/weka_{tag}_jvm*.log")):
        for line in open(lf):
            mm = re.match(r"job (\S+) ok train=(\d+) test=(\d+) fit_s=([\d.]+) predict_s=([\d.]+)", line)
            if mm:
                S, Cl, r, k, part = mm.group(1).split("|")
                tim.append(dict(set=S, clf=Cl, repeat=int(r), fold=int(k), part=part, n_train=int(mm.group(2)),
                                n_test=int(mm.group(3)), fit_s=float(mm.group(4)), predict_s=float(mm.group(5))))
    T = pd.DataFrame(tim)
    check(len(T) == len(jobs), "timing lines", len(T), len(jobs))
    T.sort_values(["set", "clf", "repeat", "fold", "part"]).to_csv(f"results/tables/p7b/{tag}_weka_timing.csv", index=False)
    print("saved", out, pred.shape)
    print("exit 0")


if __name__ == "__main__":
    main()
