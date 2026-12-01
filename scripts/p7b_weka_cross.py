"""Phase 7B regime R2 (deployed; docs/PROTOCOL_PHASE7B.md section 4 + P7B-A1) via ec418.weka.cross: per design x
representation x classifier x (repeat, outer fold), the model trained on the training arm's outer training rows (the
training ARFF is written exactly as scripts/p7b_weka.py writes it, so the fitted model is that arm's R1 model) scores the
outer test rows of each test arm, with the training arm's inner thresholds from its R1 predictions.
  LOSO:       trained on H -> H (G-R2), S (H->S), the 32 simulated arms, Sfull (P7B-A1); trained on S -> H (S->H)
  training-b: trained on H -> H (G-R2), S; trained on S -> H
usage: .venv/bin/python scripts/p7b_weka_cross.py {loso|trainingb} [NJVM] -> results/predictions/p7b_{design}_r2_predictions.csv.gz
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p7b_common as K  # noqa: E402  (G-LOCK on import)
import p7b_weka as W  # noqa: E402

import pandas as pd  # noqa: E402

from ec418.weka import cross as X  # noqa: E402
from ec418.weka.arff import CLASSIFIERS  # noqa: E402

check = K.check


def main():
    design = sys.argv[1]
    njvm = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    check(design in ("loso", "trainingb"), "design")
    arms = K.LOSO_R2_ARMS if design == "loso" else K.TB_R2_ARMS
    n_split = 6 if design == "loso" else 25
    n_exp = sum(len(v) for v in arms.values()) * 2 * 2 * n_split
    w = K.CFG["compute_estimate"]["weka_jobs"]
    check(n_exp == (w["loso_r2"] + w["loso_r2_sfull"] if design == "loso" else w["trainingb_r2"]), "R2 job count vs protocol", n_exp)
    tag = f"p7b_{design}_r2"
    ft = K.folds(design)
    if "source" not in ft.columns:
        ft = ft.assign(source="training-b")
    r1 = pd.read_csv(K.CFG["outputs"]["predictions"].replace("{design}", design).replace("{regime}", "r1"))
    wdir = f"experiments/{tag}/arff"
    os.makedirs(wdir, exist_ok=True)
    jobs, meta = [], []
    for rep in K.REPS:
        for train_arm, tests in arms.items():
            train_set = f"{train_arm}_{rep}"
            XA, feats = W.matrix(design, train_arm, rep)
            for test_arm in tests:
                test_set = f"{test_arm}_{rep}"
                XT, ft_cols = W.matrix(design, test_arm, rep)
                check(ft_cols == feats, test_set, "feature columns differ from the training arm")
                for r, k, pairs in K.splits(ft):
                    _, tr, te = pairs[0]
                    base = f"{wdir}/{train_arm}to{test_arm}_{rep}_r{r}_f{k}"
                    trf, tef = X.write_cross_pair(base, XA.loc[tr.rec_id.values], tr.y.values, XT.loc[te.rec_id.values],
                                                  te.y.values, feats, f"{train_set}_train", f"{test_set}_test")
                    ids = f"{base}_test.ids.csv"
                    te[W.IDS].to_csv(ids, index=False)
                    for Cl in K.CLFS:
                        cls, opts = CLASSIFIERS[Cl]
                        out = f"{base}_{Cl}.pred.csv"
                        jobs.append((len(jobs), X.job_line(f"{train_arm}to{test_arm}_{rep}|{Cl}|{r}|{k}|outer", trf, tef, out, cls, opts)))
                        meta.append(dict(set=test_set, train_set=train_set, clf=Cl, repeat=r, fold=k, pred=out, ids=ids))
    check(len(jobs) == n_exp, "job count", len(jobs), n_exp)
    print(f"{tag}: {len(jobs)} jobs", flush=True)
    for p in glob.glob(f"{wdir}/*.pred.csv"):
        os.remove(p)
    W.run_jobs(tag, jobs, njvm)
    rows = []
    for m in meta:
        s = X.read_scores(m["pred"], pd.read_csv(m["ids"]))
        thr = r1[r1.set == m["train_set"]]
        rows.append(X.attach_thresholds(s, thr, m["repeat"], m["fold"], m["clf"]).assign(
            set=m["set"], clf=m["clf"], repeat=m["repeat"], fold=m["fold"], train_set=m["train_set"], regime="R2"))
    pred = pd.concat(rows, ignore_index=True)[W.IDS + ["score", "set", "clf", "repeat", "fold", "thr_spec80", "thr_wacc",
                                                       "train_set", "regime"]]
    out = K.CFG["outputs"]["predictions"].replace("{design}", design).replace("{regime}", "r2")
    W.write_gz_csv(pred, out)
    print("saved", out, pred.shape)
    print("exit 0")


if __name__ == "__main__":
    main()
