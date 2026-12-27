"""Post-hoc audit (not registered; requested after phase7b-closed): every place where WEKA output rows are attached to
IDs by row position, verified from the saved work files by ID, not only by class.

Positional attach sites (WEKA output row i -> ids sidecar row i):
  Phase 5, 6 (R1), 7A (R1): scripts/06_run_patient_level_weka.py:178-181   (tags p5, p6_r1, p7_r1)
  Phase 6 R2:  scripts/p6_weka_cross.py:92 -> ec418.weka.cross.read_scores   (tag p6_r2)
  Phase 7A R2: scripts/p7_weka_cross.py:97 -> ec418.weka.cross.read_scores   (tag p7_r2)
  Phase 7B:    scripts/p7b_weka.py:107-110 (p7b_loso_r1, p7b_trainingb_r1, p7b_loso_repro);
               scripts/p7b_weka_cross.py:69 -> read_scores (p7b_loso_r2, p7b_trainingb_r2)
Each of them guards only row count and class equality (actual vs y).

For every job in experiments/<tag>/jobs_*.tsv (train ARFF, test ARFF, output):
  (1) ids <-> ARFF: test-ARFF data row i (features parsed exactly) equals the feature source's row for ids.id[i]
      (CirCor phases: scripts/06 patient_matrix(set, patients, r, k) rebuilt from data/interim; Phase 7B: the feature
      file indexed by rec_id); ARFF class string i equals ids.y[i]; attribute names equal the feature columns.
  (2) output <-> ARFF: output rows = ARFF rows, column `row` = 0..n-1, `actual` equals ARFF class i, score not missing.
  (3) output <-> committed predictions (outer jobs only): the score attached to ids.id[i] equals the committed
      prediction of that ID (exact float equality; keys id, set, clf, repeat, fold[, train_set]).
Rows whose feature vector occurs more than once in the same test ARFF are counted (a swap among identical inputs
cannot change a score). Any mismatch is reported; the script exits 1 if any mismatch is found.
usage: .venv/bin/python scripts/audit_weka_row_joins.py [NPROC] -> results/tables/weka_join_audit/*.csv,
       results/logs/weka_join_audit.log
"""
import glob
import importlib.util
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ec418.weka.arff import CLASS_VALUES, _safe  # noqa: E402

TAGS = {"p5": "Phase 5", "p6_r1": "Phase 6", "p6_r2": "Phase 6", "p7_r1": "Phase 7A", "p7_r2": "Phase 7A",
        "p7b_loso_r1": "Phase 7B", "p7b_trainingb_r1": "Phase 7B", "p7b_loso_repro": "Phase 7B",
        "p7b_loso_r2": "Phase 7B", "p7b_trainingb_r2": "Phase 7B"}
COMMITTED = {"p5": "results/predictions/p5_predictions.csv", "p6_r1": "results/predictions/p6_r1_predictions.csv",
             "p6_r2": "results/predictions/p6_r2_predictions.csv", "p7_r1": "results/predictions/p7_r1_predictions.csv",
             "p7_r2": "results/predictions/p7_r2_predictions.csv",
             "p7b_loso_r1": "results/predictions/p7b_loso_r1_predictions.csv.gz",
             "p7b_trainingb_r1": "results/predictions/p7b_trainingb_r1_predictions.csv.gz",
             "p7b_loso_repro": "results/predictions/p7b_loso_repro_predictions.csv.gz",
             "p7b_loso_r2": "results/predictions/p7b_loso_r2_predictions.csv.gz",
             "p7b_trainingb_r2": "results/predictions/p7b_trainingb_r2_predictions.csv.gz"}
R2 = {"p6_r2", "p7_r2", "p7b_loso_r2", "p7b_trainingb_r2"}
OUT = "results/tables/weka_join_audit"
_W06 = None
_P7B = None


def w06():
    global _W06
    if _W06 is None:
        spec = importlib.util.spec_from_file_location("W06", "scripts/06_run_patient_level_weka.py")
        _W06 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_W06)
    return _W06


def p7b():
    global _P7B
    if _P7B is None:
        import p7b_common
        _P7B = p7b_common
    return _P7B


def parse_arff(path):
    """(relation, attribute names without class, X float array with NaN for '?', class strings)."""
    names, rel, data = [], None, []
    with open(path) as f:
        for line in f:
            if rel is None and line.lower().startswith("@relation"):
                rel = line.split(None, 1)[1].strip()
            elif line.lower().startswith("@attribute"):
                names.append(line.split()[1])
            elif line.strip().lower() == "@data":
                break
        for line in f:
            if line.strip():
                data.append(line.rstrip("\n").split(","))
    check_cls = names[-1] == "class"
    if not check_cls:
        raise RuntimeError(f"{path}: class attribute not last")
    X = np.array([[np.nan if v == "?" else float(v) for v in row[:-1]] for row in data], float).reshape(len(data), len(names) - 1)
    return rel, names[:-1], X, [row[-1] for row in data]


def jobs_of(tag):
    rows = []
    for jf in sorted(glob.glob(f"experiments/{tag}/jobs_*.tsv")):
        for line in open(jf):
            if line.strip():
                name, tr, te, out = line.rstrip("\n").split("\t")[:4]
                S, clf, r, k, part = name.split("|")
                rows.append(dict(tag=tag, job=name, set=S, clf=clf, repeat=int(r), fold=int(k), part=part, train=tr,
                                 test=te, out=out))
    return pd.DataFrame(rows)


def expected_matrix(tag, test_set, r, k, cache):
    """Feature source indexed by ID, columns in feature order."""
    if tag.startswith("p7b_"):
        design = "trainingb" if "trainingb" in tag else "loso"
        key = (design, test_set)
        if key not in cache:
            K = p7b()
            df = pd.read_csv(K.feat_path(design, *test_set.rsplit("_", 1)))
            cache[key] = df.set_index("rec_id")[[c for c in df.columns if c not in K.META]]
        return cache[key]
    W = w06()
    fs = W.fold_specific(test_set)
    key = (test_set, r, k) if fs else (test_set,)
    if key not in cache:
        if "patients" not in cache:
            ft = pd.read_csv("configs/folds_patient_level.csv")
            cache["patients"] = ft[["patient_id", "subject_id", "y"]].drop_duplicates().sort_values("patient_id").reset_index(drop=True)
        cache[key] = W.patient_matrix(test_set, cache["patients"], r, k) if fs else W.patient_matrix(test_set, cache["patients"])
    return cache[key]


def audit_group(args):
    """All jobs of one (tag, test set): returns per-test-ARFF result rows and the outer scores by ID."""
    tag, test_set, jobs = args
    cache, res, scores = {}, [], []
    idcol = "rec_id" if tag.startswith("p7b_") else "patient_id"
    for test, g in jobs.groupby("test", sort=True):
        j0 = g.iloc[0]
        ids = pd.read_csv(test[:-5] + ".ids.csv")
        rel, names, X, cls = parse_arff(test)
        P = expected_matrix(tag, test_set, int(j0["repeat"]), int(j0["fold"]), cache)
        n = len(ids)
        name_ok = names == [_safe(c) for c in P.columns]
        E = P.loc[ids[idcol].values].to_numpy(float)
        E[~np.isfinite(E)] = np.nan
        same = (X == E) | (np.isnan(X) & np.isnan(E)) if X.shape == E.shape else np.zeros((n, 1), bool)
        feat_mis = int((~same.all(axis=1)).sum()) if X.shape == E.shape else n
        cls_mis = int((np.array([CLASS_VALUES.index(c) for c in cls]) != ids.y.values).sum()) if len(cls) == n else n
        dup = int(pd.Series([row.tobytes() for row in np.where(np.isnan(X), np.inf, X)]).duplicated(keep=False).sum())
        r = dict(tag=tag, phase=TAGS[tag], set=test_set, repeat=int(j0["repeat"]), fold=int(j0["fold"]), part=j0["part"], test_arff=test,
                 rows=n, arff_rows=len(cls), names_match=name_ok, feature_row_mismatch=feat_mis, class_mismatch=cls_mis,
                 rows_with_duplicate_feature_vector=dup, outputs=len(g), output_rows=0, output_row_index_mismatch=0,
                 output_class_mismatch=0, output_missing_score=0)
        for j in g.itertuples():
            pr = pd.read_csv(j.out)
            r["output_rows"] += len(pr)
            if len(pr) != n:
                r["output_row_index_mismatch"] += n
                continue
            r["output_row_index_mismatch"] += int((pr.row.values != np.arange(n)).sum())
            r["output_class_mismatch"] += int((pr.actual.values != np.array(cls)).sum())
            r["output_missing_score"] += int(pr.p_present.isna().sum())
            if j.part == "outer":
                tr_set = None
                if tag in R2:
                    if tag.startswith("p7b_"):
                        a, rep = j.set.rsplit("_", 1)
                        tr_set = a.split("to")[0] + "_" + rep
                    else:
                        tr_set = parse_arff_relation(j.train)
                scores.append(pd.DataFrame({"id": ids[idcol].values, "score_out": pr.p_present.values}).assign(
                    set=test_set, clf=j.clf, repeat=j.repeat, fold=j.fold, train_set=tr_set))
        res.append(r)
    return res, (pd.concat(scores, ignore_index=True) if scores else None)


def parse_arff_relation(path):
    with open(path) as f:
        for line in f:
            if line.lower().startswith("@relation"):
                rel = line.split(None, 1)[1].strip()
                if not rel.endswith("_train"):
                    raise RuntimeError(f"{path}: unexpected relation {rel}")
                return rel[: -len("_train")]
    raise RuntimeError(f"{path}: no relation")


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    os.makedirs(OUT, exist_ok=True)
    log = open("results/logs/weka_join_audit.log", "w")

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + "\n")

    say("WEKA row/ID join audit (post-hoc; read-only)")
    allres, summ = [], []
    for tag in TAGS:
        J = jobs_of(tag)
        preds_on_disk = len(glob.glob(f"experiments/{tag}/arff/*.pred.csv"))
        if tag.startswith("p7b_") and tag.endswith("r2"):
            J["test_set"] = J.set.map(lambda s: s.split("to")[1])
        else:
            J["test_set"] = J.set
        groups = [(tag, s, g) for s, g in J.groupby("test_set", sort=True)]
        with Pool(nproc) as pool:
            out = pool.map(audit_group, groups, chunksize=1)
        res = pd.DataFrame([r for rr, _ in out for r in rr])
        sc = pd.concat([s for _, s in out if s is not None], ignore_index=True)
        C = pd.read_csv(COMMITTED[tag])
        idc = "rec_id" if tag.startswith("p7b_") else "patient_id"
        key = ["id", "set", "clf", "repeat", "fold"] + (["train_set"] if tag in R2 else [])
        C = C.rename(columns={idc: "id"})
        if tag not in R2:
            sc = sc.drop(columns="train_set")
        m = sc.merge(C[key + ["score"]], on=key, how="outer", indicator=True)
        unmatched = int((m._merge != "both").sum())
        score_mis = int((m[m._merge == "both"].score_out.values != m[m._merge == "both"].score.values).sum())
        row = dict(phase=TAGS[tag], tag=tag, jobs=len(J), pred_files_on_disk=preds_on_disk, test_arffs=len(res),
                   test_rows_checked=int(res.rows.sum()), feature_row_mismatch=int(res.feature_row_mismatch.sum()),
                   class_mismatch=int(res.class_mismatch.sum()), attribute_name_mismatch_files=int((~res.names_match).sum()),
                   output_rows_checked=int(res.output_rows.sum()), output_row_index_mismatch=int(res.output_row_index_mismatch.sum()),
                   output_class_mismatch=int(res.output_class_mismatch.sum()), output_missing_score=int(res.output_missing_score.sum()),
                   committed_rows=len(C), committed_rows_checked=int((m._merge == "both").sum()), committed_unmatched=unmatched,
                   committed_score_mismatch=score_mis, rows_with_duplicate_feature_vector=int(res.rows_with_duplicate_feature_vector.sum()))
        summ.append(row)
        allres.append(res)
        say(tag, row)
    S = pd.DataFrame(summ)
    R = pd.concat(allres, ignore_index=True)
    mis_cols = ["feature_row_mismatch", "class_mismatch", "attribute_name_mismatch_files", "output_row_index_mismatch",
                "output_class_mismatch", "output_missing_score", "committed_unmatched", "committed_score_mismatch"]
    S["mismatches_total"] = S[mis_cols].sum(axis=1)
    S.to_csv(f"{OUT}/summary_by_tag.csv", index=False)
    P = S.groupby("phase", sort=False)[["jobs", "test_arffs", "test_rows_checked", "output_rows_checked", "committed_rows_checked",
                                        "mismatches_total", "rows_with_duplicate_feature_vector"]].sum().reset_index()
    P.to_csv(f"{OUT}/summary_by_phase.csv", index=False)
    bad = R[(R.feature_row_mismatch > 0) | (R.class_mismatch > 0) | (~R.names_match) | (R.output_row_index_mismatch > 0)
            | (R.output_class_mismatch > 0) | (R.output_missing_score > 0)]
    bad.to_csv(f"{OUT}/mismatching_files.csv", index=False)
    say("\nby phase:")
    say(P.to_string(index=False))
    say(f"\nfiles with any mismatch: {len(bad)}; total mismatches: {int(S.mismatches_total.sum())}")
    sys.exit(1 if len(bad) or S.mismatches_total.sum() else 0)


if __name__ == "__main__":
    main()
