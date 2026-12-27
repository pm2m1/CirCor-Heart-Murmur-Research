"""Phase 7B post-hoc diagnostics D1-D6 (NOT registered; requested after phase7b-results because every LOSO AUROC was
below 0.5). Read-only with respect to every registered script, result, lock and tag: inputs are the raw CinC files, the
Phase-7B feature files (hash-checked against results/tables/p7b/p7b_feature_hashes.sha256), the committed prediction
files and the run's ARFF/ids/pred work files in experiments/p7b_*/arff (gitignored). Diagnostic WEKA work files go to
experiments/p7b_diag/ (gitignored ARFFs); results to results/p7b_diagnostics/. Hard checks raise RuntimeError.

  D1 class mapping + in-sample RF AUROC (LOSO outer fold 0 = test training-a; training-b repeat 0 fold 0; H and PF, stft)
  D2 ID-based join of raw REFERENCE labels, feature files, fold tables, run ARFF rows, WEKA outputs and predictions
  D3 label-permutation null (LOSO outer fold 4 = test training-e, H stft, RF, 20 permutations of the training labels)
  D4 annotation timing: index range vs recording length for all annotated recordings; stft energy by H state for 10
     random eligible recordings per source; 3 overlay figures
  D5 within-source stratified 5-fold CV (recording level, StratifiedKFold seed 0) in training-a and training-e, RF stft,
     H and PF; AUROC with class-stratified percentile bootstrap CI (2000, seed 2)
  D6 source-confound probe: source predictability from PF stft (RF one-vs-rest, 5-fold); top-5 PF features (sklearn RF
     impurity importance, pooled eligible recordings) and the sign of their label association pooled vs within source;
     LOSO prevalence vs held-out mean score
usage: .venv/bin/python scripts/p7b_diag.py {d1|d2|d3|d4|d5|d6}
"""
import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p7b_common as K  # noqa: E402  (G-LOCK on import; read-only)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from ec418.weka.arff import CLASS_VALUES, CLASSIFIERS, build_runner, classpath, read_arff_header, write_arff  # noqa: E402

check = K.check
OUT = "results/p7b_diagnostics"
WORK = "experiments/p7b_diag/arff"
LOGS = f"{OUT}/logs"
ROOT = K.CFG["data"]["root"]
SRC = ["training-a", "training-b", "training-c", "training-d", "training-e", "training-f"]
RF_CLS, RF_OPT = CLASSIFIERS["RF"]
for d in (OUT, WORK, LOGS, f"{OUT}/figures"):
    os.makedirs(d, exist_ok=True)


def say(fh, *a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    fh.write(s + "\n")


def raw_reference():
    """rec_id -> (source, REFERENCE value -1/1) read directly from training-?/REFERENCE.csv."""
    rows = []
    for s in SRC:
        r = pd.read_csv(f"{ROOT}/{s}/REFERENCE.csv", header=None, names=["rec_id", "ref"])
        rows.append(r.assign(source=s))
    R = pd.concat(rows, ignore_index=True)
    check(R.rec_id.is_unique and set(R.ref) == {-1, 1}, "raw REFERENCE")
    return R.assign(y_ref=(R.ref == 1).astype(int)).set_index("rec_id")


def verify_feature_hashes():
    n = 0
    for line in open(K.CFG["outputs"]["feature_hashes"]):
        h, p = line.split()
        check(K.sha(p) == h, "feature file differs from the committed hash", p)
        n += 1
    return n


def feats(design, set_name, rep="stft"):
    df = pd.read_csv(K.feat_path(design, set_name, rep))
    return df, [c for c in df.columns if c not in K.META]


def weka(jobs, tag, njvm=6):
    """jobs: list of (name, train_arff, test_arff, out_csv). RF only. Returns {name: pred DataFrame}."""
    build_runner()
    procs = []
    for j in range(njvm):
        mine = [x for i, x in enumerate(jobs) if i % njvm == j]
        if not mine:
            continue
        jf = f"{WORK}/{tag}_jobs_{j}.tsv"
        open(jf, "w").write("\n".join("\t".join([n, a, b, o, RF_CLS, RF_OPT]) for n, a, b, o in mine) + "\n")
        log = open(f"{LOGS}/weka_{tag}_jvm{j}.log", "w")
        procs.append((subprocess.Popen(["java", "-Xmx2g", "-cp", classpath(), "WekaBatchRunner", jf], stdout=log,
                                       stderr=subprocess.STDOUT), log))
    for p, log in procs:
        rc = p.wait()
        log.close()
        check(rc == 0, "WEKA failed", tag, rc)
    return {n: pd.read_csv(o) for n, _, _, o in jobs}


def auc(y, s):
    return float(roc_auc_score(np.asarray(y).astype(int), np.asarray(s, float)))


def boot_ci(y, s, n=2000, seed=2):
    y, s = np.asarray(y).astype(int), np.asarray(s, float)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        v.append(roc_auc_score(y[idx], s[idx]))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def arff_rows(path):
    """(header lines, list of data rows as lists of strings)."""
    rows, data = [], False
    for line in open(path):
        line = line.rstrip("\n")
        if data and line:
            rows.append(line.split(","))
        elif line.strip().lower() == "@data":
            data = True
    return read_arff_header(path), rows


# ---------------------------------------------------------------------------------------------------------------- D1
def d1():
    fh = open(f"{LOGS}/d1.log", "w")
    REF = raw_reference()
    el = K.eligible_table().set_index("rec_id")
    say(fh, "D1 class mapping")
    say(fh, "raw REFERENCE.csv values per source (all training recordings / eligible recordings):")
    tab = []
    for s in SRC:
        r = REF[REF.source == s]
        e = r[r.index.isin(el.index)]
        tab.append(dict(source=s, ref_minus1_all=int((r.ref == -1).sum()), ref_plus1_all=int((r.ref == 1).sum()),
                        ref_minus1_eligible=int((e.ref == -1).sum()), ref_plus1_eligible=int((e.ref == 1).sum()),
                        prevalence_eligible=round(float((e.ref == 1).mean()), 4)))
    T = pd.DataFrame(tab)
    say(fh, T.to_string(index=False))
    T.to_csv(f"{OUT}/d1_reference_counts.csv", index=False)
    say(fh, "mapping in code: scripts/p7b_00_data_audit.py:135  y = (REFERENCE_withSQI class == 1) -> -1 -> 0, 1 -> 1;")
    say(fh, "  src/ec418/weka/arff.py:45  class string = CLASS_VALUES[int(y)] with CLASS_VALUES =", CLASS_VALUES,
        "-> 0 -> 'Absent', 1 -> 'Present'")
    say(fh, "  WekaBatchRunner.java: pos = classAttribute().indexOfValue(\"Present\"); p_present = distribution[pos];")
    say(fh, "  scripts/p7b_weka.py:110  score = pred.p_present (score = P(Present) = P(abnormal))")
    rows, mapping = [], []
    for design, base in (("loso", "experiments/p7b_loso_r1/arff/{S}_stft_r0_f0_outer_train"),
                         ("trainingb", "experiments/p7b_trainingb_r1/arff/{S}_stft_r0_f0_outer_train")):
        for S in ("H", "PF"):
            b = base.format(S=S)
            hdr, data = arff_rows(b + ".arff")
            ids = pd.read_csv(b + ".ids.csv")
            check(len(ids) == len(data), "ids rows", b)
            cls_decl = hdr[-1]
            if S == "H":
                say(fh, f"\n[{design} fold r0 f0, run ARFF {b}.arff] class declaration: {cls_decl!r} (last of {len(hdr)} attributes)")
            cstr = [r[-1] for r in data]
            m = pd.DataFrame(dict(rec_id=ids.rec_id, source=ids.source, ref=ids.rec_id.map(REF.ref), y_ids=ids.y, arff_class=cstr))
            ct = m.groupby(["source", "ref", "y_ids", "arff_class"]).size().rename("n").reset_index()
            if S == "H":
                say(fh, "REFERENCE value -> y -> ARFF class string in this training set (by source):")
                say(fh, ct.to_string(index=False))
            ok = ((m.ref == 1) == (m.arff_class == "Present")).all() and ((m.ref == -1) == (m.arff_class == "Absent")).all()
            check(ok, "D1: class string does not follow REFERENCE", b)
            mapping.append(ct.assign(design=design, set=S))
            # WEKA probability column: run pred file of the same fold, outer test: p_present > 0.5 <-> pred Present
            pr = pd.read_csv(b.replace("_outer_train", "_outer_RF.pred.csv"))
            agree = float(((pr.p_present > 0.5) == (pr.pred == "Present")).mean())
            rows.append(dict(design=design, set=S, n_train=len(data), prevalence=float((m.ref == 1).mean()),
                             runpred_p_present_vs_pred_agreement=agree, train_arff=b + ".arff"))
    pd.concat(mapping).to_csv(f"{OUT}/d1_class_mapping.csv", index=False)
    jobs = [(f"{r['design']}_{r['set']}_insample", r["train_arff"], r["train_arff"], f"{WORK}/d1_{r['design']}_{r['set']}_insample.pred.csv")
            for r in rows]
    P = weka(jobs, "d1", njvm=4)
    for r, (n, a, _, _) in zip(rows, jobs):
        pr = P[n]
        ids = pd.read_csv(a.replace(".arff", ".ids.csv"))
        check(len(pr) == len(ids) and (pr.actual.map({"Present": 1, "Absent": 0}).values == ids.y.values).all(), "D1 alignment")
        r["insample_auroc_RF"] = auc(ids.y, pr.p_present)
        r["insample_auroc_RF_with_1_minus_p"] = auc(ids.y, 1 - pr.p_present)
    D = pd.DataFrame(rows)
    say(fh, "\nin-sample RF (trained and scored on the same outer training set):")
    say(fh, D.drop(columns="train_arff").to_string(index=False))
    D.to_csv(f"{OUT}/d1_insample.csv", index=False)
    check((D.insample_auroc_RF > 0.95).all(), "D1: in-sample AUROC <= 0.95", D.insample_auroc_RF.tolist())
    say(fh, "D1 pass: in-sample AUROC > 0.95 for H and PF in both designs")
    return D


# ---------------------------------------------------------------------------------------------------------------- D2
def d2():
    fh = open(f"{LOGS}/d2.log", "w")
    REF = raw_reference()
    say(fh, f"D2 join check (ID-based). feature files verified against committed hashes: {verify_feature_hashes()}")
    el = K.eligible_table()
    out = []

    def rec(kind, name, n, dup, ymis, srcmis, extra=""):
        out.append(dict(kind=kind, name=name, rows=n, duplicated_keys=dup, y_mismatch_vs_REFERENCE=ymis,
                        source_mismatch=srcmis, note=extra))
        check(dup == 0 and ymis == 0 and srcmis == 0, "D2 mismatch", kind, name, dup, ymis, srcmis)

    # feature files
    for p in sorted(glob.glob("data/interim/p7b/features/*/rec_features_*.csv")):
        df = pd.read_csv(p, usecols=K.META)
        rec("features", p, len(df), int(df.rec_id.duplicated().sum()), int((df.y.values != df.rec_id.map(REF.y_ref).values).sum()),
            int((df.source.values != df.rec_id.map(REF.source).values).sum()))
    # eligibility and fold tables
    rec("eligibility", K.CFG["data"]["eligibility"], len(el), int(el.rec_id.duplicated().sum()),
        int((el.y.values != el.rec_id.map(REF.y_ref).values).sum()), int((el.source.values != el.rec_id.map(REF.source).values).sum()))
    for design in ("loso", "trainingb"):
        ft = K.folds(design)
        key = ["repeat", "fold", "rec_id"]
        src = ft.source if "source" in ft else pd.Series("training-b", index=ft.index)
        rec("folds", design, len(ft), int(ft.duplicated(key).sum()), int((ft.y.values != ft.rec_id.map(REF.y_ref).values).sum()),
            int((src.values != ft.rec_id.map(REF.source).values).sum()))
    # predictions
    for p in sorted(glob.glob("results/predictions/p7b_*.csv.gz")):
        df = pd.read_csv(p)
        key = ["rec_id", "set", "clf", "repeat", "fold"] + (["train_set"] if "train_set" in df else [])
        rec("predictions", p, len(df), int(df.duplicated(key).sum()), int((df.y.values != df.rec_id.map(REF.y_ref).values).sum()),
            int((df.source.values != df.rec_id.map(REF.source).values).sum()))
        if "loso" in p:
            per = df.groupby(["set", "clf"] + (["train_set"] if "train_set" in df else [])).rec_id.agg(["size", "nunique"])
            check((per["size"] == len(el)).all() and (per["nunique"] == len(el)).all(), "D2: LOSO set does not score every eligible recording once", p)
    # run ARFF rows vs feature files by rec_id; WEKA output rows vs predictions by rec_id
    L1 = pd.read_csv("results/predictions/p7b_loso_r1_predictions.csv.gz")
    T1 = pd.read_csv("results/predictions/p7b_trainingb_r1_predictions.csv.gz")
    arf = []
    for design, pred, splits in (("loso", L1, [(0, k) for k in range(6)]), ("trainingb", T1, [(0, k) for k in range(5)])):
        for S in ("H", "PF", "S"):
            F, cols = feats(design, S)
            F = F.set_index("rec_id")
            for r, k in splits:
                for part in ("outer_train", "outer_test"):
                    b = f"experiments/p7b_{design}_r1/arff/{S}_stft_r{r}_f{k}_{part}"
                    hdr, data = arff_rows(b + ".arff")
                    ids = pd.read_csv(b + ".ids.csv")
                    check(len(ids) == len(data) and ids.rec_id.is_unique, "ids", b)
                    check([h.split()[1] for h in hdr[:-1]] == cols, "ARFF attribute order differs from feature columns", b)
                    X = np.array([[float(v) for v in row[:-1]] for row in data])
                    ref = F.loc[ids.rec_id, cols].to_numpy(float)
                    nfeat = int((X != ref).any(axis=1).sum())
                    ncls = int((np.array([CLASS_VALUES.index(row[-1]) for row in data]) != ids.rec_id.map(REF.y_ref).values).sum())
                    nsc = np.nan
                    if part == "outer_test":
                        pr = pd.read_csv(b.replace("_outer_test", "_outer_RF.pred.csv"))
                        check((pr.row.values == np.arange(len(pr))).all(), "pred row order", b)
                        got = ids.assign(p=pr.p_present.values).set_index("rec_id").p
                        q = pred[(pred.set == f"{S}_stft") & (pred.clf == "RF") & (pred.repeat == r) & (pred.fold == k)].set_index("rec_id").score
                        check(set(q.index) == set(got.index), "prediction IDs differ from the ARFF ids", b)
                        nsc = int((np.abs(q.loc[got.index].values - got.values) > 5e-11).sum())
                    arf.append(dict(design=design, set=S, repeat=r, fold=k, part=part, rows=len(data), feature_rows_differing=nfeat,
                                    class_mismatch_vs_REFERENCE=ncls, score_mismatch_pred_vs_gz=nsc))
                    check(nfeat == 0 and ncls == 0 and (nsc == 0 or part == "outer_train"), "D2 ARFF/score mismatch", b, nfeat, ncls, nsc)
    O = pd.DataFrame(out)
    A = pd.DataFrame(arf)
    O.to_csv(f"{OUT}/d2_table_joins.csv", index=False)
    A.to_csv(f"{OUT}/d2_arff_joins.csv", index=False)
    say(fh, O.assign(name=O.name.str.replace("data/interim/p7b/features/", "")).to_string(index=False))
    say(fh, A.to_string(index=False))
    say(fh, f"D2 pass: {len(O)} tables, {len(A)} ARFF files: 0 duplicated keys, 0 label / source mismatches vs raw REFERENCE.csv, "
            f"0 ARFF feature rows differing from the feature files by rec_id, 0 WEKA-output vs .csv.gz score mismatches")
    return O, A


# ---------------------------------------------------------------------------------------------------------------- D3
def d3(n_perm=20):
    fh = open(f"{LOGS}/d3.log", "w")
    F, cols = feats("loso", "H")
    F = F.set_index("rec_id")
    ft = K.folds("loso")
    g = ft[ft.fold == 4]
    tr, te = g[g.role == "train"], g[g.role == "test"]
    check(set(te.source) == {"training-e"}, "fold 4 test source")
    b = f"{WORK}/d3_H_stft_f4"
    write_arff(f"{b}_test.arff", F.loc[te.rec_id], te.y.values, "d3_test", cols)
    write_arff(f"{b}_train_orig.arff", F.loc[tr.rec_id], tr.y.values, "H_stft_train", cols)
    same = open(f"{b}_train_orig.arff").read().split("@data")[1] == open("experiments/p7b_loso_r1/arff/H_stft_r0_f4_outer_train.arff").read().split("@data")[1]
    check(same, "D3: rebuilt training ARFF data differ from the run ARFF")
    jobs = [("orig", f"{b}_train_orig.arff", f"{b}_test.arff", f"{WORK}/d3_orig.pred.csv")]
    for i in range(n_perm):
        yp = np.random.default_rng(1000 + i).permutation(tr.y.values)
        write_arff(f"{b}_train_perm{i:02d}.arff", F.loc[tr.rec_id], yp, f"d3_perm{i}", cols)
        jobs.append((f"perm{i:02d}", f"{b}_train_perm{i:02d}.arff", f"{b}_test.arff", f"{WORK}/d3_perm{i:02d}.pred.csv"))
    P = weka(jobs, "d3", njvm=7)
    rows = [dict(run=n, test_auroc=auc(te.y.values, P[n].p_present)) for n, *_ in jobs]
    D = pd.DataFrame(rows)
    D.to_csv(f"{OUT}/d3_permutation_null.csv", index=False)
    pm = D[D.run != "orig"].test_auroc
    say(fh, "D3 label-permutation null: LOSO outer fold 4 (train a,b,c,d,f; test training-e), H stft, WEKA RF; training labels "
            "permuted (default_rng(1000+i).permutation), test labels unchanged")
    say(fh, f"n_train {len(tr)} (abnormal {int(tr.y.sum())}), n_test {len(te)} (abnormal {int(te.y.sum())})")
    say(fh, D.to_string(index=False))
    say(fh, f"unpermuted test AUROC {D.test_auroc.iloc[0]:.4f}; permuted: mean {pm.mean():.4f}, sd {pm.std(ddof=1):.4f}, "
            f"min {pm.min():.4f}, max {pm.max():.4f}; share of permutations below the unpermuted value {(pm < D.test_auroc.iloc[0]).mean():.2f}")
    n1, n0 = int(te.y.sum()), int((te.y == 0).sum())
    hm = np.sqrt((0.25 + (n1 - 1) * (1 / 3 - 0.25) + (n0 - 1) * (1 / 3 - 0.25)) / (n1 * n0))
    say(fh, f"sampling SD of a fixed, label-independent score's AUROC on this test set (Hanley-McNeil at A = 0.5, n1 {n1}, n0 {n0}): "
            f"{hm:.4f}; observed SD across permutations / this value = {pm.std(ddof=1) / hm:.1f}")
    return D


# ---------------------------------------------------------------------------------------------------------------- D4
def d4():
    from ec418.data import cinc2016 as C
    from ec418.preprocessing.signal import load_wav, preprocess
    from ec418.wavelets.bands import column_labels, stft_energy_map
    fh = open(f"{LOGS}/d4.log", "w")
    FS, HOP = K.CFG["pipeline"]["fs"], K.CFG["pipeline"]["hop_samples"]
    R = pd.read_csv(K.CFG["data"]["recordings"])
    R = R[R.has_H].set_index("rec_id")
    say(fh, "D4 annotation timing")
    say(fh, "documentation (PhysioNet challenge-2016 1.0.0 annotations/hand_corrected/readme.txt and springer_alg/readme.txt): "
            "two columns, 'column 1: start point of each state', 'column 2: state name (S1, systole, S2 and diastole in turn)', "
            "'Sample rate: 2,000 Hz'; hand-corrected only: noisy segment '(N' start, 'N)' end. The unit of column 1 (sample index) "
            "and 1- vs 0-based indexing are not stated. Main page: 'All recordings have been resampled to 2,000 Hz'.")
    say(fh, "code: src/ec418/data/cinc2016.py rows_to_segments: t = (i - 1) / fs with fs = 2000 (1-based sample index at 2 kHz); "
            "column centre (k*16 + 8)/2000 s (bands.column_labels); stft frame m centred at sample m*16+32 placed at column m+2 "
            f"(bands.stft_energy_map). recordings.csv fs: {sorted(R.fs.unique().tolist())}")
    # index range and state durations, all annotated recordings
    rng_rows = []
    for rid, r in R.iterrows():
        for ann, p in (("H", f"{ROOT}/annotations/hand_corrected/{r.source}_StateAns/{rid}_StateAns.mat"),
                       ("S", f"{ROOT}/annotations/springer_alg/{r.source}-Aut/{rid}_StateAns0.mat")):
            rows = C.read_state_ans(p)
            seg, _ = C.rows_to_segments(rows, int(r.n_samples), FS)
            idx = np.array([i for i, _ in rows])
            dur = {c: np.median(seg[seg[:, 2] == c, 1] - seg[seg[:, 2] == c, 0]) * 1000 if (seg[:, 2] == c).any() else np.nan for c in (1, 2, 3, 4)}
            rng_rows.append(dict(rec_id=rid, source=r.source, ann=ann, n_samples=int(r.n_samples), min_idx=int(idx.min()),
                                 max_idx=int(idx.max()), max_idx_over_n=idx.max() / r.n_samples,
                                 med_S1_ms=dur[1], med_sys_ms=dur[2], med_S2_ms=dur[3], med_dia_ms=dur[4]))
    IR = pd.DataFrame(rng_rows)
    IR.to_csv(f"{OUT}/d4_annotation_index_range.csv", index=False)
    S = IR.groupby(["source", "ann"]).agg(recordings=("rec_id", "size"), min_idx=("min_idx", "min"),
                                          share_max_idx_le_n=("max_idx_over_n", lambda v: float((v <= 1).mean())),
                                          median_max_idx_over_n=("max_idx_over_n", "median"),
                                          med_S1_ms=("med_S1_ms", "median"), med_sys_ms=("med_sys_ms", "median"),
                                          med_S2_ms=("med_S2_ms", "median"), med_dia_ms=("med_dia_ms", "median")).reset_index()
    S.to_csv(f"{OUT}/d4_annotation_index_summary.csv", index=False)
    say(fh, "\nannotation index range vs recording length (samples at 2 kHz) and median state durations (ms), all annotated recordings:")
    say(fh, S.round(3).to_string(index=False))
    # energy by state
    el = K.eligible_table()
    rng = np.random.default_rng(4)
    pick = sorted(sum([sorted(rng.choice(el[el.source == s].rec_id.values, 10, replace=False).tolist()) for s in SRC], []))
    er = []
    keep = {}
    for rid in pick:
        r = R.loc[rid]
        h = C.read_state_ans(f"{ROOT}/annotations/hand_corrected/{r.source}_StateAns/{rid}_StateAns.mat")
        seg, noise = C.rows_to_segments(h, int(r.n_samples), FS)
        x2 = preprocess(load_wav(f"{ROOT}/{r.source}/{rid}.wav", expected_fs=FS), FS, FS, 25.0, 900.0)
        E = stft_energy_map(x2, FS, 4)
        lab = column_labels(seg, E.shape[1], HOP, FS)
        valid = ~np.isnan(E).any(axis=0)
        tot = np.nansum(E, axis=0)
        m = {n: float(tot[(lab == c) & valid].mean()) for n, c in (("S1", 1), ("sys", 2), ("S2", 3), ("dia", 4))}
        er.append(dict(rec_id=rid, source=r.source, y=int(r.y), **{f"E_{k}": v for k, v in m.items()}))
        keep[rid] = (x2, seg, noise, r)
    ER = pd.DataFrame(er)
    ER["S1_gt_sys"], ER["S1_gt_dia"] = ER.E_S1 > ER.E_sys, ER.E_S1 > ER.E_dia
    ER["S2_gt_sys"], ER["S2_gt_dia"] = ER.E_S2 > ER.E_sys, ER.E_S2 > ER.E_dia
    ER["all4"] = ER[["S1_gt_sys", "S1_gt_dia", "S2_gt_sys", "S2_gt_dia"]].all(axis=1)
    ER.to_csv(f"{OUT}/d4_state_energy_per_recording.csv", index=False)
    SE = ER.groupby("source").agg(n=("rec_id", "size"), E_S1=("E_S1", "mean"), E_sys=("E_sys", "mean"), E_S2=("E_S2", "mean"),
                                  E_dia=("E_dia", "mean"), S1_gt_sys=("S1_gt_sys", "sum"), S1_gt_dia=("S1_gt_dia", "sum"),
                                  S2_gt_sys=("S2_gt_sys", "sum"), S2_gt_dia=("S2_gt_dia", "sum"), all4=("all4", "sum")).reset_index()
    SE.to_csv(f"{OUT}/d4_state_energy_by_source.csv", index=False)
    say(fh, "\nmean total stft energy per column (sum over 16 bands; z-scored signal) by H state, 10 random eligible recordings per "
            "source (default_rng(4)); counts = recordings (of 10) where the inequality holds:")
    say(fh, SE.round(3).to_string(index=False))
    say(fh, f"overall: all four inequalities hold in {int(ER.all4.sum())}/{len(ER)} recordings")
    # figures: three recordings (first normal of training-a, first abnormal of training-a, first normal of training-e)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {1: "#2a6fdb", 2: "#e0e0e0", 3: "#d9480f", 4: "#f5f5f5"}
    nm = {1: "S1", 2: "systole", 3: "S2", 4: "diastole"}
    figs = [ER[(ER.source == "training-a") & (ER.y == 0)].rec_id.iloc[0], ER[(ER.source == "training-a") & (ER.y == 1)].rec_id.iloc[0],
            ER[(ER.source == "training-e") & (ER.y == 0)].rec_id.iloc[0]]
    for rid in figs:
        x2, seg, noise, r = keep[rid]
        t0 = seg[0, 0]
        t1 = t0 + 3.0
        fig, ax = plt.subplots(figsize=(11, 3.2))
        for s, e, c in seg:
            if e > t0 and s < t1:
                ax.axvspan(max(s, t0), min(e, t1), color=col[int(c)], alpha=0.35 if c in (1, 3) else 0.6, lw=0)
        n = np.arange(int(t0 * 2000), int(t1 * 2000))
        ax.plot(n / 2000, x2[n], color="#222222", lw=0.6)
        for c in (1, 2, 3, 4):
            ax.plot([], [], color=col[c], lw=8, alpha=0.5, label=nm[c])
        ax.legend(loc="upper right", ncol=4, frameon=False, fontsize=8)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("preprocessed PCG (z)")
        ax.set_title(f"{rid} ({r.source}, {'abnormal' if r.y == 1 else 'normal'}): waveform with hand-corrected (H) states", fontsize=10)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        fig.savefig(f"{OUT}/figures/d4_overlay_{rid}.png", dpi=130)
        plt.close(fig)
    say(fh, "figures:", ", ".join(f"{OUT}/figures/d4_overlay_{r}.png" for r in figs))
    return S, SE


# ---------------------------------------------------------------------------------------------------------------- D5
def d5():
    fh = open(f"{LOGS}/d5.log", "w")
    say(fh, "D5 within-source stratified 5-fold CV (recording level; StratifiedKFold(5, shuffle=True, random_state=0)), WEKA RF, stft")
    jobs, meta = [], []
    for src in ("training-a", "training-e"):
        for S in ("H", "PF"):
            F, cols = feats("loso", S)
            F = F[F.source == src].reset_index(drop=True)
            for k, (itr, ite) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(F, F.y)):
                b = f"{WORK}/d5_{src}_{S}_f{k}"
                write_arff(f"{b}_train.arff", F.iloc[itr].set_index("rec_id"), F.y.values[itr], f"{b}_train", cols)
                write_arff(f"{b}_test.arff", F.iloc[ite].set_index("rec_id"), F.y.values[ite], f"{b}_test", cols)
                jobs.append((f"{src}|{S}|{k}", f"{b}_train.arff", f"{b}_test.arff", f"{b}_RF.pred.csv"))
                meta.append(F.iloc[ite][["rec_id", "group", "y"]].assign(source=src, set=S, fold=k))
    P = weka(jobs, "d5", njvm=7)
    oof = []
    for (n, *_), m in zip(jobs, meta):
        pr = P[n]
        check(len(pr) == len(m) and (pr.actual.map({"Present": 1, "Absent": 0}).values == m.y.values).all(), "D5 alignment", n)
        oof.append(m.assign(score=pr.p_present.values))
    O = pd.concat(oof, ignore_index=True)
    O.to_csv(f"{OUT}/d5_oof_scores.csv", index=False)
    rows = []
    for (src, S), g in O.groupby(["source", "set"]):
        lo, hi = boot_ci(g.y, g.score)
        fold_auc = [auc(h.y, h.score) for _, h in g.groupby("fold")]
        multi = int(g.group.duplicated(keep=False).sum())
        rows.append(dict(source=src, set=S, n=len(g), abnormal=int(g.y.sum()), auroc=auc(g.y, g.score), ci95_lo=lo, ci95_hi=hi,
                         fold_auroc_min=min(fold_auc), fold_auroc_max=max(fold_auc), recordings_in_multi_recording_groups=multi))
    D = pd.DataFrame(rows)
    D.to_csv(f"{OUT}/d5_within_source_cv.csv", index=False)
    say(fh, D.round(4).to_string(index=False))
    return D


# ---------------------------------------------------------------------------------------------------------------- D6
def d6():
    from sklearn.ensemble import RandomForestClassifier
    fh = open(f"{LOGS}/d6.log", "w")
    F, cols = feats("loso", "PF")
    say(fh, "D6 source-confound probe (PF stft, all 2,871 eligible recordings)")
    # (a) source predictability: WEKA RF one-vs-rest, StratifiedKFold(5, seed 0) on source
    jobs, meta = [], []
    skf = list(StratifiedKFold(5, shuffle=True, random_state=0).split(F, F.source))
    for src in SRC:
        yb = (F.source == src).astype(int).values
        for k, (itr, ite) in enumerate(skf):
            b = f"{WORK}/d6_src_{src}_f{k}"
            write_arff(f"{b}_train.arff", F.iloc[itr].set_index("rec_id"), yb[itr], f"{b}_train", cols)
            write_arff(f"{b}_test.arff", F.iloc[ite].set_index("rec_id"), yb[ite], f"{b}_test", cols)
            jobs.append((f"{src}|{k}", f"{b}_train.arff", f"{b}_test.arff", f"{b}_RF.pred.csv"))
            meta.append((src, ite, yb[ite]))
    P = weka(jobs, "d6", njvm=7)
    sc = {s: np.full(len(F), np.nan) for s in SRC}
    for (n, *_), (src, ite, yt) in zip(jobs, meta):
        check((P[n].actual.map({"Present": 1, "Absent": 0}).values == yt).all(), "D6 alignment", n)
        sc[src][ite] = P[n].p_present.values
    SP = pd.DataFrame([dict(source=s, n=int((F.source == s).sum()), ovr_auroc=auc(F.source == s, sc[s])) for s in SRC])
    M = np.column_stack([sc[s] for s in SRC])
    acc = float((np.array(SRC)[M.argmax(axis=1)] == F.source.values).mean())
    SP.to_csv(f"{OUT}/d6_source_predictability.csv", index=False)
    say(fh, "(a) source from PF features, out-of-fold one-vs-rest AUROC (WEKA RF, 5-fold stratified on source):")
    say(fh, SP.round(4).to_string(index=False))
    say(fh, f"macro OvR AUROC {SP.ovr_auroc.mean():.4f}; argmax accuracy {acc:.4f} (majority-class rate {F.source.value_counts(normalize=True).max():.4f})")
    # (b) top-5 PF features for the class label and the sign of their association, pooled vs within source
    rf = RandomForestClassifier(n_estimators=300, random_state=1, n_jobs=-1).fit(F[cols].values, F.y.values)
    imp = pd.Series(rf.feature_importances_, index=cols).sort_values(ascending=False)
    top = imp.index[:5].tolist()
    rows = []
    for c in top:
        r = dict(feature=c, importance=float(imp[c]), pooled_auroc=auc(F.y, F[c]))
        for s in SRC:
            g = F[F.source == s]
            r[s] = auc(g.y, g[c]) if g.y.nunique() == 2 else np.nan
        r["sources_opposite_sign_to_pooled"] = int(sum(np.sign(r[s] - 0.5) == -np.sign(r["pooled_auroc"] - 0.5) for s in SRC))
        rows.append(r)
    TP = pd.DataFrame(rows)
    TP.to_csv(f"{OUT}/d6_top5_pf_sign.csv", index=False)
    say(fh, "\n(b) top-5 PF features (sklearn RandomForestClassifier(300, random_state=1) impurity importance, label y, pooled); "
            "feature AUROC for abnormal (> 0.5: higher value in abnormal) pooled and within each source:")
    say(fh, TP.round(3).to_string(index=False))
    # (c) prevalence vs held-out mean score in LOSO (RF, H and PF, stft)
    L1 = pd.read_csv("results/predictions/p7b_loso_r1_predictions.csv.gz")
    ft = K.folds("loso")
    rows = []
    for s in SRC:
        k = int(ft[(ft.role == "test") & (ft.source == s)].fold.iloc[0])
        tr = ft[(ft.fold == k) & (ft.role == "train")]
        r = dict(test_source=s, fold=k, test_prevalence=float(F[F.source == s].y.mean()), train_prevalence=float(tr.y.mean()))
        for S in ("H", "PF"):
            d = L1[(L1.set == f"{S}_stft") & (L1.clf == "RF") & (L1.source == s)]
            r[f"{S}_mean_score"] = float(d.score.mean())
            r[f"{S}_within_source_auroc"] = auc(d.y, d.score)
        g = F[F.source == s]
        r["pos_neg_pairs"] = int(g.y.sum() * (g.y == 0).sum())
        rows.append(r)
    PV = pd.DataFrame(rows)
    PV["pair_share"] = PV.pos_neg_pairs / PV.pos_neg_pairs.sum()
    PV.to_csv(f"{OUT}/d6_loso_prevalence.csv", index=False)
    say(fh, "\n(c) LOSO RF stft: held-out prevalence, training prevalence, mean held-out score, within-source AUROC and the "
            "source's share of within-source positive-negative pairs (= its weight in the stratified AUROC):")
    say(fh, PV.round(4).to_string(index=False))
    for S in ("H", "PF"):
        w = float((PV.pair_share * PV[f"{S}_within_source_auroc"]).sum())
        wx = float((PV.pair_share * PV[f"{S}_within_source_auroc"])[PV.test_source != "training-e"].sum()
                   / PV.pair_share[PV.test_source != "training-e"].sum())
        say(fh, f"{S}: pair-weighted mean of the per-source AUROCs (= stratified AUROC) {w:.4f}; without training-e {wx:.4f}")
    return SP, TP, PV


if __name__ == "__main__":
    {"d1": d1, "d2": d2, "d3": d3, "d4": d4, "d5": d5, "d6": d6}[sys.argv[1]]()
