"""Phase 7D-1 run, RF part. Steps:
  build  stft energy maps once per recording, then per fold the feature files of every arm (Arm-A formulas, prefix stftA;
         phase-free: stftPF). G-LABELS (audio): REFfull and PFfull files byte-identical to the frozen P6A / P7PF files.
         G-PF: PF features on cs identical from the original and the CinC-seg labels.
  gates  G-ZERO: frozen Arm A and PF models on the full support == committed scores and thresholds, exactly
  score  frozen Arm A model (Arm-A thresholds): REFcs, DEPcs, REFes, DEPes, DEPall; frozen PF model: PFcs
  ret    RETcs = R1 on the DEPcs feature files (trained and tested on CinC-seg labels, cs); G-REPRO on repeat 0, fold 0
Outputs: results/predictions/p7d_rf_predictions.csv.gz, results/tables/p7d/run_gates_rf.csv.
usage: .venv/bin/python scripts/p7d_rf.py build|gates|score|ret
"""
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import p7d_run_common as R
from p7d_run_common import C7E, check, sha
from ec418.data.circor import load_patients, recording_table
from ec418.features import convention_mix_p7 as C7
from ec418.features import phase_shift as P
from ec418.features.extract import aligned_features
from ec418.preprocessing.signal import load_wav, preprocess
from ec418.wavelets.bands import stft_energy_map

FEAT = f"{R.INTERIM}/features"
EMAP = f"{R.INTERIM}/emap.npy"
RT = recording_table(load_patients(C7E.V5["data"]["raw"]))
META = RT[["rec_id", "patient_id", "subject_id", "location", "murmur"]]
WAV = dict(zip(RT.rec_id, RT.wav))
GF = "run_gates_rf.csv"
FROZEN = {"REFfull": "data/interim/p6/features/r{r}_f{k}/rec_features_P6A_stft.csv", "PFfull": "data/interim/p7/features/r{r}_f{k}/rec_features_P7PF_stft.csv"}
CORE = ["patient_id", "subject_id", "y", "score", "thr_spec80", "thr_wacc", "repeat", "fold"]


def index():
    z = np.load("data/interim/p7c/folds/r0_f0.npz")
    return [str(x) for x in z["rec_id"]], np.r_[0, np.cumsum(z["n_cols"])]


def emap_one(a):
    rid, o, n = a
    E = stft_energy_map(preprocess(load_wav(WAV[rid]), 4000, 2000, 25.0, 900.0), 2000, 4)
    check(E.shape == (16, n), rid, "column count")
    m = np.load(EMAP, mmap_mode="r+")
    m[o:o + n] = E.T


def build_fold(rk):
    r, k = rk
    ids, off = index()
    m = np.load(EMAP, mmap_mode="r")
    F = R.fold_labels(r, k)
    rows = {a: [] for a in list(R.ARMS) + list(R.PF_ARMS)}
    for i, rid in enumerate(ids):
        Em = np.array(m[off[i]:off[i + 1]]).T
        d = F[rid]
        check(np.array_equal(~np.isnan(Em).any(axis=0), d["valid"]), rid, "validity mask differs from the 7C cache")
        for arm, (ln, en) in R.ARMS.items():
            fx = {}
            if d["el"][en]:
                fx = aligned_features(Em, d["lab"][ln], "stftA")
                check(fx is not None and np.all(np.isfinite(list(fx.values()))), r, k, rid, arm, "features of an eligible recording")
            rows[arm].append(dict(rec_id=rid, **fx))
        for arm, (ln, en) in R.PF_ARMS.items():
            rows[arm].append(dict(rec_id=rid, **(C7.phase_free_features(Em, d["lab"][ln], "stftPF") if d["el"][en] else {})))
    os.makedirs(f"{FEAT}/r{r}_f{k}", exist_ok=True)
    h = {}
    for a, rr in rows.items():
        p = f"{FEAT}/r{r}_f{k}/rec_features_P7D{a}_stft.csv"
        META.merge(pd.DataFrame(rr), on="rec_id", how="inner").to_csv(p, index=False)
        h[a] = sha(p)
    return dict(repeat=r, fold=k, **{f"same_{a}": h[a] == sha(p.format(r=r, k=k)) for a, p in FROZEN.items()}, same_PF=h["PFcs"] == h["PFcsC"],
                eligible_cs=sum(d["el"]["cs"] for d in F.values()))


def build():
    n = R.verify_inputs()
    R.gate("G-LOCK, G-FROZEN", True, f"locks verified; {n} frozen files equal the manifests", GF)
    ids, off = index()
    np.lib.format.open_memmap(EMAP, mode="w+", dtype=np.float64, shape=(int(off[-1]), 16)).flush()
    with Pool(10) as p:
        p.map(emap_one, [(x, int(off[i]), int(off[i + 1] - off[i])) for i, x in enumerate(ids)], chunksize=32)
        B = pd.DataFrame(p.map(build_fold, [(r, k) for r in range(5) for k in range(5)], chunksize=1))
    B.to_csv(f"{R.OUT}/run_build_rf.csv", index=False)
    R.gate("G-LABELS (RF audio)", len(B) == 25 and B.same_REFfull.all() and B.same_PFfull.all(), f"rebuilt Arm-A and PF feature files byte-identical to the frozen ones: "
           f"{int(B.same_REFfull.sum())}/25 and {int(B.same_PFfull.sum())}/25 folds", GF)
    R.gate("G-PF (RF)", B.same_PF.all(), f"PF feature files on cs identical from either segmenter's labels: {int(B.same_PF.sum())}/25 folds", GF)


# ------------------------------------------------------------------ WEKA
def weka():
    import p7e_weka as W
    for a in list(R.ARMS) + list(R.PF_ARMS):
        W.W06.SETFILE[f"P7D{a}_stft"] = FEAT + "/r{r}_f{k}/rec_features_P7D" + a + "_stft.csv"
    W.W06.SETFILE["P7PF_stft"] = FROZEN["PFfull"]
    W.W06.SETFILE["P6A_stft"] = FROZEN["REFfull"]
    return W


def deployed(W, tag, train_set, ref_csv, arms):
    """R2 procedure of scripts/p6_weka_cross.py for any frozen training set, with that set's committed thresholds."""
    thr = pd.read_csv(ref_csv)
    thr = thr[(thr.set == train_set) & (thr.clf == "RF")]
    wdir = f"experiments/{tag}/arff"
    os.makedirs(wdir, exist_ok=True)
    lines, meta = [], []
    for (r, k), g in R.FT.groupby(["repeat", "outer_fold"]):
        tr, te = g[g.role == "train"], g[g.role == "test"]
        A = W.W06.patient_matrix(train_set, W.PATIENTS, r, k)
        for a in arms:
            T = W.W06.patient_matrix(f"P7D{a}_stft", W.PATIENTS, r, k)
            base = f"{wdir}/{a}_r{r}_f{k}"
            trf, tef = W.X.write_cross_pair(base, A.loc[tr.patient_id.values], tr.y.values, T.loc[te.patient_id.values], te.y.values, list(A.columns), f"{train_set}_train", f"{a}_test")
            te[["patient_id", "subject_id", "y"]].to_csv(f"{base}.ids.csv", index=False)
            lines.append((len(lines), W.X.job_line(f"{a}|RF|{r}|{k}|outer", trf, tef, f"{base}.pred.csv", *W.CLASSIFIERS["RF"])))
            meta.append((a, r, k, base))
    W.run_jobs(tag, lines, 8)
    out = [W.X.attach_thresholds(W.X.read_scores(f"{b}.pred.csv", pd.read_csv(f"{b}.ids.csv")), thr, r, k, "RF").assign(arm=a, repeat=r, fold=k) for a, r, k, b in meta]
    return pd.concat(out, ignore_index=True)[["arm"] + CORE], thr


def main(step):
    if step == "build":
        return build()
    W = weka()
    A = ("P6A_stft", "results/predictions/p6_r1_predictions.csv")
    F = ("P7PF_stft", "results/predictions/p7_r1_predictions.csv")
    if step == "gates":
        for (s, c), a in [(A, "REFfull"), (F, "PFfull")]:
            new, ref = deployed(W, f"p7d_gate_{a}", s, c, [a])
            m = new.merge(ref, on=["repeat", "fold", "patient_id"], suffixes=("", "_r"), validate="one_to_one")
            same = all((m[x] == m[f"{x}_r"]).all() for x in ["score", "thr_spec80", "thr_wacc", "y"])
            R.gate(f"G-ZERO (RF {a})", len(m) == 4370 and same, f"{int((m.score == m.score_r).sum())}/{len(m)} scores equal the committed {s} scores exactly; thresholds equal", GF)
    elif step == "score":
        P1, _ = deployed(W, "p7d_r2", *A, ["REFcs", "DEPcs", "REFes", "DEPes", "DEPall"])
        P2, _ = deployed(W, "p7d_r2pf", *F, ["PFcs"])
        pd.concat([P1, P2]).to_csv(f"{R.INTERIM}/rf_deployed.csv", index=False)
        print("deployed", len(P1) + len(P2))
    elif step == "ret":
        S = "P7DDEPcs_stft"
        new = W.r1("p7d_r1", [(S, r, k) for r in range(5) for k in range(5)], ["RF"], 8)
        rep = W.r1("p7d_repro", [(S, 0, 0)], ["RF"], 4)
        g = W.exact(rep, new)
        R.gate("G-REPRO (RF)", bool(g.identical.all()) and len(g) == 1, "RET-cs repeat 0, fold 0 rerun: scores and thresholds identical", GF)
        D = pd.concat([pd.read_csv(f"{R.INTERIM}/rf_deployed.csv"), new.assign(arm="RETcs")[["arm"] + CORE]], ignore_index=True)
        check(D.groupby("arm").size().eq(4370).all() and not D.duplicated(["arm", "repeat", "patient_id"]).any(), "output size")
        D.to_csv("results/predictions/p7d_rf_predictions.csv.gz", index=False, compression=W.GZ)
        print("saved", D.groupby("arm").size().to_dict())


if __name__ == "__main__":
    main(sys.argv[1])
