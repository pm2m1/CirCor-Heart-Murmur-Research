"""Phase 7C build: log-mel cache and per-fold labels / masks for every arm, with the build gates.

Governing protocol: docs/PROTOCOL_PHASE7C.md + amendment P7C-A1 (tag protocol-phase7c-prereg-a1). The governing lock
(configs/protocol_phase7c_lock_a1.sha256) and the folds-file hash are verified before anything else. The per-fold path up
to the E4q mask is copied unchanged from scripts/p7_run.py (Phase 7A).

Stage 1 (fold-independent): per recording, preprocessed 2 kHz signal -> log-mel frames (ec418.deep.frames.logmel) and
  Arm-A validity -> data/interim/p7c/logmel/<rec_id>.npz (gitignored).
Stage 2 (per repeat r, outer fold k): HSMM, cross-fitted decoding, detectors (gate G1), E4q selection mask, lab0; then per
  recording the selection-masked labels of every arm:
    A, SWfull (1<->3, 2<->4), SWsd (2<->4), F050k<s> (Phase-7A nested Bernoulli, p6h:<s>:<rec_id>, u < 0.5),
    G005k<s> (Phase-6 graded shift f = 0.05, p6g:0.05:<s>:<rec_id>, T_r with the Phase-6 fallback), s in 101..505.
  Gates: G-A7 (Arm-A stft feature file rebuilt from these labels is byte-identical to the Phase-7A P7A_stft hash),
  G-ELIG (CNN eligibility = Arm A features present; mask counts = phase_counts), G-SET (F050 flags = Phase-7A mix log
  sw_<s>_050; G005 offsets = Phase-6 shift log d_G05k<s>), G-PF (phase-free mask identical under every labelling),
  G-NONEMPTY (every eligible recording has non-empty S1/systole/diastole masks in every arm).
  -> data/interim/p7c/folds/r<r>_f<k>.npz (gitignored).
Outputs: results/logs/p7c_build_folds.csv, results/tables/p7c/build_gates.csv; stdout -> results/logs/p7c_build.log.
usage: NPROC=10 .venv-deep/bin/python scripts/p7c_build.py
"""
import hashlib
import json
import os
import re
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

CONFIG = "configs/protocol_phase7c.json"
_cfg0 = json.load(open(CONFIG))
LOCK = _cfg0["governing"]["lock_file"]
for _line in open(LOCK):
    _h, _p = _line.split()
    if hashlib.sha256(open(_p, "rb").read()).hexdigest() != _h:
        raise SystemExit(f"protocol lock mismatch: {_p} differs from {LOCK}")
CFG = json.load(open(CONFIG))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = CFG["data"]


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


check(hashlib.sha256(open(D["folds"], "rb").read()).hexdigest() == D["folds_sha256"], "G-FOLDS: folds file hash differs")

from ec418.data.circor import load_patients, load_segmentation, recording_table  # noqa: E402
from ec418.deep import frames as FR  # noqa: E402
from ec418.features import convention_mix_p7 as C  # noqa: E402
from ec418.features import phase_shift as P  # noqa: E402
from ec418.features import phase_shift_p6 as P6  # noqa: E402
from ec418.features.extract import aligned_features  # noqa: E402
from ec418.preprocessing.signal import load_wav, preprocess  # noqa: E402
from ec418.segmentation import lr_hsmm as H  # noqa: E402
from ec418.segmentation import spans as SP  # noqa: E402
from ec418.wavelets.bands import column_labels, stft_energy_map  # noqa: E402

FS2, HOP = CFG["pipeline"]["fs"], CFG["pipeline"]["hop_columns"]
KSEEDS = CFG["seeds"]["paired_assignment_seeds"]
G_F, MINC = 0.05, 2                                   # Phase-6 level and T_r minimum complete cycles
ROOT = "data/interim/p7c"
_g1 = re.search(r"max \|diff\| < ([0-9.eE+-]+)", CFG["gates"]["G1"])
check(_g1 is not None, "cannot parse the G1 tolerance")
G1_TOL = float(_g1.group(1))
ARMS = ["A", "SWfull", "SWsd"] + [f"F050k{s}" for s in KSEEDS] + [f"G005k{s}" for s in KSEEDS]
RT = recording_table(load_patients(D["raw"]))
FT = pd.read_csv(D["folds"])
RTB = RT[RT.patient_id.isin(FT.patient_id)]
META = RT[["rec_id", "patient_id", "subject_id", "location", "murmur"]]
REF = {}
for _line in open(D["p7a_feature_hashes"]):
    _h, _p = _line.split()
    m = re.search(r"r(\d)_f(\d)/rec_features_P7A_stft\.csv$", _p)
    if m:
        REF[(int(m.group(1)), int(m.group(2)))] = _h
check(len(REF) == 25, "Phase-7A P7A_stft reference hashes incomplete")


def logmel_job(row):
    rec_id, wav = row
    x2 = preprocess(load_wav(wav), 4000, FS2, 25.0, 900.0)
    lm = FR.logmel(x2).astype(np.float32)
    valid = FR.stft_valid(x2)
    np.savez(f"{ROOT}/logmel/{rec_id}.npz", lm=lm, valid=valid)
    return rec_id, lm.shape[0]


def load_h(rec_id):
    z = np.load(f"{D['hsmm_cache']}/{rec_id}.npz")
    return z["F"], z["ac"]


def train_hsmm(patients, seed):                    # identical to scripts/p7_run.py
    r = RT[RT.patient_id.isin(patients)]
    return H.train([load_h(x)[0] for x in r.rec_id], [load_segmentation(t) for t in r.tsv], seed=seed)


def n_keep(q, nw):
    return 0 if nw == 0 else int(min(nw, max(1, np.floor(q * nw + 0.5))))


def topk(score, k):
    sel = np.zeros(score.size, dtype=int)
    sel[np.argsort(-score, kind="stable")[:k]] = 1
    return sel


def fold_job(rk):
    r, k = rk
    t0 = time.time()
    nck = [0]

    def ck(cond, *ctx):
        nck[0] += 1
        check(cond, *ctx)

    g = FT[(FT.repeat == r) & (FT.outer_fold == k)]
    tr, te = g[g.role == "train"], g[g.role == "test"]
    inner = sorted(tr.inner_fold.unique())
    hsmm = {"outer": train_hsmm(set(tr.patient_id), 1000 * r + 10 * k)}
    assign = {p: "outer" for p in te.patient_id}
    for i, ik in enumerate(inner):
        hsmm[f"inner{int(ik)}"] = train_hsmm(set(tr[tr.inner_fold != ik].patient_id), 1000 * r + 10 * k + i + 1)
        assign.update({p: f"inner{int(ik)}" for p in tr[tr.inner_fold == ik].patient_id})
    rec = {}
    for x in RTB.itertuples():                      # same order as scripts/p7_run.py
        m = hsmm[assign[x.patient_id]]
        F, ac = load_h(x.rec_id)
        z = np.load(f"{D['window_cache']}/{x.rec_id}.npz")
        try:
            seg = H.states_to_segments(H.decode(m, F, ac)[0], int(z["n_samples"]) / FS2)
        except Exception:
            seg = np.zeros((0, 3))
        nw = z["X"].shape[0]
        X = np.column_stack([z["X"], SP.hsmm_window_confidence(H.state_probabilities(m, F), nw)])
        n_cols = int(np.ceil(int(z["n_samples"]) / HOP))
        lab0 = column_labels(seg, n_cols, HOP, FS2)
        rec[x.rec_id] = dict(patient=x.patient_id, X=X, y=z["y"], wav=x.wav, n_cols=n_cols, lab0=lab0,
                             T=P.median_cycle_cols(lab0, MINC))

    def fit_on(patients):
        ids = [i for i, v in rec.items() if v["patient"] in patients]
        return SP.fit_detector(np.vstack([rec[i]["X"] for i in ids]), np.concatenate([rec[i]["y"] for i in ids]))
    det = {"outer": fit_on(set(tr.patient_id))}
    for ik in inner:
        det[f"inner{int(ik)}"] = fit_on(set(tr[tr.inner_fold != ik].patient_id))
    saved = json.load(open(D["detector_models"].format(r=r, k=k)))   # G1
    gate = 0.0
    for n, d in det.items():
        s = saved[n]
        for a, b in [(d.lr.coef_[0], s["coef"]), ([d.lr.intercept_[0]], [s["intercept"]]), (d.scaler.mean_, s["scaler_mean"]),
                     (d.scaler.scale_, s["scaler_scale"]), ([d.threshold], [s["threshold"]])]:
            gate = max(gate, float(np.max(np.abs(np.asarray(a) - np.asarray(b)))))
    check(gate < G1_TOL, r, k, "gate G1 failed: detectors differ from E4", gate)
    trp = set(tr.patient_id)
    t_fb = float(np.median([v["T"] for v in rec.values() if v["patient"] in trp and v["T"] is not None]))

    ml = pd.read_csv(D["p7a_mix_log"], usecols=["rec_id", "repeat", "fold"] + [f"sw_{s}_050" for s in KSEEDS])
    ml = ml[(ml.repeat == r) & (ml.fold == k)].set_index("rec_id")
    sl = pd.read_csv(D["p6_shift_log"], usecols=["rec_id", "repeat", "fold"] + [f"d_G05k{s}" for s in KSEEDS])
    sl = sl[(sl.repeat == r) & (sl.fold == k)].set_index("rec_id")
    ck(len(ml) == len(rec) == len(sl), r, k, "mix log / shift log rows differ from the recordings")

    rows, ids, sel_all, labs, elig, offs = [], [], [], {a: [] for a in ARMS}, [], []
    n_elig = 0
    for rec_id, v in rec.items():
        d = det[assign[v["patient"]]]
        p = d.proba(v["X"])
        mask = SP.column_mask(topk(p, n_keep(d.train_annotated_frac, p.size)), v["n_cols"])
        lab0 = v["lab0"]
        T = v["T"] if v["T"] is not None else t_fb
        lab = {"A": P.apply_mask(lab0, mask), "SWfull": P.apply_mask(P6.swap_labels(lab0, P6.SWAP_FULL), mask),
               "SWsd": P.apply_mask(P6.swap_labels(lab0, P6.SWAP_SD), mask)}
        for s in KSEEDS:
            lf, swf = C.mix_labels(lab0, 0.5, s, rec_id, "F")
            ck(bool(swf) == bool(ml.at[rec_id, f"sw_{s}_050"]), rec_id, s, "G-SET: F050 flag differs from the Phase-7A mix log")
            lab[f"F050k{s}"] = P.apply_mask(lf, mask)
            dr = P6.graded_offset(G_F, s, rec_id, T)
            ck(int(dr) == int(sl.at[rec_id, f"d_G05k{s}"]), rec_id, s, "G-SET: G005 offset differs from the Phase-6 shift log")
            sh = P.shift_labels(lab0, dr)
            ck(np.array_equal(sh == 0, lab0 == 0), rec_id, s, "G005 moved zero positions")
            lab[f"G005k{s}"] = P.apply_mask(sh, mask)
        z = np.load(f"{ROOT}/logmel/{rec_id}.npz")
        x2 = preprocess(load_wav(v["wav"]), 4000, FS2, 25.0, 900.0)
        E = stft_energy_map(x2, FS2, 4)
        valid = ~np.isnan(E).any(axis=0)
        ck(np.array_equal(valid, z["valid"]) and z["lm"].shape[0] == v["n_cols"] == E.shape[1], rec_id, "cached validity / frames differ")
        fA = aligned_features(E, lab["A"], "stftA")
        rows.append(dict(rec_id=rec_id, **(fA or {})))
        mA = FR.phase_masks(lab["A"], valid)
        ck(FR.eligible(mA) == (fA is not None), rec_id, "G-ELIG: CNN eligibility differs from Arm A")
        ck(tuple(int(m_.sum()) for m_ in mA) == P.phase_counts(E, lab["A"]), rec_id, "G-ELIG: mask counts differ from phase_counts")
        pf0 = FR.pf_mask(lab["A"], valid)
        for a in ARMS:
            ck(np.array_equal(FR.pf_mask(lab[a], valid), pf0), rec_id, a, "G-PF: phase-free mask differs")
            if fA is not None:
                ck(all(m_.any() for m_ in FR.phase_masks(lab[a], valid)), rec_id, a, "G-NONEMPTY: empty phase mask")
        n_elig += fA is not None
        ids.append(rec_id)
        sel_all.append(mask)
        elig.append(fA is not None)
        offs.append(v["n_cols"])
        for a in ARMS:
            labs[a].append(lab[a].astype(np.int8))
    df = META.merge(pd.DataFrame(rows), on="rec_id", how="inner")
    tmp = f"{ROOT}/a7/r{r}_f{k}_rec_features_P7A_stft.csv"
    df.to_csv(tmp, index=False)
    h = hashlib.sha256(open(tmp, "rb").read()).hexdigest()
    check(h == REF[(r, k)], r, k, "G-A7 failed: rebuilt Arm-A stft features differ from Phase 7A", h)
    np.savez_compressed(f"{ROOT}/folds/r{r}_f{k}.npz", rec_id=np.array(ids), n_cols=np.array(offs), eligible=np.array(elig),
                        sel=np.concatenate(sel_all), **{f"lab_{a}": np.concatenate(labs[a]) for a in ARMS})
    return dict(repeat=r, fold=k, recordings=len(rec), eligible=n_elig, detector_max_abs_diff=gate, g1_pass=gate < G1_TOL,
                a7_sha256=h, a7_pass=True, n_checks=nck[0], seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    for dd in ["logmel", "folds", "a7"]:
        os.makedirs(f"{ROOT}/{dd}", exist_ok=True)
    t0 = time.time()
    n = int(os.environ.get("NPROC", "10"))
    with Pool(n) as p:
        lm = p.map(logmel_job, list(zip(RTB.rec_id, RTB.wav)), chunksize=16)
    print(f"stage 1: log-mel for {len(lm)} recordings, {sum(c for _, c in lm)} frames, {time.time() - t0:.0f} s", flush=True)
    jobs = [(r, k) for r in range(5) for k in range(5)]
    with Pool(n) as p:
        res = p.map(fold_job, jobs, chunksize=1)
    R = pd.DataFrame(res)
    R.to_csv("results/logs/p7c_build_folds.csv", index=False)
    gates = pd.DataFrame([dict(gate="G-FOLDS", passed=True, detail="folds sha256 equals the JSON"),
                          dict(gate="G1", passed=bool(R.g1_pass.all()), detail=f"max abs diff {R.detector_max_abs_diff.max():.3g}, 25 folds"),
                          dict(gate="G-A7", passed=bool(R.a7_pass.all()), detail="25/25 rebuilt P7A_stft files byte-identical to Phase 7A"),
                          dict(gate="G-ELIG, G-SET, G-PF, G-NONEMPTY", passed=True, detail=f"{int(R.n_checks.sum())} explicit checks, no failure")])
    os.makedirs("results/tables/p7c", exist_ok=True)
    gates.to_csv("results/tables/p7c/build_gates.csv", index=False)
    print(R.to_string(index=False))
    print(gates.to_string(index=False))
    print(f"build done in {time.time() - t0:.0f} s")
    sys.exit(0 if gates.passed.all() else 1)
