"""Phase 5 build: correct vs misaligned cardiac-phase labels on the same E4q-selected audio.

Governing protocol: docs/PROTOCOL_V4_PREREG.md + amendments P5-A1, P5-A2 (tag protocol-v4-prereg-a2). Every parameter is read
from configs/protocol_v4.json after the sha256 hashes in the governing lock file are verified.

Per outer fold (r, k) exactly as scripts/p3_g2_run.py (same HSMM models/seeds, cross-fitting, detectors, row order,
E4q selection, energy maps), then per recording and representation (stft, wpd):
  A        lab0 -> E4q mask -> aligned_features (coverage minimum)                  -> P5A_<rep>
  B_seed   lab0 -> zero-preserving shift by d_r -> E4q mask -> aligned_stats         -> P5B<seed>_<rep>
  S_seed   lab0 -> rotate values along {1,2,4} positions by d'_r -> E4q mask -> aligned_stats -> P5S<seed>_<rep>
  C        Arm-A labels -> pooled_features on S1/systole/diastole columns           -> P5C_<rep>
B, S and C have features exactly where A has features (P5-A1 item 1). Every invariant of section 1.3 and P5-A2 is
asserted (S effective support identical to A; no zero-column phase; finite features).
Outputs data/interim/p5/features/r<r>_f<k>/rec_features_<SET>.csv (gitignored), results/tables/p5/shift_log.csv,
results/tables/p5/phase_counts.csv, results/tables/p5/support_audit.csv, results/logs/p5_build_folds.csv.
usage: NPROC=10 .venv/bin/python scripts/p5_run.py 0,1,2,3,4
"""
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

GOVERNING_LOCK = "configs/protocol_v4_lock_a2.sha256"


def verify_lock(lock=GOVERNING_LOCK):
    for line in open(lock):
        h, path = line.split()
        if hashlib.sha256(open(path, "rb").read()).hexdigest() != h:
            raise SystemExit(f"protocol lock mismatch: {path} differs from {lock}")


verify_lock()
CFG = json.load(open("configs/protocol_v4.json"))

from ec418.data.circor import load_patients, load_segmentation, recording_table
from ec418.features import phase_shift as P
from ec418.features.extract import aligned_features
from ec418.preprocessing.signal import load_wav, preprocess
from ec418.segmentation import lr_hsmm as H
from ec418.segmentation import spans as SP
from ec418.wavelets.bands import column_labels, stft_energy_map, wpd_energy_map

D = CFG["data"]
DATA, HCACHE, WCACHE = D["raw"], D["hsmm_cache"], D["window_cache"]
OUT = CFG["weka"]["feature_root"]
FS2, HOP = CFG["pipeline"]["fs"], CFG["pipeline"]["hop_columns"]
SEEDS = CFG["shift"]["seeds"]
U = tuple(CFG["shift"]["u_range"])
MINC = CFG["shift"]["min_complete_cycles"]
TOL = CFG["shift"]["offset_bound_tolerance_positions"]
US = tuple(CFG["shift_S"]["u_range"])
MINC_S = CFG["shift_S"]["min_complete_cycles"]
TOL_S = CFG["shift_S"]["offset_bound_tolerance_positions"]
CMIN = CFG["coverage"]["minimum"]
G1_TOL = CFG["gates"]["G1"]["max_abs_diff_lt"]
REPS = [CFG["representations"]["primary"]] + CFG["representations"]["secondary"]
PREFIX = {"stft": ("stftA", "stftC"), "wpd": ("wpdA", "wpdC")}
assert set(REPS) == set(PREFIX) and len(SEEDS) == CFG["shift"]["K"]
RT = recording_table(load_patients(DATA))
FT = pd.read_csv(D["folds"])
RTB = RT[RT.patient_id.isin(FT.patient_id)]
META = RT[["rec_id", "patient_id", "subject_id", "location", "murmur"]]
ARMS = ["P5A"] + [f"P5B{s}" for s in SEEDS] + [f"P5S{s}" for s in SEEDS] + ["P5C"]
assert sorted(f"{a}_{r}" for a in ARMS for r in REPS) == sorted(CFG["weka"]["sets"])


def load_h(rec_id):
    z = np.load(f"{HCACHE}/{rec_id}.npz")
    return z["F"], z["ac"]


def train_hsmm(patients, seed):                    # identical to scripts/21, 26, 29, p3_g2_run
    r = RT[RT.patient_id.isin(patients)]
    return H.train([load_h(x)[0] for x in r.rec_id], [load_segmentation(t) for t in r.tsv], seed=seed)


def n_keep(q, nw):
    return 0 if nw == 0 else int(min(nw, max(1, np.floor(q * nw + 0.5))))


def topk(score, k):
    sel = np.zeros(score.size, dtype=int)
    sel[np.argsort(-score, kind="stable")[:k]] = 1
    return sel


def passes(c):
    return c[0] >= CMIN["s1"] and c[1] >= CMIN["systole"] and c[2] >= CMIN["diastole"]


def fold_job(rk):
    r, k = rk
    t0 = time.time()
    g = FT[(FT.repeat == r) & (FT.outer_fold == k)]
    tr, te = g[g.role == "train"], g[g.role == "test"]
    inner = sorted(tr.inner_fold.unique())
    hsmm = {"outer": train_hsmm(set(tr.patient_id), 1000 * r + 10 * k)}
    assign = {p: "outer" for p in te.patient_id}
    for i, ik in enumerate(inner):
        hsmm[f"inner{int(ik)}"] = train_hsmm(set(tr[tr.inner_fold != ik].patient_id), 1000 * r + 10 * k + i + 1)
        assign.update({p: f"inner{int(ik)}" for p in tr[tr.inner_fold == ik].patient_id})
    rec = {}
    for x in RTB.itertuples():                      # same order as scripts/26 and p3_g2_run
        m = hsmm[assign[x.patient_id]]
        F, ac = load_h(x.rec_id)
        z = np.load(f"{WCACHE}/{x.rec_id}.npz")
        try:
            seg = H.states_to_segments(H.decode(m, F, ac)[0], int(z["n_samples"]) / FS2)
        except Exception:
            seg = np.zeros((0, 3))
        nw = z["X"].shape[0]
        X = np.column_stack([z["X"], SP.hsmm_window_confidence(H.state_probabilities(m, F), nw)])
        n_cols = int(np.ceil(int(z["n_samples"]) / HOP))
        lab0 = column_labels(seg, n_cols, HOP, FS2)
        rec[x.rec_id] = dict(patient=x.patient_id, murmur=x.murmur, seg=seg, X=X, y=z["y"], wav=x.wav, n_cols=n_cols,
                             lab0=lab0, T=P.median_cycle_cols(lab0, MINC), Ts=P.median_support_cycle(lab0, MINC_S))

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
    # T_r fallback: median T_r of this fold's training-patient recordings with >= MINC complete cycles
    trp = set(tr.patient_id)
    t_fb = float(np.median([v["T"] for v in rec.values() if v["patient"] in trp and v["T"] is not None]))
    ts_fb = float(np.median([v["Ts"] for v in rec.values() if v["patient"] in trp and v["Ts"] is not None]))

    rows = {(a, rep): [] for a in ARMS for rep in REPS}
    slog, pcnt, saud = [], [], []
    n_fallback = n_fallback_s = 0
    for rec_id, v in rec.items():
        d = det[assign[v["patient"]]]
        p = d.proba(v["X"])
        sel = topk(p, n_keep(d.train_annotated_frac, p.size))
        mask = SP.column_mask(sel, v["n_cols"])
        lab0 = v["lab0"]
        labA = P.apply_mask(lab0, mask)
        T, fb = (v["T"], False) if v["T"] is not None else (t_fb, True)
        n_fallback += fb
        Ts, fbs = (v["Ts"], False) if v["Ts"] is not None else (ts_fb, True)
        n_fallback_s += fbs
        is124 = np.isin(lab0, P.ARM_A_LABELS)
        role = "test" if assign[v["patient"]] == "outer" else "train"
        labB, labS = {}, {}
        for s in SEEDS:
            dr = P.offset(s, rec_id, T, U)
            sh = P.shift_labels(lab0, dr)
            # ---- section 1.3 invariants (hard failures)
            assert np.array_equal(sh == 0, lab0 == 0), (rec_id, s, "zero positions moved")
            assert sorted(sh[sh != 0]) == sorted(lab0[lab0 != 0]), (rec_id, s, "label multiset changed")
            assert 0.2 * T - TOL <= dr <= 0.8 * T + TOL, (rec_id, s, "offset out of bounds")
            lb = P.apply_mask(sh, mask)
            assert np.array_equal(lb != 0, labA != 0), (rec_id, s, "selected-and-labelled set differs")
            labB[s] = lb
            ds = P.offset(s, rec_id, Ts, US, tag="p5s")
            ss = P.rotate_support(lab0, ds)
            assert np.array_equal(ss == 0, lab0 == 0) and np.array_equal(ss == 3, lab0 == 3), (rec_id, s, "S moved S2/zero")
            assert sorted(ss[ss != 0]) == sorted(lab0[lab0 != 0]), (rec_id, s, "S label multiset changed")
            assert 0.2 * Ts - TOL_S <= ds <= 0.8 * Ts + TOL_S, (rec_id, s, "S offset out of bounds")
            ls_ = P.apply_mask(ss, mask)
            labS[s] = ls_
            res, cha, nsup = P.agreement(labA, lb)
            sup124 = np.isin(labA, P.ARM_A_LABELS)
            slog.append(dict(rec_id=rec_id, patient_id=v["patient"], murmur=v["murmur"], repeat=r, fold=k, role=role,
                             seed=s, T_r=T, fallback=fb, d_r=dr, residual=res, chance=cha, n_support=nsup,
                             residual_B_124=float((lb[sup124] == labA[sup124]).mean()) if sup124.any() else np.nan,
                             Ts_r=Ts, fallback_S=fbs, ds_r=ds,
                             residual_S_124=float((ls_[sup124] == labA[sup124]).mean()) if sup124.any() else np.nan))
        x2 = preprocess(load_wav(v["wav"]), 4000, FS2, 25.0, 900.0)
        maps = {"stft": stft_energy_map(x2, FS2, 4), "wpd": wpd_energy_map(x2, "db4", 4)}
        for rep in REPS:
            E = maps[rep]
            assert E.shape[1] == v["n_cols"], (rec_id, rep, "column count differs from ceil(n_samples/16)")
            pa, pc = PREFIX[rep]
            fA = aligned_features(E, labA, pa)
            cA = P.phase_counts(E, labA)
            cnt = dict(rec_id=rec_id, patient_id=v["patient"], repeat=r, fold=k, role=role, rep=rep, A_has_features=fA is not None,
                       A_s1=cA[0], A_sys=cA[1], A_dia=cA[2], A_pass=passes(cA))
            assert (fA is not None) == passes(cA), (rec_id, rep, "coverage rule mismatch")
            rows[("P5A", rep)].append(dict(rec_id=rec_id, **(fA or {})))
            fC = P.pooled_features(E, labA, pc) if fA else {}
            assert np.all(np.isfinite(list(fC.values()))), (rec_id, rep, "non-finite C feature")
            rows[("P5C", rep)].append(dict(rec_id=rec_id, **fC))
            supA = P.effective_support(E, labA)
            for s in SEEDS:
                cB = P.phase_counts(E, labB[s])
                cnt.update({f"B{s}_s1": cB[0], f"B{s}_sys": cB[1], f"B{s}_dia": cB[2], f"B{s}_pass": passes(cB)})
                cS = P.phase_counts(E, labS[s])
                supB = P.effective_support(E, labB[s])
                supS = P.effective_support(E, labS[s])
                assert np.array_equal(supS, supA), (rec_id, rep, s, "S effective support differs from A")
                inter, union = int((supA & supB).sum()), int((supA | supB).sum())
                saud.append(dict(rec_id=rec_id, repeat=r, fold=k, role=role, rep=rep, seed=s, A_has_features=fA is not None,
                                 n_selected=int(mask.sum()), sup_A=int(supA.sum()), sup_B=int(supB.sum()), sup_S=int(supS.sum()),
                                 inter_AB=inter, union_AB=union, jaccard_AB=inter / union if union else np.nan,
                                 B_s1=cB[0], B_sys=cB[1], B_dia=cB[2], S_s1=cS[0], S_sys=cS[1], S_dia=cS[2]))
                if fA is not None:
                    fB = P.aligned_stats(E, labB[s], pa)      # raises (hard failure) if a shifted phase has 0 columns
                    fS = P.aligned_stats(E, labS[s], pa)
                    assert fB.keys() == fA.keys() == fS.keys()
                    assert np.all(np.isfinite(list(fB.values()))) and np.all(np.isfinite(list(fS.values()))), (rec_id, rep, s, "non-finite")
                else:
                    fB, fS = {}, {}
                rows[(f"P5B{s}", rep)].append(dict(rec_id=rec_id, **fB))
                rows[(f"P5S{s}", rep)].append(dict(rec_id=rec_id, **fS))
            pcnt.append(cnt)
    out = f"{OUT}/r{r}_f{k}"
    os.makedirs(out, exist_ok=True)
    miss = {}
    for (a, rep), rr in rows.items():
        df = META.merge(pd.DataFrame(rr), on="rec_id", how="inner")
        df.to_csv(f"{out}/rec_features_{a}_{rep}.csv", index=False)
        fc = [c for c in df.columns if c not in META.columns]
        miss[(a, rep)] = df[fc].isna().all(axis=1).values
    for rep in REPS:                                 # identical missingness pattern across arms
        for a in ARMS:
            assert np.array_equal(miss[(a, rep)], miss[("P5A", rep)]), (r, k, a, rep, "missingness differs")
    return dict(repeat=r, fold=k, recordings=len(rec), detector_max_abs_diff_vs_e4=gate, gate_pass=gate < G1_TOL,
                T_fallback_value=t_fb, n_fallback=n_fallback, Ts_fallback_value=ts_fb, n_fallback_S=n_fallback_s, n_no_features_stft=int(miss[("P5A", "stft")].sum()),
                n_no_features_wpd=int(miss[("P5A", "wpd")].sum()), invariants_pass=True,
                seconds=time.time() - t0), slog, pcnt, saud


if __name__ == "__main__":
    jobs = [(r, k) for r in map(int, sys.argv[1].split(",")) for k in range(5)]
    with Pool(int(os.environ.get("NPROC", "2"))) as p:
        res = p.map(fold_job, jobs, chunksize=1)
    R = pd.DataFrame([x[0] for x in res])
    R.to_csv("results/logs/p5_build_folds.csv", index=False)
    os.makedirs("results/tables/p5", exist_ok=True)
    pd.DataFrame([row for x in res for row in x[1]]).to_csv(CFG["outputs"]["shift_log"], index=False, float_format="%.6g")
    pd.DataFrame([row for x in res for row in x[2]]).to_csv(CFG["outputs"]["phase_counts"], index=False)
    pd.DataFrame([row for x in res for row in x[3]]).to_csv(CFG["outputs"]["support_audit"], index=False, float_format="%.6g")
    print(R.to_string(index=False))
    print("invariants (section 1.3 and P5-A2) pass for every recording, fold and seed:", bool(R.invariants_pass.all()))
    print("G1 detectors identical to E4:", bool(R.gate_pass.all()))
