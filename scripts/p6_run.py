"""Phase 6 build: graded shifts, consistent swaps and half swaps of the automatic phase labels on the E4q-selected audio.

Governing protocol: docs/PROTOCOL_V5_PREREG.md + amendment P6-A1 (tag protocol-v5-prereg-a1). The governing lock
(configs/protocol_v5_lock_a1.sha256) and the folds-file hash are verified before anything else; parameters come from
configs/protocol_v5.json. Kept in code, identical to scripts/p5_run.py / p3_g2_run.py (G1 and G-A check the pipeline):
the HSMM seed formula, preprocessing/wavelet constants and the "<rep>A" feature prefix (checked against the JSON).

Per outer fold (r, k) exactly as scripts/p5_run.py up to the E4q mask, then per recording and representation:
  A          lab0 -> mask -> aligned_features (coverage minimum)                        -> P6A_<rep>
  G_f,k      lab0 -> shift_labels(lab0, s_r*max(1, round(f T_r))) -> mask -> aligned_stats -> P6G<code>k<seed>_<rep>
  SW_sd      lab0 -> swap 2<->4 -> mask -> aligned_stats                                  -> P6SWsd_<rep>
  SW_full    lab0 -> swap 1<->3, 2<->4 -> mask -> aligned_stats                           -> P6SWfull_<rep>
  SW_half_k  lab0 -> SW_full swap if u(p6h:k:rec) < 0.5 -> mask -> aligned_stats          -> P6SWhalfk<seed>_<rep>
Every arm other than A has features exactly where A has. Every invariant (section 1.6) is an explicit check raising
RuntimeError; aligned_stats' zero-phase ValueError is re-raised as RuntimeError. Gate G1 is a hard failure.
Outputs: features (JSON outputs.features), shift_log, support_audit, build_folds (large-log rule: gzip -n -9 > 50 MB).
usage: NPROC=10 .venv/bin/python scripts/p6_run.py 0,1,2,3,4
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import zlib
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

CONFIG = "configs/protocol_v5.json"


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


_cfg0 = json.load(open(CONFIG))
LOCK = _cfg0["governing"]["lock_file"]
for _line in open(LOCK):
    _h, _p = _line.split()
    if hashlib.sha256(open(_p, "rb").read()).hexdigest() != _h:
        raise SystemExit(f"protocol lock mismatch: {_p} differs from {LOCK}")
CFG = json.load(open(CONFIG))
D = CFG["data"]
_fs = hashlib.sha256(open(D["folds"], "rb").read()).hexdigest()
check(_fs.startswith(D["folds_sha256_prefix"]), "folds file hash differs from the JSON", _fs[:8])

from ec418.data.circor import load_patients, load_segmentation, recording_table
from ec418.features import phase_shift as P
from ec418.features import phase_shift_p6 as P6
from ec418.features.extract import MIN_DIA_COLUMNS, MIN_S1_COLUMNS, MIN_SYS_COLUMNS, aligned_features
from ec418.preprocessing.signal import load_wav, preprocess
from ec418.segmentation import lr_hsmm as H
from ec418.segmentation import spans as SP
from ec418.wavelets.bands import column_labels, stft_energy_map, wpd_energy_map

PL, AR = CFG["pipeline"], CFG["arms"]
FS2, HOP = PL["fs"], PL["hop_columns"]
OUT = CFG["weka"]["feature_root"]
LEVELS, GSEEDS, GTAG = AR["G"]["levels"], AR["G"]["seeds"], AR["G"]["rng_tag"]
HSEEDS, HTAG = AR["SW_half"]["seeds"], AR["SW_half"]["rng_tag"]
SWSD = {int(a): b for a, b in AR["SW_sd"]["mapping"].items()}
SWFULL = {int(a): b for a, b in AR["SW_full"]["mapping"].items()}
MINC = CFG["T_r"]["min_complete_cycles"]
G1_TOL = CFG["gates"]["G1"]["max_abs_diff_lt"]
REPS = [CFG["representations"]["primary"]] + CFG["representations"]["secondary"]
CMIN = (MIN_S1_COLUMNS, MIN_SYS_COLUMNS, MIN_DIA_COLUMNS)   # aligned_features' coverage minimum (eligibility)
check(SWSD == P6.SWAP_SD and SWFULL == P6.SWAP_FULL, "swap mappings differ from the JSON")
check(GTAG == "p6g" and HTAG == "p6h" and AR["SW_half"]["seed_string"] == "p6h:{seed}:{rec_id}", "seed-string tags differ")
check(all(AR[a]["prefix"] == "{rep}A" for a in ["A", "G", "SW_sd", "SW_full", "SW_half"]), "prefixes differ from the JSON")

GARMS = [(f, s, f"P6G{P6.level_code(f)}k{s}") for f in LEVELS for s in GSEEDS]
HARMS = [(s, f"P6SWhalfk{s}") for s in HSEEDS]
ARMS = ["P6A"] + [a for _, _, a in GARMS] + ["P6SWsd", "P6SWfull"] + [a for _, a in HARMS]
check(len(ARMS) == CFG["weka"]["sets_per_rep"] and len(ARMS) * len(REPS) == CFG["weka"]["sets_total"], "set count")
CORRUPT = ARMS[1:]
RT = recording_table(load_patients(D["raw"]))
FT = pd.read_csv(D["folds"])
RTB = RT[RT.patient_id.isin(FT.patient_id)]
META = RT[["rec_id", "patient_id", "subject_id", "location", "murmur"]]


def large_log_limit():
    m = re.search(r"larger than (\d+) MB", CFG["large_log_rule"])
    check(m is not None and "plus .gz" in CFG["large_log_rule"], "cannot parse large_log_rule")
    return int(m.group(1)) * 1_000_000


def write_table(df, path, **kw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path + ".gz"):
        os.remove(path + ".gz")
    df.to_csv(path, index=False, **kw)
    if os.path.getsize(path) > large_log_limit():
        subprocess.run(["gzip", "-n", "-9", path], check=True)
        check(os.path.exists(path + ".gz") and not os.path.exists(path), path, "compression failed")


def load_h(rec_id):
    z = np.load(f"{D['hsmm_cache']}/{rec_id}.npz")
    return z["F"], z["ac"]


def train_hsmm(patients, seed):                    # identical to scripts/21, 26, 29, p3_g2_run, p5_run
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
    n_checks = [0]

    def ck(cond, *ctx):
        n_checks[0] += 1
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
    for x in RTB.itertuples():                      # same order as scripts/26, p3_g2_run, p5_run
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
        rec[x.rec_id] = dict(patient=x.patient_id, murmur=x.murmur, X=X, y=z["y"], wav=x.wav, n_cols=n_cols, lab0=lab0,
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

    rows = {(a, rep): [] for a in ARMS for rep in REPS}
    slog, saud = [], []
    n_fallback = 0
    for rec_id, v in rec.items():
        d = det[assign[v["patient"]]]
        p = d.proba(v["X"])
        mask = SP.column_mask(topk(p, n_keep(d.train_annotated_frac, p.size)), v["n_cols"])
        p2 = d.proba(v["X"])                         # independent recomputation of the selection mask (check below)
        mask_ref = SP.column_mask(topk(p2, n_keep(d.train_annotated_frac, p2.size)), v["n_cols"])
        lab0 = v["lab0"]
        labA = P.apply_mask(lab0, mask)
        T, fb = (v["T"], False) if v["T"] is not None else (t_fb, True)
        n_fallback += fb
        role = "test" if assign[v["patient"]] == "outer" else "train"
        lab, used = {}, {"P6A": mask}
        sl = dict(rec_id=rec_id, patient_id=v["patient"], murmur=v["murmur"], repeat=r, fold=k, role=role, T_r=T, fallback=fb)
        for f, s, a in GARMS:
            mag = P6.graded_magnitude(f, T)
            dr = P6.graded_offset(f, s, rec_id, T, GTAG)
            u = float(np.random.default_rng(zlib.crc32(f"{GTAG}:{f}:{s}:{rec_id}".encode())).random())
            ck(mag >= 1 and dr == (-1 if u < 0.5 else 1) * mag, rec_id, a, "graded offset differs from the recomputed draw")
            sh = P.shift_labels(lab0, dr)
            ck(np.array_equal(sh == 0, lab0 == 0), rec_id, a, "zero positions moved")
            ck(sorted(sh[sh != 0]) == sorted(lab0[lab0 != 0]), rec_id, a, "label multiset changed")
            used[a] = mask
            lab[a] = P.apply_mask(sh, used[a])
            ck(np.array_equal(lab[a] != 0, labA != 0), rec_id, a, "selected-and-labelled set differs")
            sl[f"d_{a[2:]}"] = dr
            sl[f"res_{a[2:]}"] = P.agreement(labA, lab[a])[0]
        swfull = P6.swap_labels(lab0, SWFULL)
        for a, sw, mp in [("P6SWsd", P6.swap_labels(lab0, SWSD), SWSD), ("P6SWfull", swfull, SWFULL)]:
            ck(np.array_equal(sw == 0, lab0 == 0) and np.array_equal(P6.swap_labels(sw, mp), lab0)
               and all(int((sw == b).sum()) == int((lab0 == a_).sum()) for a_, b in mp.items()), rec_id, a, "swap invariant")
            used[a] = mask
            lab[a] = P.apply_mask(sw, used[a])
            sl[f"res_{a[2:]}"] = P.agreement(labA, lab[a])[0]
        for s, a in HARMS:
            hl, sel = P6.half_swap_labels(lab0, s, rec_id, HTAG)
            ck(np.array_equal(hl, swfull if sel else lab0), rec_id, a, "half swap invariant")
            used[a] = mask
            lab[a] = P.apply_mask(hl, used[a])
            sl[f"swapped_{a[2:]}"] = sel
            sl[f"res_{a[2:]}"] = P.agreement(labA, lab[a])[0]
        ck(set(used) == set(ARMS) and all(np.array_equal(m_, mask_ref) for m_ in used.values())
           and np.array_equal(labA, P.apply_mask(lab0, mask_ref)), rec_id, "selection mask differs from the recomputed mask")
        slog.append(sl)
        x2 = preprocess(load_wav(v["wav"]), 4000, FS2, 25.0, 900.0)
        maps = {"stft": stft_energy_map(x2, FS2, 4), "wpd": wpd_energy_map(x2, "db4", 4)}
        for rep in REPS:
            E = maps[rep]
            ck(E.shape[1] == v["n_cols"], rec_id, rep, "column count differs")
            pa = AR["A"]["prefix"].format(rep=rep)
            fA = aligned_features(E, labA, pa)
            cA = P.phase_counts(E, labA)
            ck((fA is not None) == (cA[0] >= CMIN[0] and cA[1] >= CMIN[1] and cA[2] >= CMIN[2]), rec_id, rep, "coverage rule")
            rows[("P6A", rep)].append(dict(rec_id=rec_id, **(fA or {})))
            valid = ~np.isnan(E).any(axis=0)
            supA = P.effective_support(E, labA)
            au = dict(rec_id=rec_id, repeat=r, fold=k, role=role, rep=rep, A_has_features=fA is not None,
                      n_selected=int(mask.sum()), sup_A=int(supA.sum()), A_s1=cA[0], A_sys=cA[1], A_dia=cA[2])
            for a in CORRUPT:
                c = P6.support_change(labA, lab[a], valid)
                au[f"sup_{a[2:]}"] = c["sup_b"]
                au[f"jac_{a[2:]}"] = c["jaccard"]
                au[f"minph_{a[2:]}"] = min(P.phase_counts(E, lab[a]))
                if a == "P6SWsd":
                    ck(c["identical"] and np.array_equal(P.effective_support(E, lab[a]), supA), rec_id, rep,
                       "SW_sd effective support differs from A")
                if fA is not None:
                    try:
                        fx = P.aligned_stats(E, lab[a], pa)
                    except ValueError as e:
                        raise RuntimeError((rec_id, rep, a, "zero-column phase in an eligible recording", str(e)))
                    ck(fx.keys() == fA.keys(), rec_id, rep, a, "feature names differ")
                    ck(np.all(np.isfinite(list(fx.values()))), rec_id, rep, a, "non-finite feature")
                else:
                    fx = {}
                rows[(a, rep)].append(dict(rec_id=rec_id, **fx))
            saud.append(au)
    out = f"{OUT}/r{r}_f{k}"
    os.makedirs(out, exist_ok=True)
    miss = {}
    for (a, rep), rr in rows.items():
        df = META.merge(pd.DataFrame(rr), on="rec_id", how="inner")
        df.to_csv(f"{out}/rec_features_{a}_{rep}.csv", index=False)
        fc = [c for c in df.columns if c not in META.columns]
        miss[(a, rep)] = df[fc].isna().all(axis=1).values
    for rep in REPS:
        for a in ARMS:
            ck(np.array_equal(miss[(a, rep)], miss[("P6A", rep)]), r, k, a, rep, "missingness differs")
    return dict(repeat=r, fold=k, recordings=len(rec), detector_max_abs_diff_vs_e4=gate, gate_pass=gate < G1_TOL,
                T_fallback_value=t_fb, n_fallback=n_fallback, n_no_features_stft=int(miss[("P6A", "stft")].sum()),
                n_no_features_wpd=int(miss[("P6A", "wpd")].sum()), invariants_pass=n_checks[0] > 0,
                n_invariant_checks=n_checks[0], seconds=time.time() - t0), slog, saud


if __name__ == "__main__":
    jobs = [(r, k) for r in map(int, sys.argv[1].split(",")) for k in range(5)]
    with Pool(int(os.environ.get("NPROC", "2"))) as p:
        res = p.map(fold_job, jobs, chunksize=1)
    R = pd.DataFrame([x[0] for x in res])
    R.to_csv(CFG["outputs"]["build_folds"], index=False)
    write_table(pd.DataFrame([row for x in res for row in x[1]]), CFG["outputs"]["shift_log"], float_format="%.6g")
    write_table(pd.DataFrame([row for x in res for row in x[2]]), CFG["outputs"]["support_audit"], float_format="%.6g")
    print(R.to_string(index=False))
    check(bool(R.invariants_pass.all()) and bool(R.gate_pass.all()), "invariants or G1 failed")
    print("invariants pass for every recording, fold, level and seed:", bool(R.invariants_pass.all()))
    print("G1 detectors identical to E4:", bool(R.gate_pass.all()))
