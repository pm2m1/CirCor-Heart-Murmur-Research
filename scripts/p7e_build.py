"""Phase 7E build (docs/PROTOCOL_PHASE7E.md + P7E-A1): new shift arms, E1 measures, quality signals, gate rebuilds.

Per outer fold (r, k), exactly as scripts/p6_run.py up to the E4q mask (same HSMM training and seeds, same decode, same
detectors, gate G1 against results/logs/e4_models), then per recording, stft only:
  gate sets (G-CODEPATH, P7E-A1): P6A_stft, P6SWsd_stft, P6G05k{101..505}_stft, P6G40k303_stft (written exactly as
      scripts/p6_run.py writes them)
  new arms: P7EG30k*, P7EG50k* (Phase-6 graded scheme, p6g seed strings), P7Ems28k*, P7Ems56k* (E2, p7e:ms seed strings)
      lab0 -> shift -> mask -> aligned_stats where A has features
  P7EQ_stft: quality signals q1-q11 of each row's own decode (Arm-A eligibility); P7EQnoHR_stft: without q3, q4
      (descriptive addition with the run approval)
  E1 measures (outer-test rows only): reference .tsv vs lab0 on jointly labelled columns; S1/S2 onsets within 150 ms
  lab0 and T_r of every recording -> data/interim/p7e/lab0/r{r}_f{k}.npz (used by E5 and E6)
G-LABELS: selection mask == 7C cache sel; masked A, SW_sd, SW_full and G005 labels == 7C cache exactly; T_r, Phase-6
offsets and residual agreement == Phase-6 shift log. After the build (main): G-CODEPATH parts 1 and 4, the E1 table and
the high-agreement set P7EAhq_stft (Arm-A features of recordings with mean E1 column disagreement <= 0.10).
Outputs: data/interim/p7e/{features,lab0}, results/tables/p7e/{build_folds.csv, e1_rows.csv.gz, hq_recordings.csv,
gate_codepath_bytes.csv}; stdout -> results/logs/p7e_build.log.
usage: NPROC=10 .venv/bin/python scripts/p7e_build.py
"""
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import p7e_common as C
from p7e_common import P, P6, E, check

from ec418.data.circor import load_patients, load_segmentation, recording_table
from ec418.features.extract import MIN_DIA_COLUMNS, MIN_S1_COLUMNS, MIN_SYS_COLUMNS, aligned_features
from ec418.preprocessing.signal import load_wav, preprocess
from ec418.segmentation import lr_hsmm as H
from ec418.segmentation import spans as SP
from ec418.wavelets.bands import column_labels, stft_energy_map

V5 = C.V5
D, PL, AR = V5["data"], V5["pipeline"], V5["arms"]
FS2, HOP = PL["fs"], PL["hop_columns"]
MINC = V5["T_r"]["min_complete_cycles"]
G1_TOL = V5["gates"]["G1"]["max_abs_diff_lt"]
CMIN = (MIN_S1_COLUMNS, MIN_SYS_COLUMNS, MIN_DIA_COLUMNS)
PREFIX = AR["A"]["prefix"].format(rep="stft")
MAXMS = 150.0
RES_TOL = 1e-5
GATE_G = [f"G05k{s}" for s in C.KSEEDS] + ["G40k303"]
NEW = [f"G{c}k{s}" for c in ["30", "50"] for s in C.KSEEDS] + [f"ms{d}k{s}" for d in C.MS for s in C.KSEEDS]
SETS = (["P6A", "P6SWsd"] + [f"P6{a}" for a in GATE_G] + [f"P7E{a}" for a in NEW] + ["P7EQ", "P7EQnoHR"])
QCOLS = [f"q{i}" for i in range(1, 12)]
QNOHR = [q for q in QCOLS if q not in ("q3", "q4")]
RT = recording_table(load_patients(D["raw"]))
FT = pd.read_csv(D["folds"])
RTB = RT[RT.patient_id.isin(FT.patient_id)]
META = RT[["rec_id", "patient_id", "subject_id", "location", "murmur"]]
SL = pd.read_csv("results/tables/p6/shift_log.csv")


def load_h(rec_id):
    z = np.load(f"{D['hsmm_cache']}/{rec_id}.npz")
    return z["F"], z["ac"]


def train_hsmm(patients, seed):                    # identical to scripts/p6_run.py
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
    for x in RTB.itertuples():                      # same order as scripts/p6_run.py
        m = hsmm[assign[x.patient_id]]
        F, ac = load_h(x.rec_id)
        z = np.load(f"{D['window_cache']}/{x.rec_id}.npz")
        try:
            qt, info = H.decode(m, F, ac)
            seg = H.states_to_segments(qt, int(z["n_samples"]) / FS2)
            period = float(info["period_s"])
        except Exception:
            seg, period = np.zeros((0, 3)), np.nan
        nw = z["X"].shape[0]
        prob = H.state_probabilities(m, F)
        X = np.column_stack([z["X"], SP.hsmm_window_confidence(prob, nw)])
        n_cols = int(np.ceil(int(z["n_samples"]) / HOP))
        lab0 = column_labels(seg, n_cols, HOP, FS2)
        pm = np.asarray(prob).max(axis=1 if np.asarray(prob).shape[1] == 4 else 0)
        rec[x.rec_id] = dict(patient=x.patient_id, murmur=x.murmur, X=X, y=z["y"], wav=x.wav, tsv=x.tsv, n_cols=n_cols,
                             lab0=lab0, seg=seg, T=P.median_cycle_cols(lab0, MINC), period=period, pmax=pm)
    check(np.asarray(prob).ndim == 2 and 4 in np.asarray(prob).shape, "state posterior shape", np.asarray(prob).shape)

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

    zc = np.load(f"data/interim/p7c/folds/r{r}_f{k}.npz")             # G-LABELS against the frozen 7C cache
    coff = np.r_[0, np.cumsum(zc["n_cols"])]
    cpos = {str(rid): i for i, rid in enumerate(zc["rec_id"])}
    clabs = {n[4:]: zc[n] for n in zc.files if n.startswith("lab_")}
    ck(all(f"G005k{s}" in clabs for s in C.KSEEDS) and {"A", "SWsd", "SWfull"} <= set(clabs), r, k, "7C cache label names", sorted(clabs))
    sl = SL[(SL.repeat == r) & (SL.fold == k)].set_index("rec_id")

    rows = {a: [] for a in SETS}
    e1, lab_ids, lab_n, lab_all, lab_T = [], [], [], [], []
    n_fallback = 0
    for rec_id, v in rec.items():
        d = det[assign[v["patient"]]]
        p = d.proba(v["X"])
        mask = SP.column_mask(topk(p, n_keep(d.train_annotated_frac, p.size)), v["n_cols"])
        lab0 = v["lab0"]
        labA = P.apply_mask(lab0, mask)
        T, fb = (v["T"], False) if v["T"] is not None else (t_fb, True)
        n_fallback += fb
        role = "test" if assign[v["patient"]] == "outer" else "train"
        i = cpos[rec_id]
        csl = slice(coff[i], coff[i + 1])
        ck(int(zc["n_cols"][i]) == v["n_cols"] and np.array_equal(np.asarray(zc["sel"][csl]).astype(int), np.asarray(mask).astype(int)),
           r, k, rec_id, "G-LABELS: selection mask differs from the 7C cache")
        srow = sl.loc[rec_id]
        ck(srow.role == role and bool(srow.fallback) == fb and abs(float(srow.T_r) - T) < 1e-9, r, k, rec_id, "G-LABELS: T_r vs shift log")
        lab = {"A": labA}
        for name in ["SWsd", "SWfull"] + [f"G{P6.level_code(f)}k{s}" for f in C.P6_LEVELS for s in C.KSEEDS] + NEW:
            lab[name] = C.variant_label(name, lab0, mask, rec_id, T)
        for name, cn in [("A", "A"), ("SWsd", "SWsd"), ("SWfull", "SWfull")] + [(f"G05k{s}", f"G005k{s}") for s in C.KSEEDS]:
            ck(np.array_equal(lab[name], clabs[cn][csl].astype(int)), r, k, rec_id, name, "G-LABELS: masked labels differ from the 7C cache")
        for f in C.P6_LEVELS:
            for s in C.KSEEDS:
                c = f"G{P6.level_code(f)}k{s}"
                ck(int(srow[f"d_{c}"]) == C.offset(c, rec_id, T), r, k, rec_id, c, "G-LABELS: offset vs shift log")
                res = P.agreement(labA, lab[c])[0]
                ck((np.isnan(res) and np.isnan(srow[f"res_{c}"])) or abs(res - srow[f"res_{c}"]) <= RES_TOL, r, k, rec_id, c,
                   "G-LABELS: residual agreement vs shift log")
        for name in NEW:
            sh = P.shift_labels(lab0, C.offset(name, rec_id, T))
            ck(np.array_equal(sh == 0, lab0 == 0) and sorted(sh[sh != 0]) == sorted(lab0[lab0 != 0]), rec_id, name, "shift invariant")
            ck(np.array_equal(lab[name] != 0, labA != 0), rec_id, name, "selected-and-labelled set differs")
        lab_ids.append(rec_id)
        lab_n.append(v["n_cols"])
        lab_all.append(lab0.astype(np.int8))
        lab_T.append(T)
        if role == "test":                                              # E1 measures (outer-test decode)
            rseg = load_segmentation(v["tsv"])
            ref = column_labels(rseg, v["n_cols"], HOP, FS2)
            jt = (ref != 0) & (lab0 != 0)
            row = dict(rec_id=rec_id, patient_id=int(v["patient"]), murmur=v["murmur"], repeat=r, fold=k,
                       n_joint=int(jt.sum()), n_disagree=int((jt & (ref != lab0)).sum()),
                       n_swap13=int((jt & (((ref == 1) & (lab0 == 3)) | ((ref == 3) & (lab0 == 1)))).sum()),
                       n_swap24=int((jt & (((ref == 2) & (lab0 == 4)) | ((ref == 4) & (lab0 == 2)))).sum()))
            n_on = n_un = 0
            for st in (1, 3):
                e_on, a_on = P6.onsets(rseg, st), P6.onsets(v["seg"], st)
                _, ok = P6.match_onsets(e_on, a_on, MAXMS)
                n_on += e_on.size
                n_un += int((~ok).sum())
            row.update(n_ref_onsets=n_on, n_unmatched_onsets=n_un)
            e1.append(row)
        x2 = preprocess(load_wav(v["wav"]), 4000, FS2, 25.0, 900.0)
        Em = stft_energy_map(x2, FS2, 4)
        ck(Em.shape[1] == v["n_cols"], rec_id, "column count differs")
        fA = aligned_features(Em, labA, PREFIX)
        cA = P.phase_counts(Em, labA)
        ck((fA is not None) == (cA[0] >= CMIN[0] and cA[1] >= CMIN[1] and cA[2] >= CMIN[2]), rec_id, "coverage rule")
        rows["P6A"].append(dict(rec_id=rec_id, **(fA or {})))
        for a in ["P6SWsd"] + [f"P6{x}" for x in GATE_G] + [f"P7E{x}" for x in NEW]:
            name = a[2:] if a.startswith("P6") else a[3:]
            if fA is not None:
                try:
                    fx = P.aligned_stats(Em, lab[name], PREFIX)
                except ValueError as e:
                    raise RuntimeError((rec_id, a, "zero-column phase in an eligible recording", str(e)))
                ck(fx.keys() == fA.keys() and np.all(np.isfinite(list(fx.values()))), rec_id, a, "feature names or values")
            else:
                fx = {}
            rows[a].append(dict(rec_id=rec_id, **fx))
        if fA is not None:
            cl = P.cycle_lengths(lab0)
            pm = v["pmax"]
            q = dict(q1=float(np.mean(pm)), q2=float(np.percentile(pm, 10)), q3=60.0 / v["period"] if v["period"] > 0 else np.nan,
                     q4=60000.0 / (T * E.MS_PER_COLUMN), q5=int(cl.size),
                     q6=float(np.std(cl) / np.mean(cl)) if cl.size >= 2 else np.nan, q7=float(np.mean(lab0 != 0)),
                     q8=int(cA[0]), q9=int(cA[1]), q10=int(cA[2]), q11=int(np.asarray(mask).sum()))
        else:
            q = {}
        rows["P7EQ"].append(dict(rec_id=rec_id, **q))
        rows["P7EQnoHR"].append(dict(rec_id=rec_id, **{c: q[c] for c in QNOHR if c in q}))
    out = f"{C.FEAT_ROOT}/r{r}_f{k}"
    os.makedirs(out, exist_ok=True)
    miss = {}
    for a, rr in rows.items():
        df = META.merge(pd.DataFrame(rr), on="rec_id", how="inner")
        df.to_csv(f"{out}/rec_features_{a}_stft.csv", index=False)
        fc = [c for c in df.columns if c not in META.columns]
        miss[a] = df[fc].isna().all(axis=1).values
    for a in SETS:
        ck(np.array_equal(miss[a], miss["P6A"]), r, k, a, "missingness differs from A")
    os.makedirs(C.LAB_ROOT, exist_ok=True)
    np.savez_compressed(f"{C.LAB_ROOT}/r{r}_f{k}.npz", rec_id=np.array(lab_ids), n_cols=np.array(lab_n),
                        lab0=np.concatenate(lab_all), T=np.array(lab_T))
    return dict(repeat=r, fold=k, recordings=len(rec), detector_max_abs_diff_vs_e4=gate, gate_G1_pass=gate < G1_TOL,
                n_fallback=n_fallback, n_no_features=int(miss["P6A"].sum()), n_checks=nck[0], seconds=round(time.time() - t0, 1)), e1



def main():
    t0 = time.time()
    n_frozen = C.verify_frozen()
    print(f"G-LOCK passed; G-FROZEN passed ({n_frozen} files)", flush=True)
    jobs = [(r, k) for r in range(5) for k in range(5)]
    pk = "data/interim/p7e/build_res.pkl"
    if os.environ.get("POST_ONLY") == "1":                  # rerun only the post-build steps on the saved fold results
        res = pd.read_pickle(pk)
    else:
        with Pool(int(os.environ.get("NPROC", "10"))) as p:
            res = p.map(fold_job, jobs, chunksize=1)
        pd.to_pickle(res, pk)
    R = pd.DataFrame([x[0] for x in res])
    R.to_csv(f"{C.OUT}/build_folds.csv", index=False)
    print(R.to_string(index=False), flush=True)
    check(bool(R.gate_G1_pass.all()), "G1 failed")
    print(f"G1 passed (max |diff| {R.detector_max_abs_diff_vs_e4.max():.3g}); G-LABELS passed ({int(R.n_checks.sum())} checks); "
          f"T_r fallback rows {int(R.n_fallback.sum())}", flush=True)
    # G-CODEPATH part 1 (byte identity with the Phase-6 files on disk) and part 4 (committed reference)
    gb = []
    for line in open("configs/protocol_phase7e_inputs_a1.sha256"):
        h, p6 = line.split()
        rk, fn = p6.split("/")[-2], p6.split("/")[-1]
        new = f"{C.FEAT_ROOT}/{rk}/{fn}"
        gb.append(dict(part=1, file=fn, fold=rk, reference=p6, ref_sha256=h, new_sha256=C.sha(new), ref_sha_now=C.sha(p6)))
    for line in open("results/tables/p7/p6_feature_reference.sha256"):
        h, p6 = line.split()
        rk, fn = p6.split("/")[-2], p6.split("/")[-1]
        if fn in ("rec_features_P6A_stft.csv", "rec_features_P6SWsd_stft.csv"):
            gb.append(dict(part=4, file=fn, fold=rk, reference=p6, ref_sha256=h, new_sha256=C.sha(f"{C.FEAT_ROOT}/{rk}/{fn}"), ref_sha_now=""))
    GB = pd.DataFrame(gb)
    GB["identical"] = GB.ref_sha256 == GB.new_sha256
    GB.to_csv(f"{C.OUT}/gate_codepath_bytes.csv", index=False)
    n1, n4 = int((GB.part == 1).sum()), int((GB.part == 4).sum())
    ok1 = bool(GB[GB.part == 1].identical.all() and (GB[GB.part == 1].ref_sha_now == GB[GB.part == 1].ref_sha256).all())
    ok4 = bool(GB[GB.part == 4].identical.all())
    print(f"G-CODEPATH part 1 (byte identity, {n1} files): {ok1}; part 4 (P6A/P6SWsd vs committed reference, {n4} files): {ok4}", flush=True)
    check(n1 == 150 and n4 == 50 and ok1 and ok4, "G-CODEPATH parts 1/4 failed", GB[~GB.identical].head().to_dict("records"))
    # E1 table and the high-agreement recordings
    E1 = pd.DataFrame([row for x in res for row in x[1]]).sort_values(["repeat", "rec_id"]).reset_index(drop=True)
    check(len(E1) == len(RTB) * 5 and not E1.duplicated(["repeat", "rec_id"]).any(), "E1 rows: one per recording and repeat")
    E1.to_csv(f"{C.OUT}/e1_rows.csv.gz", index=False, compression={"method": "gzip", "mtime": 0, "compresslevel": 9})
    E1["share"] = np.where(E1.n_joint > 0, E1.n_disagree / E1.n_joint.where(E1.n_joint > 0, 1), np.nan)
    rd = E1.groupby("rec_id").share.mean()
    hq = rd[rd <= E.E1_HIGH_AGREEMENT_MAX].index
    pd.DataFrame({"rec_id": rd.index, "mean_disagreement": rd.values, "high_agreement": rd.index.isin(hq)}).to_csv(
        f"{C.OUT}/hq_recordings.csv", index=False)
    for r in range(5):
        for k in range(5):
            a = pd.read_csv(f"{C.FEAT_ROOT}/r{r}_f{k}/rec_features_P6A_stft.csv")
            fc = [c for c in a.columns if c not in META.columns]
            a.loc[~a.rec_id.isin(hq), fc] = np.nan
            a.to_csv(f"{C.FEAT_ROOT}/r{r}_f{k}/rec_features_P7EAhq_stft.csv", index=False)
    print(f"high-agreement recordings (mean disagreement <= {E.E1_HIGH_AGREEMENT_MAX}): {len(hq)} of {len(rd)}", flush=True)
    print(f"build done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
