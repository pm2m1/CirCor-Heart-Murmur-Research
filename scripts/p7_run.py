"""Phase 7A build: convention-mixture dose-response features (families F and D) and the phase-free baseline PF.

Governing protocol: docs/PROTOCOL_PHASE7A.md + amendment P7A-A1 (tag protocol-phase7a-prereg-a1). The governing lock
(configs/protocol_phase7a_lock_a1.sha256) and the folds-file hash are verified before anything else; parameters come
from configs/protocol_phase7a.json. The pipeline up to the E4q mask is copied unchanged from scripts/p6_run.py (gate G1
and the byte-identity gates G-F0/F50/F100/D100 check it).

Per outer fold (r, k), per recording and representation:
  P7A                 lab0 -> mask -> aligned_features (coverage minimum)                          (gate G-F0 vs P6A)
  P7<fam><code>k<s>   lab0 -> family swap iff u(p6h:s:rec) < p -> mask -> aligned_stats              (F050: G-F50/G-HALF)
  P7F100, P7D100      every recording swapped (seed-independent)                                      (G-F100, G-D100)
  P7PF                whole_features on valid selected columns with label in {1,2,3,4}, Arm-A eligibility
Every set has features exactly where P7A has. Each set's labels equal exactly one of three labelings of the recording
(A, F-swapped, D-swapped; checked), so G-PF is verified by computing PF from each of the three and requiring byte identity.
Every invariant is an explicit check raising RuntimeError.
usage: NPROC=10 .venv/bin/python scripts/p7_run.py 0,1,2,3,4
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

CONFIG = "configs/protocol_phase7a.json"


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
check(hashlib.sha256(open(D["folds"], "rb").read()).hexdigest() == D["folds_sha256"], "folds file hash differs")

from ec418.data.circor import load_patients, load_segmentation, recording_table
from ec418.features import convention_mix_p7 as C
from ec418.features import phase_shift as P
from ec418.features import phase_shift_p6 as P6
from ec418.features.extract import MIN_DIA_COLUMNS, MIN_S1_COLUMNS, MIN_SYS_COLUMNS, aligned_features
from ec418.preprocessing.signal import load_wav, preprocess
from ec418.segmentation import lr_hsmm as H
from ec418.segmentation import spans as SP
from ec418.wavelets.bands import column_labels, stft_energy_map, wpd_energy_map

PL, AS = CFG["pipeline"], CFG["assignment"]
FS2, HOP = PL["fs"], PL["hop_columns"]
OUT = CFG["weka"]["feature_root"]
SEEDS, DOSES, INTER = AS["seeds"], AS["doses"], AS["intermediate_doses"]
FAM = {f: {int(a): b for a, b in CFG["families"][f]["mapping"].items()} for f in ["F", "D"]}
check(FAM["F"] == P6.SWAP_FULL == C.FAMILIES["F"] and FAM["D"] == P6.SWAP_SD == C.FAMILIES["D"], "family mappings")
check(AS["rng_tag"] == C.RNG_TAG == "p6h" and AS["seed_string"] == "p6h:{seed}:{rec_id}", "seed string")
check(DOSES == [0.0] + INTER + [1.0], "doses")
REPS = [CFG["representations"]["primary"]] + CFG["representations"]["secondary"]
CMIN = (MIN_S1_COLUMNS, MIN_SYS_COLUMNS, MIN_DIA_COLUMNS)
_g1 = re.search(r"max \|diff\| < ([0-9.eE+-]+)", CFG["gates"]["G1"])
check(_g1 is not None, "cannot parse the G1 tolerance from the JSON")
G1_TOL = float(_g1.group(1))                        # 1e-8 (configs/protocol_phase7a.json gates.G1)
MIXSETS = [(fam, p, s, C.set_name(fam, p, s)) for fam in ["F", "D"] for p in INTER for s in SEEDS]
SETS = ["P7A"] + [n for *_, n in MIXSETS] + ["P7F100", "P7D100", "P7PF"]
REF = {}                                            # Phase-6 reference hashes (Part 1)
for _line in open(D["p6_feature_reference"]):
    _h, _p = _line.split()
    REF[_p] = _h
GATE_MAP = {"P7A": "P6A", "P7F100": "P6SWfull", "P7D100": "P6SWsd", **{f"P7F050k{s}": f"P6SWhalfk{s}" for s in SEEDS}}
RT = recording_table(load_patients(D["raw"]))
FT = pd.read_csv(D["folds"])
RTB = RT[RT.patient_id.isin(FT.patient_id)]
META = RT[["rec_id", "patient_id", "subject_id", "location", "murmur"]]
SL6 = pd.read_csv(CFG["data"].get("p6_shift_log", "results/tables/p6/shift_log.csv"),
                  usecols=["rec_id", "repeat", "fold"] + [f"swapped_SWhalfk{s}" for s in SEEDS])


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


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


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
    for x in RTB.itertuples():                      # same order as scripts/p6_run.py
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
        rec[x.rec_id] = dict(patient=x.patient_id, X=X, y=z["y"], wav=x.wav, n_cols=n_cols, lab0=lab0)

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

    sl6 = SL6[(SL6.repeat == r) & (SL6.fold == k)].set_index("rec_id")
    featstore, whichstore = {}, {}
    mlog, saud = [], []
    for rec_id, v in rec.items():
        d = det[assign[v["patient"]]]
        p = d.proba(v["X"])
        mask = SP.column_mask(topk(p, n_keep(d.train_annotated_frac, p.size)), v["n_cols"])
        p2 = d.proba(v["X"])
        mask_ref = SP.column_mask(topk(p2, n_keep(d.train_annotated_frac, p2.size)), v["n_cols"])
        ck(np.array_equal(mask, mask_ref), rec_id, "selection mask differs from the recomputed mask")
        lab0 = v["lab0"]
        labA = P.apply_mask(lab0, mask)
        sw0 = {f: P6.swap_labels(lab0, FAM[f]) for f in FAM}
        for f in FAM:
            ck(np.array_equal(sw0[f] == 0, lab0 == 0) and np.array_equal(P6.swap_labels(sw0[f], FAM[f]), lab0)
               and all(int((sw0[f] == b).sum()) == int((lab0 == a_).sum()) for a_, b in FAM[f].items()), rec_id, f, "swap invariant")
        labS = {"A": labA, "F": P.apply_mask(sw0["F"], mask), "D": P.apply_mask(sw0["D"], mask)}
        role = "test" if assign[v["patient"]] == "outer" else "train"
        ml = dict(rec_id=rec_id, patient_id=v["patient"], repeat=r, fold=k, role=role)
        which = {"P7A": "A", "P7F100": "F", "P7D100": "D", "P7PF": "PF"}
        for s in SEEDS:
            u = C.draw_u(s, rec_id)
            ml[f"u_{s}"] = u
            ck(bool(sl6.at[rec_id, f"swapped_SWhalfk{s}"]) == (u < 0.5), rec_id, s, "dose-0.5 subset differs from Phase-6 SW_half")
            prev = False
            for pdose in DOSES:
                sel = C.swapped_at(pdose, u)
                ck(sel >= prev, rec_id, s, pdose, "subsets not nested")
                prev = sel
            ck(not C.swapped_at(0.0, u) and C.swapped_at(1.0, u), rec_id, s, "endpoints")
            for pdose in INTER:
                ml[f"sw_{s}_{C.dose_code(pdose)}"] = C.swapped_at(pdose, u)
        for fam, pdose, s, name in MIXSETS:
            lab, sel = C.mix_labels(lab0, pdose, s, rec_id, fam)
            ck(sel == (ml[f"u_{s}"] < pdose) and np.array_equal(lab, sw0[fam] if sel else lab0), rec_id, name, "mix labels")
            if fam == "F" and pdose == 0.5:
                hl, hsel = P6.half_swap_labels(lab0, s, rec_id)
                ck(hsel == sel and np.array_equal(hl, lab), rec_id, name, "dose 0.5 differs from P6 SW_half labels")
            ck(np.array_equal(P.apply_mask(lab, mask), labS[fam if sel else "A"]), rec_id, name, "set labels not one of the three")
            which[name] = fam if sel else "A"
        whichstore[rec_id] = which
        mlog.append(ml)
        x2 = preprocess(load_wav(v["wav"]), 4000, FS2, 25.0, 900.0)
        maps = {"stft": stft_energy_map(x2, FS2, 4), "wpd": wpd_energy_map(x2, "db4", 4)}
        for rep in REPS:
            E = maps[rep]
            ck(E.shape[1] == v["n_cols"], rec_id, rep, "column count differs")
            pa, ppf = f"{rep}A", f"{rep}PF"
            fA = aligned_features(E, labA, pa)
            cA = P.phase_counts(E, labA)
            ck((fA is not None) == all(c >= m_ for c, m_ in zip(cA, CMIN)), rec_id, rep, "coverage rule")
            valid = ~np.isnan(E).any(axis=0)
            supA = P.effective_support(E, labA)
            ck(np.array_equal(P.effective_support(E, labS["D"]), supA), rec_id, rep, "D effective support differs from A")
            pfsup = {key: C.phase_free_support(E, labS[key]) for key in ["A", "F", "D"]}
            ck(all(np.array_equal(pfsup[key], pfsup["A"]) for key in pfsup), rec_id, rep, "G-PF: PF support differs")
            cF = P6.support_change(labA, labS["F"], valid)
            saud.append(dict(rec_id=rec_id, repeat=r, fold=k, role=role, rep=rep, A_has_features=fA is not None,
                             sup_A=int(supA.sum()), sup_F=cF["sup_b"], F_entering=cF["entering"], F_leaving=cF["leaving"],
                             jac_F=cF["jaccard"], pf_support=int(pfsup["A"].sum()), A_s1=cA[0], A_sys=cA[1], A_dia=cA[2],
                             minph_F=min(P.phase_counts(E, labS["F"])), minph_D=min(P.phase_counts(E, labS["D"]))))
            feats = {}
            if fA is not None:
                feats["A"] = fA
                for key in ["F", "D"]:
                    try:
                        fx = P.aligned_stats(E, labS[key], pa)
                    except ValueError as e:
                        raise RuntimeError((rec_id, rep, key, "zero-column phase in an eligible recording", str(e)))
                    ck(fx.keys() == fA.keys() and np.all(np.isfinite(list(fx.values()))), rec_id, rep, key, "features")
                    feats[key] = fx
                try:
                    pf = {key: C.phase_free_features(E, labS[key], ppf) for key in ["A", "F", "D"]}
                except ValueError as e:
                    raise RuntimeError((rec_id, rep, "empty phase-free support in an eligible recording", str(e)))
                ref = np.array(list(pf["A"].values())).tobytes()
                ck(all(np.array(list(pf[key].values())).tobytes() == ref for key in pf) and len(pf["A"]) == 34
                   and np.all(np.isfinite(list(pf["A"].values()))), rec_id, rep, "G-PF: PF features differ or non-finite")
                feats["PF"] = pf["A"]
            featstore[(rec_id, rep)] = feats
    out = f"{OUT}/r{r}_f{k}"
    os.makedirs(out, exist_ok=True)
    miss, hashes, gates = {}, [], []
    for a in SETS:
      for rep in REPS:
        rr = [dict(rec_id=rid, **featstore[(rid, rep)].get(whichstore[rid][a], {})) for rid in rec]
        df = META.merge(pd.DataFrame(rr), on="rec_id", how="inner")
        pth = f"{out}/rec_features_{a}_{rep}.csv"
        df.to_csv(pth, index=False)
        h = sha(pth)
        hashes.append(f"{h}  {pth}")
        fc = [c for c in df.columns if c not in META.columns]
        miss[(a, rep)] = df[fc].isna().all(axis=1).values
        if a in GATE_MAP:
            p6 = CFG["data"]["p6_features"].format(r=r, k=k, SET=f"{GATE_MAP[a]}_{rep}")
            ok = REF[p6] == h
            gates.append(dict(repeat=r, fold=k, set=f"{a}_{rep}", reference=f"{GATE_MAP[a]}_{rep}", identical=ok))
            check(ok, r, k, a, rep, "byte-identity gate failed (G-F0/F50/F100/D100)")
    for rep in REPS:
        for a in SETS:
            ck(np.array_equal(miss[(a, rep)], miss[("P7A", rep)]), r, k, a, rep, "missingness differs")
    return (dict(repeat=r, fold=k, recordings=len(rec), detector_max_abs_diff_vs_e4=gate, gate_pass=gate < G1_TOL,
                 n_no_features_stft=int(miss[("P7A", "stft")].sum()), n_no_features_wpd=int(miss[("P7A", "wpd")].sum()),
                 byte_gates=len(gates), byte_gates_pass=all(x["identical"] for x in gates),
                 n_invariant_checks=n_checks[0], seconds=time.time() - t0), mlog, saud, hashes, gates)


if __name__ == "__main__":
    jobs = [(r, k) for r in map(int, sys.argv[1].split(",")) for k in range(5)]
    with Pool(int(os.environ.get("NPROC", "2"))) as p:
        res = p.map(fold_job, jobs, chunksize=1)
    O = CFG["outputs"]
    R = pd.DataFrame([x[0] for x in res])
    R.to_csv(O["build_folds"], index=False)
    pd.DataFrame([row for x in res for row in x[1]]).to_csv(O["mix_log"], index=False, float_format="%.10g")
    pd.DataFrame([row for x in res for row in x[2]]).to_csv(O["support_audit"], index=False, float_format="%.6g")
    open(O["feature_hashes"], "w").write("\n".join(h for x in res for h in x[3]) + "\n")
    pd.DataFrame([row for x in res for row in x[4]]).to_csv("results/tables/p7/gate_bytes.csv", index=False)
    for pth in [O["mix_log"], O["support_audit"]]:
        if os.path.getsize(pth) > 50_000_000:
            subprocess.run(["gzip", "-n", "-9", "-f", pth], check=True)
    print(R.to_string(index=False))
    check(bool(R.gate_pass.all()) and bool(R.byte_gates_pass.all()), "G1 or byte-identity gates failed")
    print("G1 detectors identical to E4:", bool(R.gate_pass.all()))
    print("byte-identity gates G-F0/F50/F100/D100 pass:", int(R.byte_gates.sum()), "files")
    print("invariants and G-PF pass for every recording, fold, set and seed; checks:", int(R.n_invariant_checks.sum()))
