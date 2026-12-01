"""Phase 7B build (docs/PROTOCOL_PHASE7B.md section 8 + P7B-A1): gates G-LOCK, G-DATA, G-VAL, G-GROUP, then per
annotated recording the H/S common support, energy maps (stft, wpd) and the feature sets of both designs; gates
G-SUPPORT and G-A1-SFULL. Every invariant raises RuntimeError (the run stops; nothing is written for a failed gate).

Per recording (cinc2016 rules, 2 kHz, hop 16): lh, ls = H and S column labels (H noisy spans unlabelled), cs = common
support, lhc/lsc = labels restricted to cs. Eligibility recomputed and required to equal results/tables/p7b/eligibility.csv.
For eligible recordings, prefix '<rep>A' for every phase-aligned set (so a model trained on one set scores another):
  H        aligned_features(E, lhc)          S       aligned_features(E, lsc)          PF  phase_free_features(E, lhc)
  G<ff>k<s> aligned_stats on restrict(shift_labels(lh, d), cs); d = graded_offset(f, s, rec, T_r, tag 'p7bg');
           T_r = median_cycle_cols(lh) (fallback registered but needed by 0 recordings: a missing T_r raises)
  SWsd / SWfull   swap_labels(lh, SWAP_SD / SWAP_FULL) then cs;  SWhalfk<s>  half_swap_labels(lh, s, rec, tag 'p7bh') then cs
  Sfull    (P7B-A1) aligned_stats on cinc2016_a1.sfull_labels(ls); gate check_sfull; byte-identical to S where nothing is added
G-SUPPORT: every arm's non-zero columns equal cs; PF byte-identical under H, S and every simulated arm; simulated and S
features exist exactly where H has (zero-column phases raise).
usage: NPROC=12 .venv/bin/python scripts/p7b_run.py   (stdout -> results/logs/p7b_build.log)
"""
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p7b_common as K  # noqa: E402  (verifies the governing lock on import: G-LOCK)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ec418.data import cinc2016 as C  # noqa: E402
from ec418.data import cinc2016_a1 as CA  # noqa: E402
from ec418.features import convention_mix_p7 as CM  # noqa: E402
from ec418.features import phase_shift as P  # noqa: E402
from ec418.features import phase_shift_p6 as P6  # noqa: E402
from ec418.features.extract import aligned_features  # noqa: E402
from ec418.preprocessing.signal import load_wav, preprocess  # noqa: E402
from ec418.wavelets.bands import column_labels, stft_energy_map, wpd_energy_map  # noqa: E402

check, CFG = K.check, K.CFG
D = CFG["data"]
ROOT = D["root"]
ARCH = os.path.join(os.path.dirname(ROOT), "archives")
FS, HOP = CFG["pipeline"]["fs"], CFG["pipeline"]["hop_samples"]
check(CFG["arms"]["G"]["seed_string"] == "p7bg:{f}:{k}:{rec_id}" and CFG["arms"]["SW_half"]["seed_string"] == "p7bh:{k}:{rec_id}",
      "seed strings")
TB = "results/tables/p7b"


def gates_data():
    t0 = time.time()
    for name, a in D["archives"].items():                                          # G-DATA
        p = os.path.join(ARCH, name)
        check(os.path.getsize(p) == a["bytes"] and K.sha(p) == a["sha256"], "G-DATA: archive differs", name)
    inv = pd.read_csv(D["file_inventory"])
    base = os.path.dirname(ROOT)
    bad = [r.path for r in inv.itertuples() if os.path.getsize(os.path.join(base, r.path)) != r.bytes
           or K.sha(os.path.join(base, r.path)) != r.sha256]
    check(not bad, "G-DATA: inventory files differ", bad[:5], len(bad))
    for p, h in list(D["frozen_sha256"].items()) + list(CFG["amendment_a1"]["frozen_sha256"].items()):
        check(K.sha(p) == h, "G-DATA: frozen Part-1 / A1 table differs", p)
    V = pd.read_csv("results/tables/p7b/validation_overlap.csv")                    # G-VAL
    check(len(V) == 301 and V.same_name_in_training.all() and (V.raw_identical_to == V.validation_rec_id).all()
          and V.label_equal_to_training.all(), "G-VAL: validation overlap")
    for design in ("loso", "trainingb"):                                           # G-GROUP
        ft = K.folds(design)
        n = 0
        for r, k, pairs in K.splits(ft):
            for part, a, b in pairs:
                check(not set(a.group) & set(b.group) and not set(a.rec_id) & set(b.rec_id), "G-GROUP", design, r, k, part)
                n += 1
        if design == "loso":
            check((ft.groupby("group").source.nunique() == 1).all(), "G-GROUP: group spans sources")
    print(f"G-LOCK pass ({K.N_LOCKED} locked files, {K.LOCK}); G-DATA pass (3 archives, {len(inv)} inventory files, "
          f"{len(D['frozen_sha256']) + len(CFG['amendment_a1']['frozen_sha256'])} frozen tables); G-VAL pass (301/301); "
          f"G-GROUP pass (frozen fold hashes; no group or recording across train/test in any outer or inner split) "
          f"[{time.time() - t0:.0f}s]", flush=True)


R = pd.read_csv(D["recordings"])
R = R[R.has_H].sort_values("rec_id").reset_index(drop=True)
EL = pd.read_csv(D["eligibility"]).set_index("rec_id")
GROUP = pd.read_csv(D["folds_loso"]).drop_duplicates("rec_id").set_index("rec_id").group


def rec_job(i):
    r = R.iloc[i]
    rid = r.rec_id
    h = C.read_state_ans(f"{ROOT}/annotations/hand_corrected/{r.source}_StateAns/{rid}_StateAns.mat")
    s = C.read_state_ans(f"{ROOT}/annotations/springer_alg/{r.source}-Aut/{rid}_StateAns0.mat")
    seg_h, noise = C.rows_to_segments(h, int(r.n_samples), FS)
    seg_s, noise_s = C.rows_to_segments(s, int(r.n_samples), FS)
    check(noise_s.size == 0, rid, "noisy span in S")
    x2 = preprocess(load_wav(f"{ROOT}/{r.source}/{rid}.wav", expected_fs=FS), FS, FS, 25.0, 900.0)
    maps = {"stft": stft_energy_map(x2, FS, 4), "wpd": wpd_energy_map(x2, "db4", 4)}
    n_cols = int(np.ceil(x2.size / HOP))
    lh, ls = column_labels(seg_h, n_cols, HOP, FS), column_labels(seg_s, n_cols, HOP, FS)
    cs = C.common_support(lh, ls, C.span_columns(noise, n_cols, HOP, FS))
    lhc, lsc = C.restrict(lh, cs), C.restrict(ls, cs)
    e_ref = EL.loc[rid]
    out = dict(rec_id=rid, feats={}, audit=[], shifts=[])
    elig = {}
    for rep, E in maps.items():
        check(E.shape[1] == n_cols, rid, rep, "column count")
        el = C.eligibility(E, lhc, lsc)
        elig[rep] = el["eligible"]
        check(el["eligible"] == bool(e_ref[f"{rep}_eligible"]) and el["H_S1"] == int(e_ref[f"{rep}_H_S1"])
              and el["S_dia"] == int(e_ref[f"{rep}_S_dia"]), rid, rep, "G-SUPPORT: eligibility differs from eligibility.csv")
    check(C.label_difference(lhc, lsc) == bool(e_ref.label_difference), rid, "stratum differs")
    if not elig["stft"]:
        return out
    t_r = P.median_cycle_cols(lh)
    check(t_r is not None, rid, "T_r fallback needed (registered as needed by 0 recordings): stop")
    labs = {}
    for f in K.LEVELS:
        for sd in K.GSEEDS:
            d = P6.graded_offset(f, sd, rid, t_r, tag="p7bg")
            labs[f"G{K.lcode(f)}k{sd}"] = C.restrict(P.shift_labels(lh, d), cs)
            out["shifts"].append(dict(rec_id=rid, f=f, seed=sd, T_r=t_r, d=d))
    labs["SWsd"] = C.restrict(P6.swap_labels(lh, P6.SWAP_SD), cs)
    labs["SWfull"] = C.restrict(P6.swap_labels(lh, P6.SWAP_FULL), cs)
    for sd in K.HSEEDS:
        hl, sel = P6.half_swap_labels(lh, sd, rid, tag="p7bh")
        labs[f"SWhalfk{sd}"] = C.restrict(hl, cs)
        out["shifts"].append(dict(rec_id=rid, f=-1.0, seed=sd, T_r=t_r, d=int(sel)))
    for name, lab in [("H", lhc), ("S", lsc)] + list(labs.items()):
        check(np.array_equal(lab != 0, cs), rid, name, "G-SUPPORT: arm support differs from the common support")
    sf = CA.sfull_labels(ls)
    for rep, E in maps.items():
        pa = f"{rep}A"
        fH, fS = aligned_features(E, lhc, pa), aligned_features(E, lsc, pa)
        check(fH is not None and fS is not None, rid, rep, "G-SUPPORT: H or S features missing in an eligible recording")
        fs = {"H": fH, "S": fS}
        for name, lab in labs.items():
            try:
                fs[name] = P.aligned_stats(E, lab, pa)
            except ValueError as e:
                raise RuntimeError((rid, rep, name, "zero-column phase in an eligible recording", str(e)))
        pf = CM.phase_free_features(E, lhc, f"{rep}PF")
        ref = np.array(list(pf.values())).tobytes()
        for name, lab in [("S", lsc)] + list(labs.items()):
            check(np.array(list(CM.phase_free_features(E, lab, f"{rep}PF").values())).tobytes() == ref, rid, rep, name,
                  "G-SUPPORT: PF features differ between arms")
        fs["PF"] = pf
        g = CA.check_sfull(sf, lsc, cs, E)                                         # G-A1-SFULL (raises)
        fs["Sfull"] = P.aligned_stats(E, sf, pa)
        same = np.array(list(fs["Sfull"].values())).tobytes() == np.array(list(fS.values())).tobytes()
        if not g["differs"]:
            check(same, rid, rep, "G-A1-SFULL: S_full features differ from S where nothing is added")
        for name, v in fs.items():
            check(len(v) == 34 and np.all(np.isfinite(list(v.values()))), rid, rep, name, "features not 34 finite values")
        out["feats"][rep] = fs
        out["audit"].append(dict(rec_id=rid, rep=rep, n_common=int(cs.sum()), sfull_added=g["added_cols"],
                                 sfull_differs=g["differs"], sfull_features_equal_S=same))
    return out


if __name__ == "__main__":
    t0 = time.time()
    gates_data()
    with Pool(int(os.environ.get("NPROC", "4"))) as pool:
        res = pool.map(rec_job, range(len(R)), chunksize=8)
    elig = [x for x in res if x["feats"]]
    check(len(elig) == 2871 and [x["rec_id"] for x in elig] == sorted(K.eligible_table().rec_id), "eligible recordings")
    print(f"features computed for {len(elig)} eligible of {len(R)} annotated recordings [{time.time() - t0:.0f}s]", flush=True)
    A = pd.DataFrame([a for x in elig for a in x["audit"]])
    n_diff = A[A.rep == "stft"].sfull_differs.sum()
    check(n_diff == CFG["amendment_a1"]["secondaries"]["H_to_S_full"]["recordings_differing_from_S"] == 117
          and (A.groupby("rec_id").sfull_differs.nunique() == 1).all(), "G-A1-SFULL: recordings where S_full adds columns", n_diff)
    check(((~A.sfull_differs) <= A.sfull_features_equal_S).all(), "G-A1-SFULL: identity")
    A.to_csv(f"{TB}/p7b_sfull_audit.csv", index=False)
    SH = pd.DataFrame([s for x in elig for s in x["shifts"]])
    SH.to_csv(f"{TB}/p7b_shift_log.csv", index=False, float_format="%.10g")
    meta = K.eligible_table()[["rec_id", "source", "y"]].assign(group=lambda d: d.rec_id.map(GROUP))[K.META]
    check(meta.group.notna().all(), "groups")
    hashes = []
    for design, sets, keep in [("loso", K.LOSO_R1_SETS + ["Sfull"], meta.rec_id),
                               ("trainingb", K.TB_R1_SETS, meta[meta.source == "training-b"].rec_id)]:
        os.makedirs(os.path.dirname(K.feat_path(design, "x", "y")), exist_ok=True)
        kept = set(keep)
        for set_name in sets:
            for rep in K.REPS:
                rows = [dict(rec_id=x["rec_id"], **x["feats"][rep][set_name]) for x in elig if x["rec_id"] in kept]
                df = meta[meta.rec_id.isin(kept)].merge(pd.DataFrame(rows), on="rec_id", how="inner")
                check(len(df) == len(kept) and df.drop(columns=K.META).notna().all().all(), design, set_name, rep, "feature rows")
                p = K.feat_path(design, set_name, rep)
                df.to_csv(p, index=False)
                hashes.append(f"{K.sha(p)}  {p}")
    open(CFG["outputs"]["feature_hashes"], "w").write("\n".join(hashes) + "\n")
    tr = SH[SH.f > 0].drop_duplicates("rec_id").T_r
    summ = SH[SH.f > 0].assign(abs_d=lambda d: d.d.abs()).groupby("f").abs_d.median()
    print("G-SUPPORT pass: eligibility = eligibility.csv for all 3,153 recordings (stft, wpd); every arm's support = common "
          "support; PF byte-identical under H, S and all 32 simulated arms; all sets 34 finite features")
    print(f"G-A1-SFULL pass: S_full covers the common support and equals S there, coverage minimum met; "
          f"S_full adds columns in {n_diff} recordings; S_full features byte-identical to S in the other {2871 - n_diff}")
    print(f"T_r (columns): median {tr.median():g}, fallback needed by 0 recordings")
    print("achieved median |d| per level (columns / ms): " + ", ".join(f"f={f:g}: {v:g} / {8 * v:g} ms" for f, v in summ.items()))
    print(f"SW_half share swapped per seed: " + ", ".join(f"{s}: {SH[(SH.f < 0) & (SH.seed == s)].d.mean():.4f}" for s in K.HSEEDS))
    print(f"feature files: {len(hashes)} -> {CFG['outputs']['feature_hashes']} [{time.time() - t0:.0f}s]")
    print("exit 0")
