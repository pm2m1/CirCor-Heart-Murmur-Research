"""Phase-6 Part 1, outcome-blind label structure of the Phase-6 arms (docs/PROTOCOL_V5_PREREG.md section 1.5.2).

Per (repeat, outer fold) exactly as scripts/p5_run.py up to the E4q selection mask (same HSMM models and seeds,
cross-fitting, row order, window features, span detectors with gate G1 against results/logs/e4_models, E4q top-k
selection), then from LABELS ONLY (no energy map, so no NaN-column validity; no feature, prediction, murmur label or
metric), for every recording:
  * selected columns per label (S1, systole, S2, diastole) inside the mask;
  * SW_sd and SW_full support change (phase_shift_p6.support_change on the masked labels, support = label in {1,2,4});
  * T_r (+ fallback) and, per graded level f, |d_r| = max(1, round(f T_r)) and the residual agreement of A vs G_f,k
    (share of selected-and-labelled columns whose label is unchanged; mean over the five seeds) and the smallest
    selected S1/systole/diastole count over the five seeds (a zero would be a hard failure in Part 2 if A has features);
  * label-only eligibility proxy (selected S1 >= 10, systole >= 40, diastole >= 40, validity ignored).
usage: NPROC=10 .venv/bin/python scripts/p6_00_label_structure.py
-> results/tables/p6/label_structure.csv (+ _summary.csv), results/logs/p6_label_structure_folds.csv
"""
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from ec418.data.circor import load_patients, load_segmentation, recording_table
from ec418.features import phase_shift as P
from ec418.features import phase_shift_p6 as P6
from ec418.segmentation import lr_hsmm as H
from ec418.segmentation import spans as SP
from ec418.wavelets.bands import column_labels

CFG = json.load(open("configs/protocol_v5.json"))
D, PL = CFG["data"], CFG["pipeline"]
FS2, HOP = PL["fs"], PL["hop_columns"]
G = CFG["arms"]["G"]
LEVELS, SEEDS, TAG = G["levels"], G["seeds"], G["rng_tag"]
MINC = CFG["T_r"]["min_complete_cycles"]
G1_TOL = CFG["gates"]["G1"]["max_abs_diff_lt"]
SWSD = {int(a): b for a, b in CFG["arms"]["SW_sd"]["mapping"].items()}
SWFULL = {int(a): b for a, b in CFG["arms"]["SW_full"]["mapping"].items()}
RT = recording_table(load_patients(D["raw"]))
FT = pd.read_csv(D["folds"])
RTB = RT[RT.patient_id.isin(FT.patient_id)]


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


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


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
        rec[x.rec_id] = dict(patient=x.patient_id, X=X, y=z["y"], n_cols=n_cols, lab0=lab0,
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
    check(gate < G1_TOL, r, k, "G1: detectors differ from E4", gate)
    trp = set(tr.patient_id)
    t_fb = float(np.median([v["T"] for v in rec.values() if v["patient"] in trp and v["T"] is not None]))
    rows = []
    for rec_id, v in rec.items():
        d = det[assign[v["patient"]]]
        p = d.proba(v["X"])
        mask = SP.column_mask(topk(p, n_keep(d.train_annotated_frac, p.size)), v["n_cols"])
        lab0 = v["lab0"]
        labA = P.apply_mask(lab0, mask)
        T, fb = (v["T"], False) if v["T"] is not None else (t_fb, True)
        cnt = {s: int((labA == s).sum()) for s in (1, 2, 3, 4)}
        row = dict(rec_id=rec_id, patient_id=v["patient"], repeat=r, fold=k,
                   role="test" if assign[v["patient"]] == "outer" else "train", n_cols=v["n_cols"],
                   n_selected=int(mask.sum()), sel_S1=cnt[1], sel_sys=cnt[2], sel_S2=cnt[3], sel_dia=cnt[4],
                   eligible_label_proxy=cnt[1] >= 10 and cnt[2] >= 40 and cnt[4] >= 40, T_r=T, fallback=fb)
        for name, mp in [("SWsd", SWSD), ("SWfull", SWFULL)]:
            sw = P6.swap_labels(lab0, mp)
            check(np.array_equal(sw == 0, lab0 == 0) and np.array_equal(P6.swap_labels(sw, mp), lab0)
                  and all(int((sw == b).sum()) == int((lab0 == a).sum()) for a, b in mp.items()), rec_id, name, "swap invariant")
            lsw = P.apply_mask(sw, mask)
            c = P6.support_change(labA, lsw)
            row.update({f"{name}_sup_A": c["sup_a"], f"{name}_sup": c["sup_b"], f"{name}_entering": c["entering"],
                        f"{name}_leaving": c["leaving"], f"{name}_jaccard": c["jaccard"],
                        f"{name}_support_identical": c["identical"], f"{name}_residual": P.agreement(labA, lsw)[0],
                        f"{name}_min_phase": min(int((lsw == s).sum()) for s in (1, 2, 4))})
        check(row["SWsd_support_identical"], rec_id, "SW_sd support differs from A")
        for f in LEVELS:
            mag = P6.graded_magnitude(f, T)
            res, mins = [], []
            for s in SEEDS:
                dr = P6.graded_offset(f, s, rec_id, T, TAG)
                check(abs(dr) == mag and abs(dr) >= 1, rec_id, f, s, "graded offset")
                sh = P.shift_labels(lab0, dr)
                check(np.array_equal(sh == 0, lab0 == 0), rec_id, f, s, "zero positions moved")
                lb = P.apply_mask(sh, mask)
                res.append(P.agreement(labA, lb)[0])
                mins.append(min(int((lb == st).sum()) for st in (1, 2, 4)))
            c = P6.level_code(f)
            row.update({f"G{c}_abs_d": mag, f"G{c}_residual_mean": float(np.mean(res)), f"G{c}_min_phase": min(mins)})
        rows.append(row)
    return dict(repeat=r, fold=k, recordings=len(rec), detector_max_abs_diff_vs_e4=gate, gate_pass=gate < G1_TOL,
                T_fallback_value=t_fb, seconds=time.time() - t0), rows


if __name__ == "__main__":
    jobs = [(r, k) for r in range(5) for k in range(5)]
    with Pool(int(os.environ.get("NPROC", "2"))) as p:
        res = p.map(fold_job, jobs, chunksize=1)
    pd.DataFrame([x[0] for x in res]).to_csv("results/logs/p6_label_structure_folds.csv", index=False)
    L = pd.DataFrame([row for x in res for row in x[1]])
    L.to_csv(CFG["outputs"]["label_structure"], index=False)
    S = {}
    for role in ["all", "test"]:
        d = L if role == "all" else L[L.role == "test"]
        e = d[d.eligible_label_proxy]
        S[f"{role}_rows"] = len(d)
        S[f"{role}_rows_eligible_label_proxy"] = len(e)
        S[f"{role}_fallback"] = int(d.fallback.sum())
        S[f"{role}_SWsd_support_identical_all"] = bool(d.SWsd_support_identical.all())
        for c in ["n_selected", "sel_S1", "sel_sys", "sel_S2", "sel_dia", "SWfull_entering", "SWfull_leaving", "SWfull_sup_A",
                  "SWfull_sup", "SWfull_jaccard", "SWfull_residual", "SWsd_residual"]:
            S[f"{role}_eligible_{c}_median"] = float(e[c].median())
        S[f"{role}_eligible_SWfull_jaccard_p05"] = float(e.SWfull_jaccard.quantile(0.05))
        S[f"{role}_eligible_SWfull_jaccard_min"] = float(e.SWfull_jaccard.min())
        S[f"{role}_eligible_SWfull_net_change_median"] = float((e.SWfull_entering - e.SWfull_leaving).median())
        S[f"{role}_eligible_SWfull_zero_S1_after_swap"] = int((e.SWfull_min_phase == 0).sum())
        S[f"{role}_eligible_SWfull_S1_after_swap_lt10"] = int((e.sel_S2 < 10).sum())
        for f in LEVELS:
            c = P6.level_code(f)
            S[f"{role}_eligible_G{c}_abs_d_median"] = float(e[f"G{c}_abs_d"].median())
            S[f"{role}_eligible_G{c}_residual_median"] = float(e[f"G{c}_residual_mean"].median())
            S[f"{role}_eligible_G{c}_zero_phase_rows"] = int((e[f"G{c}_min_phase"] == 0).sum())
    pd.Series(S).to_csv(CFG["outputs"]["label_structure_summary"], header=["value"])
    print(pd.Series(S).to_string())
    sys.exit(0)
