"""Phase-6 Part 1, outcome-blind: agreement of the automatic segmentation with the CirCor reference annotations
(docs/PROTOCOL_V5_PREREG.md section 1.5.1 as amended by P6-A1; parameters from configs/protocol_v5.json "seg_error").

The reference .tsv labels come from voting between three automatic algorithms, reviewed beat by beat by cardiac
physiologists, and were retained only for sections judged high quality and representative
(https://physionet.org/content/circor-heart-sound/1.0.3/). The LR-HSMM was trained on such labels, so agreement is
likely optimistic, especially for noisy recordings. This is not an error against an independent ground truth.

Every binary-task recording is decoded ONCE with the repeat-0 outer-fold HSMM of the fold in which its patient is a test
patient (trained exactly as scripts/p5_00_label_structure.py / p3_g2_run.py: training patients of (repeat 0, fold k),
seed 10k). S1 and S2 onsets (phase_shift_p6.onsets) of the reference .tsv and of the automatic segmentation are matched
(phase_shift_p6.match_onsets, nearest automatic onset of the same state, matched if |error| <= max_match_ms).
T_r = median complete-cycle length of the automatic lab0 (columns of 16 samples at 2 kHz = 8 ms), as Phase 5.
No murmur label, energy map, feature, detector output, prediction or metric is used.
Note: automatic boundaries lie on a 20 ms grid offset by half a 50 Hz frame ((a - 0.5)/50 s, states_to_segments); about
half of the reference boundaries lie on a 20 ms grid offset by 0.25 ms, so a same-frame match shows |error| of ~10 ms.
Onset-level shares within 10.5 / 30.5 / 50.5 / 100 ms are reported to make this quantization visible.
usage: NPROC=5 .venv/bin/python scripts/p6_00_seg_error.py -> results/tables/p6/seg_error.csv, seg_error_summary.csv
"""
import json
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from ec418.data.circor import load_patients, load_segmentation, recording_table
from ec418.features import phase_shift as P
from ec418.features import phase_shift_p6 as P6
from ec418.segmentation import lr_hsmm as H
from ec418.wavelets.bands import column_labels

CFG = json.load(open("configs/protocol_v5.json"))
D, PL, SE = CFG["data"], CFG["pipeline"], CFG["seg_error"]
FS2, HOP, MS_COL = PL["fs"], PL["hop_columns"], PL["ms_per_column"]
MAXMS = SE["max_match_ms"]
LEVELS = CFG["arms"]["G"]["levels"]
ONSET_BANDS_MS = [10.5, 30.5, 50.5, 100.0]       # descriptive onset-level shares (automatic onsets lie on a 20 ms grid)
RT = recording_table(load_patients(D["raw"]))
FT = pd.read_csv(D["folds"])
RTB = RT[RT.patient_id.isin(FT.patient_id)]
if not np.isclose(MS_COL, 1000.0 * HOP / FS2):
    raise RuntimeError("ms_per_column inconsistent with fs and hop")


def load_h(rec_id):
    z = np.load(f"{D['hsmm_cache']}/{rec_id}.npz")
    return z["F"], z["ac"]


def train_hsmm(patients, seed):                    # identical to scripts/21, 26, 29, p3_g2_run, p5_run
    r = RT[RT.patient_id.isin(patients)]
    return H.train([load_h(x)[0] for x in r.rec_id], [load_segmentation(t) for t in r.tsv], seed=seed)


def med(x):
    return float(np.median(x)) if len(x) else np.nan


def fold_job(k):
    g = FT[(FT.repeat == 0) & (FT.outer_fold == k)]
    tr, te = g[g.role == "train"], g[g.role == "test"]
    m = train_hsmm(set(tr.patient_id), 10 * k)
    out = []
    for x in RTB[RTB.patient_id.isin(set(te.patient_id))].itertuples():
        F, ac = load_h(x.rec_id)
        n_samples = int(np.load(f"{D['window_cache']}/{x.rec_id}.npz")["n_samples"])
        try:
            seg = H.states_to_segments(H.decode(m, F, ac)[0], n_samples / FS2)
            failed = False
        except Exception:
            seg, failed = np.zeros((0, 3)), True
        lab0 = column_labels(seg, int(np.ceil(n_samples / HOP)), HOP, FS2)
        t_r = P.median_cycle_cols(lab0, CFG["T_r"]["min_complete_cycles"])
        ref = load_segmentation(x.tsv)
        row = dict(rec_id=x.rec_id, patient_id=x.patient_id, fold=k, decode_failed=failed,
                   T_r_cols=t_r if t_r is not None else np.nan)
        pooled_err, n_exp_all, n_un_all = [], 0, 0
        band = {w: 0 for w in ONSET_BANDS_MS}
        for st, name in [(1, "S1"), (3, "S2")]:
            e_on, a_on = P6.onsets(ref, st), P6.onsets(seg, st)
            err, ok = P6.match_onsets(e_on, a_on, MAXMS)
            row.update({f"n_ref_{name}": int(e_on.size), f"n_auto_{name}": int(a_on.size),
                        f"n_matched_{name}": int(ok.sum()),
                        f"share_unmatched_{name}": float(1 - ok.mean()) if e_on.size else np.nan,
                        f"med_abs_err_{name}_ms": med(np.abs(err[ok])), f"med_signed_err_{name}_ms": med(err[ok])})
            pooled_err += list(np.abs(err[ok]))
            for w in ONSET_BANDS_MS:
                band[w] += int((np.abs(err) <= w).sum())          # NaN (no automatic onset) counts as outside
            n_exp_all += int(e_on.size)
            n_un_all += int((~ok).sum())
        row.update(n_ref_onsets=n_exp_all, share_unmatched=n_un_all / n_exp_all if n_exp_all else np.nan,
                   med_abs_err_ms=med(pooled_err), **{f"n_onsets_abs_err_le_{w}ms": band[w] for w in ONSET_BANDS_MS})
        tms = row["T_r_cols"] * MS_COL
        for name in ["S1", "S2"]:
            row[f"err_frac_{name}"] = row[f"med_abs_err_{name}_ms"] / tms
        row["err_frac"] = row["med_abs_err_ms"] / tms
        out.append(row)
    return out


def q(s, p):
    return float(s.quantile(p))


if __name__ == "__main__":
    with Pool(int(os.environ.get("NPROC", "5"))) as p:
        L = pd.DataFrame([row for part in p.map(fold_job, range(5), chunksize=1) for row in part])
    L = L.sort_values("rec_id").reset_index(drop=True)
    if len(L) != len(RTB) or not L.rec_id.is_unique:
        raise RuntimeError("not every binary-task recording decoded exactly once")
    os.makedirs(os.path.dirname(CFG["outputs"]["seg_error"]), exist_ok=True)
    L.to_csv(CFG["outputs"]["seg_error"], index=False)
    S = {"recordings": len(L), "decode_failed": int(L.decode_failed.sum()),
         "recordings_with_ref_onsets": int((L.n_ref_onsets > 0).sum()),
         "recordings_with_matched_onsets": int(L.med_abs_err_ms.notna().sum()),
         "share_recordings_with_any_unmatched_onset": float(((L.n_matched_S1 + L.n_matched_S2) < L.n_ref_onsets)[L.n_ref_onsets > 0].mean()),
         "ref_onsets_total": int(L.n_ref_onsets.sum()),
         "share_unmatched_overall": float((L.share_unmatched * L.n_ref_onsets).sum() / L.n_ref_onsets.sum()),
         "share_unmatched_S1_overall": float((L.share_unmatched_S1 * L.n_ref_S1).sum() / L.n_ref_S1.sum()),
         "share_unmatched_S2_overall": float((L.share_unmatched_S2 * L.n_ref_S2).sum() / L.n_ref_S2.sum()),
         "T_r_cols_median": q(L.T_r_cols, 0.5), "T_r_cols_p25": q(L.T_r_cols, 0.25), "T_r_cols_p75": q(L.T_r_cols, 0.75),
         "T_r_ms_median": q(L.T_r_cols, 0.5) * MS_COL, "T_r_fallback_needed": int(L.T_r_cols.isna().sum())}
    for c, lab in [("med_abs_err_S1_ms", "S1_ms"), ("med_abs_err_S2_ms", "S2_ms"), ("med_abs_err_ms", "pooled_ms"),
                   ("med_signed_err_S1_ms", "S1_signed_ms"), ("med_signed_err_S2_ms", "S2_signed_ms"),
                   ("err_frac_S1", "S1_frac_T"), ("err_frac_S2", "S2_frac_T"), ("err_frac", "pooled_frac_T")]:
        S[f"{lab}_median"], S[f"{lab}_p25"], S[f"{lab}_p75"] = q(L[c], 0.5), q(L[c], 0.25), q(L[c], 0.75)
        S[f"{lab}_p90"] = q(L[c], 0.9)
    for w in ONSET_BANDS_MS:
        S[f"onset_share_abs_err_le_{w}ms"] = float(L[f"n_onsets_abs_err_le_{w}ms"].sum() / L.n_ref_onsets.sum())
    ok = L.err_frac.notna()
    for f in LEVELS:
        S[f"share_recordings_pooled_frac_T_below_{f}"] = float((L.err_frac[ok] < f).mean())
        S[f"level_{f}_ms_at_median_T_r"] = f * S["T_r_ms_median"]
    pd.Series(S).to_csv(CFG["outputs"]["seg_error_summary"], header=["value"])
    print(pd.Series(S).to_string())
    sys.exit(0)
