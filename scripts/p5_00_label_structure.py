"""Phase-5 outcome-blind label-structure check (docs/PROTOCOL_V4_PREREG.md section 1.5b).

Each recording is decoded ONCE with the repeat-0 outer-fold HSMM of the fold in which its patient is a test patient
(trained exactly as scripts/p3_g2_run.py: training patients of (repeat 0, fold k), seed 1000*0 + 10*k). Column labels
are built exactly as G2 builds lab0 (column_labels on ceil(len(preprocessed signal)/16) columns). Per recording:
labelled columns, internal zero columns, complete cycles, T_r (columns), fallback flag. No energy map, feature,
detector output, prediction, murmur label or metric is computed.
usage: NPROC=5 .venv/bin/python scripts/p5_00_label_structure.py -> results/tables/p5/label_structure{,_summary}.csv
"""
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from ec418.data.circor import load_patients, load_segmentation, recording_table
from ec418.features import phase_shift as P
from ec418.preprocessing.signal import load_wav, preprocess
from ec418.segmentation import lr_hsmm as H
from ec418.wavelets.bands import column_labels

DATA = "data/raw/circor_training_data"
HCACHE, WCACHE = "data/interim/e1b/springer", "data/interim/e4/windows"
FS2, HOP = 2000, 16
OUT = "results/tables/p5/label_structure.csv"
RT = recording_table(load_patients(DATA))
FT = pd.read_csv("configs/folds_patient_level.csv")
RTB = RT[RT.patient_id.isin(FT.patient_id)]


def load_h(rec_id):
    z = np.load(f"{HCACHE}/{rec_id}.npz")
    return z["F"], z["ac"]


def train_hsmm(patients, seed):                    # identical to scripts/21, 26, 29, p3_g2_run
    r = RT[RT.patient_id.isin(patients)]
    return H.train([load_h(x)[0] for x in r.rec_id], [load_segmentation(t) for t in r.tsv], seed=seed)


def fold_job(k):
    g = FT[(FT.repeat == 0) & (FT.outer_fold == k)]
    tr, te = g[g.role == "train"], g[g.role == "test"]
    m = train_hsmm(set(tr.patient_id), 10 * k)
    out = []
    for x in RTB[RTB.patient_id.isin(set(te.patient_id))].itertuples():
        F, ac = load_h(x.rec_id)
        n_samples = int(np.load(f"{WCACHE}/{x.rec_id}.npz")["n_samples"])
        failed = False
        try:
            seg = H.states_to_segments(H.decode(m, F, ac)[0], n_samples / FS2)
        except Exception:
            seg, failed = np.zeros((0, 3)), True
        n2 = preprocess(load_wav(x.wav), 4000, FS2, 25.0, 900.0).size
        n_cols = int(np.ceil(n2 / HOP))
        lab0 = column_labels(seg, n_cols, HOP, FS2)
        cyc = P.cycle_lengths(lab0)
        t_r = P.median_cycle_cols(lab0)
        idx = np.flatnonzero(lab0)
        out.append(dict(rec_id=x.rec_id, patient_id=x.patient_id, fold=k, decode_failed=failed, n_samples_cache=n_samples,
                        n_samples_preproc=n2, n_cols=n_cols, n_labelled=int(idx.size),
                        leading_zeros=int(idx[0]) if idx.size else n_cols,
                        trailing_zeros=int(n_cols - 1 - idx[-1]) if idx.size else n_cols,
                        internal_zeros=P.internal_zeros(lab0), n_complete_cycles=int(cyc.size),
                        T_r_cols=t_r if t_r is not None else np.nan, uses_fallback=t_r is None))
    return out


if __name__ == "__main__":
    with Pool(int(os.environ.get("NPROC", "5"))) as p:
        L = pd.DataFrame([row for part in p.map(fold_job, range(5), chunksize=1) for row in part])
    L = L.sort_values("rec_id").reset_index(drop=True)
    assert len(L) == len(RTB) and L.rec_id.is_unique
    L.to_csv(OUT, index=False)
    S = dict(recordings=len(L), decode_failed=int(L.decode_failed.sum()),
             n_samples_cache_eq_preproc=bool((L.n_samples_cache == L.n_samples_preproc).all()),
             recordings_with_internal_zeros=int((L.internal_zeros > 0).sum()),
             internal_zeros_total=int(L.internal_zeros.sum()),
             labelled_frac_median=float((L.n_labelled / L.n_cols).median()),
             leading_zeros_median=float(L.leading_zeros.median()), trailing_zeros_median=float(L.trailing_zeros.median()),
             complete_cycles_median=float(L.n_complete_cycles.median()),
             complete_cycles_p05=float(L.n_complete_cycles.quantile(0.05)),
             fallback_n=int(L.uses_fallback.sum()), fallback_share=float(L.uses_fallback.mean()),
             T_r_cols_median=float(L.T_r_cols.median()), T_r_cols_p05=float(L.T_r_cols.quantile(0.05)),
             T_r_cols_p95=float(L.T_r_cols.quantile(0.95)))
    pd.Series(S).to_csv(OUT.replace(".csv", "_summary.csv"), header=["value"])
    print(pd.Series(S).to_string())
    sys.exit(0)
