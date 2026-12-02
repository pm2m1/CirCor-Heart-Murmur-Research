"""Phase 7C Part 1: outcome-blind frame-grid audit on the real recordings (audio lengths and frames only).

For each of the 3,007 recordings of the 874 study patients: the preprocessed 2 kHz signal (as Arm A: resample, band-pass
25-900 Hz, z-normalise) has the window cache's n_samples; the log-mel map has one frame per label column
(ceil(n / 16)) and as many columns as Arm A's STFT map; the valid columns (finite STFT column) form one block starting at
column 2; for every valid column the log-mel window lies inside the signal except for at most 8 samples at the end.
No label, murmur status or prediction is read. Any violation raises RuntimeError.
Outputs: results/tables/p7c/frame_grid_audit.csv, results/logs/p7c_frame_grid_audit.log (stdout).
usage: .venv-deep/bin/python scripts/p7c_00_frame_grid_audit.py
"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from ec418.data.circor import load_patients, recording_table
from ec418.deep import frames as FR
from ec418.preprocessing.signal import load_wav, preprocess
from ec418.wavelets.bands import stft_energy_map

OUT = "results/tables/p7c/frame_grid_audit.csv"
RT = recording_table(load_patients("data/raw/circor_training_data"))
FT = pd.read_csv("configs/folds_patient_level.csv")
RTB = RT[RT.patient_id.isin(FT.patient_id)]


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


def one(row):
    rec_id, wav = row
    x2 = preprocess(load_wav(wav), 4000, FR.FS, 25.0, 900.0)
    n = x2.size
    nz = int(np.load(f"data/interim/e4/windows/{rec_id}.npz")["n_samples"])
    lm = FR.logmel(x2)
    E = stft_energy_map(x2, FR.FS, 4)
    valid = ~np.isnan(E).any(axis=0)
    v = np.flatnonzero(valid)
    starts = FR.frame_centres(lm.shape[0]) - FR.HOP // 2 - FR.PAD_LEFT
    over = starts[v] + FR.WIN - n
    check(n == nz, rec_id, "n_samples differs from the window cache", n, nz)
    check(lm.shape == (FR.n_columns(n), FR.N_MELS) and E.shape[1] == lm.shape[0], rec_id, "frame count")
    check(v.size > 0 and v[0] == 2 and np.all(np.diff(v) == 1), rec_id, "valid columns not one block from column 2")
    check(starts[v[0]] >= 0 and over.max() <= 8, rec_id, "valid log-mel window outside the signal")
    check(np.all(np.isfinite(lm)), rec_id, "non-finite log-mel")
    check(np.array_equal(FR.frame_centres(lm.shape[0]), np.arange(lm.shape[0]) * 16 + 8), rec_id, "frame centres")
    return dict(rec_id=rec_id, n_samples=n, n_cols=lm.shape[0], n_valid=int(v.size), first_valid=int(v[0]),
                last_valid=int(v[-1]), zero_samples_last_valid_frame=int(max(over[-1], 0)))


if __name__ == "__main__":
    with Pool(int(os.environ.get("NPROC", "8"))) as p:
        rows = p.map(one, list(zip(RTB.rec_id, RTB.wav)), chunksize=16)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"recordings {len(df)}, patients {RTB.patient_id.nunique()}; all checks pass")
    print(f"columns per recording: median {df.n_cols.median():.0f}, min {df.n_cols.min()}, max {df.n_cols.max()}; "
          f"total {df.n_cols.sum()}")
    print(f"first valid column 2 in {int((df.first_valid == 2).sum())}/{len(df)}; invalid columns per recording "
          f"{(df.n_cols - df.n_valid).min()}-{(df.n_cols - df.n_valid).max()}")
    z = df.zero_samples_last_valid_frame
    print(f"last valid frame zero-padded: {int((z > 0).sum())}/{len(df)} recordings, max {z.max()} of 64 samples")
