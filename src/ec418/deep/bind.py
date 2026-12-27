"""ID-and-hash binding of PyTorch scores to patients (Phase 7C; the PyTorch equivalent of ec418.weka.rowbind).

Every scored patient carries ``input_sha256`` = SHA-256 over its patient_id, label and, per eligible recording in
model order, the rec_id, the active-column mask, the raw log-mel frames of the active columns and the pooling masks of
the scored variant. A score row is accepted only if its patient_id is expected exactly once and its fingerprint equals
the fingerprint recomputed from the inputs the analysis expects; never by row position. ``model.score_bound`` builds
each record (ID, label, fingerprint, score) from the very batch object the model consumed.
"""
from __future__ import annotations

import hashlib
import os
import subprocess

import numpy as np
import pandas as pd


class BindError(RuntimeError):
    pass


def patient_fingerprint(p, variant: str) -> str:
    h = hashlib.sha256()
    h.update(f"{p.patient_id}|{int(p.y)}|{variant}|{len(p.recs)}".encode())
    for r in p.recs:
        h.update(r.rec_id.encode())
        a = np.ascontiguousarray(r.active, dtype=np.uint8)
        h.update(a.tobytes())
        h.update(np.ascontiguousarray(r.lm[r.active], dtype=np.float32).tobytes())
        h.update(np.ascontiguousarray(r.masks[variant], dtype=np.uint8).tobytes())
    return h.hexdigest()


def frame(ids, ys, fps, scores, **const) -> pd.DataFrame:
    """Score table [patient_id, y, input_sha256, score, <const columns>] from per-patient records produced together
    in the scoring loop (``ec418.deep.model.score_bound``)."""
    scores = np.asarray(scores, float)
    if not (len(ids) == len(ys) == len(fps) == scores.size) or not np.all(np.isfinite(scores)):
        raise BindError("score records are inconsistent or not finite")
    df = pd.DataFrame(dict(patient_id=list(ids), y=[int(v) for v in ys], input_sha256=list(fps), score=scores))
    for k, v in const.items():
        df[k] = v
    if df.patient_id.duplicated().any():
        raise BindError("duplicate patient_id")
    return df


def check_bound(df: pd.DataFrame, patients, variant: str) -> pd.Series:
    """Verify a score table against the expected inputs; returns score indexed by patient_id."""
    exp = {p.patient_id: (int(p.y), patient_fingerprint(p, variant)) for p in patients}
    if df.patient_id.duplicated().any():
        raise BindError("duplicate patient_id in the score table")
    if set(df.patient_id) != set(exp):
        raise BindError(f"patient sets differ: {len(set(df.patient_id) ^ set(exp))} ids")
    bad = [pid for pid, y, fp in zip(df.patient_id, df.y, df.input_sha256) if exp[pid] != (int(y), fp)]
    if bad:
        raise BindError(f"{len(bad)} rows do not match their patient's inputs (first {bad[0]})")
    return df.set_index("patient_id").score


def write_csv_gz(df: pd.DataFrame, path: str, **kw) -> None:
    """Plain CSV then ``gzip -n -9`` (deterministic); ``path`` ends in .csv.gz."""
    if not path.endswith(".csv.gz"):
        raise ValueError(path)
    plain = path[:-3]
    if os.path.exists(path):
        os.remove(path)
    df.to_csv(plain, index=False, **kw)
    subprocess.run(["gzip", "-n", "-9", plain], check=True)
    if not os.path.exists(path) or os.path.exists(plain):
        raise RuntimeError(f"{path}: compression failed")
