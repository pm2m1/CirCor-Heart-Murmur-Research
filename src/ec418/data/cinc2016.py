"""PhysioNet/CinC Challenge 2016 v1.0.0 helpers for Phase 7B (docs/PROTOCOL_PHASE7B.md; locked).

Annotation format (annotations/hand_corrected/*/<rec>_StateAns.mat, variable ``state_ans``; annotations/springer_alg/
*/<rec>_StateAns0.mat, variable ``state_ans0``): an (n, 2) cell array; row = (1-based sample index at 2 kHz, label).
A row starts a state that lasts until the next row starts. Labels: 'S1', 'systole', 'S2', 'diastole'; the hand-corrected
files additionally contain '(N' (start of a noisy span) and 'N)' (end of a noisy span).

Registered conversion rules
* sample index i (1-based) -> time (i - 1) / fs seconds.
* a state row ends where the next row starts; the LAST row ends at the recording end (n_samples / fs): the Springer
  segmenter assigns a state to every sample, so its change-point list has no closing row; the same rule is applied to H.
* '(N' at i starts a noisy span; it ends at the next 'N)' (or at the recording end if none follows). Inside a noisy span
  nothing is labelled; a state row inside a span is ignored, and a state that was running when the span started ends at
  the span start. After 'N)' the recording stays unlabelled until the next state row.
* labels map to the project's column codes: S1 = 1, systole = 2, S2 = 3, diastole = 4 (0 = unlabelled).

Common support (per recording, on the 8 ms column grid): columns labelled in BOTH H and S, minus columns whose centre lies
in an H noisy span. H and S labels outside it are set to 0, so the H and S arms use identical audio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STATE_CODE = {"S1": 1, "systole": 2, "S2": 3, "diastole": 4}
NOISE_START, NOISE_END = "(N", "N)"


def _label(x) -> str:
    v = x
    while isinstance(v, np.ndarray):
        if v.size != 1:
            raise ValueError(f"unexpected annotation cell {x!r}")
        v = v.ravel()[0]
    return str(v)


def read_state_ans(path: str) -> list[tuple[int, str]]:
    """[(1-based sample index, label), ...] from a CinC 2016 annotation .mat file (exactly one data variable)."""
    import scipy.io as sio
    m = sio.loadmat(path)
    keys = [k for k in m if not k.startswith("__")]
    if len(keys) != 1:
        raise ValueError(f"{path}: expected one variable, found {keys}")
    v = m[keys[0]]
    if v.ndim != 2 or v.shape[1] != 2:
        raise ValueError(f"{path}: expected an (n, 2) table, found {v.shape}")
    rows = [(int(np.ravel(r[0])[0]), _label(r[1])) for r in v]
    idx = [i for i, _ in rows]
    if any(b < a for a, b in zip(idx, idx[1:])):
        raise ValueError(f"{path}: sample indices not non-decreasing")
    bad = {l for _, l in rows} - set(STATE_CODE) - {NOISE_START, NOISE_END}
    if bad:
        raise ValueError(f"{path}: unknown labels {sorted(bad)}")
    return rows


def rows_to_segments(rows: list[tuple[int, str]], n_samples: int, fs: float = 2000.0):
    """(seg, noise): seg = (k, 3) float array [start_s, end_s, code] of labelled state segments; noise = (m, 2) array
    [start_s, end_s] of noisy spans. Rules in the module docstring."""
    t_end = n_samples / fs
    seg, noise = [], []
    in_noise, noise_start = False, None
    cur = None                                         # (start_s, code) of the running state
    for i, lab in rows:
        t = (i - 1) / fs
        if lab == NOISE_START:
            if cur is not None:
                seg.append((cur[0], t, cur[1]))
                cur = None
            if not in_noise:
                in_noise, noise_start = True, t
        elif lab == NOISE_END:
            if in_noise:
                noise.append((noise_start, t))
                in_noise = False
        else:
            if in_noise:
                continue
            if cur is not None:
                seg.append((cur[0], t, cur[1]))
            cur = (t, STATE_CODE[lab])
    if cur is not None:
        seg.append((cur[0], t_end, cur[1]))
    if in_noise:
        noise.append((noise_start, t_end))
    seg = np.array([s for s in seg if s[1] > s[0]], float).reshape(-1, 3)
    noise = np.array([s for s in noise if s[1] > s[0]], float).reshape(-1, 2)
    return seg, noise


def span_columns(spans: np.ndarray, n_cols: int, hop_samples: int, fs: float) -> np.ndarray:
    """Boolean column mask: column centre (k * hop + hop / 2) / fs inside any [start, end) span."""
    centres = (np.arange(n_cols) * hop_samples + hop_samples / 2) / fs
    m = np.zeros(n_cols, bool)
    for s, e in np.asarray(spans, float).reshape(-1, 2):
        m |= (centres >= s) & (centres < e)
    return m


def common_support(lab_h: np.ndarray, lab_s: np.ndarray, noise_cols: np.ndarray) -> np.ndarray:
    """Columns labelled (non-zero) in both H and S and outside the H noisy spans."""
    lab_h, lab_s, noise_cols = np.asarray(lab_h), np.asarray(lab_s), np.asarray(noise_cols, bool)
    if not (lab_h.shape == lab_s.shape == noise_cols.shape):
        raise ValueError("label arrays and noise mask must have the same length")
    return (lab_h != 0) & (lab_s != 0) & ~noise_cols


def restrict(lab: np.ndarray, support: np.ndarray) -> np.ndarray:
    out = np.asarray(lab).copy()
    out[~np.asarray(support, bool)] = 0
    return out


# ---------------------------------------------------------------- duplicates and groups
class _UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def group_units(rec_ids, keys: list) -> dict:
    """Connected components over recordings that share any key value (e.g. raw-byte hash, PCM hash, subject ID; None
    values never link). Returns rec_id -> group id (the smallest rec_id of the component)."""
    rec_ids = list(rec_ids)
    uf = _UF()
    for r in rec_ids:
        uf.find(r)
    for key in keys:
        first = {}
        for r, v in zip(rec_ids, key):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            if v in first:
                uf.union(first[v], r)
            else:
                first[v] = r
    return {r: uf.find(r) for r in rec_ids}


# ---------------------------------------------------------------- folds
def loso_folds(units: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-source-out: one outer fold per source (sorted source names); inner folds = leave-one-source-out among
    the training sources. ``units``: rec_id, source, group, y. Raises ValueError if a group spans sources.
    Long table: outer_fold, test_source, rec_id, source, group, y, role ('test'/'train'), inner_fold (-1 for test;
    index of the held-out training source for train rows)."""
    if units.rec_id.duplicated().any():
        raise ValueError("duplicate rec_id")
    if (units.groupby("group").source.nunique() > 1).any():
        raise ValueError("a duplicate/subject group spans sources; leave-source-out cannot keep it together")
    srcs = sorted(units.source.unique())
    rows = []
    for k, s in enumerate(srcs):
        train_srcs = [x for x in srcs if x != s]
        for u in units.itertuples():
            if u.source == s:
                rows.append((k, s, u.rec_id, u.source, u.group, u.y, "test", -1))
            else:
                rows.append((k, s, u.rec_id, u.source, u.group, u.y, "train", train_srcs.index(u.source)))
    return pd.DataFrame(rows, columns=["outer_fold", "test_source", "rec_id", "source", "group", "y", "role", "inner_fold"])


def grouped_folds(units: pd.DataFrame, n_splits=5, seeds=(0, 1, 2, 3, 4), inner_splits=3) -> pd.DataFrame:
    """Repeated subject-grouped, label-stratified folds (ec418.evaluation.splits.make_fold_table with recordings as rows
    and ``group`` as the grouping column). ``units``: rec_id, group, y."""
    from ec418.evaluation.splits import make_fold_table, verify_fold_table
    pt = units.rename(columns={"rec_id": "patient_id", "group": "subject_id"})[["patient_id", "subject_id", "y"]]
    ft = make_fold_table(pt.reset_index(drop=True), n_splits=n_splits, seeds=tuple(seeds), inner_splits=inner_splits)
    verify_fold_table(ft)
    ft = ft.merge(pt[["patient_id", "y"]], on="patient_id")
    return ft.rename(columns={"patient_id": "rec_id", "subject_id": "group"})


# ---------------------------------------------------------------- eligibility and strata (annotations + map validity only)
def eligibility(E: np.ndarray, lab_h_cs: np.ndarray, lab_s_cs: np.ndarray) -> dict:
    """Registered Phase-7B eligibility on the common support (labels already restricted to it): the Phase-5/7A coverage
    minimum of ``aligned_features`` (>= MIN_S1_COLUMNS valid S1, >= MIN_SYS_COLUMNS valid systole, >= MIN_DIA_COLUMNS valid
    diastole columns; valid = finite energy in every band) must hold under BOTH H and S. Returns the per-phase counts and
    the flags; a recording is eligible for every arm iff ``eligible``."""
    from ec418.features.extract import MIN_DIA_COLUMNS, MIN_S1_COLUMNS, MIN_SYS_COLUMNS
    valid = ~np.isnan(E).any(axis=0)
    out = {}
    for name, lab in (("H", lab_h_cs), ("S", lab_s_cs)):
        lab = np.asarray(lab)
        c = {p: int(((lab == code) & valid).sum()) for p, code in (("S1", 1), ("sys", 2), ("dia", 4))}
        out.update({f"{name}_{p}": v for p, v in c.items()})
        out[f"eligible_{name}"] = c["S1"] >= MIN_S1_COLUMNS and c["sys"] >= MIN_SYS_COLUMNS and c["dia"] >= MIN_DIA_COLUMNS
    out["eligible"] = out["eligible_H"] and out["eligible_S"]
    return out


def label_difference(lab_h_cs: np.ndarray, lab_s_cs: np.ndarray) -> bool:
    """Stratum flag (annotations only): True iff H and S labels differ on at least one common-support column."""
    return bool(np.any(np.asarray(lab_h_cs) != np.asarray(lab_s_cs)))
