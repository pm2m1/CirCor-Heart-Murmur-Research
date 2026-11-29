"""Phase-5 timing experiment helpers (docs/PROTOCOL_V4_PREREG.md, configs/protocol_v4.json).

Column labels follow ``column_labels``: 0 = unlabelled, 1 = S1, 2 = systole, 3 = S2, 4 = diastole.

Arm A    correct automatic labels, E4q selection mask, ``aligned_features`` (= G2's E4q).
Arm B_k  zero-preserving circular shift of the label VALUES along the labelled positions of the
         unmasked labels (lab0), offset d_r = round(u * T_r) positions, u ~ U(0.2, 0.8) drawn from
         default_rng(crc32("p5:<seed>:<rec_id>")); then the same mask; then the same statistics.
Arm C    the columns Arm A uses (labels 1, 2, 4 inside the selection; not S2) pooled as one segment
         (phase identities removed; amendment P5-A1).

Arm S_k  (P5-A2) support-preserving control: rotate the label VALUES along the lab0 positions with label in {1, 2, 4}
         (S2 and zero columns never move) by d'_r = round(u * T'_r), u from crc32("p5s:<seed>:<rec_id>"),
         T'_r = median number of {1,2,4} positions per complete cycle; then the mask; then aligned_stats.
         Not a literal temporal shift; phase order across an S2 gap is not preserved.

Missingness (pre-registered): the coverage minimum of ``aligned_features`` is applied once, to Arm A.
B_k and C have features exactly for the recordings (and representation) where A has features.
"""
from __future__ import annotations

import zlib

import numpy as np

from .extract import EPS, _entropy

CYCLE = (1, 2, 3, 4)
ARM_A_LABELS = (1, 2, 4)          # S1, systole, diastole: the columns aligned_features uses


def runs(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run-length encoding: (start, length, value) of each maximal run of equal labels."""
    lab = np.asarray(lab)
    if lab.size == 0:
        return (np.zeros(0, int),) * 3
    ch = np.flatnonzero(np.diff(lab)) + 1
    starts = np.r_[0, ch]
    lengths = np.diff(np.r_[starts, lab.size])
    return starts, lengths, lab[starts]


def cycle_lengths(lab: np.ndarray) -> np.ndarray:
    """Lengths (columns) of complete cardiac cycles: an S1-run onset to the next S1-run onset, with exactly the
    runs S1, systole, S2, diastole in between and no unlabelled (0) column."""
    s, _, v = runs(lab)
    out = [s[i + 4] - s[i] for i in range(len(v) - 4) if tuple(v[i:i + 4]) == CYCLE and v[i + 4] == 1]
    return np.asarray(out, dtype=float)


def median_cycle_cols(lab: np.ndarray, min_cycles: int = 2) -> float | None:
    """T_r in columns (median complete-cycle length), or None if fewer than ``min_cycles`` complete cycles."""
    c = cycle_lengths(lab)
    return float(np.median(c)) if c.size >= min_cycles else None


def support_cycle_counts(lab: np.ndarray, labels=ARM_A_LABELS) -> np.ndarray:
    """Per complete cycle (as in cycle_lengths): number of positions whose label is in ``labels``."""
    lab = np.asarray(lab)
    s, _, v = runs(lab)
    out = [np.isin(lab[s[i]:s[i + 4]], labels).sum() for i in range(len(v) - 4)
           if tuple(v[i:i + 4]) == CYCLE and v[i + 4] == 1]
    return np.asarray(out, dtype=float)


def median_support_cycle(lab: np.ndarray, min_cycles: int = 2) -> float | None:
    """T'_r: median number of {1,2,4} positions per complete cycle, or None if fewer than ``min_cycles`` cycles."""
    c = support_cycle_counts(lab)
    return float(np.median(c)) if c.size >= min_cycles else None


def rotate_support(lab0: np.ndarray, d: int, labels=ARM_A_LABELS) -> np.ndarray:
    """S_k: rotate the label values along the positions whose label is in ``labels``; all other positions
    (S2 and unlabelled) keep their value."""
    lab0 = np.asarray(lab0)
    pos = np.flatnonzero(np.isin(lab0, labels))
    out = lab0.copy()
    out[pos] = np.roll(lab0[pos], d)
    return out


def effective_support(E: np.ndarray, labels: np.ndarray, phases=ARM_A_LABELS) -> np.ndarray:
    """Boolean column mask of the columns that enter the aligned statistics: valid and label in {1,2,4}."""
    return np.isin(np.asarray(labels), phases) & ~np.isnan(E).any(axis=0)


def internal_zeros(lab: np.ndarray) -> int:
    """Number of unlabelled columns strictly between the first and the last labelled column."""
    idx = np.flatnonzero(lab)
    return 0 if idx.size == 0 else int((np.asarray(lab)[idx[0]:idx[-1] + 1] == 0).sum())


def draw_u(seed: int, rec_id: str, u_range=(0.2, 0.8), tag: str = "p5") -> float:
    """One uniform draw from default_rng(crc32(f"{tag}:{seed}:{rec_id}")); tag "p5" for B_k, "p5s" for S_k."""
    return float(np.random.default_rng(zlib.crc32(f"{tag}:{seed}:{rec_id}".encode())).uniform(*u_range))


def offset(seed: int, rec_id: str, t_r: float, u_range=(0.2, 0.8), tag: str = "p5") -> int:
    """d_r = round(u * T_r) positions (Python round; ties have probability 0)."""
    return int(round(draw_u(seed, rec_id, u_range, tag) * t_r))


def shift_labels(lab0: np.ndarray, d: int) -> np.ndarray:
    """Zero-preserving circular shift: roll only the non-zero label values along the labelled positions."""
    lab0 = np.asarray(lab0)
    idx = np.flatnonzero(lab0)
    out = np.zeros_like(lab0)
    out[idx] = np.roll(lab0[idx], d)
    return out


def apply_mask(lab: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.asarray(lab).copy()
    out[~mask] = 0
    return out


def agreement(lab_true: np.ndarray, lab_other: np.ndarray) -> tuple[float, float, int]:
    """(residual, chance, n) on the support = columns labelled in ``lab_true`` (selected and labelled).
    residual = share of support columns whose label is unchanged; chance = sum_s p_s^2 of lab_true's state shares."""
    sup = np.asarray(lab_true) != 0
    n = int(sup.sum())
    if n == 0:
        return float("nan"), float("nan"), 0
    a, b = np.asarray(lab_true)[sup], np.asarray(lab_other)[sup]
    p = np.array([(a == s).mean() for s in CYCLE])
    return float((a == b).mean()), float((p ** 2).sum()), n


def aligned_stats(E: np.ndarray, labels: np.ndarray, prefix: str) -> dict:
    """The 34 statistics of ``aligned_features`` (same formulas, same names) WITHOUT its coverage minimum.
    Used for Arm B_k only for recordings where Arm A passed the coverage minimum. Raises ValueError if S1,
    systole or diastole has no valid column (a pre-registered hard failure)."""
    valid = ~np.isnan(E).any(axis=0)
    sys_m, dia_m, s1_m = (labels == 2) & valid, (labels == 4) & valid, (labels == 1) & valid
    if min(sys_m.sum(), dia_m.sum(), s1_m.sum()) == 0:
        raise ValueError("a shifted phase (S1, systole or diastole) has no valid column")
    nb = E.shape[0]
    es = E[:, sys_m].mean(axis=1) + EPS
    ed = E[:, dia_m].mean(axis=1) + EPS
    e1 = E[:, s1_m].mean(axis=1).sum() + EPS
    f = {}
    for b in range(nb):
        f[f"{prefix}_sysrel{b:02d}"] = float(np.log(es[b] / e1))
    for b in range(nb):
        f[f"{prefix}_sdratio{b:02d}"] = float(np.log(es[b] / ed[b]))
    f[f"{prefix}_sys_entropy"] = _entropy(es)
    f[f"{prefix}_dia_entropy"] = _entropy(ed)
    return f


def pooled_features(E: np.ndarray, labels: np.ndarray, prefix: str) -> dict:
    """Arm C: phase identities removed. Pool every valid column with label in {1, 2, 4} (the columns Arm A uses;
    S2 = 3 excluded, amendment P5-A1):
    e_b = mean band energy + EPS; <prefix>_poolrel<b> = log(e_b / sum_b e_b) (nb features);
    <prefix>_pool_entropy = spectral entropy of e (1 feature). Raises ValueError if the support is empty."""
    sup = np.isin(np.asarray(labels), ARM_A_LABELS) & ~np.isnan(E).any(axis=0)
    if not sup.any():
        raise ValueError("empty support")
    e = E[:, sup].mean(axis=1) + EPS
    tot = e.sum()
    f = {f"{prefix}_poolrel{b:02d}": float(np.log(e[b] / tot)) for b in range(E.shape[0])}
    f[f"{prefix}_pool_entropy"] = _entropy(e)
    return f


def phase_counts(E: np.ndarray, labels: np.ndarray) -> tuple[int, int, int]:
    """Valid selected columns per phase (S1, systole, diastole), as counted by the aligned_features coverage minimum."""
    valid = ~np.isnan(E).any(axis=0)
    return tuple(int(((labels == s) & valid).sum()) for s in (1, 2, 4))
