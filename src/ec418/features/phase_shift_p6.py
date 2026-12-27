"""Phase-6 helpers (docs/PROTOCOL_V5_PREREG.md, configs/protocol_v5.json). The locked Phase-5 helper
``ec418.features.phase_shift`` is reused unchanged (shift_labels, apply_mask, effective_support, aligned_stats, ...).

Column labels: 0 = unlabelled, 1 = S1, 2 = systole, 3 = S2, 4 = diastole.

Graded random shift G_f,k   d_r = s_r * max(1, round(f * T_r)) labelled positions (Python round, float64), with
                            s_r = -1 if u < 0.5 else +1, u = default_rng(crc32(f"p6g:{f}:{k}:{rec_id}")).random()
                            (f formatted by Python's str(float): 0.02, 0.05, 0.1, 0.2, 0.4); then the Phase-5
                            zero-preserving shift ``phase_shift.shift_labels``, the E4q mask and ``aligned_stats``.
                            Seed strings as generated: p6g:0.02:<k>:<rec_id>, p6g:0.05:..., p6g:0.1:..., p6g:0.2:...,
                            p6g:0.4:<k>:<rec_id>.
Consistent swaps            SW_sd: 2 <-> 4 (systole <-> diastole); SW_full: 1 <-> 3 and 2 <-> 4. Zeros never change.
Half swap SW_half_k (P6-A1) each recording independently gets the SW_full swap if u < 0.5, u = one draw
                            default_rng(crc32(f"p6h:{k}:{rec_id}")).random(); otherwise its labels are unchanged.
Agreement with the reference onsets of S1 (S1 run directly after a diastole run) and S2 (S2 run directly after a systole
annotations                 run), CirCor reference .tsv vs automatic, nearest automatic onset of the same state.
"""
from __future__ import annotations

import zlib

import numpy as np

SWAP_SD = {2: 4, 4: 2}
SWAP_FULL = {1: 3, 3: 1, 2: 4, 4: 2}
SUPPORT_LABELS = (1, 2, 4)        # the columns aligned_features / aligned_stats use (S1, systole, diastole)


# ---------------------------------------------------------------- graded random shift
def draw_sign(f: float, seed: int, rec_id: str, tag: str = "p6g") -> int:
    """s_r in {-1, +1}: one draw u = default_rng(crc32(f"{tag}:{f}:{seed}:{rec_id}")).random(); -1 if u < 0.5."""
    u = float(np.random.default_rng(zlib.crc32(f"{tag}:{f}:{seed}:{rec_id}".encode())).random())
    return -1 if u < 0.5 else 1


def graded_magnitude(f: float, t_r: float) -> int:
    """|d_r| = max(1, round(f * T_r)) labelled positions (Python round of the float64 product)."""
    return int(max(1, round(f * t_r)))


def graded_offset(f: float, seed: int, rec_id: str, t_r: float, tag: str = "p6g") -> int:
    """d_r = s_r * max(1, round(f * T_r))."""
    return draw_sign(f, seed, rec_id, tag) * graded_magnitude(f, t_r)


def level_code(f: float) -> str:
    """Set-name code of a level: 0.02 -> '02', 0.1 -> '10', 0.4 -> '40'."""
    return f"{int(round(f * 100)):02d}"


# ---------------------------------------------------------------- consistent swaps
def swap_labels(lab: np.ndarray, mapping: dict) -> np.ndarray:
    """Replace label values by ``mapping`` (simultaneously); values not in the mapping, including 0, are unchanged."""
    lab = np.asarray(lab)
    out = lab.copy()
    for a, b in mapping.items():
        out[lab == a] = b
    return out


def half_swap_selected(seed: int, rec_id: str, tag: str = "p6h") -> bool:
    """SW_half_k (P6-A1): True (apply SWAP_FULL) if u < 0.5, u = default_rng(crc32(f"{tag}:{seed}:{rec_id}")).random()."""
    return bool(np.random.default_rng(zlib.crc32(f"{tag}:{seed}:{rec_id}".encode())).random() < 0.5)


def half_swap_labels(lab: np.ndarray, seed: int, rec_id: str, tag: str = "p6h") -> tuple[np.ndarray, bool]:
    """(labels, swapped): SWAP_FULL applied if half_swap_selected, else an unchanged copy."""
    sel = half_swap_selected(seed, rec_id, tag)
    return (swap_labels(lab, SWAP_FULL) if sel else np.asarray(lab).copy()), sel


# ---------------------------------------------------------------- support changes (labels only)
def support_change(lab_a: np.ndarray, lab_b: np.ndarray, valid: np.ndarray | None = None,
                   phases=SUPPORT_LABELS) -> dict:
    """Columns entering / leaving the effective support (label in ``phases``, and ``valid`` if given) from A to B.
    Labels are taken after the selection mask."""
    a = np.isin(np.asarray(lab_a), phases)
    b = np.isin(np.asarray(lab_b), phases)
    if valid is not None:
        a, b = a & valid, b & valid
    inter, union = int((a & b).sum()), int((a | b).sum())
    return dict(sup_a=int(a.sum()), sup_b=int(b.sum()), entering=int((b & ~a).sum()), leaving=int((a & ~b).sum()),
                jaccard=inter / union if union else float("nan"), identical=bool(np.array_equal(a, b)))


# ---------------------------------------------------------------- segmentation error
ONSET_RULE = {1: 4, 3: 2}         # S1 onset: S1 directly after diastole; S2 onset: S2 directly after systole


def onsets(seg: np.ndarray, state: int, tol: float = 1e-6) -> np.ndarray:
    """Onset times (s) of ``state`` runs that directly follow a run of ONSET_RULE[state] (contiguous within ``tol``).
    ``seg`` = [start_s, end_s, label] rows; rows with label 0 or non-positive duration are ignored."""
    seg = np.asarray(seg, float).reshape(-1, 3)
    seg = seg[(seg[:, 2] > 0) & (seg[:, 1] > seg[:, 0])]
    seg = seg[np.argsort(seg[:, 0], kind="stable")]
    prev = ONSET_RULE[state]
    out = [seg[i, 0] for i in range(1, len(seg))
           if seg[i, 2] == state and seg[i - 1, 2] == prev and abs(seg[i - 1, 1] - seg[i, 0]) <= tol]
    return np.asarray(out, float)


def match_onsets(expert: np.ndarray, auto: np.ndarray, max_ms: float) -> tuple[np.ndarray, np.ndarray]:
    """For every expert onset: signed error (ms) to the nearest automatic onset (auto - expert; NaN if there is no
    automatic onset; ties go to the earlier automatic onset) and a matched flag (|error| <= max_ms)."""
    expert, auto = np.asarray(expert, float), np.sort(np.asarray(auto, float))
    if expert.size == 0:
        return np.zeros(0), np.zeros(0, bool)
    if auto.size == 0:
        return np.full(expert.size, np.nan), np.zeros(expert.size, bool)
    j = np.clip(np.searchsorted(auto, expert), 1, auto.size - 1) if auto.size > 1 else np.zeros(expert.size, int)
    if auto.size > 1:
        left, right = auto[j - 1], auto[j]
        near = np.where(np.abs(expert - left) <= np.abs(right - expert), left, right)
    else:
        near = np.full(expert.size, auto[0])
    err = (near - expert) * 1000.0
    return err, np.abs(err) <= max_ms
