"""Phase-7A helpers: convention-mixture dose-response (docs/PROTOCOL_PHASE7A.md, configs/protocol_phase7a.json).

Column labels (``column_labels``): 0 = unlabelled, 1 = S1, 2 = systole, 3 = S2, 4 = diastole.

Hash rank      u(k, rec) = default_rng(crc32(f"p6h:{k}:{rec_id}")).random() -- the SW_half_k draw of Phase 6
               (``phase_shift_p6.half_swap_selected``), so the Phase-6 SW_half_k assignment is the dose-0.5 subset.
Dose p         recording ``rec_id`` is swapped at dose p under seed k iff u(k, rec) < p (strict). Subsets are nested
               in p for every seed (u < p implies u < p' for p' > p); p = 0 swaps nothing; p = 1 swaps every recording
               (random() lies in [0, 1)). The unit is the recording; the draw does not depend on fold, role, regime,
               family, representation, classifier or any label.
Family F       swapped recordings get SWAP_FULL (1<->3, 2<->4; Phase-6 SW_full; the support changes: true S2 enters
               as "S1", true S1 leaves). F at p = 0.5 is Phase-6 SW_half_k; F at p = 1 is Phase-6 SW_full.
Family D       swapped recordings get SWAP_SD (2<->4; Phase-6 SW_sd; support identical to A). D at p = 1 is SW_sd.
Phase-free PF  ``whole_features`` (the 34 W statistics) on the valid selected columns whose label is in {1,2,3,4}.
               Every swap is a permutation of {1,2,3,4} that keeps zeros, so PF is identical under every arm.
"""
from __future__ import annotations

import zlib

import numpy as np

from .extract import whole_features
from .phase_shift_p6 import SWAP_FULL, SWAP_SD, swap_labels

RNG_TAG = "p6h"                 # seed string f"p6h:{seed}:{rec_id}" (Phase-6 SW_half_k, P6-A1)
FAMILIES = {"F": SWAP_FULL, "D": SWAP_SD}
PF_LABELS = (1, 2, 3, 4)


def draw_u(seed: int, rec_id: str, tag: str = RNG_TAG) -> float:
    """u = default_rng(crc32(f"{tag}:{seed}:{rec_id}")).random(), in [0, 1)."""
    return float(np.random.default_rng(zlib.crc32(f"{tag}:{seed}:{rec_id}".encode())).random())


def swapped_at(p: float, u: float) -> bool:
    """True iff u < p (strict). p = 0 -> never; p = 1 -> always (u < 1)."""
    return bool(u < p)


def dose_code(p: float) -> str:
    """Set-name code of a dose: 0.1 -> '010', 0.25 -> '025', 0.5 -> '050', 1.0 -> '100'."""
    return f"{int(round(p * 100)):03d}"


def set_name(family: str, p: float, seed: int) -> str:
    """'P7F025k101' etc. (without the _<rep> suffix)."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    return f"P7{family}{dose_code(p)}k{seed}"


def mix_labels(lab0: np.ndarray, p: float, seed: int, rec_id: str, family: str,
               tag: str = RNG_TAG) -> tuple[np.ndarray, bool]:
    """(labels, swapped): the family's swap applied iff u(seed, rec_id) < p, else an unchanged copy."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    sel = swapped_at(p, draw_u(seed, rec_id, tag))
    return (swap_labels(lab0, FAMILIES[family]) if sel else np.asarray(lab0).copy()), sel


def phase_free_support(E: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Boolean mask: valid (finite) columns whose label is in {1,2,3,4} (labels taken after the selection mask)."""
    return np.isin(np.asarray(labels), PF_LABELS) & ~np.isnan(E).any(axis=0)


def phase_free_features(E: np.ndarray, labels: np.ndarray, prefix: str) -> dict:
    """PF: ``whole_features`` (rel_b, burst_b, entropy, frame_entropy; 34 for 16 bands) of the phase-free support,
    columns kept in time order. Raises ValueError if the support is empty."""
    sup = phase_free_support(E, labels)
    if not sup.any():
        raise ValueError("empty phase-free support")
    return whole_features(E[:, sup], prefix)
