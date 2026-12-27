"""Phase-7B amendment P7B-A1: labels of the deployment-realistic arm H->S_full (docs/PROTOCOL_PHASE7B.md, "P7B-A1";
locked by configs/protocol_phase7b_lock_a1.sha256).

S_full = the Springer (S) column labels on EVERY column S labels, without restriction to the H/S common support and without
removing H noisy spans: what a deployed pipeline would see if it ran the automatic segmenter and nothing else. Compared
with the H arm, the S_full arm therefore uses different audio by design (H noisy spans and any column H leaves unlabelled
are included). The recording set is NOT re-derived: eligibility stays the registered common-support rule
(results/tables/p7b/eligibility.csv), so H->H and H->S_full are paired on identical recordings.
"""
from __future__ import annotations

import numpy as np

from ec418.features.extract import MIN_DIA_COLUMNS, MIN_S1_COLUMNS, MIN_SYS_COLUMNS


def sfull_labels(lab_s: np.ndarray) -> np.ndarray:
    """S_full labels: a copy of the full S column labels (0 only where S itself labels nothing)."""
    return np.asarray(lab_s).copy()


def check_sfull(lab_sfull: np.ndarray, lab_s_cs: np.ndarray, cs: np.ndarray, E: np.ndarray) -> dict:
    """Gate G-A1-SFULL for one eligible recording (explicit errors): S_full labels cover the common support, equal the
    common-support S labels there, and meet the coverage minimum on valid columns. Returns the number of columns S_full
    adds outside the common support and whether S_full differs from the common-support S labels."""
    lab_sfull, lab_s_cs, cs = np.asarray(lab_sfull), np.asarray(lab_s_cs), np.asarray(cs, bool)
    if not (lab_sfull.shape == lab_s_cs.shape == cs.shape) or E.shape[1] != cs.size:
        raise ValueError("S_full: shape mismatch")
    if np.any(lab_sfull[cs] == 0):
        raise ValueError("S_full does not cover the common support")
    if np.any(lab_sfull[cs] != lab_s_cs[cs]) or np.any(lab_s_cs[~cs] != 0):
        raise ValueError("S_full differs from the S labels on the common support")
    valid = ~np.isnan(E).any(axis=0)
    c = {code: int(((lab_sfull == code) & valid).sum()) for code in (1, 2, 4)}
    if c[1] < MIN_S1_COLUMNS or c[2] < MIN_SYS_COLUMNS or c[4] < MIN_DIA_COLUMNS:
        raise ValueError(f"S_full below the coverage minimum: {c}")
    added = int(((lab_sfull != 0) & ~cs).sum())
    return {"added_cols": added, "differs": added > 0}
