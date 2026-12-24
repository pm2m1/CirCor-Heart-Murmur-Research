"""Phase-7E estimands, perturbations and decision rules (docs/PROTOCOL_PHASE7E.md; configs/protocol_phase7e.json; locked).

Losses are AUROC(correct phases) - AUROC(arm). AUROCs: per seed, patient scores averaged over the 5 repeats (never across
seeds); the arm AUROC is the mean of the seed-level AUROCs. Intervals: percentile, from one joint linked-subject bootstrap
(ec418.evaluation.metrics.subject_bootstrap, 2,000 resamples, seed 2) shared by every arm. Decision thresholds below were
fixed by the researcher on 2026-12-24 before any Phase-7E outcome existed (see the protocol for each source).
"""
from __future__ import annotations

import zlib

import numpy as np

from .p7_estimands import MARGIN, auroc, percentile_ci  # noqa: F401  (MARGIN = 0.03, unchanged since Phase 1)
from .p7c_estimands import FLOOR, difference_label, equivalence_label, loss_label  # noqa: F401

E1_MARGIN = 0.01                 # E1 primary: margin on the Present - Absent mean column disagreement (researcher)
E1_HIGH_AGREEMENT_MAX = 0.10     # E1 leakage test 2: high-agreement recordings have column disagreement <= 0.10 (prompt)
E1_QUALITY_AUROC_MIN = 0.60      # E1 leakage test 1: quality-only AUROC lower 95 % bound > 0.60 (prompt)
E2_FLAT = MARGIN                 # E2: "flat" = 90 % CI inside +/-0.03 (prompt example, confirmed by the researcher)
ECE_BINS = 10                    # E4: 10 equal-width bins on [0, 1] (researcher)
MS_PER_COLUMN = 8.0              # 16 samples at 2 kHz
MS_TAG = "p7e"                   # fixed-ms seed string p7e:ms{d}:{k}:{rec_id}
SWAP_SD = {2: 4, 4: 2}


# ---------------------------------------------------------------- perturbations (labels only)
def ms_columns(d_ms: float) -> int:
    """|d| in labelled positions for a fixed shift of d_ms: max(1, round(d_ms / 8)) with Python round (28 -> 4, 56 -> 7)."""
    return int(max(1, round(d_ms / MS_PER_COLUMN)))


def ms_sign(d_ms: int, seed: int, rec_id: str, tag: str = MS_TAG) -> int:
    """s_r = -1 if u < 0.5 else +1; u = default_rng(crc32(f"{tag}:ms{d_ms}:{seed}:{rec_id}")).random(), one draw."""
    u = float(np.random.default_rng(zlib.crc32(f"{tag}:ms{int(d_ms)}:{seed}:{rec_id}".encode())).random())
    return -1 if u < 0.5 else 1


def ms_offset(d_ms: int, seed: int, rec_id: str, tag: str = MS_TAG) -> int:
    """d_r = s_r * ms_columns(d_ms): the same for every recording regardless of its cycle length T_r."""
    return ms_sign(d_ms, seed, rec_id, tag) * ms_columns(d_ms)


def overlap_sd24(lab_a: np.ndarray, lab_shift: np.ndarray, lab_sd: np.ndarray) -> tuple[float, int]:
    """E3 registered overlap: among the columns where A (masked) is systole or diastole, the share where the shifted label
    (masked) equals the SW_sd label (masked). Returns (share, n); share is NaN when n = 0."""
    a = np.asarray(lab_a)
    m = np.isin(a, (2, 4))
    n = int(m.sum())
    if n == 0:
        return float("nan"), 0
    return float((np.asarray(lab_shift)[m] == np.asarray(lab_sd)[m]).mean()), n


# ---------------------------------------------------------------- E1
def e1_primary_label(lo95: float, hi95: float, margin: float = E1_MARGIN) -> dict:
    """Present - Absent mean column disagreement. 'worse' if lo95 > margin; 'better' if hi95 < -margin; 'no class difference'
    if the 95 % CI lies inside (-margin, margin); otherwise 'inconclusive'. Always also states whether the CI excludes 0."""
    if not (np.isfinite(lo95) and np.isfinite(hi95)):
        raise RuntimeError("non-finite E1 bound")
    if lo95 > margin:
        lab = "Present segmented worse by more than the margin"
    elif hi95 < -margin:
        lab = "Present segmented better by more than the margin"
    elif lo95 > -margin and hi95 < margin:
        lab = "no class difference beyond the margin"
    else:
        lab = "inconclusive"
    return dict(label=lab, ci_excludes_zero=bool(lo95 > 0 or hi95 < 0))


def e1_quality_carries_label(lo95: float) -> bool:
    """Leakage test 1: segmentation behaviour itself carries label information if the quality-only AUROC lower 95 % > 0.60."""
    if not np.isfinite(lo95):
        raise RuntimeError("non-finite bound")
    return bool(lo95 > E1_QUALITY_AUROC_MIN)


def e1_inflation(loss_lo95: float, loss_hi95: float) -> dict:
    """Leakage test 2: loss = AUROC(A, all eligible) - AUROC(A, high-agreement recordings) on the same patients.
    'segmentation error inflates the result' if the loss is larger than the margin (lower 95 % > 0.03)."""
    if not (np.isfinite(loss_lo95) and np.isfinite(loss_hi95)):
        raise RuntimeError("non-finite bound")
    return dict(inflates=bool(loss_lo95 > MARGIN), label=loss_label(loss_lo95, loss_hi95))


# ---------------------------------------------------------------- E2
def e2_slope_label(lo90: float, hi90: float, flat: float = E2_FLAT) -> str:
    """Slope = deployed loss (high-HR tertile) - deployed loss (low-HR tertile), 90 % CI.
    rising if lo90 > 0; falling if hi90 < 0 (these take precedence); flat if the CI lies inside (-0.03, 0.03);
    otherwise inconclusive."""
    if not (np.isfinite(lo90) and np.isfinite(hi90)):
        raise RuntimeError("non-finite E2 bound")
    if lo90 > 0:
        return "rising"
    if hi90 < 0:
        return "falling"
    if lo90 > -flat and hi90 < flat:
        return "flat"
    return "inconclusive"


def e2_verdict(labels: dict) -> str:
    """labels: arm -> slope label for G005, G010 (fraction shifts) and ms28, ms56 (fixed-ms shifts).
    'tolerance scales with the cycle' if both G arms are flat and both ms arms rising;
    'tolerance fixed in ms' if both ms arms are flat and both G arms falling; otherwise 'inconclusive'."""
    need = {"G005", "G010", "ms28", "ms56"}
    if set(labels) != need:
        raise RuntimeError(f"E2 verdict needs exactly {sorted(need)}")
    g = [labels["G005"], labels["G010"]]
    m = [labels["ms28"], labels["ms56"]]
    if all(x == "flat" for x in g) and all(x == "rising" for x in m):
        return "tolerance scales with the cycle"
    if all(x == "flat" for x in m) and all(x == "falling" for x in g):
        return "tolerance fixed in ms"
    return "inconclusive"


# ---------------------------------------------------------------- E3
def e3_supported(ret_diff_hi90: float) -> str:
    """ret_diff = retrained loss at f = 0.5 (the sd24-overlap maximum) - retrained loss at f = 0.2.
    'supported' if its 90 % upper bound < 0, else 'not supported'. The deployed curve is descriptive."""
    if not np.isfinite(ret_diff_hi90):
        raise RuntimeError("non-finite E3 bound")
    return "supported" if ret_diff_hi90 < 0 else "not supported"


# ---------------------------------------------------------------- E5
def e5_label(lo95: float, hi95: float, lo90: float, hi90: float, margin: float = MARGIN) -> dict:
    """Paired RF - CNN difference in deployed loss (Phase-7A difference labels, worded for this contrast)."""
    if not np.all(np.isfinite([lo95, hi95, lo90, hi90])):
        raise RuntimeError("non-finite E5 bound")
    if lo95 > margin:
        s = "RF loss exceeds CNN loss by more than the margin"
    elif lo95 > 0:
        s = "RF loss exceeds CNN loss; a difference >= 0.03 is not established"
    elif hi95 < 0:
        s = "CNN loss exceeds RF loss"
    else:
        s = "no significant difference"
    return dict(superiority=s, equivalence=equivalence_label(lo90, hi90))


def largest_equivalent_shift(levels, lo90, hi90, margin: float = MARGIN):
    """Largest tested level whose deployed loss has a 90 % CI inside (-margin, margin); None if none."""
    ok = [lv for lv, a, b in zip(levels, lo90, hi90) if a > -margin and b < margin]
    return max(ok) if ok else None


def smallest_below_pf_shift(levels, minus_pf_hi95):
    """Smallest tested level at which AUROC(arm) - AUROC(matching phase-free model) has a 95 % upper bound < 0."""
    ok = [lv for lv, b in zip(levels, minus_pf_hi95) if b < 0]
    return min(ok) if ok else None


# ---------------------------------------------------------------- E4 / E6
def ece(y, s, bins: int = ECE_BINS) -> float:
    """Expected calibration error with ``bins`` equal-width bins on [0, 1] (last bin closed):
    sum_b (n_b / N) |mean(y_b) - mean(s_b)|."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    if y.shape != s.shape or y.size == 0 or not np.all(np.isfinite(s)) or s.min() < 0 or s.max() > 1:
        raise RuntimeError("bad ECE input")
    idx = np.minimum((s * bins).astype(int), bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - s[m].mean())
    return float(tot)


def reversal_pair(a: float) -> tuple[float, float]:
    """(AUROC, max(AUROC, 1 - AUROC)): separates a reversed ranking from lost information (E6)."""
    if not np.isfinite(a):
        raise RuntimeError("non-finite AUROC")
    return float(a), float(max(a, 1.0 - a))
