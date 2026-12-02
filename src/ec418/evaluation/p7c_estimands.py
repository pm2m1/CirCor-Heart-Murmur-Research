"""Phase-7C estimands, decision rules and control criteria (docs/PROTOCOL_PHASE7C.md sections 4-5; locked).

AUROCs: per training seed, patient scores averaged over the 5 repeats (never across seeds); the arm AUROC is the mean of
the 5 seed-level AUROCs. Losses: AUROC(correct) - AUROC(other). Intervals: percentile, from one joint subject bootstrap
(ec418.evaluation.metrics.subject_bootstrap, 2,000 resamples, seed 2) shared by every arm and the Phase-7A RF columns.
"""
from __future__ import annotations

import numpy as np

from .p7_estimands import MARGIN, auroc, percentile_ci  # noqa: F401  (MARGIN = 0.03, unchanged)

FLOOR = 0.65                     # discrimination floor: lower 95 % bound of the phase-correct CNN AUROC
POS_CLEAN_MIN = 0.95             # synthetic positive control: phase-pooled clean AUROC >= 0.95
POS_PF_MAX = 0.60                # phase-free AUROC <= 0.60
POS_COLLAPSE_MIN = 0.30          # clean - deployed full swap >= 0.30
NEG_BAND = (0.40, 0.60)          # synthetic negative control: every model's seed-mean AUROC in [0.40, 0.60]
                                 # (researcher decision 2026-12-02; the prompt fixed no number)
DESCRIPTIVE = "descriptive only (discrimination floor not met)"


def floor_met(lo95: float) -> bool:
    if not np.isfinite(lo95):
        raise RuntimeError("non-finite floor bound")
    return bool(lo95 >= FLOOR)


def loss_label(lo95: float, hi95: float, margin: float = MARGIN) -> str:
    """Labels for a loss L = AUROC(correct phases) - AUROC(other) (Phase-7A label rules, worded for a loss)."""
    if lo95 > margin:
        return "loss larger than the margin"
    if lo95 > 0:
        return "positive loss; a loss >= 0.03 is not established"
    if hi95 < 0:
        return "the other arm scores higher than correct phases"
    return "no significant difference"


def difference_label(lo95: float, hi95: float, margin: float = MARGIN) -> str:
    """Labels for D = deployed loss - retrained loss (verbatim Phase-7A rules)."""
    if lo95 > margin:
        return "deployed loss exceeds retrained loss by more than the margin"
    if lo95 > 0:
        return "deployed loss exceeds retrained loss; a difference >= 0.03 is not established"
    if hi95 < 0:
        return "retrained loss exceeds deployed loss"
    return "no significant difference"


def equivalence_label(lo90: float, hi90: float, margin: float = MARGIN) -> str:
    return ("practically equivalent within +/-0.03" if (lo90 > -margin and hi90 < margin)
            else "equivalence not shown")


def labelled(kind: str, lo95, hi95, lo90, hi90, floor_ok: bool) -> dict:
    """Superiority, equivalence and overall labels; all three are DESCRIPTIVE when the floor is not met."""
    if not floor_ok:
        return dict(superiority=DESCRIPTIVE, equivalence=DESCRIPTIVE, overall=DESCRIPTIVE)
    s = (loss_label if kind == "loss" else difference_label)(lo95, hi95)
    e = equivalence_label(lo90, hi90)
    parts = ([s] if s != "no significant difference" else []) + ([e] if e.startswith("practically") else [])
    return dict(superiority=s, equivalence=e, overall="; ".join(parts) if parts else "inconclusive")


def pattern(floor_ok: bool, upside_lo95: float, retrained_lo90: float, retrained_hi90: float,
            primary_lo95: float, below_pf_lo95: float) -> dict:
    """The three-part Phase 5-7A pattern, read with the registered 0 / +/-0.03 rules only.
    (1) upside: AUROC(pp correct) - AUROC(pf) has lower 95 % > 0;
    (2) retrained consistent swap nearly free: AUROC(correct) - AUROC(retrained SW_full) 90 % CI inside +/-0.03;
    (3) deployed mismatch costly: primary lower 95 % > 0.03 AND AUROC(pf) - AUROC(deployed SW_full) lower 95 % > 0.
    'replicated' only if the floor is met and all three hold; with the floor not met every part is descriptive."""
    parts = dict(upside=upside_lo95 > 0, retrained_free=(retrained_lo90 > -MARGIN and retrained_hi90 < MARGIN),
                 deployed_costly=(primary_lo95 > MARGIN and below_pf_lo95 > 0))
    if not floor_ok:
        return dict(**parts, verdict=DESCRIPTIVE)
    n = sum(parts.values())
    verdict = ("pattern replicated (all three parts)" if n == 3 else
               "pattern not replicated (no part holds)" if n == 0 else "pattern partly replicated")
    return dict(**parts, verdict=verdict)


def seed_mean_auroc(y, score_by_seed) -> float:
    """Mean over seeds of the AUROC of each seed's repeat-averaged scores; score_by_seed: (n_patients, n_seeds)."""
    s = np.asarray(score_by_seed, float)
    if s.ndim != 2 or not np.all(np.isfinite(s)):
        raise RuntimeError("bad score matrix")
    return float(np.mean([auroc(y, s[:, j]) for j in range(s.shape[1])]))


def positive_control_pass(auc_clean_pp: float, auc_pf: float, auc_deployed_swap: float) -> dict:
    c = dict(clean=auc_clean_pp >= POS_CLEAN_MIN, phase_free=auc_pf <= POS_PF_MAX,
             collapse=(auc_clean_pp - auc_deployed_swap) >= POS_COLLAPSE_MIN)
    return dict(**c, passed=all(c.values()))


def negative_control_pass(aucs: dict) -> dict:
    """aucs: model -> seed-mean AUROC (phase-pooled clean, phase-free, phase-pooled deployed full swap)."""
    lo, hi = NEG_BAND
    c = {k: bool(lo <= v <= hi) for k, v in aucs.items()}
    return dict(**c, passed=all(c.values()) and len(c) > 0)
