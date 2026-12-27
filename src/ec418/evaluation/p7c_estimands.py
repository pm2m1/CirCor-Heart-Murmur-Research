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


REPLICATED, PARTIAL, NOT_REPLICATED = "REPLICATED", "PARTIALLY REPLICATED", "NOT REPLICATED"
DESCRIPTIVE_ONLY = "DESCRIPTIVE ONLY"


def replication_verdict(floor_ok: bool, dep_lo95: float, ret_lo90: float, ret_hi90: float, d050_lo95: float) -> dict:
    """(P7C-A1) Composite replication rule, applied identically to the phase-pooled CNN and to the Phase-7A RF columns:
    (a) discrimination floor passes; (b) deployed SW_full loss lower 95 % > 0; (c) retrained SW_full loss practically
    equivalent (90 % CI inside +/-0.03); (d) deployed - retrained loss at p = 0.5 lower 95 % > 0.
    REPLICATED if (a)-(d); PARTIALLY REPLICATED if (a), (b) and not both (c), (d); NOT REPLICATED if (a) and not (b);
    DESCRIPTIVE ONLY if not (a)."""
    vals = [dep_lo95, ret_lo90, ret_hi90, d050_lo95]
    if not np.all(np.isfinite(vals)):
        raise RuntimeError("non-finite input to the replication rule")
    c = dict(a=bool(floor_ok), b=bool(dep_lo95 > 0), c=bool(ret_lo90 > -MARGIN and ret_hi90 < MARGIN), d=bool(d050_lo95 > 0))
    if not c["a"]:
        v = DESCRIPTIVE_ONLY
    elif not c["b"]:
        v = NOT_REPLICATED
    elif c["c"] and c["d"]:
        v = REPLICATED
    else:
        v = PARTIAL
    return dict(**c, verdict=v)


def below_pf_claim(pf_minus_deployed_lo95: float) -> bool:
    """(P7C-A1) "deployed falls below phase-free" is claimed only if PF - deployed SW_full has lower 95 % > 0.
    Conservative: the PF pool includes S2 audio, which the phase-pooled pools do not."""
    if not np.isfinite(pf_minus_deployed_lo95):
        raise RuntimeError("non-finite bound")
    return bool(pf_minus_deployed_lo95 > 0)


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
