"""Phase 7D-1 supports and decision rules (docs/PROTOCOL_PHASE7D1.md; configs/protocol_phase7d1.json; locked).

Loss = AUROC(REF-cs) - AUROC(arm). Intervals are percentile intervals of the joint linked-subject bootstrap. The 97.5 %
interval (1.25, 98.75) decides losses and "below phase-free"; the 95 % interval (2.5, 97.5) decides equivalence: both are
the Bonferroni adjustment for two co-primary endpoints.
"""
from __future__ import annotations

import numpy as np

MARGIN = 0.03
FLOOR = 0.65
CI_LOSS = (1.25, 98.75)
CI_EQUIV = (2.5, 97.5)
MIN_COLUMNS = {1: 10, 2: 40, 4: 40}          # registered coverage rule: valid S1, systole, diastole columns
MEANING = {
    "both": "A real segmenter change harms both models. The deployment warning does not rest on simulation alone.",
    "rf_only": "Harm depends on the features, in line with the 7E timing result.",
    "equivalent": "A real change between two similar segmenters is within tolerance on CirCor. The large simulated losses then "
                  "describe convention changes that this pair of segmenters does not produce, and the papers must say so prominently.",
}


def common_support(sel, lab_a, lab_b) -> np.ndarray:
    """Columns inside the Arm-A window that both label sets label (non-zero)."""
    return np.asarray(sel, bool) & (np.asarray(lab_a) != 0) & (np.asarray(lab_b) != 0)


def restrict(lab, support) -> np.ndarray:
    """Labels on the support, 0 elsewhere."""
    return np.where(np.asarray(support, bool), np.asarray(lab), 0)


def eligible(lab, valid) -> bool:
    lab, valid = np.asarray(lab), np.asarray(valid, bool)
    return all(int(((lab == s) & valid).sum()) >= n for s, n in MIN_COLUMNS.items())


def eligible_both(lab_a, lab_b, support, valid) -> bool:
    """One eligibility decision shared by every paired arm: the coverage rule holds under both label sets."""
    return eligible(restrict(lab_a, support), valid) and eligible(restrict(lab_b, support), valid)


def _finite(*x):
    if not np.all(np.isfinite(x)):
        raise RuntimeError("non-finite bound")


def floor_ok(ref_lo95: float) -> bool:
    _finite(ref_lo95)
    return ref_lo95 >= FLOOR


def endpoint(lo975: float, lo95: float, hi95: float, ref_lo95: float) -> dict:
    """Labels of one co-primary endpoint. "Loss shown" and "practically equivalent" are separate statements and can both
    hold (a real loss smaller than the margin); then both are reported. A model below the floor gets no label."""
    _finite(lo975, lo95, hi95)
    if lo975 > lo95:
        raise RuntimeError("the 97.5 % lower bound cannot exceed the 95 % lower bound")
    if not floor_ok(ref_lo95):
        return dict(decides=False, loss=False, larger=False, equivalent=False, label="descriptive only (below the discrimination floor)")
    loss, larger, eq = lo975 > 0, lo975 > MARGIN, lo95 > -MARGIN and hi95 < MARGIN
    if larger:
        lab = "loss larger than the margin"
    elif loss and eq:
        lab = "loss shown; practically equivalent (loss smaller than the margin)"
    elif loss:
        lab = "loss shown"
    elif eq:
        lab = "practically equivalent"
    else:
        lab = "inconclusive"
    return dict(decides=True, loss=loss, larger=larger, equivalent=eq, label=lab)


def below_phase_free(pf_minus_dep_lo975: float) -> bool:
    _finite(pf_minus_dep_lo975)
    return pf_minus_dep_lo975 > 0


def meanings(rf: dict, cnn: dict) -> list[str]:
    """Registered statements that apply. Every other pattern has no joint meaning: each endpoint is reported by itself."""
    if not (rf["decides"] and cnn["decides"]):
        return []
    out = []
    if rf["loss"] and cnn["loss"]:
        out.append(MEANING["both"])
    if rf["loss"] and not cnn["loss"]:
        out.append(MEANING["rf_only"])
    if rf["equivalent"] and cnn["equivalent"]:
        out.append(MEANING["equivalent"])
    return out
