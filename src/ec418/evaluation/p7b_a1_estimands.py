"""Phase-7B amendment P7B-A1 secondary estimands (docs/PROTOCOL_PHASE7B.md, section "P7B-A1"; locked by
configs/protocol_phase7b_lock_a1.sha256). Built only from the locked p7b_estimands functions.

* per-source deployment losses: AUROC_s(reference) - AUROC_s(arm) for every held-out source s (NaN if s is single-class);
* equal-weight deployment loss: unweighted mean of the defined per-source losses (every source with both classes);
* stratified AUROC excluding sources (registered: training-e), i.e. the within-source pair concordance over the
  remaining sources' held-out predictions (their models were still trained with training-e in the training sources);
* descriptive-only rule: a source with fewer than MIN_PER_CLASS eligible recordings of either class gets a point estimate
  and percentile CI but no label;
* stratum rule: the label-difference stratum keeps its CIs and labels (TOST) iff it has >= MIN_STRATUM_ABNORMAL abnormal
  recordings overall.
"""
from __future__ import annotations

import numpy as np

from ec418.evaluation.p7b_estimands import per_stratum_auroc, stratified_auroc

MIN_PER_CLASS = 10
MIN_STRATUM_ABNORMAL = 50
EXCLUDED_SOURCES = ("training-e",)


def per_source_losses(y, score_ref, score_arm, source) -> dict:
    """{source: AUROC_s(ref) - AUROC_s(arm)} (NaN where the source is single-class)."""
    a = per_stratum_auroc(y, score_ref, source)
    b = per_stratum_auroc(y, score_arm, source)
    if a.keys() != b.keys():
        raise ValueError("reference and arm have different sources")
    return {s: (a[s][0] - b[s][0]) if a[s][1] else float("nan") for s in a}


def equal_weight_loss(y, score_ref, score_arm, source) -> float:
    """Unweighted mean of the defined per-source deployment losses; NaN if none is defined."""
    v = [d for d in per_source_losses(y, score_ref, score_arm, source).values() if np.isfinite(d)]
    return float(np.mean(v)) if v else float("nan")


def stratified_auroc_excluding(y, score, source, exclude=EXCLUDED_SOURCES) -> float:
    """Stratified (within-source) AUROC over the held-out predictions of the sources not in ``exclude``."""
    y, score, source = np.asarray(y), np.asarray(score, float), np.asarray(source)
    keep = ~np.isin(source, list(exclude))
    if not keep.any():
        raise ValueError("every source excluded")
    return stratified_auroc(y[keep], score[keep], source[keep])


def descriptive_only_sources(y, source, min_per_class: int = MIN_PER_CLASS) -> list:
    """Sources (sorted) with fewer than ``min_per_class`` recordings of either class: descriptive only, no label."""
    y, source = np.asarray(y).astype(int), np.asarray(source)
    out = []
    for s in sorted(set(source.tolist())):
        m = source == s
        if min(int((y[m] == 0).sum()), int((y[m] == 1).sum())) < min_per_class:
            out.append(s)
    return out


def stratum_inferential(n_abnormal: int, threshold: int = MIN_STRATUM_ABNORMAL) -> bool:
    """True iff the label-difference stratum analysis keeps CIs with labels (TOST); False -> descriptive only."""
    return int(n_abnormal) >= threshold
