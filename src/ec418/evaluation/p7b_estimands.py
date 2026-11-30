"""Phase-7B estimands (docs/PROTOCOL_PHASE7B.md; locked).

Leave-one-source-out (LOSO) predictions come from six different models (one per held-out source), so pooling their scores
in one ranking mixes models. The primary AUROC is therefore the STRATIFIED (within-source) AUROC: the concordance over all
positive-negative pairs whose two recordings come from the same held-out source (ties count 1/2); equivalently the
pair-weighted mean of the per-source AUROCs. Pooled AUROC (all pairs) and the equal-weight mean of per-source AUROCs are
secondary. A source with a single class contributes no within-source pair; its per-source AUROC is undefined (NaN) and it
enters only the pooled AUROC.

Bootstrap: clusters (training-b subjects; every other recording its own cluster) resampled with replacement WITHIN each
source, sources in sorted order, clusters in order of first appearance; one resample shared by every arm.
"""
from __future__ import annotations

import numpy as np

MARGIN = 0.03


def _concordance(pos: np.ndarray, neg: np.ndarray) -> tuple[float, int]:
    """(sum of concordance credits, number of pairs) via sorting: credit 1 for pos > neg, 1/2 for ties."""
    if pos.size == 0 or neg.size == 0:
        return 0.0, 0
    neg = np.sort(neg)
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    return float(lo.sum() + 0.5 * (hi - lo).sum()), int(pos.size * neg.size)


def per_stratum_auroc(y, score, strata) -> dict:
    """{stratum: (auroc or nan, n_pairs)}."""
    y, score, strata = np.asarray(y).astype(int), np.asarray(score, float), np.asarray(strata)
    out = {}
    for s in sorted(set(strata.tolist())):
        m = strata == s
        c, n = _concordance(score[m & (y == 1)], score[m & (y == 0)])
        out[s] = (c / n if n else float("nan"), n)
    return out


def stratified_auroc(y, score, strata) -> float:
    """Concordance over within-stratum positive-negative pairs (primary LOSO AUROC). NaN if there is no such pair."""
    d = per_stratum_auroc(y, score, strata)
    num = sum(a * n for a, n in d.values() if n)
    den = sum(n for _, n in d.values())
    return num / den if den else float("nan")


def equal_weight_auroc(y, score, strata) -> float:
    """Mean of the defined per-stratum AUROCs (secondary)."""
    v = [a for a, n in per_stratum_auroc(y, score, strata).values() if n]
    return float(np.mean(v)) if v else float("nan")


def pooled_auroc(y, score) -> float:
    y, score = np.asarray(y).astype(int), np.asarray(score, float)
    c, n = _concordance(score[y == 1], score[y == 0])
    return c / n if n else float("nan")


def stratified_cluster_bootstrap(strata, clusters, n_boot: int, seed: int):
    """Yield n_boot index arrays: within each stratum (sorted), clusters (order of first appearance) drawn with replacement
    (as many draws as clusters in that stratum) from one np.random.default_rng(seed); all rows of a drawn cluster kept."""
    strata, clusters = np.asarray(strata), np.asarray(clusters)
    rng = np.random.default_rng(seed)
    plan = []
    for s in sorted(set(strata.tolist())):
        rows = np.flatnonzero(strata == s)
        order = list(dict.fromkeys(clusters[rows].tolist()))
        plan.append([rows[clusters[rows] == c] for c in order])
    for _ in range(n_boot):
        idx = []
        for groups in plan:
            pick = rng.integers(0, len(groups), size=len(groups))
            idx.extend(groups[i] for i in pick)
        yield np.concatenate(idx)


# ---------------------------------------------------------------- labels (deployment loss; Phase-6/7A structure)
def superiority_label(lo95: float, hi95: float, margin: float = MARGIN) -> str:
    if lo95 > margin:
        return "deployment loss larger than the margin"
    if lo95 > 0:
        return "positive deployment loss; a loss >= 0.03 is not established"
    if hi95 < 0:
        return "negative deployment loss (the mismatched annotation scores higher)"
    return "no significant difference"


def equivalence_label(lo90: float, hi90: float, margin: float = MARGIN) -> str:
    return "practically equivalent within +/-0.03" if (lo90 > -margin and hi90 < margin) else "equivalence not shown"


def overall_label(lo95, hi95, lo90, hi90, margin: float = MARGIN) -> str:
    s = superiority_label(lo95, hi95, margin)
    e = equivalence_label(lo90, hi90, margin)
    parts = ([s] if s != "no significant difference" else []) + ([e] if e.startswith("practically") else [])
    return "; ".join(parts) if parts else "inconclusive"
