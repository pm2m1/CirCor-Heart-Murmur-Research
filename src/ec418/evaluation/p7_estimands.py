"""Phase-7A estimands and summaries (docs/PROTOCOL_PHASE7A.md section 4; locked with the protocol).

Notation: L_R(p) = AUROC(A) - mean_k AUROC(arm_{p,k}) in regime R (R1 retrained, R2 deployed); AUROCs on
repeat-averaged patient scores, seed-level AUROCs averaged (scores are never averaged across seeds).
D(p) = L_R2(p) - L_R1(p). Primary: ID = sum_p w_p D(p) over the intermediate doses with normalized trapezoidal weights.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

MARGIN = 0.03


# ---------------------------------------------------------------- integration
def trapezoid_weights(doses) -> np.ndarray:
    """Normalized trapezoidal weights over the sorted knots ``doses`` (sum 1): the trapezoid-rule integral of a
    piecewise-linear curve through the knots divided by the dose range. Raises ValueError on <2 or unsorted knots."""
    x = np.asarray(doses, float)
    if x.size < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("need >= 2 strictly increasing doses")
    h = np.diff(x)
    w = np.zeros(x.size)
    w[:-1] += h / 2
    w[1:] += h / 2
    return w / (x[-1] - x[0])


def integrated(values, doses) -> float | np.ndarray:
    """sum_p w_p * values[p]; ``values`` has the dose axis last (works on bootstrap matrices)."""
    return np.asarray(values, float) @ trapezoid_weights(doses)


# ---------------------------------------------------------------- intervals
def percentile_ci(boot, level: float) -> tuple[float, float]:
    """Percentile interval; any non-finite bootstrap value is a hard failure (RuntimeError)."""
    b = np.asarray(boot, float)
    if b.size == 0 or not np.all(np.isfinite(b)):
        raise RuntimeError("missing or non-finite bootstrap value")
    a = (1 - level) / 2 * 100
    return float(np.percentile(b, a)), float(np.percentile(b, 100 - a))


def simultaneous_band(theta_hat, boot, level: float = 0.95) -> tuple[np.ndarray, np.ndarray, float]:
    """Max-|t| simultaneous band over the last axis: theta_hat (m,), boot (B, m). Returns (lo, hi, c) with
    c = level-quantile of max_j |boot_j - theta_hat_j| / sd_j, sd_j = bootstrap SD. Components with sd 0 get width 0."""
    th = np.asarray(theta_hat, float)
    b = np.asarray(boot, float)
    if b.ndim != 2 or b.shape[1] != th.size or not np.all(np.isfinite(b)):
        raise RuntimeError("bad bootstrap matrix for the simultaneous band")
    sd = b.std(axis=0, ddof=1)
    z = np.where(sd > 0, np.abs(b - th) / np.where(sd > 0, sd, 1.0), 0.0)
    c = float(np.quantile(z.max(axis=1), level))
    return th - c * sd, th + c * sd, c


# ---------------------------------------------------------------- decision labels (primary endpoint)
def superiority_label(lo95: float, hi95: float, margin: float = MARGIN) -> str:
    """Labels for ID = deployed loss - retrained loss (95 % CI)."""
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


def overall_label(lo95, hi95, lo90, hi90, margin: float = MARGIN) -> str:
    s = superiority_label(lo95, hi95, margin)
    e = equivalence_label(lo90, hi90, margin)
    parts = ([s] if s != "no significant difference" else []) + ([e] if e.startswith("practically") else [])
    return "; ".join(parts) if parts else "inconclusive"


# ---------------------------------------------------------------- calibration and accuracy
def brier(y, s) -> float:
    y, s = np.asarray(y, float), np.asarray(s, float)
    return float(np.mean((s - y) ** 2))


def _logit(s, clip):
    s = np.clip(np.asarray(s, float), clip, 1 - clip)
    return np.log(s / (1 - s))


def _newton_logistic(X, y, offset, iters=100, tol=1e-10):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = offset + X @ beta
        p = 1 / (1 + np.exp(-eta))
        g = X.T @ (y - p)
        Hm = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(Hm, g)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            return beta, True
    return beta, False


def calibration(y, s, clip: float = 1e-3) -> dict:
    """Calibration intercept (calibration-in-the-large: logit P(y) = a + logit(s), slope fixed at 1) and slope
    (logit P(y) = a + b logit(s)); scores clipped to [clip, 1 - clip]. Not estimable (NaN, estimable False) when y has
    one class, logit(s) has < 2 distinct values, the fit does not converge or is non-finite."""
    y = np.asarray(y, float)
    z = _logit(s, clip)
    out = dict(cal_intercept=float("nan"), cal_slope=float("nan"), estimable=False)
    if np.unique(y).size < 2 or np.unique(z).size < 2:
        return out
    try:
        (a,), ok1 = _newton_logistic(np.ones((y.size, 1)), y, z)
        (a2, b), ok2 = _newton_logistic(np.column_stack([np.ones(y.size), z]), y, np.zeros(y.size))
    except np.linalg.LinAlgError:
        return out
    if ok1 and ok2 and np.isfinite([a, a2, b]).all():
        out.update(cal_intercept=float(a), cal_slope=float(b), estimable=True)
    return out


# ---------------------------------------------------------------- pair-type decomposition (descriptive)
def pair_type_decomposition(y, score, status) -> list[dict]:
    """Descriptive AUROC decomposition over positive-negative patient pairs by (status of the positive, status of the
    negative), status in {'unswapped', 'mixed', 'swapped'} (share of the patient's eligible recordings swapped: 0,
    strictly between, 1). Per pair type: n_pairs, share of all pairs, concordance (P(score_pos > score_neg) + 0.5 ties).
    The pair-weighted mean of the concordances equals the overall AUROC."""
    y, score, status = np.asarray(y).astype(int), np.asarray(score, float), np.asarray(status)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    total = pos.size * neg.size
    out = []
    for sp in ("unswapped", "mixed", "swapped"):
        for sn in ("unswapped", "mixed", "swapped"):
            P, N = score[pos[status[pos] == sp]], score[neg[status[neg] == sn]]
            n = P.size * N.size
            if n == 0:
                conc = float("nan")
            else:
                d = P[:, None] - N[None, :]
                conc = float(((d > 0).sum() + 0.5 * (d == 0).sum()) / n)
            out.append(dict(pos_status=sp, neg_status=sn, n_pairs=int(n), share_pairs=n / total if total else float("nan"),
                            concordance=conc))
    return out


def auroc(y, s) -> float:
    return float(roc_auc_score(np.asarray(y).astype(int), np.asarray(s, float)))
