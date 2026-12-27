"""Phase 7D-1 amendment P7D1-A1 (docs/PROTOCOL_PHASE7D1_A1.md; locked by configs/protocol_phase7d1_lock_a1.sha256).

Primary CNN AUROC = mean over training seeds of the seed-level AUROC (scores averaged over the 5 repeats, never across
seeds; the 7C/7E method). Heart-rate groups for the secondary split. Exclusion-free deployment support.
"""
from __future__ import annotations

import numpy as np

HR_LIMIT_BPM = 125.0          # CinC-seg's shortest heart period is 480 ms; 125 bpm itself is inside its range


def hr_group(hr_bpm) -> np.ndarray:
    hr = np.asarray(hr_bpm, float)
    if not np.all(np.isfinite(hr)):
        raise RuntimeError("missing heart rate")
    return np.where(hr <= HR_LIMIT_BPM, "within", "above")


def deployment_labels(sel, lab_new) -> np.ndarray:
    """CinC-seg labels in the Arm-A window, not restricted to columns the original segmenter labels."""
    return np.where(np.asarray(sel, bool), np.asarray(lab_new), 0)


def seed_mean_auroc(seed_aurocs) -> float:
    a = np.asarray(seed_aurocs, float)
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise RuntimeError("missing seed-level AUROC")
    return float(a.mean())
