"""Synthetic controls and the benchmark generator for Phase 7C (numpy only; never mixed with real data).

Positive control ("twins"). Each pair shares one wholly synthetic audio signal and differs only in its phase labels:
  audio (4 kHz, 12 s, then the real preprocessing: resample to 2 kHz, band-pass 25-900 Hz, z-normalise) is a train of
  clicks A, interval A, click B, interval B, ... starting at a random point of the first cycle. Clicks A and B are drawn
  from ONE distribution (duration U(80, 120) ms, Hann-windowed sinusoid of U(40, 120) Hz, amplitude U(0.8, 1.2)); both
  interval types have durations from ONE distribution, U(200, 350) ms. Every interval A carries one cue: Butterworth
  band-pass (150-400 Hz, order 4) white noise, RMS U(0.25, 0.45), 10 ms raised-cosine tapers, duration 0.6 x the
  interval, start uniform within the interval. Background white noise RMS 0.05.
  Class 1 (Present-like) labels: click A = S1, interval A = systole, click B = S2, interval B = diastole -> cue in systole.
  Class 0 twin: the same audio with the full swap (S1<->S2, systole<->diastole) -> cue in diastole.
  So the audio, every cue statistic (count, duration, amplitude, position, distance to clicks) and the phase-free
  support are IDENTICAL across classes; only the phase labels differ. Twins share one subject (fold group).
Negative control: independent recordings from the same generator (cue in interval A = systole for every recording) with
  labels from a seeded random permutation (exactly half Present), independent of the audio.
Benchmark generator: random N(0, 1) "log-mel" frames with realistic sizes (no audio, no outcome), for timing only.
All columns are selected in the controls (no E4q selection); validity follows Arm A's STFT rule.
"""
from __future__ import annotations

import zlib

import numpy as np
from scipy.signal import butter, sosfilt

from ..preprocessing.signal import preprocess
from ..wavelets.bands import column_labels
from . import frames as FR
from .model import Patient, Rec

FS_RAW = 4000
DUR_S = 12.0
CLICK_S = (0.08, 0.12)
CLICK_HZ = (40.0, 120.0)
CLICK_AMP = (0.8, 1.2)
INTERVAL_S = (0.20, 0.35)
CUE_BAND = (150.0, 400.0)
CUE_RMS = (0.25, 0.45)
CUE_FRAC = 0.6
TAPER_S = 0.010
NOISE_RMS = 0.05
SWAP_FULL = {1: 3, 2: 4, 3: 1, 4: 2}


def rng_for(*parts) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(":".join(str(p) for p in parts).encode()))


def _taper(n, fs):
    w = np.ones(n)
    m = min(int(TAPER_S * fs), n // 2)
    if m > 0:
        r = 0.5 - 0.5 * np.cos(np.pi * np.arange(m) / m)
        w[:m], w[n - m:] = r, r[::-1]
    return w


def synth_audio(rng: np.random.Generator, dur_s: float = DUR_S):
    """Raw 4 kHz signal and event list [(start_s, end_s, kind)], kind in clickA, intA, clickB, intB; cue list."""
    n = int(dur_s * FS_RAW)
    x = rng.normal(0.0, NOISE_RMS, n)
    sos = butter(4, CUE_BAND, btype="bandpass", fs=FS_RAW, output="sos")
    kinds = ["clickA", "intA", "clickB", "intB"]
    t = -rng.uniform(0.0, 2 * CLICK_S[1] + 2 * INTERVAL_S[1])        # random starting point within the first cycle
    i = 0
    events, cues = [], []
    while t < dur_s:
        kind = kinds[i % 4]
        d = rng.uniform(*CLICK_S) if kind.startswith("click") else rng.uniform(*INTERVAL_S)
        a, b = t, t + d
        ia, ib = int(round(a * FS_RAW)), int(round(b * FS_RAW))
        if kind.startswith("click"):
            f0, amp = rng.uniform(*CLICK_HZ), rng.uniform(*CLICK_AMP)
            tt = np.arange(ib - ia) / FS_RAW
            wave = amp * np.sin(2 * np.pi * f0 * tt) * np.hanning(ib - ia)
        else:
            wave = None
            if kind == "intA":
                cd = CUE_FRAC * d
                cs = a + rng.uniform(0.0, d - cd)
                rms = rng.uniform(*CUE_RMS)
                ca, cb = int(round(cs * FS_RAW)), int(round((cs + cd) * FS_RAW))
                z = sosfilt(sos, rng.normal(0.0, 1.0, cb - ca + 400))[400:]
                z = z / np.sqrt(np.mean(z ** 2)) * rms * _taper(cb - ca, FS_RAW)
                lo, hi = max(ca, 0), min(cb, n)
                if hi > lo:
                    x[lo:hi] += z[lo - ca:hi - ca]
                cues.append((cs, cs + cd, rms))
        if wave is not None:
            lo, hi = max(ia, 0), min(ib, n)
            if hi > lo:
                x[lo:hi] += wave[lo - ia:hi - ia]
        events.append((a, b, kind))
        t = b
        i += 1
    return x, events, cues


def swap_full(lab: np.ndarray) -> np.ndarray:
    """1<->3, 2<->4, zeros kept (the Phase-6 SW_full mapping)."""
    lab = np.asarray(lab)
    out = lab.copy()
    for a, b in SWAP_FULL.items():
        out[lab == a] = b
    return out


def event_labels(events, swapped: bool) -> np.ndarray:
    """Segmentation rows (start_s, end_s, label) for class 1 (swapped False) or its full-swap twin (True)."""
    base = {"clickA": 1, "intA": 2, "clickB": 3, "intB": 4}
    rows = []
    for a, b, k in events:
        lab = base[k]
        rows.append((max(a, 0.0), b, SWAP_FULL[lab] if swapped else lab))
    return np.array(rows, dtype=float)


def recording_from_audio(rec_id: str, x_raw: np.ndarray, seg: np.ndarray, variants=("A",)) -> tuple[Rec, dict]:
    """Rec with log-mel, all columns selected, Arm-A validity, and the pooling masks of the requested variants."""
    x2 = preprocess(x_raw, FS_RAW, FR.FS, 25.0, 900.0)
    nc = FR.n_columns(x2.size)
    lab = column_labels(seg, nc, FR.HOP, FR.FS)
    valid = FR.stft_valid(x2)
    active = FR.encoder_active(np.ones(nc, bool), valid)
    masks = {}
    for v in variants:
        if v == "A":
            lv = lab
        elif v == "F100":
            lv = swap_full(lab)
        else:
            raise ValueError(v)
        masks[f"pp:{v}"] = FR.phase_masks(lv, valid)
        masks[f"pf:{v}"] = FR.pf_mask(lv, valid)
    rec = Rec(rec_id, FR.logmel(x2).astype(np.float32), active, masks)
    return rec, dict(x2=x2, lab=lab, valid=valid)


def positive_control(n_pairs: int, n_recs: int = 2, seed: int = 7) -> tuple[list[Patient], list[str]]:
    """Twin pairs: patient '<pair>a' (class 1, cue in systole) and '<pair>b' (class 0, same audio, full swap)."""
    pats, groups = [], []
    for i in range(n_pairs):
        ra, rb = [], []
        for j in range(n_recs):
            x, ev, _ = synth_audio(rng_for("p7c-pos", seed, i, j))
            r1, _ = recording_from_audio(f"pos{i:04d}a_{j}", x, event_labels(ev, False), ("A", "F100"))
            r0, _ = recording_from_audio(f"pos{i:04d}b_{j}", x, event_labels(ev, True), ("A", "F100"))
            ra.append(r1)
            rb.append(r0)
        pats += [Patient(f"pos{i:04d}a", 1, ra), Patient(f"pos{i:04d}b", 0, rb)]
        groups += [f"pair{i:04d}", f"pair{i:04d}"]
    return pats, groups


def negative_control(n_patients: int, n_recs: int = 2, seed: int = 8) -> tuple[list[Patient], list[str]]:
    """Independent recordings (cue in systole for everyone); labels from a seeded permutation, half Present."""
    y = np.zeros(n_patients, int)
    y[rng_for("p7c-neg-labels", seed).permutation(n_patients)[: n_patients // 2]] = 1
    pats, groups = [], []
    for i in range(n_patients):
        rr = []
        for j in range(n_recs):
            x, ev, _ = synth_audio(rng_for("p7c-neg", seed, i, j))
            r, _ = recording_from_audio(f"neg{i:04d}_{j}", x, event_labels(ev, False), ("A", "F100"))
            rr.append(r)
        pats.append(Patient(f"neg{i:04d}", int(y[i]), rr))
        groups.append(f"neg{i:04d}")
    return pats, groups


def grouped_folds(groups, n_folds: int, seed: int, tag: str) -> np.ndarray:
    """Fold index per unit; whole groups assigned by a seeded permutation of the sorted unique groups."""
    ug = np.array(sorted(set(groups)))
    perm = rng_for(tag, seed).permutation(ug.size)
    gf = {g: int(i % n_folds) for i, g in zip(range(ug.size), ug[perm])}
    return np.array([gf[g] for g in groups])


def control_folds(groups, tag: str, n_outer: int = 5, n_inner: int = 3, seed: int = 1):
    """(P7C-A1) Outer and inner folds of a synthetic control, both grouped by ``groups`` (twin pair or patient):
    outer = grouped_folds(groups, 5, seed, f"{tag}-folds"); within each outer training set k,
    inner = grouped_folds(training groups, 3, seed, f"{tag}-inner:{k}"). Returns (outer (n,), inner (5, n) with -1
    for the outer-test units of k). G-TWIN is checked before returning."""
    groups = list(groups)
    outer = grouped_folds(groups, n_outer, seed, f"{tag}-folds")
    inner = np.full((n_outer, len(groups)), -1, dtype=int)
    for k in range(n_outer):
        tr = np.flatnonzero(outer != k)
        inner[k, tr] = grouped_folds([groups[i] for i in tr], n_inner, seed, f"{tag}-inner:{k}")
    check_twin_folds(groups, outer, inner)
    return outer, inner


def check_twin_folds(groups, outer, inner) -> int:
    """G-TWIN (P7C-A1): every group (twin pair) lies in exactly one outer fold and, in every outer training set, in
    exactly one inner fold. Raises RuntimeError naming the first split group; returns the number of groups checked."""
    groups = np.asarray(list(groups))
    outer, inner = np.asarray(outer), np.asarray(inner)
    if outer.shape != groups.shape or inner.shape[1] != groups.size:
        raise RuntimeError("G-TWIN: fold arrays do not match the units")
    for g in np.unique(groups):
        m = groups == g
        if np.unique(outer[m]).size != 1:
            raise RuntimeError(f"G-TWIN failed: group {g} split across outer folds {sorted(set(outer[m]))}")
        for k in range(inner.shape[0]):
            v = inner[k, m]
            if np.unique(v).size != 1 or (outer[m][0] == k) != (v[0] == -1):
                raise RuntimeError(f"G-TWIN failed: group {g} split or misassigned in the inner folds of outer fold {k}")
    return int(np.unique(groups).size)


def benchmark_patients(n_patients: int, recs_per_patient, selected_windows, seed: int = 9) -> list[Patient]:
    """Random frames with realistic sizes: recordings per patient and selected 1-s windows drawn from the given
    outcome-blind empirical distributions; labels follow a fixed 72-column cycle; y alternates. Timing only."""
    rng = rng_for("p7c-bench", seed)
    cyc = np.r_[np.full(10, 1), np.full(22, 2), np.full(10, 3), np.full(30, 4)]
    pats = []
    for i in range(n_patients):
        rr = []
        for j in range(int(rng.choice(recs_per_patient))):
            nw = int(rng.choice(selected_windows))
            nc = (nw + 2) * 125
            active = np.zeros(nc, bool)
            active[125:125 + nw * 125] = True
            active[:2] = False
            lab = np.resize(np.roll(cyc, int(rng.integers(72))), nc) * active
            rr.append(Rec(f"b{i}_{j}", rng.normal(size=(nc, FR.N_MELS)).astype(np.float32), active,
                          {"pp:A": FR.phase_masks(lab, active), "pf:A": FR.pf_mask(lab, active)}))
        pats.append(Patient(f"b{i:05d}", i % 2, rr))
    return pats
