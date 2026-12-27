"""Log-mel frames on the existing 8 ms label grid, encoder input and pooling masks (Phase 7C; numpy only).

Label grid (unchanged, ``ec418.wavelets.bands.column_labels``): at fs = 2000 Hz column t covers samples [16t, 16t + 16)
and takes the segmentation label at its centre, sample 16t + 8 (time (16t + 8) / 2000 s); n_cols = ceil(n / 16).

Log-mel frame t (this module) is centred on the same sample 16t + 8: periodic Hann window of 64 samples (32 ms, the
window length of Arm A's STFT map) on samples [16t - 24, 16t + 40), zero-padded to a 128-point FFT, power spectrum,
32 Slaney mel bands over 25-900 Hz (librosa.filters.mel; every band covers 3-4 FFT bins), natural log of (power + 1e-6).
Samples outside [0, n) are zeros. There is exactly one frame per label column, so phase masks need no re-quantisation.

Validity: column t is valid iff Arm A's STFT column is valid (``~isnan(stft_energy_map(x, 2000, 4)).any(axis=0)``),
i.e. the same columns Arm A's statistics and coverage counts use. For such a column the log-mel window extends past
the end of the signal by at most 8 samples (zeros); the first valid column is t = 2.

Encoder input: columns that are valid AND inside the E4q selection mask carry the (fold-normalised) log-mel frame; every
other column is zero. The encoder therefore sees the same audio in every arm: no input depends on the phase labels.
Pooling masks (labels after the selection mask, valid columns only):
  phase-pooled  S1 = label 1, systole = label 2, diastole = label 4 (S2 = 3 is not pooled, as in Arm A)
  phase-free    one mask, label in {1, 2, 3, 4} (the Phase-7A PF support; identical under every relabelling that
                permutes {1, 2, 3, 4} and keeps zeros)
"""
from __future__ import annotations

import numpy as np
from scipy.signal import get_window

FS = 2000
HOP = 16
WIN = 64
NFFT = 128
N_MELS = 32
FMIN, FMAX = 25.0, 900.0
LOG_EPS = 1e-6
PAD_LEFT = WIN // 2 - HOP // 2          # 24: frame t starts at sample 16t - 24
PHASES = (1, 2, 4)                      # S1, systole, diastole (pooled); S2 = 3 is not pooled
PF_LABELS = (1, 2, 3, 4)
MIN_COLUMNS = (10, 40, 40)              # Arm A's coverage minimum (S1, systole, diastole), ec418.features.extract

_MEL = None


def mel_matrix() -> np.ndarray:
    global _MEL
    if _MEL is None:
        import librosa
        _MEL = librosa.filters.mel(sr=FS, n_fft=NFFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX).astype(np.float64)
        if (_MEL > 0).sum(axis=1).min() < 1:
            raise RuntimeError("empty mel band")
    return _MEL


def n_columns(n_samples: int) -> int:
    return int(np.ceil(n_samples / HOP))


def frame_centres(n_cols: int) -> np.ndarray:
    """Centre sample of each log-mel frame (= label column centre 16t + 8)."""
    return np.arange(n_cols) * HOP + HOP // 2


def logmel(x: np.ndarray) -> np.ndarray:
    """(n_cols, 32) log-mel frames of a 2 kHz signal, frame t centred on sample 16t + 8."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    nc = n_columns(n)
    xp = np.zeros(PAD_LEFT + nc * HOP + WIN)
    xp[PAD_LEFT:PAD_LEFT + n] = x
    idx = np.arange(nc)[:, None] * HOP + np.arange(WIN)[None, :]
    fr = xp[idx] * get_window("hann", WIN)[None, :]
    P = np.abs(np.fft.rfft(fr, n=NFFT, axis=1)) ** 2
    return np.log(P @ mel_matrix().T + LOG_EPS)


def stft_valid(x: np.ndarray) -> np.ndarray:
    """Arm A's valid columns: the STFT energy map of ec418.wavelets.bands is finite."""
    from ..wavelets.bands import stft_energy_map
    return ~np.isnan(stft_energy_map(np.asarray(x, dtype=np.float64), FS, 4)).any(axis=0)


def phase_masks(lab: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(3, n_cols) boolean pooling masks S1, systole, diastole on valid columns of the (selection-masked) labels."""
    lab = np.asarray(lab)
    return np.stack([(lab == p) & valid for p in PHASES])


def pf_mask(lab: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(1, n_cols) phase-free pooling mask: valid columns with label in {1, 2, 3, 4}."""
    return (np.isin(np.asarray(lab), PF_LABELS) & valid)[None, :]


def eligible(masks3: np.ndarray) -> bool:
    """Arm A's coverage minimum on the pooling masks (>= 10 S1, >= 40 systole, >= 40 diastole columns)."""
    return all(int(m.sum()) >= c for m, c in zip(masks3, MIN_COLUMNS))


def encoder_active(selection: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Columns that carry a log-mel frame in the encoder input (selected and valid); all others are zero."""
    return np.asarray(selection, bool) & np.asarray(valid, bool)


def runs_of(active: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs [start, end) of True."""
    a = np.r_[False, np.asarray(active, bool), False].astype(np.int8)
    d = np.diff(a)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
