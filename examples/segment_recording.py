"""Split one heart-sound recording into cardiac phases with the replacement LR-HSMM segmenter, then swap its labels.

The segmenter was trained on PhysioNet/CinC 2016 (saved in results/tables/p7d/cincseg_model.json) and supports heart
rates up to 125 bpm. Research code, not for medical use.

usage: python examples/segment_recording.py [recording.wav]     mono, 4 kHz; without a file, a synthetic heartbeat is used
"""
import json
import sys
from pathlib import Path

import numpy as np

from ec418.features.phase_shift_p6 import SWAP_FULL, swap_labels
from ec418.preprocessing.signal import FS_RAW, load_wav
from ec418.segmentation import lr_hsmm

MODEL = Path(__file__).resolve().parents[1] / "results/tables/p7d/cincseg_model.json"
NAMES = {1: "S1", 2: "systole", 3: "S2", 4: "diastole"}


def load_segmenter(path=MODEL) -> lr_hsmm.LRHSMM:
    d = json.loads(Path(path).read_text())
    params = {k: tuple(v) if isinstance(v, list) else v for k, v in d["params"].items()}
    return lr_hsmm.LRHSMM(*(np.array(d[k]) for k in ("coef", "intercept", "mu", "cov")), params)


def synthetic_heartbeat(bpm=80, seconds=12, seed=0) -> np.ndarray:
    """Two tone bursts per beat (S1, then a quieter S2 300 ms later) over weak noise."""
    x = np.random.default_rng(seed).normal(0, 0.01, FS_RAW * seconds)
    n = FS_RAW // 10
    t = np.arange(n) / FS_RAW
    for beat in np.arange(0.3, seconds - 0.5, 60 / bpm):
        for delay, freq, amp in ((0.0, 60, 0.30), (0.3, 80, 0.21)):
            i = int((beat + delay) * FS_RAW)
            x[i:i + n] += amp * np.hanning(n) * np.sin(2 * np.pi * freq * t)
    return x


def segment(x: np.ndarray, model: lr_hsmm.LRHSMM | None = None):
    """States 1-4 at 50 Hz, and the estimated heart rate in bpm."""
    states, info = lr_hsmm.decode(model or load_segmenter(), *lr_hsmm.springer_features(x))
    return states, 60 / info["period_s"]


def main():
    x = load_wav(sys.argv[1]) if len(sys.argv) > 1 else synthetic_heartbeat()
    states, bpm = segment(x)
    swapped = swap_labels(states, SWAP_FULL)            # same audio, S1<->S2 and systole<->diastole
    print(f"heart rate: {bpm:.0f} bpm\n\n start    end  phase     after full swap")
    for start, end, label in lr_hsmm.states_to_segments(states, x.size / FS_RAW)[:8]:
        k = int(round((start + end) / 2 * lr_hsmm.FEAT_FS))
        print(f"{start:6.2f} {end:6.2f}  {NAMES[int(label)]:<9} {NAMES[int(swapped[k])]}")


if __name__ == "__main__":
    main()
