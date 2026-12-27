"""The README example runs without the dataset and finds the phases of a synthetic heartbeat."""
import importlib.util
from pathlib import Path

import numpy as np

from ec418.segmentation import lr_hsmm

SPEC = importlib.util.spec_from_file_location(
    "segment_recording", Path(__file__).resolve().parents[1] / "examples/segment_recording.py")
EX = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EX)


def test_synthetic_heartbeat_is_segmented():
    x = EX.synthetic_heartbeat(bpm=80)
    states, bpm = EX.segment(x)
    assert abs(bpm - 80) < 3
    assert set(np.unique(states)) == {1, 2, 3, 4}
    seg = lr_hsmm.states_to_segments(states, x.size / EX.FS_RAW)
    order = seg[:, 2].astype(int)
    assert all(b == a % 4 + 1 for a, b in zip(order, order[1:]))          # S1 -> systole -> S2 -> diastole -> S1
    s1_mid = seg[order == 1][:, :2].mean(axis=1)
    truth = np.arange(0.3, 11.5, 0.75) + 0.05                             # centres of the first burst of every beat
    assert truth.size == 15 and all(np.abs(s1_mid - t).min() < 0.04 for t in truth)
