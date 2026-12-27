"""Phase 7D-1 Part 1: trial of gate G-ZERO on one fold with ORIGINAL labels only (shows the gate can be run as written).
Refits the 7E linear model and contrast on repeat 0, fold 0 with scripts/p7e_e6.py and compares the scores with the
committed ones by patient ID. No CinC-seg label is read and no AUROC is computed.
Output: results/tables/p7d/gate_trial.csv.  usage: .venv/bin/python scripts/p7d_00_gate_trial.py
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import p7e_e6 as E6
from p7e_common import check

a = pd.DataFrame(E6.fold_job((0, 0)))
a = a[a.arm == "A"]
b = pd.read_csv("results/predictions/p7e_e6_predictions.csv.gz")
b = b[(b.arm == "A") & (b.repeat == 0) & (b.fold == 0)]
m = a.merge(b, on=["model", "patient_id"], suffixes=("", "_ref"), validate="one_to_one")
check(len(m) == len(a) == len(b), "keys differ")
T = pd.DataFrame([dict(model=k, patients=len(g), max_abs_diff=float(np.abs(g.score - g.score_ref).max()), identical=bool((g.score == g.score_ref).all()))
                  for k, g in m.groupby("model")])
T.to_csv("results/tables/p7d/gate_trial.csv", index=False)
print(T.to_string(index=False))
check(bool(T.identical.all()), "G-ZERO trial failed")
