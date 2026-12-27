"""Phase 7D-1 shared helpers for Part 1 (outcome-blind). Verifies the Phase-7E locks on import (through p7e_common)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import p7e_common as C7E                                    # noqa: F401  (verifies both 7E locks and the folds hash)
from p7e_common import check, sha                           # noqa: F401
from ec418.segmentation import lr_hsmm as H

OUT = "results/tables/p7d"
INTERIM = "data/interim/p7d"
MODEL = f"{OUT}/cincseg_model.json"


def load_cincseg():
    d = json.load(open(MODEL))
    p = dict(d["params"])
    for k in ("period_range", "sys_ratio_range"):
        p[k] = tuple(p[k])
    return H.LRHSMM(np.array(d["coef"]), np.array(d["intercept"]), np.array(d["mu"]), np.array(d["cov"]), p)
