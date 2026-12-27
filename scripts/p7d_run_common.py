"""Phase 7D-1 run: shared code (docs/PROTOCOL_PHASE7D1.md + P7D1-A1). On import: verifies the A1 lock and the original lock.
fold_labels(r, k) is the only place where the arms' labels and eligibility are built (used by the RF, linear, CNN parts)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import p7d_common as D7
from p7d_common import C7E, check, sha
from ec418.evaluation import p7d_a1 as A1
from ec418.evaluation import p7d_estimands as E

LOCK = "configs/protocol_phase7d1_lock_a1.sha256"
OUT, INTERIM = D7.OUT, D7.INTERIM
for _f in (LOCK, "configs/protocol_phase7d1_lock.sha256"):
    for _l in open(_f):
        _h, _p = _l.split()
        check(sha(_p) == _h, "G-LOCK failed", _p)
FT = pd.read_csv("configs/folds_patient_level.csv")
# arm -> (label name, eligibility name)
ARMS = {"REFfull": ("A", "A"), "REFcs": ("csA", "cs"), "DEPcs": ("csC", "cs"), "REFes": ("esA", "es"), "DEPes": ("esE", "es"), "DEPall": ("allC", "all")}
PF_ARMS = {"PFfull": ("A", "A"), "PFcs": ("csA", "cs"), "PFcsC": ("csC", "cs")}         # PFcsC: gate G-PF only


def verify_inputs(prefixes=None):
    n = C7E.verify_frozen(prefixes)
    for ln in open("configs/protocol_phase7d1_inputs.sha256"):
        h, p = ln.split()
        if prefixes is None or any(p.startswith(x) for x in prefixes):
            check(sha(p) == h, "G-FROZEN failed", p)
            n += 1
    return n


def fold_labels(r, k):
    """rec_id -> dict(lab: masked labels per name, el: eligibility per name, sel, valid)."""
    z, q = np.load(f"data/interim/p7c/folds/r{r}_f{k}.npz"), np.load(f"{C7E.LAB_ROOT}/r{r}_f{k}.npz")
    L = np.load(f"{INTERIM}/cincseg_labels.npz")
    ids = z["rec_id"]
    check(np.array_equal(ids, L["rec_id"]) and np.array_equal(ids, q["rec_id"]) and np.array_equal(z["n_cols"], L["n_cols"]), "recording order")
    off = np.r_[0, np.cumsum(z["n_cols"])]
    sel, el, labA, a0, b0, e0, v0 = z["sel"], z["eligible"], z["lab_A"], q["lab0"], L["lab"], L["ref"], L["valid"]
    out = {}
    for i, rid in enumerate(ids):
        s = slice(off[i], off[i + 1])
        se, a, b, e, v = sel[s], a0[s].astype(int), b0[s].astype(int), e0[s].astype(int), v0[s]
        cs, es, al = E.common_support(se, a, b), E.common_support(se, a, e), A1.deployment_labels(se, b)
        lab = dict(A=np.where(se, a, 0), csA=E.restrict(a, cs), csC=E.restrict(b, cs), esA=E.restrict(a, es), esE=E.restrict(e, es), allC=al)
        check(np.array_equal(lab["A"], labA[s]), r, k, rid, "G-LABELS: masked labels differ from the 7C cache")
        ok = dict(A=bool(el[i]), cs=E.eligible_both(a, b, cs, v), es=E.eligible_both(a, e, es, v), all=E.eligible(al, v))
        out[str(rid)] = dict(lab=lab, el=ok, sel=se, valid=v)
    return out


def gate(name, ok, detail, path):
    """Append one gate row and stop on failure."""
    p = f"{OUT}/{path}"
    old = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
    old = old[old.gate != name] if len(old) else old
    pd.concat([old, pd.DataFrame([dict(gate=name, passed=bool(ok), detail=detail)])], ignore_index=True).to_csv(p, index=False)
    print(f"{name}: {'PASS' if ok else 'FAIL'} - {detail}", flush=True)
    if not ok:
        raise SystemExit(f"STOP: {name} failed")
