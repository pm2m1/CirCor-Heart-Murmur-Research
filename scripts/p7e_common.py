"""Phase 7E shared code: governing-lock and frozen-input verification, constants, and the one function that turns the
automatic labels (lab0) of a recording into the masked labels of every arm (used by the build, E5 and E6 alike).

Governing: docs/PROTOCOL_PHASE7E.md + amendment P7E-A1 (lock configs/protocol_phase7e_lock_a1.sha256).
"""
import hashlib
import json
import os

import numpy as np

LOCK = "configs/protocol_phase7e_lock_a1.sha256"
FEAT_ROOT = "data/interim/p7e/features"
LAB_ROOT = "data/interim/p7e/lab0"
OUT = "results/tables/p7e"


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def verify_lock():
    """G-LOCK: the A1 lock (which also covers the original lock file and every originally locked file)."""
    for line in open(LOCK):
        h, p = line.split()
        check(sha(p) == h, "G-LOCK failed", p)
    for line in open("configs/protocol_phase7e_lock.sha256"):
        h, p = line.split()
        check(sha(p) == h, "G-LOCK failed (original lock)", p)


def verify_frozen(prefixes=None):
    """G-FROZEN: frozen inputs equal the manifest (all of them, or those whose path starts with one of ``prefixes``)."""
    n = 0
    for man in ["configs/protocol_phase7e_inputs.sha256", "configs/protocol_phase7e_inputs_a1.sha256"]:
        for line in open(man):
            h, p = line.split()
            if prefixes is None or any(p.startswith(x) for x in prefixes):
                check(sha(p) == h, "G-FROZEN failed", p)
                n += 1
    return n


verify_lock()
CFG = json.load(open("configs/protocol_phase7e.json"))
A1 = json.load(open("configs/protocol_phase7e_a1.json"))
V5 = json.load(open("configs/protocol_v5.json"))
for _line in open(V5["governing"]["lock_file"]):            # Phase-6 parameters are read from the locked v5 JSON
    _h, _p = _line.split()
    check(sha(_p) == _h, "Phase-6 (v5) lock mismatch", _p)
_fs = sha(CFG["data"]["folds"])
check(_fs == CFG["data"]["folds_sha256"], "G-FOLDS failed", _fs)

from ec418.evaluation import p7e_estimands as E          # noqa: E402  (locked module)
from ec418.features import phase_shift as P              # noqa: E402
from ec418.features import phase_shift_p6 as P6          # noqa: E402

KSEEDS = CFG["seeds"]["phase6_shift_seeds"]
CNN_SEEDS = CFG["seeds"]["cnn_training_seeds"]
KJ = {j: 101 * j for j in CNN_SEEDS}
check(list(KJ.values()) == KSEEDS, "CNN seed pairing differs from the JSON")
P6_LEVELS = V5["arms"]["G"]["levels"]
GTAG = V5["arms"]["G"]["rng_tag"]
check(GTAG == "p6g", "graded rng tag")
NEW_LEVELS = [0.3, 0.5]
ALL_LEVELS = sorted(P6_LEVELS + NEW_LEVELS)
MS = [28, 56]
check([E.ms_columns(d) for d in MS] == [CFG["E2"]["arms_new"]["ms28"]["columns"], CFG["E2"]["arms_new"]["ms56"]["columns"]],
      "ms columns differ from the JSON")
CODE2F = {P6.level_code(f): f for f in ALL_LEVELS}
check(set(CODE2F) == {"02", "05", "10", "20", "30", "40", "50"}, "level codes", sorted(CODE2F))
MS_REALISED = {d: E.ms_columns(d) * E.MS_PER_COLUMN for d in MS}           # 28 -> 32 ms, 56 -> 56 ms


def offset(name, rec_id, T):
    """Signed column offset of a shift arm: 'G<code>k<seed>' (Phase-6 graded scheme) or 'ms<d>k<seed>' (E2)."""
    base, s = name.split("k")
    s = int(s)
    if base.startswith("G"):
        return P6.graded_offset(CODE2F[base[1:]], s, rec_id, T, GTAG)
    return E.ms_offset(int(base[2:]), s, rec_id)


def variant_label(name, lab0, sel, rec_id, T):
    """Masked labels of one recording under arm ``name``: 'A', 'SWsd', 'SWfull', 'G<code>k<seed>', 'ms<d>k<seed>'."""
    if name == "A":
        return P.apply_mask(lab0, sel)
    if name == "SWsd":
        return P.apply_mask(P6.swap_labels(lab0, P6.SWAP_SD), sel)
    if name == "SWfull":
        return P.apply_mask(P6.swap_labels(lab0, P6.SWAP_FULL), sel)
    return P.apply_mask(P.shift_labels(lab0, offset(name, rec_id, T)), sel)


def load_lab0(r, k):
    """Per fold: rec_id order, n_cols, concatenated lab0 (int8) and T_r (with the Phase-6 fallback) from the build."""
    z = np.load(f"{LAB_ROOT}/r{r}_f{k}.npz")
    off = np.r_[0, np.cumsum(z["n_cols"])]
    return {str(rid): (z["lab0"][off[i]:off[i + 1]].astype(int), float(z["T"][i])) for i, rid in enumerate(z["rec_id"])}


os.makedirs(OUT, exist_ok=True)
