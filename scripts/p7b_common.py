"""Shared Phase-7B run helpers (docs/PROTOCOL_PHASE7B.md + P7B-A1): governing-lock check (G-LOCK), configuration, set
names, eligible units and fold tables restricted to eligible recordings. Every invariant raises RuntimeError."""
import hashlib
import json

import pandas as pd

CONFIG = "configs/protocol_phase7b.json"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


def verify_lock():
    """G-LOCK: the governing lock (P7B-A1) is verified before any parameter is read."""
    lock = json.load(open(CONFIG))["governing"]["lock_file"]
    if lock != "configs/protocol_phase7b_lock_a1.sha256":
        raise SystemExit(f"G-LOCK: unexpected governing lock {lock}")
    n = 0
    for line in open(lock):
        h, p = line.split()
        if sha(p) != h:
            raise SystemExit(f"G-LOCK: protocol lock mismatch: {p} differs from {lock}")
        n += 1
    return lock, n


LOCK, N_LOCKED = verify_lock()
CFG = json.load(open(CONFIG))
AR = CFG["arms"]
LEVELS, GSEEDS, HSEEDS = AR["G"]["levels"], AR["G"]["seeds"], AR["SW_half"]["seeds"]
REPS = [CFG["representations"]["primary"]] + CFG["representations"]["secondary"]
CLFS = [CFG["classifiers"]["decides"]] + CFG["classifiers"]["descriptive"]
check(REPS == ["stft", "wpd"] and CLFS == ["RF", "SMO"], "representations / classifiers")


def lcode(f):
    return f"{int(round(f * 100)):02d}"


SIM = [f"G{lcode(f)}k{s}" for f in LEVELS for s in GSEEDS] + ["SWsd", "SWfull"] + [f"SWhalfk{s}" for s in HSEEDS]
LOSO_R1_SETS = ["H", "S", "PF"] + SIM                                  # 35
LOSO_R2_ARMS = {"H": ["H", "S"] + SIM + ["Sfull"], "S": ["H"]}         # 36 test arms (P7B-A1 adds Sfull)
TB_R1_SETS = ["H", "S", "PF"]
TB_R2_ARMS = {"H": ["H", "S"], "S": ["H"]}
check(len(SIM) == 32 and len(LOSO_R1_SETS) == 35, "set counts")
FEAT = CFG["outputs"]["features"]                                      # data/interim/p7b/features/{design}/rec_features_{SET}.csv
META = ["rec_id", "source", "group", "y"]


def feat_path(design, set_name, rep):
    return FEAT.replace("{design}", design).replace("{SET}", f"{set_name}_{rep}")


def eligible_table():
    EL = pd.read_csv(CFG["data"]["eligibility"])
    check(len(EL) == 3153 and (EL.stft_eligible == EL.wpd_eligible).all(), "eligibility table")
    return EL[EL.stft_eligible].reset_index(drop=True)


def folds(design):
    """Registered fold table restricted to eligible recordings (eligibility is identical in every arm)."""
    key = "folds_loso" if design == "loso" else "folds_trainingb"
    p = CFG["data"][key]
    check(sha(p) == CFG["data"]["frozen_sha256"][p], "G-GROUP: fold table hash differs", p)
    ft = pd.read_csv(p)
    el = set(eligible_table().rec_id)
    ft = ft[ft.rec_id.isin(el)].reset_index(drop=True)
    if design == "loso":
        ft = ft.rename(columns={"outer_fold": "fold"}).assign(repeat=0)
    else:
        ft = ft.rename(columns={"outer_fold": "fold"})
    return ft


def splits(ft):
    """Yield (repeat, fold, [(part, train_df, test_df), ...]) with part 'outer' and 'inner<i>'."""
    for (r, k), g in ft.groupby(["repeat", "fold"]):
        tr, te = g[g.role == "train"], g[g.role == "test"]
        pairs = [("outer", tr, te)]
        for ik in sorted(tr.inner_fold.unique()):
            pairs.append((f"inner{int(ik)}", tr[tr.inner_fold != ik], tr[tr.inner_fold == ik]))
        yield int(r), int(k), pairs
