"""Phase 7C: verify every completed fit and job file on disk before a restart (no fitting, no scoring, no outcome).

Fit = checkpoint data/interim/p7c/checkpoints/<arm>/j<j>_r<r>_k<k>_v<v>.pt + meta JSON. Verified iff both exist, the meta's
settings hash equals SHA-256 of configs/protocol_phase7c_lock_a1.sha256 (the lock under which every fit was made), and
the state_sha256 / fit_sha256 recomputed from the checkpoint equal the meta. Job = <arm>_j<j>_r<r>_k<k>.csv.gz + JSON.
Verified iff both exist, the gzip stream is intact, the row count equals n_test x number of scored variants, the arm,
seed, repeat and fold columns match the name, and the JSON's fit checksums equal the three verified fit metas.
Anything partial (a checkpoint without meta or vice versa, a *.tmp, a job missing one of its two files) or unverifiable
is moved (never deleted) to data/interim/p7c/quarantine/<timestamp>/ with its relative path.
Outputs: results/tables/p7c/state_verify_<timestamp>.csv; summary to stdout.
usage: .venv-deep/bin/python scripts/p7c_verify_state.py
"""
import glob
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch

from ec418.deep.model import state_sha256

ROOT = "data/interim/p7c"
FIT_SETTINGS = hashlib.sha256(open("configs/protocol_phase7c_lock_a1.sha256", "rb").read()).hexdigest()
N_VARIANTS = {"REF": 11}                                   # REF jobs score 11 variants, every other arm 1
STAMP = time.strftime("%Y%m%dT%H%M%S")
QDIR = f"{ROOT}/quarantine/{STAMP}"
rows, moved = [], []


def quarantine(path, why):
    dst = f"{QDIR}/{os.path.relpath(path, ROOT)}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(path, dst)
    moved.append(dict(path=path, moved_to=dst, reason=why))


def fit_sha(state, mu, sd):
    s1 = state_sha256(state)
    h = hashlib.sha256(s1.encode())
    h.update(np.ascontiguousarray(mu, np.float32).tobytes())
    h.update(np.ascontiguousarray(sd, np.float32).tobytes())
    return s1, h.hexdigest()


# ------------------------------------------------------------------ fits
fit_ok = {}
for tmp in glob.glob(f"{ROOT}/checkpoints/*/*.tmp") + glob.glob(f"{ROOT}/jobs/*.tmp"):
    quarantine(tmp, "temporary file of an unfinished write")
pts = {p[:-3] for p in glob.glob(f"{ROOT}/checkpoints/*/*.pt")}
metas = {p[:-5] for p in glob.glob(f"{ROOT}/checkpoints/*/*.json")}
for base in sorted(pts | metas):
    arm, name = base.split("/")[-2:]
    ok, why = False, ""
    if base not in pts or base not in metas:
        why = "checkpoint without meta JSON" if base in pts else "meta JSON without checkpoint"
    else:
        try:
            m = json.load(open(base + ".json"))
            ck = torch.load(base + ".pt", weights_only=False)
            s1, s2 = fit_sha(ck["state"], ck["mu"], ck["sd"])
            ok = m["settings"] == FIT_SETTINGS and m["state_sha256"] == s1 and m["fit_sha256"] == s2
            why = "" if ok else "checksum or settings hash differs from the meta JSON"
        except Exception as e:                              # unreadable -> unverifiable
            why = f"unreadable: {type(e).__name__}: {e}"
    rows.append(dict(kind="fit", arm=arm, name=name, verified=ok, reason=why))
    if ok:
        fit_ok[(arm, name)] = m["fit_sha256"]
    else:
        for ext in [".pt", ".json"]:
            if os.path.exists(base + ext):
                quarantine(base + ext, why)

# ------------------------------------------------------------------ jobs
csvs = {p[:-7] for p in glob.glob(f"{ROOT}/jobs/*.csv.gz")}
jsons = {p[:-5] for p in glob.glob(f"{ROOT}/jobs/*.json")}
for base in sorted(csvs | jsons):
    name = os.path.basename(base)
    mt = re.fullmatch(r"(.+)_j(\d)_r(\d)_k(\d)", name)
    ok, why = False, ""
    if base not in csvs or base not in jsons:
        why = "job CSV without JSON" if base in csvs else "job JSON without CSV"
    else:
        try:
            arm, j, r, k = mt.group(1), *map(int, mt.groups()[1:])
            jm = json.load(open(base + ".json"))
            with gzip.open(base + ".csv.gz", "rb") as f:
                df = pd.read_csv(f)
            fits = [fit_ok.get((arm, f"j{j}_r{r}_k{k}_v{v}")) for v in range(3)]
            n_exp = jm["n_test"] * N_VARIANTS.get(arm, 1)
            ok = (jm["settings"] == FIT_SETTINGS and None not in fits and jm["fit_sha256"] == fits and len(df) == n_exp
                  and (df.seed == j).all() and (df.repeat == r).all() and (df.fold == k).all()
                  and df.patient_id.nunique() == jm["n_test"] and df.score.notna().all())
            why = "" if ok else "fit checksums, row count or keys inconsistent"
        except Exception as e:
            why = f"unreadable: {type(e).__name__}: {e}"
    rows.append(dict(kind="job", arm=name.rsplit("_j", 1)[0], name=name, verified=ok, reason=why))
    if not ok:
        for ext in [".csv.gz", ".json"]:
            if os.path.exists(base + ext):
                quarantine(base + ext, why)

R = pd.DataFrame(rows)
out = f"results/tables/p7c/state_verify_{STAMP}.csv"
R.merge(pd.DataFrame(moved, columns=["path", "moved_to", "reason"]).assign(name=lambda d: d.path.map(lambda p: os.path.basename(p).split(".")[0])),
        on="name", how="left", suffixes=("", "_moved")).to_csv(out, index=False)
print(R.groupby(["kind", "arm"]).verified.agg(["sum", "size"]).rename(columns={"sum": "verified", "size": "files"}).to_string())
print(f"verified fits {int(R[R.kind == 'fit'].verified.sum())}/{int((R.kind == 'fit').sum())}, "
      f"verified jobs {int(R[R.kind == 'job'].verified.sum())}/{int((R.kind == 'job').sum())}")
print(f"moved aside: {len(moved)}" + ("" if not moved else f" -> {QDIR}"))
for m in moved:
    print("  ", m["path"], "|", m["reason"])
print("table:", out)
sys.exit(0)
