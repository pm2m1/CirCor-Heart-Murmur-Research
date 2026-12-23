"""Phase 7C amendment P7C-A2: one memory-mapped log-mel cache shared read-only by all run workers (compute only).

Reads the per-recording cache written by scripts/p7c_build.py (data/interim/p7c/logmel/<rec_id>.npz: lm float32 (n, 32),
valid bool (n,)) in the CirCor recording-table order of the 874 study patients and writes
  data/interim/p7c/logmel_mmap/lm.npy     float32 (N, 32), all recordings concatenated
  data/interim/p7c/logmel_mmap/valid.npy  bool (N,)
  data/interim/p7c/logmel_mmap/index.csv  rec_id, offset, n_cols
  data/interim/p7c/logmel_mmap/manifest.json  SHA-256 of the three files
then makes them read-only (chmod 444), reopens lm.npy / valid.npy with numpy mmap_mode='r' and verifies, for every
recording, that the memory-mapped slice is byte-identical (dtype, shape and bytes) to the per-recording file. Any
difference raises RuntimeError. Output: results/tables/p7c/cache_verify.csv; stdout -> results/logs/p7c_build_cache.log.
usage: .venv-deep/bin/python scripts/p7c_build_cache.py
"""
import hashlib
import json
import os
import stat

import numpy as np
import pandas as pd

from ec418.data.circor import load_patients, recording_table

SRC, DST = "data/interim/p7c/logmel", "data/interim/p7c/logmel_mmap"
RT = recording_table(load_patients("data/raw/circor_training_data"))
FT = pd.read_csv("configs/folds_patient_level.csv")
RTB = RT[RT.patient_id.isin(FT.patient_id)]


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    ids = list(RTB.rec_id)
    n = [int(np.load(f"{SRC}/{r}.npz")["valid"].shape[0]) for r in ids]
    off = np.r_[0, np.cumsum(n)]
    os.makedirs(DST, exist_ok=True)
    for f in ["lm.npy", "valid.npy", "index.csv", "manifest.json"]:
        p = f"{DST}/{f}"
        if os.path.exists(p):
            os.chmod(p, stat.S_IWUSR | stat.S_IRUSR)
            os.remove(p)
    lm = np.lib.format.open_memmap(f"{DST}/lm.npy", mode="w+", dtype=np.float32, shape=(int(off[-1]), 32))
    va = np.lib.format.open_memmap(f"{DST}/valid.npy", mode="w+", dtype=np.bool_, shape=(int(off[-1]),))
    for i, r in enumerate(ids):
        z = np.load(f"{SRC}/{r}.npz")
        check(z["lm"].dtype == np.float32 and z["lm"].shape == (n[i], 32) and z["valid"].dtype == np.bool_, r, "source dtype/shape")
        lm[off[i]:off[i + 1]] = z["lm"]
        va[off[i]:off[i + 1]] = z["valid"]
    lm.flush()
    va.flush()
    del lm, va
    pd.DataFrame(dict(rec_id=ids, offset=off[:-1], n_cols=n)).to_csv(f"{DST}/index.csv", index=False)
    man = {f: sha(f"{DST}/{f}") for f in ["lm.npy", "valid.npy", "index.csv"]}
    json.dump(man, open(f"{DST}/manifest.json", "w"), indent=1, sort_keys=True)
    for f in ["lm.npy", "valid.npy", "index.csv", "manifest.json"]:
        os.chmod(f"{DST}/{f}", stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    # verification on the read-only memory map
    LM = np.load(f"{DST}/lm.npy", mmap_mode="r")
    VA = np.load(f"{DST}/valid.npy", mmap_mode="r")
    idx = pd.read_csv(f"{DST}/index.csv")
    check(list(idx.rec_id) == ids and isinstance(LM, np.memmap) and not LM.flags.writeable, "index order or read-only map")
    rows = []
    for r, o, c in zip(idx.rec_id, idx.offset, idx.n_cols):
        z = np.load(f"{SRC}/{r}.npz")
        a, v = LM[o:o + c], VA[o:o + c]
        same = (a.dtype == z["lm"].dtype and a.shape == z["lm"].shape and np.asarray(a).tobytes() == z["lm"].tobytes()
                and v.dtype == z["valid"].dtype and v.shape == z["valid"].shape and np.asarray(v).tobytes() == z["valid"].tobytes())
        rows.append(dict(rec_id=r, offset=int(o), n_cols=int(c), byte_identical=bool(same)))
    R = pd.DataFrame(rows)
    R.to_csv("results/tables/p7c/cache_verify.csv", index=False)
    print(f"recordings {len(R)}, frames {int(off[-1])}, byte-identical {int(R.byte_identical.sum())}/{len(R)}")
    print("manifest:", json.dumps(man, sort_keys=True))
    check(bool(R.byte_identical.all()), "memory-mapped cache differs from the per-recording cache")
    print("cache verified: every recording byte-identical (lm and valid); files read-only")
