"""Phase 7D-1 Part 1: train the second segmenter ("CinC-seg") on PhysioNet/CinC 2016 hand-corrected annotations.

One LR-HSMM, trained by the unchanged project code (ec418.segmentation.lr_hsmm: springer_features, train). No CirCor file
is read: every file opened under the project's data/ folder or configs/ is recorded by an audit hook with its SHA-256, and
the script stops if any of them lies outside data/external/cinc2016/extracted. The normal/abnormal label is not read
(REFERENCE files are never opened).

Training list: recordings of training-a ... training-f that have a hand-corrected annotation file with at least one
labelled state outside the noisy spans. Sources with more than 200 such recordings contribute the 200 with the smallest
u = default_rng(crc32(f"p7d:seg:{rec_id}")).random() (ties by rec_id); smaller sources contribute all.
Noisy spans "(N ... N)" are unlabelled (ec418.data.cinc2016.rows_to_segments), so they enter neither the emission model
nor the duration parameters. The balanced subsampling inside H.train needs one generator seed: crc32("p7d:seg:train").
Outputs: results/tables/p7d/{seg_training_list.csv, seg_files_read.csv, cincseg_model.json}.
usage: .venv/bin/python scripts/p7d_00_seg_train.py
"""
import hashlib
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = os.getcwd()
X = "data/external/cinc2016/extracted"
OUT = "results/tables/p7d"
OPENED = set()


def _hook(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.path.relpath(os.path.abspath(os.fsdecode(args[0])), ROOT)
        if p.startswith(("data" + os.sep, "configs" + os.sep, "results" + os.sep, "experiments" + os.sep)):
            OPENED.add(p)


sys.addaudithook(_hook)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402

from ec418.data.cinc2016 import read_state_ans, rows_to_segments  # noqa: E402
from ec418.segmentation import lr_hsmm as H  # noqa: E402

FS, CAP = 2000, 200
SOURCES = [f"training-{c}" for c in "abcdef"]


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def paths(source, rec_id):
    return f"{X}/{source}/{rec_id}.wav", f"{X}/annotations/hand_corrected/{source}_StateAns/{rec_id}_StateAns.mat"


def load(job):
    """(rec_id, source, F, ac, seg, noise, n_samples); soundfile opens in C, so the caller records the paths itself."""
    source, rec_id = job
    w, a = paths(source, rec_id)
    x, fs = sf.read(w, dtype="float64", always_2d=False)
    check(fs == FS and x.ndim == 1, rec_id, "sampling rate or channels")
    seg, noise = rows_to_segments(read_state_ans(a), x.size, FS)
    F, ac = H.springer_features(x, fs_in=FS)
    check(np.all(np.isfinite(F)), rec_id, "non-finite features")
    return rec_id, source, F, ac, seg, noise, x.size


def draw(rec_id):
    return float(np.random.default_rng(zlib.crc32(f"p7d:seg:{rec_id}".encode())).random())


def candidates():
    """One row per annotated recording: labelled seconds outside noisy spans, draw and selection."""
    rows = []
    for s in SOURCES:
        recs = sorted(l.strip() for l in open(f"{X}/{s}/RECORDS") if l.strip())
        for r in recs:
            w, a = paths(s, r)
            if not os.path.exists(a):
                rows.append(dict(rec_id=r, source=s, annotated=False))
                continue
            seg, noise = rows_to_segments(read_state_ans(a), sf.info(w).frames, FS)
            rows.append(dict(rec_id=r, source=s, annotated=True, labelled_s=float((seg[:, 1] - seg[:, 0]).sum()) if len(seg) else 0.0,
                             noisy_s=float((noise[:, 1] - noise[:, 0]).sum()) if len(noise) else 0.0, u=draw(r)))
    C = pd.DataFrame(rows)
    C["usable"] = C.annotated & (C.labelled_s > 0)
    C["selected"] = False
    for s, g in C[C.usable].groupby("source"):
        pick = g if len(g) <= CAP else g.sort_values(["u", "rec_id"]).head(CAP)
        C.loc[pick.index, "selected"] = True
    return C


def main():
    os.makedirs(OUT, exist_ok=True)
    C = candidates()
    L = C[C.selected].sort_values(["source", "rec_id"]).reset_index(drop=True)
    with ProcessPoolExecutor(10) as ex:
        data = list(ex.map(load, list(zip(L.source, L.rec_id)), chunksize=8))
    check([d[0] for d in data] == list(L.rec_id), "order")
    m = H.train([d[2] for d in data], [d[4] for d in data], seed=zlib.crc32(b"p7d:seg:train"))
    read = set(OPENED)
    for s, r in zip(L.source, L.rec_id):
        read.update(paths(s, r))
    read = sorted(p for p in read if not p.startswith(OUT))
    bad = [p for p in read if not p.startswith(X + "/")]
    check(not bad, "a file outside the CinC 2016 folder was read", bad[:5])
    check(not [p for p in read if "REFERENCE" in p], "a class-label file was read")
    pd.DataFrame(dict(path=read, sha256=[sha(p) for p in read])).to_csv(f"{OUT}/seg_files_read.csv", index=False)
    L["wav_sha256"] = [sha(paths(s, r)[0]) for s, r in zip(L.source, L.rec_id)]
    L["annotation_sha256"] = [sha(paths(s, r)[1]) for s, r in zip(L.source, L.rec_id)]
    L[["rec_id", "source", "u", "labelled_s", "noisy_s", "wav_sha256", "annotation_sha256"]].to_csv(
        f"{OUT}/seg_training_list.csv", index=False)
    json.dump(dict(coef=m.coef.tolist(), intercept=m.intercept.tolist(), mu=m.mu.tolist(), cov=m.cov.tolist(), params=m.params,
                   training_list_sha256=sha(f"{OUT}/seg_training_list.csv")), open(f"{OUT}/cincseg_model.json", "w"), indent=1)
    T = C.groupby("source").agg(recordings=("rec_id", "size"), annotated=("annotated", "sum"), usable=("usable", "sum"), selected=("selected", "sum"))
    T["selected_labelled_h"] = L.groupby("source").labelled_s.sum() / 3600
    print(T.to_string())
    print("files read:", len(read), "| all under", X, "| class-label files read: 0")
    print("parameters:", json.dumps(m.params, indent=1))
    print("training list sha256", sha(f"{OUT}/seg_training_list.csv"))
    print("model sha256", sha(f"{OUT}/cincseg_model.json"))


if __name__ == "__main__":
    main()
