"""Phase 7D-1 Part 1: sanity check of CinC-seg on annotated CinC 2016 recordings that were NOT sampled for training.

Only sources with more than 200 usable recordings have such recordings. Recordings whose WAV is byte-identical to a
training recording are excluded. For training-b (subject IDs exist) the check is repeated without subjects that are in
the training list. Reference = hand-corrected states outside noisy spans.
Per recording: S1 and S2 onsets (phase_shift_p6.onsets) of the reference; error = CinC-seg minus reference to the
nearest CinC-seg onset of the same state, with NO matching limit for the stop rule (so failures count as large errors);
a recording that cannot be decoded gives error = infinity. Also: share unmatched within 150 ms, and column disagreement
on the 8 ms grid over columns labelled by both.
Stop rule (prompt): STOP if the median absolute onset error (pooled over onsets) exceeds 60 ms in every source.
Outputs: results/tables/p7d/{seg_check_recordings.csv, seg_check_summary.csv}.
usage: .venv/bin/python scripts/p7d_00_seg_check.py
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import p7d_00_seg_train as S
from p7d_common import load_cincseg
from ec418.features import phase_shift_p6 as P6
from ec418.segmentation import lr_hsmm as H
from ec418.wavelets.bands import column_labels

MODEL = load_cincseg()


def one(job):
    rec_id, source, F, ac, ref, _, n = S.load(job)
    try:
        seg, failed = H.states_to_segments(H.decode(MODEL, F, ac)[0], n / S.FS), False
    except ValueError:
        seg, failed = np.zeros((0, 3)), True
    err = []
    for st in (1, 3):
        e = P6.match_onsets(P6.onsets(ref, st), P6.onsets(seg, st), 150.0)[0]
        err.append(np.where(np.isnan(e), np.inf, e))
    err = np.concatenate(err)
    nc = int(np.ceil(n / 16))
    a, b = column_labels(ref, nc, 16, S.FS), column_labels(seg, nc, 16, S.FS)
    j = (a > 0) & (b > 0)
    return dict(rec_id=rec_id, source=source, decode_failed=failed, n_onsets=err.size, n_unmatched=int((np.abs(err) > 150).sum()),
                n_joint=int(j.sum()), n_disagree=int((a != b)[j].sum()),
                n_swap13=int((j & (((a == 1) & (b == 3)) | ((a == 3) & (b == 1)))).sum()),
                n_swap24=int((j & (((a == 2) & (b == 4)) | ((a == 4) & (b == 2)))).sum())), err


def main():
    C = S.candidates()
    tr = pd.read_csv(f"{S.OUT}/seg_training_list.csv")
    S.check(set(tr.rec_id) == set(C[C.selected].rec_id), "training list changed")
    G = C[C.usable & ~C.selected].copy()
    G["sha"] = [S.sha(S.paths(s, r)[0]) for s, r in zip(G.source, G.rec_id)]
    dup = G.sha.isin(set(tr.wav_sha256))
    G = G[~dup]
    apx = pd.read_csv(f"{S.X}/annotations/Online Appendix_training set.csv", usecols=lambda c: c.startswith(("Challenge record name", "Subject ID")))
    apx.columns = ["rec_id" if c.startswith("Challenge") else "subject" for c in apx.columns]
    subj = apx.set_index("rec_id").subject
    seen = set(subj.reindex(tr.rec_id).dropna())
    with ProcessPoolExecutor(10) as ex:
        res = list(ex.map(one, list(zip(G.source, G.rec_id)), chunksize=16))
    R = pd.DataFrame([r for r, _ in res])
    R["subject_in_training"] = subj.reindex(R.rec_id).isin(seen).to_numpy()
    R["subject_known"] = subj.reindex(R.rec_id).notna().to_numpy()
    R["med_abs_err_ms"] = [float(np.median(np.abs(e))) if e.size else np.nan for _, e in res]
    R.to_csv(f"{S.OUT}/seg_check_recordings.csv", index=False)
    errs = {r["rec_id"]: e for r, e in res}
    out = []
    groups = [(s, g) for s, g in R.groupby("source")]
    b = R[(R.source == "training-b") & R.subject_known & ~R.subject_in_training]
    if len(b):
        groups.append(("training-b, subjects not in the training list", b))
    for n, g in groups:
        e = np.abs(np.concatenate([errs[r] for r in g.rec_id]))
        sg = np.concatenate([errs[r] for r in g.rec_id])
        out.append(dict(group=n, recordings=len(g), decode_failed=int(g.decode_failed.sum()), onsets=e.size, median_abs_err_ms=float(np.median(e)),
                        p90_abs_err_ms=float(np.quantile(e, .9, method="lower")), median_signed_err_ms=float(np.median(sg)),
                        unmatched_150ms=float((e > 150).mean()), column_disagreement_mean=float((g.n_disagree / g.n_joint.where(g.n_joint > 0)).mean()),
                        column_disagreement_median=float((g.n_disagree / g.n_joint.where(g.n_joint > 0)).median()),
                        s1_s2_swap=float(g.n_swap13.sum() / g.n_joint.sum()), sys_dia_swap=float(g.n_swap24.sum() / g.n_joint.sum())))
    T = pd.DataFrame(out)
    T.to_csv(f"{S.OUT}/seg_check_summary.csv", index=False)
    print(f"held-out recordings {len(R)}; byte-identical to a training recording and excluded: {int(dup.sum())}")
    print(T.round(4).to_string(index=False))
    src = T[T.group.isin(S.SOURCES)]
    print("sources without an unsampled recording:", sorted(set(S.SOURCES) - set(src.group)))
    if bool((src.median_abs_err_ms > 60).all()):
        raise SystemExit("STOP: median onset error > 60 ms in every source that can be checked")
    print("stop rule not triggered")


if __name__ == "__main__":
    main()
