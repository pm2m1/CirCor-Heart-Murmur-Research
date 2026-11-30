"""Phase 7B Part 1 (outcome-blind): agreement of the Springer automatic annotation (S) with the hand-corrected annotation (H)
of PhysioNet/CinC 2016, and the H/S common support (docs/PROTOCOL_PHASE7B.md).

Per annotated recording (3,153): H and S state segments (ec418.data.cinc2016 rules: last state ends at the recording end;
H noisy spans unlabelled), column labels on the 8 ms grid (2 kHz, hop 16 samples), common support CS = columns labelled in
both and outside H noisy spans. On CS: share of columns whose label differs, confusion types (S1<->S2, systole<->diastole,
adjacent-state boundary differences). Onsets (S1 after diastole, S2 after systole; phase_shift_p6.onsets) inside CS;
every H onset matched to the nearest S onset of the same state; |S - H| <= 150 ms counts as matched. Label-only eligibility
counts per phase on CS (the registered eligibility, which also needs energy-map validity, is computed by
scripts/p7b_00_eligibility.py). No outcome label is used except to COUNT recordings per class in
common_support_summary.csv (requested design information). Per-source distribution of the per-recording column-disagreement share in the
summary (median, 75th, 90th, 99th percentile; recordings with an empty common support excluded from it).
usage: .venv/bin/python scripts/p7b_00_annotation_disagreement.py -> results/tables/p7b/{annotation_disagreement,
       annotation_disagreement_summary,common_support_summary}.csv, results/logs/p7b_annotation_disagreement.log (stdout)
"""
import numpy as np
import pandas as pd

from ec418.data import cinc2016 as C
from ec418.features.phase_shift_p6 import match_onsets, onsets
from ec418.wavelets.bands import column_labels

E = "data/external/cinc2016/extracted"
OUT = "results/tables/p7b"
FS, HOP, MAXMS = 2000, 16, 150.0
R = pd.read_csv(f"{OUT}/recordings.csv")
R = R[R.has_H].reset_index(drop=True)
if len(R) != 3153:
    raise RuntimeError(("annotated recordings", len(R)))


def in_spans(t, spans):
    t = np.asarray(t, float)
    m = np.zeros(t.size, bool)
    for s, e in spans:
        m |= (t >= s) & (t < e)
    return m


rows = []
for r in R.itertuples():
    h = C.read_state_ans(f"{E}/annotations/hand_corrected/{r.source}_StateAns/{r.rec_id}_StateAns.mat")
    s = C.read_state_ans(f"{E}/annotations/springer_alg/{r.source}-Aut/{r.rec_id}_StateAns0.mat")
    seg_h, noise = C.rows_to_segments(h, r.n_samples, FS)
    seg_s, noise_s = C.rows_to_segments(s, r.n_samples, FS)
    if noise_s.size:
        raise RuntimeError((r.rec_id, "noisy span in S"))
    n_cols = int(np.ceil(r.n_samples / HOP))
    lh, ls = column_labels(seg_h, n_cols, HOP, FS), column_labels(seg_s, n_cols, HOP, FS)
    nz = C.span_columns(noise, n_cols, HOP, FS)
    cs = C.common_support(lh, ls, nz)
    a, b = lh[cs], ls[cs]
    diff = a != b
    pair = lambda x, y: int(((a == x) & (b == y)).sum())
    row = dict(rec_id=r.rec_id, source=r.source, n_cols=n_cols, n_H_labelled=int((lh != 0).sum()), n_S_labelled=int((ls != 0).sum()),
               n_noise_cols=int(nz.sum()), n_common=int(cs.sum()), share_removed=1 - cs.mean(),
               share_cols_differ=float(diff.mean()) if cs.any() else np.nan,
               swap_S1_S2=pair(1, 3) + pair(3, 1), swap_sys_dia=pair(2, 4) + pair(4, 2),
               adjacent_diff=sum(pair(x, y) + pair(y, x) for x, y in [(1, 2), (2, 3), (3, 4), (4, 1)]),
               identical_on_common=bool(cs.any() and not diff.any()))
    for code, name in [(1, "S1"), (2, "sys"), (4, "dia")]:
        row[f"H_{name}_cols"] = int((a == code).sum())
        row[f"S_{name}_cols"] = int((b == code).sum())
    errs = []
    for state, name in [(1, "S1"), (3, "S2")]:
        oh, os_ = onsets(seg_h, state), onsets(seg_s, state)
        oh, os_ = oh[~in_spans(oh, noise)], os_[~in_spans(os_, noise)]
        e, mt = match_onsets(oh, os_, MAXMS)
        row[f"n_H_{name}"], row[f"n_S_{name}"], row[f"n_matched_{name}"] = oh.size, os_.size, int(mt.sum())
        row[f"med_abs_ms_{name}"] = float(np.median(np.abs(e[mt]))) if mt.any() else np.nan
        row[f"exact_{name}"] = int((np.abs(e[mt]) < 0.25).sum())
        errs.append(np.abs(e[mt]))
    allm = np.concatenate(errs)
    row["n_H_onsets"] = row["n_H_S1"] + row["n_H_S2"]
    row["n_matched"] = row["n_matched_S1"] + row["n_matched_S2"]
    row["share_unmatched"] = 1 - row["n_matched"] / row["n_H_onsets"] if row["n_H_onsets"] else np.nan
    row["med_abs_ms"] = float(np.median(allm)) if allm.size else np.nan
    row["p90_abs_ms"] = float(np.percentile(allm, 90)) if allm.size else np.nan
    row["share_onsets_exact"] = (row["exact_S1"] + row["exact_S2"]) / row["n_matched"] if row["n_matched"] else np.nan
    rows.append(row)
D = pd.DataFrame(rows)
D.to_csv(f"{OUT}/annotation_disagreement.csv", index=False, float_format="%.6g")


def summ(d, label):
    q = lambda v, p: float(np.nanpercentile(v, p)) if np.isfinite(v).any() else np.nan
    allon = d.n_H_onsets.sum()
    ne = d[d.n_common > 0]                       # recordings with a non-empty common support
    return dict(group=label, recordings=len(d), recordings_common_empty=int((d.n_common == 0).sum()),
                recordings_common_nonempty=len(ne), identical_on_common=int(ne.identical_on_common.sum()),
                share_identical_nonempty=ne.identical_on_common.mean(),
                cols_differ_median=q(d.share_cols_differ, 50), cols_differ_p75=q(d.share_cols_differ, 75),
                cols_differ_p90=q(d.share_cols_differ, 90), cols_differ_p99=q(d.share_cols_differ, 99), cols_differ_pooled=(d.share_cols_differ * d.n_common).sum() / d.n_common.sum(),
                recordings_with_S1S2_swap_cols=int((d.swap_S1_S2 > 0).sum()), recordings_with_sysdia_swap_cols=int((d.swap_sys_dia > 0).sum()),
                swap_S1S2_cols_share=d.swap_S1_S2.sum() / d.n_common.sum(), swap_sysdia_cols_share=d.swap_sys_dia.sum() / d.n_common.sum(),
                onset_med_abs_ms_median=q(d.med_abs_ms, 50), onset_med_abs_ms_p25=q(d.med_abs_ms, 25), onset_med_abs_ms_p75=q(d.med_abs_ms, 75),
                onset_med_abs_ms_p90=q(d.med_abs_ms, 90), S1_med_abs_ms_median=q(d.med_abs_ms_S1, 50), S2_med_abs_ms_median=q(d.med_abs_ms_S2, 50),
                onsets_H=int(allon), onsets_unmatched_share=1 - d.n_matched.sum() / allon if allon else np.nan,
                recordings_any_unmatched=int((d.n_matched < d.n_H_onsets).sum()),
                recordings_without_matched_onset=int(((d.n_matched == 0)).sum()),
                share_matched_onsets_exact=(d.exact_S1.sum() + d.exact_S2.sum()) / d.n_matched.sum() if d.n_matched.sum() else np.nan)


S = pd.DataFrame([summ(D, "all")] + [summ(g, s) for s, g in D.groupby("source")])
S.to_csv(f"{OUT}/annotation_disagreement_summary.csv", index=False, float_format="%.6g")
# common support by source and class (class used only for counting)
Y = D.merge(R[["rec_id", "y", "sqi"]], on="rec_id")
cs = Y.groupby(["source", "y"]).agg(recordings=("rec_id", "size"), cols_total=("n_cols", "sum"), cols_noise=("n_noise_cols", "sum"),
                                    cols_common=("n_common", "sum"), recordings_noise=("n_noise_cols", lambda v: int((v > 0).sum())),
                                    recordings_common_empty=("n_common", lambda v: int((v == 0).sum())))
cs["cols_removed"] = cs.cols_total - cs.cols_common
cs["share_cols_removed"] = cs.cols_removed / cs.cols_total
cs = cs.reset_index()
cs["y"] = cs.y.map({0.0: "normal", 1.0: "abnormal"})
cs.to_csv(f"{OUT}/common_support_summary.csv", index=False, float_format="%.6g")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print("== H vs S disagreement (outcome-blind) ==")
print(S.T.to_string())
print("\n== common support by source and class (registered eligibility: scripts/p7b_00_eligibility.py) ==")
print(cs.to_string(index=False))
