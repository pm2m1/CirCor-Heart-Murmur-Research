"""Phase 7B amendment P7B-A1, item 1 (outcome-blind): reconcile the share of recordings with an H vs S difference
(10.0 % of eligible recordings on the common support) with Liu et al. 2016 ("22.8% of the recordings in the training set
... required hand correction, with corresponding percentages of hand corrected heart beats at 13.8%"; 84,467 training
beats after hand correction). Item 2: class counts of the label-difference stratum per source (class used only to count).

Per annotated recording (3,153; ec418.data.cinc2016 rules; 8 ms columns, hop 16 samples at 2 kHz):
  lh, ls  H and S column labels (H noisy spans unlabelled in lh); nz = H noisy-span columns; cs = common support.
Recording-level definitions of "any H vs S difference":
  (a)   on the common support (registered stratum definition), over eligible / non-empty-CS / all recordings
  (b1)  full H-annotated timeline T_H = (lh != 0) | nz; a column differs if it is in an H noisy span and S labels it,
        or H labels it and S's label is different (including S unlabelled)
  (b2)  union timeline T_U = T_H | (ls != 0); additionally a column S labels and H does not (outside noisy spans) differs
  (c)   (a) with the 280 recordings without common support counted as different, over all 3,153
  (d1)  annotation rows: the H row list (sample index, label; noise markers included) differs from the S row list
  (d2)  annotation state rows outside H noisy spans differ (noise markers and rows inside spans dropped from both)
Also counted: S S1 rows inside H noisy spans (S beats replaced by a noise mark).
Beat level: H beat = interval from an H S1 row (outside noisy spans) to the next H S1 row, noisy-span start or recording
end. A beat differs (rows) if a state row of H or S (outside noisy spans) inside it is not in the other's row set; a beat
differs (columns) if any column in it differs as in (b2).
Differing-column partition (b2 differing columns): region (common support / H noisy span / labelled by one only) x
recording (eligible / excluded).
Within eligible recordings: S_full = all S-labelled columns (P7B-A1 arm H->S_full); columns S_full adds to the common
support and recordings where S_full differs from the common-support S labels.
usage: .venv/bin/python scripts/p7b_a1_00_reconcile.py -> results/tables/p7b/{a1_reconcile_recordings,a1_reconcile_summary,
       a1_diff_partition,a1_stratum_classes,a1_sfull_support}.csv; stdout -> results/logs/p7b_a1_reconcile.log
"""
import numpy as np
import pandas as pd

from ec418.data import cinc2016 as C
from ec418.wavelets.bands import column_labels

E = "data/external/cinc2016/extracted"
OUT = "results/tables/p7b"
FS, HOP = 2000, 16
R = pd.read_csv(f"{OUT}/recordings.csv")
R = R[R.has_H].reset_index(drop=True)
EL = pd.read_csv(f"{OUT}/eligibility.csv")
if len(R) != 3153 or len(EL) != 3153 or set(R.rec_id) != set(EL.rec_id):
    raise RuntimeError(("annotated recordings", len(R), len(EL)))
if not (EL.stft_eligible == EL.wpd_eligible).all():
    raise RuntimeError("stft and wpd eligibility differ")
ELIG = dict(zip(EL.rec_id, EL.stft_eligible))
LDIFF = dict(zip(EL.rec_id, EL.label_difference))


def state_rows_outside(rows, noise):
    """Set of (index, label) state rows whose time is outside every H noisy span."""
    out = set()
    for i, lab in rows:
        if lab in (C.NOISE_START, C.NOISE_END):
            continue
        t = (i - 1) / FS
        if any(s <= t < e for s, e in noise):
            continue
        out.add((i, lab))
    return out


recs, beats_total = [], 0
part = {}                                   # (region, eligible) -> differing columns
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
    if np.any(lh[nz] != 0):
        raise RuntimeError((r.rec_id, "H labels inside a noisy span"))
    elig = bool(ELIG[r.rec_id])
    # column differences
    d_cs = cs & (lh != ls)
    d_noise = nz & (ls != 0)
    d_honly = ~nz & (lh != 0) & (ls == 0)
    d_sonly = ~nz & (lh == 0) & (ls != 0)
    d_b1 = d_cs | d_noise | d_honly
    d_b2 = d_b1 | d_sonly
    if bool(d_cs.any()) != bool(LDIFF[r.rec_id]):
        raise RuntimeError((r.rec_id, "common-support difference disagrees with eligibility.csv label_difference"))
    for reg, m in (("common_support", d_cs), ("H_noisy_span_S_labelled", d_noise), ("H_only_labelled", d_honly),
                   ("S_only_labelled", d_sonly)):
        part[(reg, elig)] = part.get((reg, elig), 0) + int(m.sum())
    # annotation rows
    rows_h_states = state_rows_outside(h, noise)
    rows_s_states = state_rows_outside(s, noise)
    d1 = [tuple(x) for x in h] != [tuple(x) for x in s]
    d2 = rows_h_states != rows_s_states
    # beats (H S1 rows outside noisy spans)
    s1 = sorted(i for i, lab in rows_h_states if lab == "S1")
    ends = []
    nstarts = sorted((ns * FS + 1) for ns, _ in noise)
    for k, i in enumerate(s1):
        e = s1[k + 1] if k + 1 < len(s1) else r.n_samples + 1
        e = min([e] + [x for x in nstarts if x > i])
        ends.append(e)
    sym = rows_h_states ^ rows_s_states
    sym_idx = np.array(sorted(i for i, _ in sym), float)
    centres_sample = np.arange(n_cols) * HOP + HOP / 2 + 1          # 1-based sample position of column centres
    nb_rows = nb_cols = 0
    for i, e in zip(s1, ends):
        if sym_idx.size and np.any((sym_idx >= i) & (sym_idx < e)):
            nb_rows += 1
        m = (centres_sample >= i) & (centres_sample < e)
        if d_b2[m].any():
            nb_cols += 1
    beats_total += len(s1)
    s1_in_noise = sum(1 for i, lab in s if lab == "S1" and any(a <= (i - 1) / FS < b for a, b in noise))
    # S_full (eligible recordings): every S-labelled column
    sfull = ls != 0
    recs.append(dict(rec_id=r.rec_id, source=r.source, sqi=r.sqi, eligible=elig, n_cols=n_cols, n_common=int(cs.sum()),
                     n_noise_cols=int(nz.sum()), n_H_noise_spans=int(len(noise)),
                     a_diff_common=bool(d_cs.any()), b1_diff_H_timeline=bool(d_b1.any()), b2_diff_union_timeline=bool(d_b2.any()),
                     d1_rows_differ=d1, d2_state_rows_differ=d2,
                     cols_diff_cs=int(d_cs.sum()), cols_diff_noise=int(d_noise.sum()), cols_diff_H_only=int(d_honly.sum()),
                     cols_diff_S_only=int(d_sonly.sum()), cols_T_H=int(((lh != 0) | nz).sum()), cols_T_U=int(((lh != 0) | nz | (ls != 0)).sum()),
                     beats_H=len(s1), beats_diff_rows=nb_rows, beats_diff_cols=nb_cols, S_S1_rows_in_H_noise=s1_in_noise,
                     sfull_cols=int(sfull.sum()), sfull_added_cols=int((sfull & ~cs).sum()),
                     sfull_added_in_noise=int((sfull & nz).sum()), sfull_added_H_unlabelled=int((sfull & ~nz & (lh == 0)).sum()),
                     sfull_differs_from_S_cs=bool((sfull & ~cs).any())))
D = pd.DataFrame(recs)
if not (D.sfull_added_cols == D.sfull_added_in_noise + D.sfull_added_H_unlabelled).all():
    raise RuntimeError("S_full added-column partition does not add up")
D.to_csv(f"{OUT}/a1_reconcile_recordings.csv", index=False)

# ---------------------------------------------------------------- recording- and beat-level summary
n_all, el = len(D), D[D.eligible]
ne = D[D.n_common > 0]
emp = D.n_common == 0
rows = [
    ("a: common support, eligible recordings (registered stratum)", int(el.a_diff_common.sum()), len(el)),
    ("a: common support, recordings with non-empty common support", int(ne.a_diff_common.sum()), len(ne)),
    ("a: common support, all annotated (empty support = no difference)", int(D.a_diff_common.sum()), n_all),
    ("b1: full H timeline incl. noisy spans, all annotated", int(D.b1_diff_H_timeline.sum()), n_all),
    ("b2: union H/S timeline incl. noisy spans, all annotated", int(D.b2_diff_union_timeline.sum()), n_all),
    ("c: common support, empty support counted as different, all annotated", int((D.a_diff_common | emp).sum()), n_all),
    ("d1: annotation rows differ (noise markers included), all annotated", int(D.d1_rows_differ.sum()), n_all),
    ("d2: state rows outside noisy spans differ, all annotated", int(D.d2_state_rows_differ.sum()), n_all),
    ("b1 restricted to eligible recordings", int(el.b1_diff_H_timeline.sum()), len(el)),
    ("d1 restricted to eligible recordings", int(el.d1_rows_differ.sum()), len(el)),
    ("recordings with >= 1 H noisy span, all annotated", int((D.n_H_noise_spans > 0).sum()), n_all),
    ("d1 among SQI = 1 recordings", int(D[D.sqi == 1].d1_rows_differ.sum()), int((D.sqi == 1).sum())),
    ("d1 among SQI = 0 recordings", int(D[D.sqi == 0].d1_rows_differ.sum()), int((D.sqi == 0).sum())),
    ("d1 but not d2 (rows differ only by noise marking), all annotated", int((D.d1_rows_differ & ~D.d2_state_rows_differ).sum()), n_all),
    ("recordings needed for 22.8 % of 3,153 (reference, not data)", int(round(0.228 * n_all)), n_all),
]
S = pd.DataFrame(rows, columns=["definition", "numerator", "denominator"])
S["share"] = S.numerator / S.denominator
B = pd.DataFrame([("beats (H S1 rows outside noisy spans), all annotated", int(D.beats_H.sum()), np.nan),
                  ("beat differs (rows), all annotated", int(D.beats_diff_rows.sum()), int(D.beats_H.sum())),
                  ("beat differs (columns, b2), all annotated", int(D.beats_diff_cols.sum()), int(D.beats_H.sum())),
                  ("S S1 rows inside H noisy spans (beats replaced by a noise mark), all annotated", int(D.S_S1_rows_in_H_noise.sum()), np.nan),
                  ("beat differs (rows) + S beats inside noisy spans, over H beats", int(D.beats_diff_rows.sum() + D.S_S1_rows_in_H_noise.sum()), int(D.beats_H.sum())),
                  ("beat differs (rows) + S beats inside noisy spans, over H beats + S beats inside noisy spans",
                   int(D.beats_diff_rows.sum() + D.S_S1_rows_in_H_noise.sum()), int(D.beats_H.sum() + D.S_S1_rows_in_H_noise.sum())),
                  ("beat differs (rows), eligible recordings", int(el.beats_diff_rows.sum()), int(el.beats_H.sum())),
                  ("beat differs (columns, b2), eligible recordings", int(el.beats_diff_cols.sum()), int(el.beats_H.sum()))],
                 columns=["definition", "numerator", "denominator"])
B["share"] = B.numerator / B.denominator
S = pd.concat([S, B], ignore_index=True)
S.to_csv(f"{OUT}/a1_reconcile_summary.csv", index=False, float_format="%.6g")

# ---------------------------------------------------------------- differing-column partition
P = pd.DataFrame([(reg, "eligible" if e else "excluded", n) for (reg, e), n in sorted(part.items())],
                 columns=["region", "recording", "differing_cols"])
tot = P.differing_cols.sum()
P["share_of_all_differing"] = P.differing_cols / tot
P.to_csv(f"{OUT}/a1_diff_partition.csv", index=False, float_format="%.6g")
if tot != int(D[["cols_diff_cs", "cols_diff_noise", "cols_diff_H_only", "cols_diff_S_only"]].values.sum()):
    raise RuntimeError("partition total")

# ---------------------------------------------------------------- item 2: stratum class counts (class used only to count)
L = EL[EL.stft_eligible].assign(cls=lambda d: d.y.map({0: "normal", 1: "abnormal"}),
                                stratum=lambda d: np.where(d.label_difference, "label_difference", "identical"))
K = L.groupby(["source", "stratum", "cls"]).size().unstack("cls", fill_value=0)[["normal", "abnormal"]].reset_index()
K = pd.concat([K, L.groupby(["stratum", "cls"]).size().unstack("cls", fill_value=0)[["normal", "abnormal"]].reset_index()
               .assign(source="all")], ignore_index=True)[["source", "stratum", "normal", "abnormal"]]
K["within_source_pairs"] = np.where(K.source == "all", 0, K.normal * K.abnormal)
for st in ("label_difference", "identical"):
    m = (K.stratum == st)
    K.loc[m & (K.source == "all"), "within_source_pairs"] = K.loc[m & (K.source != "all"), "within_source_pairs"].sum()
K["share_of_stratum_pairs"] = [r.within_source_pairs / K[(K.stratum == r.stratum) & (K.source == "all")].within_source_pairs.iloc[0]
                               for r in K.itertuples()]
K.to_csv(f"{OUT}/a1_stratum_classes.csv", index=False)

# ---------------------------------------------------------------- S_full within eligible recordings
F = el.groupby("source").agg(eligible=("rec_id", "size"), sfull_differs=("sfull_differs_from_S_cs", "sum"),
                             cols_common=("n_common", "sum"), sfull_cols=("sfull_cols", "sum"), added=("sfull_added_cols", "sum"),
                             added_in_noise=("sfull_added_in_noise", "sum"), added_H_unlabelled=("sfull_added_H_unlabelled", "sum"),
                             recs_with_noise=("n_H_noise_spans", lambda v: int((v > 0).sum())))
F.loc["all"] = F.sum()
F["share_cols_added"] = F.added / F.sfull_cols
F = F.reset_index()
F.to_csv(f"{OUT}/a1_sfull_support.csv", index=False, float_format="%.6g")

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 80)
print("== P7B-A1 reconciliation (outcome-blind) ==")
print(S.to_string(index=False))
print("\n== differing columns (b2) by region and recording ==")
print(P.to_string(index=False))
print(f"total differing columns: {tot}")
print("\n== label-difference / identical strata by source and class (eligible) ==")
print(K.to_string(index=False))
print("\n== S_full (all S-labelled columns) within eligible recordings ==")
print(F.to_string(index=False))
