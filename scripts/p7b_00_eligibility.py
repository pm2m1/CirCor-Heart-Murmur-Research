"""Phase 7B Part 1: registered eligibility on the H/S common support and the outcome-blind label-difference strata
(docs/PROTOCOL_PHASE7B.md; researcher decisions 2 and 5 of 2026-12-01).

Per annotated recording: the preprocessed signal (ec418.preprocessing.signal.preprocess, fs 2000 -> 2000, band-pass 25-900 Hz,
z-score) and its stft and wpd energy maps are computed ONLY to obtain column validity (finite energy); no feature is
computed or stored. Labels: H and S column labels restricted to the common support (ec418.data.cinc2016). Eligibility
(cinc2016.eligibility): the Phase-5/7A coverage minimum under BOTH H and S, per representation. Strata: label-difference
(H != S on at least one common-support column) vs identical labels. Class labels are used only to count.
usage: .venv/bin/python scripts/p7b_00_eligibility.py -> results/tables/p7b/{eligibility,eligibility_summary}.csv
"""
import numpy as np
import pandas as pd

from ec418.data import cinc2016 as C
from ec418.preprocessing.signal import load_wav, preprocess
from ec418.wavelets.bands import column_labels, stft_energy_map, wpd_energy_map

E_ = "data/external/cinc2016/extracted"
OUT = "results/tables/p7b"
FS, HOP = 2000, 16
R = pd.read_csv(f"{OUT}/recordings.csv")
R = R[R.has_H].reset_index(drop=True)
rows = []
for r in R.itertuples():
    h = C.read_state_ans(f"{E_}/annotations/hand_corrected/{r.source}_StateAns/{r.rec_id}_StateAns.mat")
    s = C.read_state_ans(f"{E_}/annotations/springer_alg/{r.source}-Aut/{r.rec_id}_StateAns0.mat")
    seg_h, noise = C.rows_to_segments(h, r.n_samples, FS)
    seg_s, _ = C.rows_to_segments(s, r.n_samples, FS)
    x2 = preprocess(load_wav(f"{E_}/{r.source}/{r.rec_id}.wav", expected_fs=FS), FS, FS, 25.0, 900.0)
    maps = {"stft": stft_energy_map(x2, FS, 4), "wpd": wpd_energy_map(x2, "db4", 4)}
    n_cols = int(np.ceil(x2.size / HOP))
    lh, ls = column_labels(seg_h, n_cols, HOP, FS), column_labels(seg_s, n_cols, HOP, FS)
    cs = C.common_support(lh, ls, C.span_columns(noise, n_cols, HOP, FS))
    lhc, lsc = C.restrict(lh, cs), C.restrict(ls, cs)
    row = dict(rec_id=r.rec_id, source=r.source, y=int(r.y), n_cols=n_cols, n_common=int(cs.sum()),
               label_difference=C.label_difference(lhc, lsc))
    for rep, E in maps.items():
        if E.shape[1] != n_cols:
            raise RuntimeError((r.rec_id, rep, "energy-map columns differ from the label grid", E.shape[1], n_cols))
        el = C.eligibility(E, lhc, lsc)
        row.update({f"{rep}_{k}": v for k, v in el.items()})
        row[f"{rep}_invalid_cols"] = int(np.isnan(E).any(axis=0).sum())
    rows.append(row)
D = pd.DataFrame(rows)
if not (D.stft_eligible == D.wpd_eligible).all():
    print("NOTE: eligibility differs between stft and wpd for", int((D.stft_eligible != D.wpd_eligible).sum()), "recordings")
D.to_csv(f"{OUT}/eligibility.csv", index=False)
S = (D.assign(cls=D.y.map({0: "normal", 1: "abnormal"}))
     .groupby(["source", "cls"]).agg(recordings=("rec_id", "size"), eligible_stft=("stft_eligible", "sum"), eligible_wpd=("wpd_eligible", "sum"),
                                     eligible_H_only_stft=("stft_eligible_H", "sum"), eligible_S_only_stft=("stft_eligible_S", "sum"),
                                     diff_stratum_eligible=("label_difference", lambda v: int((v & D.loc[v.index, "stft_eligible"]).sum())),
                                     identical_stratum_eligible=("label_difference", lambda v: int((~v & D.loc[v.index, "stft_eligible"]).sum())))
     .reset_index())
S["eligible_H_only_stft"] = S.eligible_H_only_stft - S.eligible_stft      # pass under H but not under S
S["eligible_S_only_stft"] = S.eligible_S_only_stft - S.eligible_stft      # pass under S but not under H
S.to_csv(f"{OUT}/eligibility_summary.csv", index=False)
pd.set_option("display.width", 220)
print(S.to_string(index=False))
el = D[D.stft_eligible]
print(f"\neligible (stft): {len(el)} of {len(D)} (normal {int((el.y == 0).sum())}, abnormal {int((el.y == 1).sum())});"
      f" eligible (wpd): {int(D.wpd_eligible.sum())}; stft == wpd for every recording: {bool((D.stft_eligible == D.wpd_eligible).all())}")
print(f"pass under exactly one of H/S (excluded from both arms): stft {int((D.stft_eligible_H != D.stft_eligible_S).sum())}")
print(f"label-difference stratum among eligible: {int(el.label_difference.sum())} ({el.label_difference.mean():.1%});"
      f" by class: {el.groupby('y').label_difference.sum().to_dict()}; identical-label stratum: {int((~el.label_difference).sum())}")
