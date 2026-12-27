"""Phase-7A Part 1 (descriptive; no model output): who fails the automatic-vs-reference agreement, and coverage by class
(docs/P7_AUDIT.md A0.3).

Inputs: the committed Phase-6 agreement table (results/tables/p6/seg_error.csv: automatic segmentation of every
binary-task recording vs the CirCor reference annotations, onsets matched within 150 ms), header metadata (murmur
status, location, age group), recording duration (WAV header), the reference annotated fraction (.tsv: share of the
recording's duration with a non-zero reference label; a quality proxy, since CirCor annotated only sections judged high
quality), heart rate 60 / (T_r * 8 ms), and the Phase-6 Arm-A eligibility of every outer-test recording-fold row
(support_audit.csv.gz, stft; eligibility = the 10/40/40 coverage minimum on the automatic labels). No feature, score,
prediction or AUROC is read.

Uncertainty: subject-clustered percentile bootstrap (resampling the 816 linked subjects; 2000 resamples, seed 2),
ratio estimators recomputed per resample. Associations are descriptive; they are not evidence of label leakage.
usage: .venv/bin/python scripts/p7_00_agreement_audit.py -> results/tables/p7/agreement_by_class.csv,
       results/tables/p7/agreement_strata.csv, results/logs/p7_agreement_audit.log (stdout)
"""
import json

import numpy as np
import pandas as pd
import soundfile as sf

from ec418.data.circor import load_patients, load_segmentation, patient_table, recording_table

V5 = json.load(open("configs/protocol_v5.json"))
D = V5["data"]
NB, SEED = 2000, 2
OUT = "results/tables/p7"


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


pats = load_patients(D["raw"])
PT = patient_table(pats).set_index("patient_id")
RT = recording_table(pats)
L = pd.read_csv(V5["outputs"]["seg_error"])
check(len(L) == 3007 and L.rec_id.is_unique, "seg_error rows")
L = L.merge(RT[["rec_id", "subject_id", "location", "murmur", "wav", "tsv"]], on="rec_id", how="left")
check(L.murmur.isin(["Present", "Absent"]).all(), "non-binary recording in seg_error")
L["age"] = L.patient_id.map(PT.age).fillna("missing")
L["duration_s"] = [sf.info(w).duration for w in L.wav]
ann = []
for t, dur in zip(L.tsv, L.duration_s):
    s = load_segmentation(t)
    ann.append(float(np.clip(s[s[:, 2] > 0, 1] - s[s[:, 2] > 0, 0], 0, None).sum() / dur) if len(s) else 0.0)
L["ref_annotated_frac"] = ann
L["hr_bpm"] = 60.0 / (L.T_r_cols * 0.008)
L["fail"] = L.err_frac.isna()                                       # no reference onset matched within 150 ms
L["any_unmatched"] = (L.n_matched_S1 + L.n_matched_S2) < L.n_ref_onsets
L["n_unmatched"] = L.n_ref_onsets - (L.n_matched_S1 + L.n_matched_S2)
L["present"] = (L.murmur == "Present").astype(int)
S = pd.read_csv(V5["outputs"]["support_audit"] + ".gz", usecols=["rec_id", "repeat", "fold", "role", "rep", "A_has_features"])
S = S[(S.role == "test") & (S.rep == "stft")]
check(len(S) == 15035 and S.groupby("rec_id").size().eq(5).all(), "outer-test rows: each recording once per repeat")
cov = S.groupby("rec_id").A_has_features.mean()
L["eligible_share"] = L.rec_id.map(cov)

# ------------------------------------------------------------------ class contrasts with subject-clustered bootstrap
def stats(d):
    has_ref = d.n_ref_onsets > 0
    out = {}
    for c, g in (("Present", d[d.present == 1]), ("Absent", d[d.present == 0])):
        hr = g.n_ref_onsets > 0
        out[c] = dict(n_recordings=len(g), failure_rate=g.fail.mean(),
                      share_any_unmatched=g.any_unmatched[hr].mean(),
                      share_onsets_unmatched=g.n_unmatched.sum() / g.n_ref_onsets.sum(),
                      median_err_frac_matched=g.err_frac.median(),
                      eligible_share=g.eligible_share.mean())
    del has_ref
    return out


METRICS = ["failure_rate", "share_any_unmatched", "share_onsets_unmatched", "median_err_frac_matched", "eligible_share"]
point = stats(L)
subj = L.subject_id.unique()
idx = {s: np.flatnonzero(L.subject_id.values == s) for s in subj}
rng = np.random.default_rng(SEED)
boot = {m: {"Present": [], "Absent": []} for m in METRICS}
for _ in range(NB):
    pick = rng.choice(subj, size=subj.size, replace=True)
    b = stats(L.iloc[np.concatenate([idx[s] for s in pick])])
    for m in METRICS:
        for c in ("Present", "Absent"):
            boot[m][c].append(b[c][m])
rows = []
for m in METRICS:
    bp, ba = np.array(boot[m]["Present"], float), np.array(boot[m]["Absent"], float)
    check(np.isfinite(bp).all() and np.isfinite(ba).all(), m, "non-finite bootstrap value")
    for c, bb in (("Present", bp), ("Absent", ba)):
        rows.append(dict(metric=m, group=c, n_recordings=point[c]["n_recordings"], value=point[c][m],
                         ci95_lo=np.percentile(bb, 2.5), ci95_hi=np.percentile(bb, 97.5)))
    d = bp - ba
    rows.append(dict(metric=m, group="Present - Absent", n_recordings=len(L), value=point["Present"][m] - point["Absent"][m],
                     ci95_lo=np.percentile(d, 2.5), ci95_hi=np.percentile(d, 97.5)))
T = pd.DataFrame(rows)
T.insert(0, "status", "descriptive (Phase-7A Part 1; agreement and eligibility only, no model output)")
T.to_csv(f"{OUT}/agreement_by_class.csv", index=False, float_format="%.6g")

# patients: share with >= 1 failed recording, by class
pp = L.groupby("patient_id").agg(present=("present", "first"), any_fail=("fail", "any"), n_rec=("fail", "size"))

# ------------------------------------------------------------------ descriptive strata (possible confounders)
L["duration_tertile"] = pd.qcut(L.duration_s, 3, labels=["short", "middle", "long"])
L["hr_tertile"] = pd.qcut(L.hr_bpm, 3, labels=["low", "middle", "high"])
L["ref_annot_tertile"] = pd.qcut(L.ref_annotated_frac, 3, labels=["low", "middle", "high"])
strata = []
for var in ["location", "age", "duration_tertile", "hr_tertile", "ref_annot_tertile"]:
    for (lvl, c), g in L.groupby([var, "murmur"], observed=True):
        hr = g.n_ref_onsets > 0
        strata.append(dict(variable=var, level=str(lvl), murmur=c, n_recordings=len(g), failures=int(g.fail.sum()),
                           failure_rate=g.fail.mean(), share_any_unmatched=g.any_unmatched[hr].mean() if hr.any() else np.nan,
                           share_onsets_unmatched=(g.n_unmatched.sum() / g.n_ref_onsets.sum()) if g.n_ref_onsets.sum() else np.nan,
                           median_err_frac_matched=g.err_frac.median(), eligible_share=g.eligible_share.mean()))
ST = pd.DataFrame(strata)
ST.insert(0, "status", "descriptive (association is not evidence of label leakage)")
ST.to_csv(f"{OUT}/agreement_strata.csv", index=False, float_format="%.6g")
cuts = dict(duration_s=L.duration_s.quantile([1 / 3, 2 / 3]).round(2).tolist(),
            hr_bpm=L.hr_bpm.quantile([1 / 3, 2 / 3]).round(1).tolist(),
            ref_annotated_frac=L.ref_annotated_frac.quantile([1 / 3, 2 / 3]).round(3).tolist())
# failures vs the quality proxy and duration overall (descriptive)
fq = L.groupby("fail")[["ref_annotated_frac", "duration_s", "hr_bpm"]].median()

pd.set_option("display.width", 220)
print("== class contrasts (subject-clustered bootstrap, 2000, seed 2) ==")
print(T.drop(columns="status").to_string(index=False))
print("\nfailures:", int(L.fail.sum()), "of", len(L), "| by class:", L.groupby("murmur").fail.sum().to_dict())
print("failed recordings with zero reference onsets:", int((L.fail & (L.n_ref_onsets == 0)).sum()))
print("patients with >= 1 failed recording:", pp.groupby("present").any_fail.agg(["sum", "size"]).to_dict())
print("\ntertile cut points:", cuts)
print("\nmedians by failure status:\n", fq.to_string())
print("\n== strata ==")
print(ST.drop(columns="status").to_string(index=False))
