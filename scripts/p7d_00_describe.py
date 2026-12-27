"""Phase 7D-1 Part 1: descriptive tables from the committed agreement rows (outcome-blind; nothing split by murmur status
except the patient counts of the fixed evaluation sets).

1. heart_rate_limit.csv: CinC-seg can only decode heart periods inside its learned range (period_range in
   cincseg_model.json); agreement for patients whose CirCor-segmenter heart rate is above / inside that range.
2. disagreement_bands.csv: distribution of the per-recording column disagreement (outer-test rows).
3. evaluation_sets.csv: patients with >= 1 eligible recording in every repeat, per support, with class counts.
Output folder results/tables/p7d; stdout -> results/logs/p7d_describe.log.
usage: .venv/bin/python scripts/p7d_00_describe.py
"""
import json

import numpy as np
import pandas as pd

import p7d_common as D7

T = pd.read_csv(f"{D7.OUT}/agreement_rows.csv.gz")
HR = pd.read_csv("results/tables/p7e/design_hr_patients.csv").set_index("patient_id")
lo, hi = json.load(open(D7.MODEL))["params"]["period_range"]
T["dis"] = T.n_disagree / T.n_cs
T["un"] = (T.n_un1 + T.n_un3) / (T.n_on1 + T.n_on3)
T["hr"] = HR.hr_bpm.reindex(T.patient_id).values
band = np.where(T.hr > 60 / lo, "above", np.where(T.hr < 60 / hi, "below", "inside"))
H = T.groupby(band).agg(rows=("dis", "size"), patients=("patient_id", "nunique"), disagreement_mean=("dis", "mean"), disagreement_median=("dis", "median"),
                        unmatched_onsets_mean=("un", "mean")).rename_axis("heart_rate_vs_CinC_seg_range").reset_index()
H["range_bpm"] = f"{60 / hi:.1f}-{60 / lo:.1f}"
H.to_csv(f"{D7.OUT}/heart_rate_limit.csv", index=False)
edges = [0, .05, .1, .2, .3, .5, .7, 1.0000001]
c = pd.cut(T.dis, edges, right=False)
B = c.value_counts(sort=False, normalize=True).rename("share_of_rows").rename_axis("column_disagreement").reset_index()
B.to_csv(f"{D7.OUT}/disagreement_bands.csv", index=False)
T["eligible_cs"] = T.eligible_cs_orig & T.eligible_cs_cinc
T["eligible_es"] = T.eligible_es_auto & T.eligible_es_expert
rows = []
for n in ["eligible_A", "eligible_cs", "eligible_es"]:
    k = T[T[n]].groupby("patient_id")["repeat"].nunique()
    s = k.index[k == 5]
    m = HR.murmur.reindex(s)
    rows.append(dict(rule=n, patients_every_repeat=len(s), present=int((m == "Present").sum()), absent=int((m == "Absent").sum()), patients_any_repeat=len(k)))
pd.DataFrame(rows).to_csv(f"{D7.OUT}/evaluation_sets.csv", index=False)
for t in (H, B, pd.DataFrame(rows)):
    print(t.round(4).to_string(index=False), "\n")
