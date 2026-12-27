"""Phase-6 Part 1 design numbers (docs/PROTOCOL_V5_PREREG.md section 1.5.3 and Q4 group sizes). No Phase-6 feature,
prediction or AUROC exists or is read.

* Precision note: the Phase-5 historical half-width table (results/tables/p5/precision_from_history_summary.csv), the
  Phase-5 per-seed spread of Delta_k (results/logs/p5_analysis.json "seed_sd", "seed_range") and the half-widths of the
  Phase-5 primary Delta-bar CIs (already published Phase-5 results; the closest analogue of a Phase-6 Delta_f).
* Q4 group sizes: binary-task patients (configs/folds_patient_level.csv) by systolic murmur grade (patient .txt
  headers), after excluding present patients with any diastolic murmur. Patient metadata only.
usage: .venv/bin/python scripts/p6_00_design.py -> results/tables/p6/design_numbers.csv
"""
import json
import os

import pandas as pd

from ec418.data.circor import load_patients

CFG = json.load(open("configs/protocol_v5.json"))
rows = []


def put(section, name, value, source):
    rows.append(dict(section=section, name=name, value=value, source=source))


h = pd.read_csv("results/tables/p5/precision_from_history_summary.csv", index_col=0)
for stat in ["count", "min", "50%", "max"]:
    for c in ["halfwidth95", "halfwidth90_implied"]:
        put("precision_history", f"{c}_{stat}", float(h.loc[stat, c]), "results/tables/p5/precision_from_history_summary.csv")
j = json.load(open("results/logs/p5_analysis.json"))
put("precision_p5", "seed_sd_delta_k", j["seed_sd"], "results/logs/p5_analysis.json")
put("precision_p5", "seed_range_lo", j["seed_range"][0], "results/logs/p5_analysis.json")
put("precision_p5", "seed_range_hi", j["seed_range"][1], "results/logs/p5_analysis.json")
put("precision_p5", "primary_halfwidth95", (j["primary"]["ci95"][1] - j["primary"]["ci95"][0]) / 2, "results/logs/p5_analysis.json")
put("precision_p5", "primary_halfwidth90", (j["primary"]["ci90"][1] - j["primary"]["ci90"][0]) / 2, "results/logs/p5_analysis.json")

P = load_patients(CFG["data"]["raw"])
ids = set(pd.read_csv(CFG["data"]["folds"]).patient_id)
pts = [P[i] for i in sorted(ids)]
pres = [p for p in pts if p.murmur == "Present"]
dia = [p for p in pres if p.diastolic_timing]
put("q4", "patients", len(pts), "patient headers")
put("q4", "absent", sum(p.murmur == "Absent" for p in pts), "patient headers")
put("q4", "present", len(pres), "patient headers")
put("q4", "present_with_diastolic_murmur_excluded", len(dia), "patient headers")
put("q4", "present_diastolic_only", sum(1 for p in dia if not p.systolic_grading), "patient headers")
keep = [p for p in pres if not p.diastolic_timing]
for g in ["I/VI", "II/VI", "III/VI"]:
    put("q4", f"present_systolic_only_grade_{g.split('/')[0]}", sum(p.systolic_grading == g for p in keep), "patient headers")
put("q4", "present_systolic_only_without_grade", sum(not p.systolic_grading for p in keep), "patient headers")
os.makedirs(os.path.dirname(CFG["outputs"]["design_numbers"]), exist_ok=True)
T = pd.DataFrame(rows)
T.to_csv(CFG["outputs"]["design_numbers"], index=False)
print(T.to_string(index=False))
