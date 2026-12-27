"""Phase-7A post-results provenance check (docs/P7A_AUDIT.md finding 5; P7A_RESULTS deviation 6).

Regenerates the claim that every one of the 874 patients has at least one recording with Arm-A features in at least one
outer-test row (the basis of the pair-type status), and lists the patient-repeat combinations without an eligible
outer-test recording in that repeat. Inputs: results/tables/p7/support_audit.csv (eligibility; stft and wpd) and
results/tables/p7/mix_log.csv (recording -> patient). No feature, score or label is read.
usage: .venv/bin/python scripts/p7_check_patients.py -> results/tables/p7/check_patients.csv
"""
import pandas as pd

SA = pd.read_csv("results/tables/p7/support_audit.csv", usecols=["rec_id", "repeat", "fold", "role", "rep", "A_has_features"])
ML = pd.read_csv("results/tables/p7/mix_log.csv", usecols=["rec_id", "repeat", "fold", "patient_id"])
rows = []
for rep in ["stft", "wpd"]:
    te = SA[(SA.role == "test") & (SA.rep == rep)].merge(ML, on=["rec_id", "repeat", "fold"], validate="one_to_one")
    ever = te.groupby("rec_id").A_has_features.any()
    pat = te.drop_duplicates("rec_id").set_index("rec_id").patient_id
    per_patient = ever.groupby(pat[ever.index].values).any()
    pr = te.groupby(["patient_id", "repeat"]).A_has_features.any()
    missing = pr[~pr].index.tolist()
    rows.append(dict(rep=rep, patients=int(per_patient.size), patients_with_ever_eligible_recording=int(per_patient.sum()),
                     patient_repeat_without_eligible_outer_test_recording=len(missing),
                     which=";".join(f"{p}@r{r}" for p, r in missing)))
T = pd.DataFrame(rows)
T.to_csv("results/tables/p7/check_patients.csv", index=False)
print(T.to_string(index=False))
if not ((T.patients == 874) & (T.patients_with_ever_eligible_recording == 874)).all():
    raise SystemExit("patient check differs from the reported result")
