"""Phase-7A Part 1 (outcome-blind): patient/recording flow, subject linkage, split and key audit (docs/P7_AUDIT.md A0.1).

Reads only metadata (per-patient .txt headers), the frozen fold table, Phase-6 feature-file headers and the KEYS and
labels (patient, classifier, repeat, fold, y) of the committed Phase-6 prediction files. No score, AUROC or other
model outcome is read or computed. Every check raises RuntimeError (never bare assert).
usage: .venv/bin/python scripts/p7_00_flow.py -> results/tables/p7/{flow,linkage_components,split_audit}.csv,
       results/logs/p7_flow.json
"""
import hashlib
import json
import os
import re

import pandas as pd

from ec418.data.circor import canonical_subjects, linkage_report, load_patients, patient_table, recording_table
from ec418.evaluation.splits import verify_fold_table

V5 = json.load(open("configs/protocol_v5.json"))
D = V5["data"]
OUT = "results/tables/p7"
os.makedirs(OUT, exist_ok=True)
log = {}


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


pats = load_patients(D["raw"])
PT = patient_table(pats)
RT = recording_table(pats)
FT = pd.read_csv(D["folds"])
fsha = hashlib.sha256(open(D["folds"], "rb").read()).hexdigest()
check(fsha.startswith(D["folds_sha256_prefix"]), "folds hash", fsha)

# ------------------------------------------------------------------ flow
lab = PT[PT.murmur.isin(["Present", "Absent"])]
unk = PT[PT.murmur == "Unknown"]
rb = RT[RT.patient_id.isin(lab.patient_id)]
flow = [
    ("patient IDs (per-patient .txt headers)", len(PT), "patients"),
    ("recordings listed in headers", len(RT), "recordings"),
    ("murmur Unknown (excluded; never relabelled Absent)", len(unk), "patients"),
    ("murmur Unknown recordings (excluded)", int(RT.murmur.eq("Unknown").sum()), "recordings"),
    ("labelled patient IDs (Present + Absent)", len(lab), "patients"),
    ("  Present", int((lab.murmur == "Present").sum()), "patients"),
    ("  Absent", int((lab.murmur == "Absent").sum()), "patients"),
    ("linked biological-subject groups among labelled patients", int(lab.subject_id.nunique()), "subjects"),
    ("canonical subjects among all 942 patient IDs", int(PT.subject_id.nunique()), "subjects"),
    ("binary-task recordings", len(rb), "recordings"),
    ("  of Present patients", int((rb.murmur == "Present").sum()), "recordings"),
    ("  of Absent patients", int((rb.murmur == "Absent").sum()), "recordings"),
    ("binary-task recordings with a reference .tsv file listed", int(rb.tsv.notna().sum()), "recordings"),
]
F = pd.DataFrame(flow, columns=["step", "n", "unit"])
F.to_csv(f"{OUT}/flow.csv", index=False)
exp = {0: 942, 1: 3163, 2: 68, 4: 874, 7: 816, 9: 3007}
for i, n in exp.items():
    check(F.n[i] == n, "flow count differs from the documented value", F.step[i], F.n[i], n)

# ------------------------------------------------------------------ linkage (transitive; union-find over Additional ID)
rep = linkage_report(pats)
subj = canonical_subjects(pats)
check(all(PT.set_index("patient_id").subject_id[p] == s for p, s in subj.items()), "patient_table subject ids")
comp = []
for s, g in PT.groupby("subject_id"):
    if len(g) < 2:
        continue
    labs = sorted(g.murmur)
    comp.append(dict(subject_id=s, patient_ids="+".join(map(str, sorted(g.patient_id))), size=len(g),
                     labels="+".join(labs), campaigns="+".join(sorted(str(c) for c in g.campaign)),
                     all_in_binary_task=bool(g.murmur.isin(["Present", "Absent"]).all()),
                     any_in_binary_task=bool(g.murmur.isin(["Present", "Absent"]).any()),
                     label_conflict=len(set(labs)) > 1,
                     present_absent_conflict={"Present", "Absent"} <= set(labs)))
LC = pd.DataFrame(comp)
LC.to_csv(f"{OUT}/linkage_components.csv", index=False)
log["linkage"] = dict(n_patients=rep["n_patients"], n_subjects=rep["n_subjects"], component_sizes=rep["component_sizes"],
                      n_patients_with_additional_id=rep["n_patients_with_additional_id"],
                      dangling_links=rep["dangling_links"], asymmetric_links=rep["asymmetric_links"],
                      linked_components=len(LC), max_component_size=int(LC["size"].max()),
                      components_with_label_conflict=int(LC.label_conflict.sum()),
                      present_absent_conflicts=int(LC.present_absent_conflict.sum()),
                      present_absent_conflict_patients=LC[LC.present_absent_conflict].patient_ids.tolist(),
                      components_fully_in_binary_task=int(LC.all_in_binary_task.sum()),
                      components_partly_in_binary_task=int((LC.any_in_binary_task & ~LC.all_in_binary_task).sum()),
                      policy="patient-level labels kept as recorded; linked patients share one subject_id and are never "
                             "split across train/test; Unknown patients excluded, never relabelled")
check(rep["dangling_links"] == [] and rep["asymmetric_links"] == [], "dangling or asymmetric links")

# ------------------------------------------------------------------ folds: frozen table vs metadata, all splits
fold_rep = verify_fold_table(FT)                    # raises LeakageError on any subject/patient overlap (outer, inner)
P1 = FT[["patient_id", "subject_id", "y"]].drop_duplicates()
check(P1.patient_id.is_unique and len(P1) == 874, "one subject and label per patient in the folds")
m = P1.merge(lab[["patient_id", "subject_id", "murmur"]], on="patient_id", suffixes=("", "_meta"), how="outer",
             indicator=True)
check((m._merge == "both").all(), "folds and metadata patient sets differ")
check((m.subject_id == m.subject_id_meta).all(), "fold subject_id differs from canonical linkage")
check((m.y == (m.murmur == "Present").astype(int)).all(), "fold label differs from the header label")
rows = []
for (r, k), g in FT.groupby(["repeat", "outer_fold"]):
    tr, te = g[g.role == "train"], g[g.role == "test"]
    check(not set(tr.subject_id) & set(te.subject_id), r, k, "outer subject overlap")
    check(set(tr.patient_id) | set(te.patient_id) == set(P1.patient_id), r, k, "fold does not cover every patient")
    rec_tr, rec_te = rb[rb.patient_id.isin(tr.patient_id)], rb[rb.patient_id.isin(te.patient_id)]
    check(not set(rec_tr.rec_id) & set(rec_te.rec_id) and len(rec_tr) + len(rec_te) == len(rb), r, k, "record split")
    inner_ok = True
    for ik in sorted(tr.inner_fold.unique()):
        a, b = tr[tr.inner_fold == ik], tr[tr.inner_fold != ik]
        inner_ok &= not (set(a.subject_id) & set(b.subject_id))
    check(inner_ok, r, k, "inner subject overlap")
    rows.append(dict(repeat=r, outer_fold=k, n_train=len(tr), n_test=len(te), test_pos=int(te.y.sum()),
                     test_subjects=te.subject_id.nunique(), rec_train=len(rec_tr), rec_test=len(rec_te),
                     inner_folds=tr.inner_fold.nunique(), outer_disjoint=True, inner_disjoint=inner_ok))
S = pd.DataFrame(rows)
S.to_csv(f"{OUT}/split_audit.csv", index=False)
check(RT.rec_id.is_unique, "a recording id appears twice")
for r_, g in FT[FT.role == "test"].groupby("repeat"):
    check(g.patient_id.is_unique and len(g) == 874, r_, "each patient tested exactly once per repeat")
log["folds"] = dict(sha256=fsha, verify_fold_table_checks=fold_rep["n_checks"], outer_folds=len(S),
                    test_patients_per_fold=[int(S.n_test.min()), int(S.n_test.max())],
                    test_recordings_per_fold=[int(S.rec_test.min()), int(S.rec_test.max())])

# ------------------------------------------------------------------ no outcome / id in features (Phase-6 headers)
META = ["rec_id", "patient_id", "subject_id", "location", "murmur"]
idlike = re.compile(r"(patient|subject|record|rec_)_?id|murmur|outcome|label|^y$", re.I)
hdr_sets = set()
for f in sorted(os.listdir("data/interim/p6/features/r0_f0")):
    cols = pd.read_csv(f"data/interim/p6/features/r0_f0/{f}", nrows=0).columns.tolist()
    check(cols[:5] == META, f, "metadata columns")
    feats = cols[5:]
    check(len(feats) == 34 and not any(idlike.search(c) for c in feats), f, "feature names")
    hdr_sets.add(tuple(c.split("_", 1)[1] for c in feats))
log["feature_headers"] = dict(files_checked=66, feature_columns_per_file=34, distinct_feature_name_patterns=len(hdr_sets),
                              note="06_run_patient_level_weka.patient_matrix drops META before aggregation; "
                                   "ec418.weka.arff refuses ID-like attribute names")

# ------------------------------------------------------------------ paired keys across arms (keys and y only)
for regime, path in [("R1", V5["outputs"]["r1_predictions"]), ("R2", V5["outputs"]["r2_predictions"])]:
    K = pd.read_csv(path, usecols=["patient_id", "subject_id", "y", "set", "clf", "repeat", "fold"])
    ref = None
    for (s, c), g in K.groupby(["set", "clf"]):
        key = g.sort_values(["repeat", "patient_id"])[["patient_id", "subject_id", "y", "repeat", "fold"]].to_numpy()
        if ref is None:
            ref = key
        check(len(g) == 4370 and (key == ref).all(), regime, s, c, "keys differ across arms")
    log[f"keys_{regime}"] = dict(sets=int(K.set.nunique()), classifiers=sorted(K.clf.unique()), rows_per_set_clf=4370,
                                 identical_keys_and_y=True)
    m2 = K[["patient_id", "y"]].drop_duplicates().merge(P1, on="patient_id")
    check((m2.y_x == m2.y_y).all(), regime, "prediction y differs from folds")

json.dump(log, open("results/logs/p7_flow.json", "w"), indent=1, default=str)
print(F.to_string(index=False))
print(json.dumps(log, indent=1, default=str))
