"""Phase 7B Part 1: fixed fold tables, built before any feature or outcome (docs/PROTOCOL_PHASE7B.md 3).

Units: the 3,153 annotated training recordings (the 87 training-e recordings without H/S annotations are excluded).
Groups: connected components of identical raw-WAV/PCM hashes (results/tables/p7b/duplicate_groups.csv; all singletons)
joined with the official training-b subject IDs (Online Appendix 'Subject ID'). Labels (updated REFERENCE_withSQI.csv) are
used only for stratification of the training-b folds, as for the CirCor fold table.
* Primary: leave-one-source-database-out (6 outer folds, a-f); inner folds = leave-one-source-out among the 5 training
  sources (thresholds from inner out-of-fold predictions).
* Secondary: training-b only, subject-grouped, label-stratified, 5 repeats x 5 outer folds, 3 inner folds
  (ec418.evaluation.splits.make_fold_table, repeat seeds 0-4, inner seeds 1000 + 10*seed + k).
usage: .venv/bin/python scripts/p7b_00_folds.py -> configs/p7b_folds_loso.csv, configs/p7b_folds_trainingb.csv,
       results/tables/p7b/fold_composition.csv (sha256 printed; recorded in configs/protocol_phase7b.json)
"""
import hashlib

import numpy as np
import pandas as pd

from ec418.data import cinc2016 as C

R = pd.read_csv("results/tables/p7b/recordings.csv")
R = R[R.has_H].reset_index(drop=True)
if len(R) != 3153 or R.y.isna().any():
    raise RuntimeError("annotated recordings or labels")
dup = pd.read_csv("results/tables/p7b/duplicate_groups.csv").set_index("rec_id").dup_group
subj = [f"b-subject-{int(s)}" if pd.notna(s) else None for s in R.subject_id_official]
grp = C.group_units(R.rec_id, [R.rec_id.map(dup).tolist(), subj])
U = pd.DataFrame(dict(rec_id=R.rec_id, source=R.source, group=R.rec_id.map(grp), y=R.y.astype(int)))
# group checks (replaced after the first run failed on a wrongly formulated check; approved by the researcher 2026-12-01)
size = U.groupby("group").rec_id.transform("size")
o_ = U.source != "training-b"
if not ((size[o_] == 1).all() and (U.group[o_] == U.rec_id[o_]).all()):
    raise RuntimeError("outside training-b every group must have size 1 and group == rec_id")
b = U[~o_].assign(subject=R.subject_id_official[~o_].values)
if b.subject.isna().any():
    raise RuntimeError("training-b recording without an official subject ID")
if not ((b.groupby("subject").group.nunique() == 1).all() and (b.groupby("group").subject.nunique() == 1).all()):
    raise RuntimeError("training-b: subject IDs and groups are not one-to-one")
if (U.groupby("group").source.nunique() > 1).any():
    raise RuntimeError("a group spans sources")
if not (b.group.nunique() == 106 and len(b) == 490 and U.rec_id.is_unique and U.group.notna().all()):
    raise RuntimeError("training-b must have 106 groups / 490 recordings; every recording in exactly one group")
L = C.loso_folds(U)
L.to_csv("configs/p7b_folds_loso.csv", index=False)
B = C.grouped_folds(U[U.source == "training-b"][["rec_id", "group", "y"]], n_splits=5, seeds=(0, 1, 2, 3, 4), inner_splits=3)
B.to_csv("configs/p7b_folds_trainingb.csv", index=False)
for (r, k), g in B.groupby(["repeat", "outer_fold"]):
    tr, te = g[g.role == "train"], g[g.role == "test"]
    if set(tr.group) & set(te.group):
        raise RuntimeError((r, k, "subject in train and test"))
comp = [dict(design="LOSO", fold=k, test=s, n_test=int((g.role == "test").sum()), test_abnormal=int(g[g.role == "test"].y.sum()),
             n_train=int((g.role == "train").sum()), train_abnormal=int(g[g.role == "train"].y.sum()))
        for (k, s), g in L.groupby(["outer_fold", "test_source"])]
comp += [dict(design="training-b", fold=f"r{r}f{k}", test="training-b", n_test=int((g.role == "test").sum()),
              test_abnormal=int(g[g.role == "test"].y.sum()), test_subjects=int(g[g.role == "test"].group.nunique()),
              n_train=int((g.role == "train").sum()), train_abnormal=int(g[g.role == "train"].y.sum()))
         for (r, k), g in B.groupby(["repeat", "outer_fold"])]
CP = pd.DataFrame(comp)
CP.to_csv("results/tables/p7b/fold_composition.csv", index=False)
print(CP.to_string(index=False))
for p in ["configs/p7b_folds_loso.csv", "configs/p7b_folds_trainingb.csv"]:
    print(p, hashlib.sha256(open(p, "rb").read()).hexdigest())
