"""Phase-7A post-results provenance check (docs/P7A_AUDIT.md finding 5; P7A_RESULTS deviation 1).

Regenerates the claim "0 of 408 blocks differ": every set x classifier block of the committed Phase-7A R1 and R2
prediction files has exactly the keys (patient, classifier, repeat, fold), subject and y of the committed Phase-6
P6A_stft block of the same classifier. Also reproduces why the first analysis run failed gate G-KEYS: compared with the
reference holding BOTH classifiers (8,740 rows; the original check), every block differs. Reads keys and labels only.
usage: .venv/bin/python scripts/p7_check_keys.py -> results/tables/p7/check_keys.csv
"""
import pandas as pd

GKEY = ["patient_id", "clf", "repeat", "fold"]
COLS = GKEY + ["subject_id", "y"]
p6 = pd.read_csv("results/predictions/p6_r1_predictions.csv", usecols=COLS + ["set"])
ref_both = p6[p6.set == "P6A_stft"].sort_values(GKEY)[COLS].reset_index(drop=True)
rows = []
for regime, path in [("R1", "results/predictions/p7_r1_predictions.csv"), ("R2", "results/predictions/p7_r2_predictions.csv")]:
    P = pd.read_csv(path, usecols=COLS + ["set", "score"])
    for (s, cl), g in P.groupby(["set", "clf"]):
        k = g.sort_values(GKEY)[COLS].reset_index(drop=True)
        ref = ref_both[ref_both.clf == cl].reset_index(drop=True)
        rows.append(dict(regime=regime, set=s, clf=cl, n_rows=len(g), n_ref_matched=len(ref), n_ref_both=len(ref_both),
                         keys_equal_classifier_matched=bool(k.equals(ref)),
                         keys_equal_both_classifier_reference=bool(len(k) == len(ref_both) and k.equals(ref_both)),
                         score_missing=int(g.score.isna().sum()), duplicate_keys=int(g.duplicated(GKEY).sum())))
T = pd.DataFrame(rows)
T.to_csv("results/tables/p7/check_keys.csv", index=False)
n = len(T)
n_diff = int((~T.keys_equal_classifier_matched | (T.score_missing > 0) | (T.duplicate_keys > 0) | (T.n_rows != 4370)).sum())
print(f"blocks: {n}; differing from the classifier-matched P6A_stft reference: {n_diff}; "
      f"differing from the two-classifier reference used in the first run: {int((~T.keys_equal_both_classifier_reference).sum())}")
if n != 408 or n_diff != 0:
    raise SystemExit("key check differs from the reported result")
