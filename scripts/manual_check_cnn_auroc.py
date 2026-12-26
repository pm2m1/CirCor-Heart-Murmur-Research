# Run by hand by Parth on 2026-12-26.
import pandas as pd
from sklearn.metrics import roc_auc_score

df = pd.read_csv("results/predictions/p7c_predictions.csv.gz")

for arm in ["REF", "R2_SW_full"]:
    aucs = []

    for seed in range(1, 6):
        rows = df[
            (df["arm"] == arm) & (df["seed"] == seed)
        ]

        assert len(rows) == 874 * 5
        assert not rows.duplicated(["patient_id", "repeat"]).any()

        groups = rows.groupby("patient_id")
        assert groups["repeat"].nunique().eq(5).all()
        assert groups["y"].nunique().eq(1).all()

        patients = groups.agg(
            score=("score", "mean"),
            y=("y", "first")
        )

        assert len(patients) == 874

        auc = roc_auc_score(patients["y"], patients["score"])
        aucs.append(auc)

        print(f"{arm}, Seed {seed}: {auc:.6f}")

    print(f"Mean AUROC: {sum(aucs) / len(aucs):.6f}\n")
