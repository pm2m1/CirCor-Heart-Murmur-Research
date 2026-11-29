"""Phase-5 precision assessment from HISTORICAL contrast tables only (docs/PROTOCOL_V4_PREREG.md section 1.5).

Reads committed paired-contrast tables (RF rows, subject-bootstrap 95 % CIs) and reports, per contrast, the 95 % CI
half-width (ci_hi - ci_lo)/2 and the implied 90 % half-width (x 1.645/1.96, normal approximation). No Phase-5
feature, prediction or AUROC is read or produced. The contrasts differ from A - B, so this is a feasibility guide only.
Phase-1 (contrasts.csv, v1 protocol) and post-hoc tables are not used. Exact duplicates (same a, b, CI) are dropped.
usage: .venv/bin/python scripts/p5_00_precision.py -> results/tables/p5/precision_from_history.csv (+ summary rows)
"""
import os

import pandas as pd

TABLES = [  # (path, phase)
    ("results/tables/p3/g2_contrasts.csv", "P3-G2"),
    ("results/tables/p3/g4_scattering_contrasts.csv", "P3-G4"),
    ("results/tables/e1_hypotheses.csv", "P2-E1"),
    ("results/tables/e1b_hypotheses.csv", "P2-E1b"),
    ("results/tables/e1b_descriptive_contrasts.csv", "P2-E1b"),
    ("results/tables/e2_contrasts.csv", "P2-E2"),
    ("results/tables/e4_hypotheses.csv", "P2-E4"),
    ("results/tables/s1_contrasts.csv", "P2-S1"),
    ("results/tables/diag_contrasts.csv", "P2-diag"),
]
Z90_OVER_Z95 = 1.645 / 1.96
OUT = "results/tables/p5/precision_from_history.csv"

rows = []
for path, phase in TABLES:
    d = pd.read_csv(path)
    d = d[d.clf == "RF"]
    delta = next(c for c in ["delta", "delta_auroc_repeat_averaged"] if c in d.columns)
    for _, r in d.iterrows():
        hw95 = (r.ci_hi - r.ci_lo) / 2
        rows.append(dict(source=path, phase=phase, a=r.a, b=r.b, delta=r[delta], ci_lo=r.ci_lo, ci_hi=r.ci_hi,
                         halfwidth95=hw95, halfwidth90_implied=hw95 * Z90_OVER_Z95))
T = pd.DataFrame(rows).drop_duplicates(subset=["a", "b", "ci_lo", "ci_hi"]).reset_index(drop=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
T.to_csv(OUT, index=False)
S = T[["halfwidth95", "halfwidth90_implied"]].describe(percentiles=[0.5]).loc[["count", "min", "50%", "max"]]
S.to_csv(OUT.replace(".csv", "_summary.csv"))
print(f"{len(T)} unique RF paired contrasts from {len(TABLES)} tables")
print(S.round(4).to_string())
print("share with implied 90% half-width < 0.03:", round(float((T.halfwidth90_implied < 0.03).mean()), 3))
