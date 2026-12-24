"""Phase 7D-1 Part 1: predicted deployed loss per model (rough forecast, not a test) and the compute estimate.

(i) shift-like: deployed graded-shift loss (Phase 6/7E) interpolated linearly at the observed mean column disagreement;
    x of level f = 1 - mean_per_row overlap with Arm A (design_overlap.csv). (ii) swap-like: deployed family-F loss
    (Phase 6/7A; CNN 7C; linear and contrast 7E) interpolated linearly at the observed share of recordings with more than
    half of their systole/diastole columns swapped; RF points p = .1,.25,.5,.75,.9,1, the others p = .5, 1. The origin
    (0 disagreement or 0 swapped -> loss 0) is added to every curve. Loss = AUROC(correct) - AUROC(deployed).
Only frozen, committed tables and results/tables/p7d/agreement.csv are read.
Outputs: results/tables/p7d/{forecast_curves.csv, forecast.csv, compute_estimate.csv}.
usage: .venv/bin/python scripts/p7d_00_forecast.py
"""
import re

import numpy as np
import pandas as pd

import p7d_common as D7
from p7d_common import check

ARMS = pd.read_csv("results/tables/p7e/deployed_arms.csv")
OV = pd.read_csv("results/tables/p7e/design_overlap.csv")
OV = OV[OV.overlap_with == "A"].set_index("f").mean_per_row
BASE = {"RF": "RF", "CNN": "CNN", "linear": "E6 linear (exploratory)", "contrast": "E6 contrast (exploratory)"}


def correct():
    e = pd.read_csv("results/tables/p7e/e6_baselines.csv")
    e = e[e.kind == "auroc"].set_index("model").estimate
    c7 = pd.read_csv("results/tables/p7c/auroc.csv")
    rf = ARMS[(ARMS.model == "RF") & (ARMS.arm == "R2 SWsd")].auroc.iloc[0]
    c = pd.read_csv("results/tables/p7e/contrasts.csv").set_index("quantity").estimate
    return {"RF": rf + c["E3 R2 SW_sd loss"], "CNN": c7[(c7.model == "CNN") & (c7.arm == "REF")].auroc.iloc[0],
            "linear": e["linear"], "contrast": e["contrast"]}


def main():
    A = pd.read_csv(f"{D7.OUT}/agreement.csv").set_index(["group", "value"]).loc[("overall", "all")]
    dis, share = float(A.column_disagreement_mean), float(A.share_rows_majority_swapped)
    ref, pts, out = correct(), [], []
    for m, name in BASE.items():
        g = ARMS[ARMS.model == name]
        S, F = [(0.0, 0.0, "origin")], [(0.0, 0.0, "origin")]
        for arm, au in zip(g.arm, g.auroc):
            x = re.search(r"G f=([\d.]+)", arm)
            if x:
                S.append((1 - float(OV[float(x.group(1))]), ref[m] - au, arm))
            x = re.search(r"F p=([\d.]+)", arm)
            if x and "Phase 6" not in arm:
                F.append((float(x.group(1)), ref[m] - au, arm))
            if "SWfull" in arm:
                F.append((1.0, ref[m] - au, arm))
        S, F = sorted(S), sorted(F)
        check(len(S) == 8 and len(F) == (7 if m == "RF" else 3), m, "curve points", len(S), len(F))
        check(all(b[0] > a[0] for c in (S, F) for a, b in zip(c, c[1:])), m, "curve x not increasing")
        pts += [dict(model=m, curve=c, x=x, loss=y, source=s) for c, L in (("shift", S), ("swap", F)) for x, y, s in L]
        i = float(np.interp(dis, [p[0] for p in S], [p[1] for p in S]))
        ii = float(np.interp(share, [p[0] for p in F], [p[1] for p in F]))
        out.append(dict(model=m, auroc_correct_frozen=ref[m], mean_column_disagreement=dis, share_recordings_swapped=share,
                        shift_like=i, swap_like=ii, predicted_low=min(i, ii), predicted_high=max(i, ii)))
    pd.DataFrame(pts).to_csv(f"{D7.OUT}/forecast_curves.csv", index=False)
    print(pd.DataFrame(out).round(4).to_string(index=False))
    pd.DataFrame(out).to_csv(f"{D7.OUT}/forecast.csv", index=False)

    # compute: measured Phase 7C-A3 (8 fresh-process slots) and 7E rates
    tm = pd.read_csv("results/tables/p7c/task_memory.csv")
    fits, sc = tm[tm.kind == "fit"], tm[tm.kind == "score"]
    e5 = pd.read_csv("results/tables/p7e/e5_task_memory.csv")
    ce = pd.read_csv("results/tables/p7e/compute_estimate.csv").set_index("item").value.astype(float)
    r1 = ce["R1 jobs per second (slower of Phase 6 / 7A)"]
    r2 = ce["R2 jobs per second (slower of Phase 6 / 7A)"]
    n_fit, n_score, slots = 125 * 3 + 3, 125 + 1, 8
    rows = [("measured 7C-A3 fit seconds, mean", fits.seconds.mean()), ("measured 7C-A3 score seconds, mean", sc.seconds.mean()),
            ("measured 7E-E5 inference task seconds, mean (10 variants, 3 fits)", e5.seconds.mean()),
            ("CNN RET-cs fits (5 seeds x 25 folds x 3 inner) + 3 repeat fits", n_fit), ("CNN RET-cs scoring tasks", n_score),
            ("CNN frozen-REF and frozen-PF inference tasks (2 x 125)", 250),
            ("CNN RET-cs wall (s), 8 slots", (n_fit * fits.seconds.mean() + n_score * sc.seconds.mean()) / slots),
            ("CNN inference wall (s), 8 slots", 250 * e5.seconds.mean() / slots),
            ("WEKA RET-cs R1 jobs (1 set x 25 folds x 4) + 4", 104), ("WEKA R2 jobs (gate A, REF-cs, DEP-cs, REF-es, DEP-es, PF gate, PF-cs, PF-es) x 25", 200),
            ("WEKA wall (s)", 104 / r1 + 200 / r2)]
    E = pd.DataFrame(rows, columns=["item", "value"])
    tot = E[E.item.str.contains(r"wall \(s\)")].value.sum()
    E.loc[len(E)] = ["total CNN + WEKA wall (h); feature build, linear model and analysis are extra (7E: minutes)", tot / 3600]
    E.to_csv(f"{D7.OUT}/compute_estimate.csv", index=False)
    print(E.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
