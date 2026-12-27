"""Phase 7E: render the result tables of docs/P7E_RESULTS.md from the saved analysis outputs (results/tables/p7e/*.csv),
so that every table number comes from a committed script and a saved output. No computation beyond rounding.
Writes results/tables/p7e/report_tables.md (sections '## <name>'); docs/P7E_RESULTS.md embeds these tables verbatim.
usage: .venv/bin/python scripts/p7e_report_tables.py [TEMPLATE OUT]   (with a template: replace '{{name}}' by the table)
"""
import sys

import pandas as pd

D = "results/tables/p7e/"


def ci(e, lo, hi, nd=3):
    return f"{e:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v).replace("|", "\\|") for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


T = {}
g = pd.read_csv(D + "gates.csv")
T["gates_analysis"] = md(g.assign(passed=g.passed.map({True: "pass", False: "FAIL"})))
e1 = pd.read_csv(D + "e1_primary.csv")
T["e1"] = md(pd.DataFrame({"quantity": e1.quantity, "estimate [95 % CI]": [ci(*r) for r in zip(e1.estimate, e1.lo95, e1.hi95)],
                           "90 % CI": [f"[{a:.3f}, {b:.3f}]" for a, b in zip(e1.lo90, e1.hi90)],
                           "resamples without the group": e1.nan_resamples}))
T["e1_counts"] = md(pd.read_csv(D + "e1_counts.csv"))
e2 = pd.read_csv(D + "e2_slopes.csv")
rows = []
for (arm, reg), gg in e2.groupby(["arm", "regime"], sort=False):
    gg = gg.set_index("kind")
    s = gg.loc["slope"]
    rows.append({"arm": arm, "regime": reg, **{f"loss {t}": ci(gg.loc[f"loss_{t}", "estimate"], gg.loc[f"loss_{t}", "lo95"], gg.loc[f"loss_{t}", "hi95"])
                                               for t in ["low", "mid", "high"]},
                 "slope high - low [95 % CI]": ci(s.estimate, s.lo95, s.hi95), "90 % CI": f"[{s.lo90:.3f}, {s.hi90:.3f}]",
                 "label": s.label if reg == "R2" else f"{s.label} (descriptive)"})
T["e2"] = md(pd.DataFrame(rows))
e3 = pd.read_csv(D + "e3_curve.csv")
rows = []
for f, gg in e3.groupby("f", sort=False):
    gg = gg.set_index("regime")
    rows.append({"f": f, "sd24 overlap": f"{gg.loc['R1', 'overlap_sd24']:.3f}" if f != "SW_sd" else "1 (definition)",
                 "known before 7E": "yes" if gg.loc["R1", "known_before"] else "**new**",
                 "retrained loss [95 % CI]": ci(gg.loc["R1", "estimate"], gg.loc["R1", "lo95"], gg.loc["R1", "hi95"]),
                 "deployed loss [95 % CI]": ci(gg.loc["R2", "estimate"], gg.loc["R2", "lo95"], gg.loc["R2", "hi95"])})
T["e3"] = md(pd.DataFrame(rows))
e5 = pd.read_csv(D + "e5_curves.csv")
rows = []
for arm, gg in e5.groupby("arm", sort=False):
    gg = gg.set_index("model")
    r, c = gg.loc["RF"], gg.loc["CNN"]
    lab = f"G f = {r.f}" if arm.startswith("G") else ("32 ms (registered as 28 ms)" if arm == "ms28" else "56 ms")
    rows.append({"arm": lab, "realised shift, median (ms)": f"{r.realised_ms_median:.0f}",
                 "RF loss [95 %]": ci(r.loss, r.loss_lo95, r.loss_hi95), "CNN loss [95 %]": ci(c.loss, c.loss_lo95, c.loss_hi95),
                 "RF - CNN [95 %]": ci(r.rf_minus_cnn, r.rf_minus_cnn_lo95, r.rf_minus_cnn_hi95),
                 "RF - CNN 90 %": f"[{r.rf_minus_cnn_lo90:.3f}, {r.rf_minus_cnn_hi90:.3f}]",
                 "RF AUROC - RF PF [95 %]": ci(r.minus_pf, r.minus_pf_lo95, r.minus_pf_hi95),
                 "CNN AUROC - CNN PF [95 %]": ci(c.minus_pf, c.minus_pf_lo95, c.minus_pf_hi95)})
T["e5"] = md(pd.DataFrame(rows))
T["e5_loss90"] = md(pd.DataFrame([{"arm": a, "model": m, "loss 90 % CI": f"[{lo:.3f}, {hi:.3f}]"}
                                  for a, m, lo, hi in zip(e5.arm, e5.model, e5.loss_lo90, e5.loss_hi90)]))
dp = pd.read_csv(D + "deployed_arms.csv")
T["deployed"] = md(pd.DataFrame({"model": dp.model, "deployed arm": dp.arm, "AUROC [95 %]": [ci(*r) for r in zip(dp.auroc, dp.auroc_lo95, dp.auroc_hi95)],
                                 "max(AUROC, 1 - AUROC) [95 %]": [ci(*r) for r in zip(dp.max_auroc, dp.max_lo95, dp.max_hi95)],
                                 "AUROC - matching PF [95 %]": [ci(*r) if pd.notna(r[0]) else "no phase-free model of its own"
                                                                for r in zip(dp.minus_pf, dp.minus_pf_lo95, dp.minus_pf_hi95)]}))
e6 = pd.read_csv(D + "e6_baselines.csv").fillna("")
T["e6"] = md(pd.DataFrame({"kind": e6.kind, "model": e6.model, "vs / arm": e6.other,
                           "estimate [95 %]": [ci(*r) for r in zip(e6.estimate, e6.lo95, e6.hi95)],
                           "90 %": [f"[{a:.3f}, {b:.3f}]" for a, b in zip(e6.lo90, e6.hi90)]}))
e4 = pd.read_csv(D + "e4_calibration_threshold.csv")
c4 = e4.drop_duplicates("arm")[["arm", "brier", "slope", "intercept", "ece"]].round(3)
T["e4_cal"] = md(c4.rename(columns={"slope": "calibration slope", "intercept": "calibration intercept", "ece": "ECE (10 bins)"}))
T["e4_thr"] = md(pd.DataFrame({"arm": e4.arm, "threshold": e4.threshold, "sensitivity": e4.sens.round(3), "specificity": e4.spec.round(3),
                               "Δ sensitivity vs A [95 %]": [ci(*r) for r in zip(e4.d_sens, e4.d_sens_lo95, e4.d_sens_hi95)],
                               "Δ specificity vs A [95 %]": [ci(*r) for r in zip(e4.d_spec, e4.d_spec_lo95, e4.d_spec_hi95)]}))
with open(D + "report_tables.md", "w") as fh:
    for k, v in T.items():
        fh.write(f"## {k}\n\n{v}\n\n")
if len(sys.argv) == 3:
    s = open(sys.argv[1]).read()
    for k, v in T.items():
        s = s.replace("{{" + k + "}}", v)
    if "{{" in s:
        raise RuntimeError("unreplaced placeholder in the template")
    open(sys.argv[2], "w").write(s)
print("tables:", ", ".join(T))
