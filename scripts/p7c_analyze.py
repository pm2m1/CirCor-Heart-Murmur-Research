"""Phase 7C analysis (docs/PROTOCOL_PHASE7C.md sections 4 and 8, amendment P7C-A1).

Gates first (G-LOCK, build gates, run gates, G-KEYS, then G-RF after the bootstrap); if any gate fails only
results/tables/p7c/gate.csv is written and the script exits before any outcome is printed.
Wide table keyed by [patient_id, subject_id, y] sorted by patient_id (as scripts/p7_analyze.py): the RF stft columns from
the committed Phase-6/7A predictions (repeat-averaged) and one column per CNN arm x training seed (repeat-averaged).
One joint subject bootstrap (ec418.evaluation.metrics.subject_bootstrap, 2,000 resamples, seed 2) of AUROC, AUPRC and
Brier for every column; arm AUROC = mean of the seed-level AUROCs. Endpoints, labels and verdicts from
ec418.evaluation.p7c_estimands. Outputs: results/tables/p7c/{gate,auroc,contrasts,verdicts,per_seed,threshold_metrics,
probe,epochs}.csv, results/logs/p7c_analysis.json, results/figures/p7c_main.png; stdout -> results/logs/p7c_analysis.log.
usage: .venv-deep/bin/python scripts/p7c_analyze.py
"""
import hashlib
import json
import os
import sys

CONFIG = "configs/protocol_phase7c.json"
_cfg0 = json.load(open(CONFIG))
LOCK = _cfg0["governing"]["lock_file"]
for _line in open(LOCK):
    _h, _p = _line.split()
    if hashlib.sha256(open(_p, "rb").read()).hexdigest() != _h:
        raise SystemExit(f"protocol lock mismatch: {_p} differs from {LOCK}")
CFG = json.load(open(CONFIG))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from ec418.evaluation import p7c_estimands as E  # noqa: E402
from ec418.evaluation.metrics import subject_bootstrap  # noqa: E402

D = CFG["data"]
OUT = "results/tables/p7c"
SEEDS, KSEEDS = CFG["seeds"]["training"], CFG["seeds"]["paired_assignment_seeds"]
NB, BSEED = CFG["bootstrap"]["n_boot"], CFG["bootstrap"]["seed"]
KEY = ["patient_id", "subject_id", "y"]
FT = pd.read_csv(D["folds"])
N_PAT, N_REP = FT.patient_id.nunique(), FT.repeat.nunique()
CNN_ARMS = ["REF", "R1_SW_full", "R1_SW_sd", "R1_F050", "R1_G005", "PF", "R2_SW_full", "R2_SW_sd", "R2_F050", "R2_G005",
            "probe_uniform"] + [f"probe_perm_{p}" for p in ["SDY", "YSD", "YDS", "DSY", "DYS"]]
GATES = []


def gate(name, ok, detail):
    GATES.append(dict(gate=name, passed=bool(ok), detail=detail))
    if not ok:
        pd.DataFrame(GATES).to_csv(f"{OUT}/gate.csv", index=False)
        raise SystemExit(f"gate {name} failed: {detail}")


gate("G-LOCK", True, f"{LOCK} verified")
for f in ["build_gates.csv", "run_gates.csv"]:
    g = pd.read_csv(f"{OUT}/{f}")
    gate(f"{f[:-4]}", bool(g.passed.all()), "; ".join(f"{a}: {b}" for a, b in zip(g.gate, g.detail)))
ctrl = pd.read_csv(f"{OUT}/controls.csv")
gate("G-CTRL", bool(ctrl.passed.dropna().astype(bool).all()), "positive and negative synthetic controls passed")

P = pd.read_csv("results/predictions/p7c_predictions.csv.gz")
te = FT[FT.role == "test"][["repeat", "patient_id", "subject_id", "y"]].sort_values(["repeat", "patient_id"]).reset_index(drop=True)
bad = 0
for (a, j), g in P.groupby(["arm", "seed"]):
    g = g.sort_values(["repeat", "patient_id"]).reset_index(drop=True)
    bad += not (len(g) == N_PAT * N_REP and not g.duplicated(["repeat", "patient_id"]).any()
                and g[["repeat", "patient_id", "subject_id", "y"]].equals(te))
gate("G-KEYS", bad == 0 and set(P.arm) == set(CNN_ARMS) and set(P.seed) == set(SEEDS),
     f"{len(CNN_ARMS)} arms x {len(SEEDS)} seeds: {N_PAT} patients x {N_REP} repeats, keys/subject/y equal the folds file ({bad} bad blocks)")

# ------------------------------------------------------------------ wide table
p6r1, p6r2 = pd.read_csv(D["p6_r1_predictions"]), pd.read_csv(D["p6_r2_predictions"])
p7r1 = pd.read_csv(D["p7_r1_predictions"])
RFCOLS = [("RF:R1:A", p6r1, "P6A_stft"), ("RF:R1:F100", p6r1, "P6SWfull_stft"), ("RF:R2:F100", p6r2, "P6SWfull_stft"),
          ("RF:R1:D100", p6r1, "P6SWsd_stft"), ("RF:R2:D100", p6r2, "P6SWsd_stft")]
RFCOLS += [(f"RF:{reg}:F050k{s}", df, f"P6SWhalfk{s}_stft") for reg, df in [("R1", p6r1), ("R2", p6r2)] for s in KSEEDS]
RFCOLS += [("RF:R1:PF", p7r1, "P7PF_stft")]
RFCOLS += [(f"RF:{reg}:G05k{s}", df, f"P6G05k{s}_stft") for reg, df in [("R1", p6r1), ("R2", p6r2)] for s in KSEEDS]
W = None
for name, df, s in RFCOLS:
    d = df[(df.set == s) & (df.clf == "RF")]
    if d.groupby("repeat").patient_id.nunique().tolist() != [N_PAT] * N_REP or d.duplicated(["patient_id", "repeat"]).any():
        gate("G-KEYS-RF", False, f"{s}: not one prediction per patient and repeat")
    d = d.groupby(KEY, as_index=False).score.mean().rename(columns={"score": name})
    W = d if W is None else W.merge(d, on=KEY, validate="one_to_one")
for a in CNN_ARMS:
    for j in SEEDS:
        d = P[(P.arm == a) & (P.seed == j)].groupby(KEY, as_index=False).score.mean().rename(columns={"score": f"CNN:{a}:j{j}"})
        W = W.merge(d, on=KEY, validate="one_to_one")
W = W.reset_index(drop=True)
gate("G-WIDE", len(W) == N_PAT and W.patient_id.is_monotonic_increasing, f"{len(W)} patients, sorted by patient_id")
NAMES = [c for c in W.columns if c not in KEY]
IDX = {n: i for i, n in enumerate(NAMES)}
NC = len(NAMES)


def metrics(df):
    y = df.y.values
    a = [roc_auc_score(y, df[n].values) for n in NAMES]
    p = [average_precision_score(y, df[n].values) for n in NAMES]
    b = [float(np.mean((df[n].values - y) ** 2)) for n in NAMES]
    return np.array(a + p + b)


PT = metrics(W)
_, _, BOOT = subject_bootstrap(W, metrics, n_boot=NB, seed=BSEED)
if BOOT.shape != (NB, 3 * NC) or not np.isfinite(BOOT).all():
    gate("G-BOOT", False, "bootstrap lost resamples or non-finite values")


def cols(a, block=0):
    """Column indices of an arm: CNN arm -> its 5 seed columns; RF arm -> its column(s)."""
    if a.startswith("RF:"):
        if a.endswith("F050") or a.endswith("G05"):
            return [IDX[f"{a}k{s}"] + block * NC for s in KSEEDS]
        return [IDX[a] + block * NC]
    return [IDX[f"CNN:{a}:j{j}"] + block * NC for j in SEEDS]


def arm_val(a, block=0):
    ii = cols(a, block)
    return PT[ii].mean(), BOOT[:, ii].mean(axis=1)


def ci(v, level):
    return E.percentile_ci(v, level)


# ------------------------------------------------------------------ G-RF: RF columns reproduce Phase 7A / Phase 6
a7 = pd.read_csv(D["p7_auroc"])
a7 = a7[(a7.clf == "RF") & (a7.rep == "stft")].set_index("column")
a6 = pd.read_csv(D["p6_auroc"])
a6 = a6[(a6.clf == "RF") & (a6.rep == "stft")].drop_duplicates("column").set_index("column")
mx = 0.0
n_rf = 0
for n in NAMES:
    if not n.startswith("RF:"):
        continue
    c = n[3:]
    i = IDX[n]
    lo, hi = ci(BOOT[:, i], 0.95)
    if c.startswith("R1:G05") or c.startswith("R2:G05"):
        ref = a6.loc[c, ["auroc", "ci95_lo", "ci95_hi"]].to_numpy(float)
    else:
        c7 = c.replace("D100", "D100").replace("F050k", "F050k")
        ref = a7.loc[c7, ["auroc", "auroc_ci95_lo", "auroc_ci95_hi"]].to_numpy(float)
    mx = max(mx, float(np.max(np.abs(np.array([PT[i], lo, hi]) - ref))))
    n_rf += 1
gate("G-RF", mx <= 1e-12, f"{n_rf} RF columns: AUROC and 95 % CI vs results/tables/p7/auroc.csv and p6/auroc.csv, max |diff| {mx:.3g}")
pd.DataFrame(GATES).to_csv(f"{OUT}/gate.csv", index=False)

# ------------------------------------------------------------------ AUROC / AUPRC / Brier per arm
RF_ARMS = ["RF:R1:A", "RF:R1:PF", "RF:R1:F100", "RF:R2:F100", "RF:R1:D100", "RF:R2:D100", "RF:R1:F050", "RF:R2:F050",
           "RF:R1:G05", "RF:R2:G05"]
rows = []
for a in CNN_ARMS + RF_ARMS:
    r = dict(model="RF stft" if a.startswith("RF:") else "CNN", arm=a)
    for b, m in enumerate(["auroc", "auprc", "brier"]):
        v, bv = arm_val(a, b)
        lo, hi = ci(bv, 0.95)
        r.update({m: v, f"{m}_ci95_lo": lo, f"{m}_ci95_hi": hi})
    rows.append(r)
AU = pd.DataFrame(rows)
AU.to_csv(f"{OUT}/auroc.csv", index=False)


def contrast(name, a, b, kind, group, model, floor_ok, labelled=True):
    v1, b1 = arm_val(a)
    v2, b2 = arm_val(b)
    d, bd = v1 - v2, b1 - b2
    lo95, hi95 = ci(bd, 0.95)
    lo90, hi90 = ci(bd, 0.90)
    lab = E.labelled(kind, lo95, hi95, lo90, hi90, floor_ok) if labelled else dict(superiority="", equivalence="", overall="")
    return dict(group=group, model=model, contrast=name, first=a, second=b, delta=d, ci95_lo=lo95, ci95_hi=hi95, ci90_lo=lo90,
                ci90_hi=hi90, **lab), bd


ref_v, ref_b = arm_val("REF")
rf_v, rf_b = arm_val("RF:R1:A")
FLOOR = dict(CNN=(ref_v, *ci(ref_b, 0.95)), RF=(rf_v, *ci(rf_b, 0.95)))
FOK = {m: E.floor_met(FLOOR[m][1]) for m in FLOOR}
SPEC = {"CNN": dict(A="REF", PF="PF", R1F="R1_SW_full", R2F="R2_SW_full", R1H="R1_F050", R2H="R2_F050", R1D="R1_SW_sd",
                    R2D="R2_SW_sd", R1G="R1_G005", R2G="R2_G005"),
        "RF": dict(A="RF:R1:A", PF="RF:R1:PF", R1F="RF:R1:F100", R2F="RF:R2:F100", R1H="RF:R1:F050", R2H="RF:R2:F050",
                   R1D="RF:R1:D100", R2D="RF:R2:D100", R1G="RF:R1:G05", R2G="RF:R2:G05")}
CT, BD = [], {}
for m, s in SPEC.items():
    for name, a, b, kind, grp in [
            ("primary: deployed SW_full loss", s["A"], s["R2F"], "loss", "primary"),
            ("1 upside: correct - phase-free", s["A"], s["PF"], "loss", "key secondary"),
            ("2 below phase-free: PF - deployed SW_full", s["PF"], s["R2F"], "loss", "key secondary"),
            ("3 retrained SW_full loss", s["A"], s["R1F"], "loss", "key secondary"),
            ("4 D050 = deployed - retrained loss at p = 0.5", s["R1H"], s["R2H"], "diff", "key secondary"),
            ("retrained SW_sd loss", s["A"], s["R1D"], "loss", "secondary"),
            ("deployed SW_sd loss", s["A"], s["R2D"], "loss", "secondary"),
            ("retrained G005 loss", s["A"], s["R1G"], "loss", "secondary"),
            ("deployed G005 loss", s["A"], s["R2G"], "loss", "secondary"),
            ("D_G005 = deployed - retrained loss at G005", s["R1G"], s["R2G"], "diff", "secondary")]:
        row, bd = contrast(name, a, b, kind, grp, m, FOK[m], labelled=grp != "secondary")
        CT.append(row)
        BD[(m, name)] = bd
for name in [c["contrast"] for c in CT if c["model"] == "CNN"]:
    d = BD[("CNN", name)] - BD[("RF", name)]
    pt = [c["delta"] for c in CT if c["contrast"] == name and c["model"] == "CNN"][0] - \
         [c["delta"] for c in CT if c["contrast"] == name and c["model"] == "RF"][0]
    lo95, hi95 = ci(d, 0.95)
    lo90, hi90 = ci(d, 0.90)
    CT.append(dict(group="CNN - RF (descriptive)", model="CNN - RF", contrast=name, first="CNN", second="RF", delta=pt,
                   ci95_lo=lo95, ci95_hi=hi95, ci90_lo=lo90, ci90_hi=hi90, superiority="", equivalence="", overall=""))
for p in ["probe_uniform"] + [f"probe_perm_{q}" for q in ["SDY", "YSD", "YDS", "DSY", "DYS"]]:
    row, _ = contrast(f"deletion probe loss: REF - {p}", "REF", p, "loss", "probe", "CNN", FOK["CNN"], labelled=False)
    CT.append(row)
CTD = pd.DataFrame(CT)
CTD.to_csv(f"{OUT}/contrasts.csv", index=False)


def get(m, name):
    return CTD[(CTD.model == m) & (CTD.contrast == name)].iloc[0]


VR = []
for m in ["CNN", "RF"]:
    dep, ret = get(m, "primary: deployed SW_full loss"), get(m, "3 retrained SW_full loss")
    d50, bpf = get(m, "4 D050 = deployed - retrained loss at p = 0.5"), get(m, "2 below phase-free: PF - deployed SW_full")
    v = E.replication_verdict(FOK[m], dep.ci95_lo, ret.ci90_lo, ret.ci90_hi, d50.ci95_lo)
    VR.append(dict(model=m, floor_auroc=FLOOR[m][0], floor_ci95_lo=FLOOR[m][1], floor_ci95_hi=FLOOR[m][2], a_floor=v["a"],
                   b_deployed_lo95=dep.ci95_lo, b=v["b"], c_retrained_ci90_lo=ret.ci90_lo, c_retrained_ci90_hi=ret.ci90_hi, c=v["c"],
                   d_D050_lo95=d50.ci95_lo, d=v["d"], verdict=v["verdict"], pf_minus_deployed=bpf.delta, pf_minus_deployed_lo95=bpf.ci95_lo,
                   below_pf_claim=E.below_pf_claim(bpf.ci95_lo)))
VRD = pd.DataFrame(VR)
VRD.to_csv(f"{OUT}/verdicts.csv", index=False)

# ------------------------------------------------------------------ per seed, thresholds, probe, epochs
ps = []
for a in CNN_ARMS:
    for j in SEEDS:
        ps.append(dict(model="CNN", arm=a, seed=j, auroc=PT[IDX[f"CNN:{a}:j{j}"]]))
for a in ["RF:R1:F050", "RF:R2:F050", "RF:R1:G05", "RF:R2:G05"]:
    for s in KSEEDS:
        ps.append(dict(model="RF stft", arm=a, seed=s, auroc=PT[IDX[f"{a}k{s}"]]))
PS = pd.DataFrame(ps)
PS = PS.merge(PS.groupby("arm").auroc.agg(seed_mean="mean", seed_sd="std").reset_index(), on="arm")
PS.to_csv(f"{OUT}/per_seed.csv", index=False)
tm = []
for (a, j, r), g in P.groupby(["arm", "seed", "repeat"]):
    y, s = g.y.values, g.score.values
    for t in ["thr_spec80", "thr_wacc"]:
        pr = s >= g[t].values
        tm.append(dict(arm=a, seed=j, repeat=r, threshold=t, sensitivity=float(pr[y == 1].mean()), specificity=float((~pr)[y == 0].mean())))
TM = pd.DataFrame(tm).groupby(["arm", "threshold"]).agg(sens_mean=("sensitivity", "mean"), sens_sd=("sensitivity", "std"),
                                                         spec_mean=("specificity", "mean"), spec_sd=("specificity", "std"),
                                                         n=("sensitivity", "size")).reset_index()
TM["arm"] = pd.Categorical(TM.arm, CNN_ARMS, ordered=True)
TM = TM.sort_values(["arm", "threshold"]).reset_index(drop=True)
TM.to_csv(f"{OUT}/threshold_metrics.csv", index=False)
PR = AU[AU.arm.str.startswith("probe") | (AU.arm == "REF")][["arm", "auroc", "auroc_ci95_lo", "auroc_ci95_hi"]]
PR.to_csv(f"{OUT}/probe.csv", index=False)
FI = pd.read_csv(f"{OUT}/fits.csv")
EP = FI.groupby("arm").agg(fits=("best_epoch", "size"), best_epoch_median=("best_epoch", "median"),
                           best_epoch_q1=("best_epoch", lambda x: float(np.percentile(x, 25))),
                           best_epoch_q3=("best_epoch", lambda x: float(np.percentile(x, 75))),
                           epochs_run_median=("epochs_run", "median"),
                           at_cap=("epochs_run", lambda x: int((x == CFG["training"]["max_epochs"]).sum())),
                           fit_seconds_total=("seconds", "sum")).reset_index()
EP.to_csv(f"{OUT}/epochs.csv", index=False)

# ------------------------------------------------------------------ figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
show = [("correct", "REF", "RF:R1:A"), ("phase-free", "PF", "RF:R1:PF"), ("R1 SW_full", "R1_SW_full", "RF:R1:F100"),
        ("R2 SW_full", "R2_SW_full", "RF:R2:F100"), ("R1 F p=0.5", "R1_F050", "RF:R1:F050"), ("R2 F p=0.5", "R2_F050", "RF:R2:F050"),
        ("R1 SW_sd", "R1_SW_sd", "RF:R1:D100"), ("R2 SW_sd", "R2_SW_sd", "RF:R2:D100"), ("R1 G0.05", "R1_G005", "RF:R1:G05"),
        ("R2 G0.05", "R2_G005", "RF:R2:G05")]
for axi, (title, k_) in zip(ax, [("phase-pooled CNN", 1), ("RF stft (Phase 6/7A)", 2)]):
    for i, row in enumerate(show):
        r_ = AU[AU.arm == row[k_]].iloc[0]
        axi.errorbar(r_.auroc, i, xerr=[[r_.auroc - r_.auroc_ci95_lo], [r_.auroc_ci95_hi - r_.auroc]], fmt="o", color="#2a6f97", ms=5, lw=1.5)
    axi.axvline(0.5, color="#999", lw=0.8, ls=":")
    axi.axvline(E.FLOOR, color="#c44", lw=0.8, ls="--")
    axi.set_title(title)
    axi.set_xlabel("AUROC (seed mean, 95 % CI)")
    axi.set_yticks(range(len(show)), [s[0] for s in show])
    axi.invert_yaxis()
    axi.grid(axis="x", color="#eee")
fig.tight_layout()
os.makedirs("results/figures", exist_ok=True)
fig.savefig("results/figures/p7c_main.png", dpi=150, metadata={"Software": None})

# ------------------------------------------------------------------ JSON and printout
out = dict(gates=GATES, floor={m: dict(auroc=FLOOR[m][0], ci95=[FLOOR[m][1], FLOOR[m][2]], met=FOK[m]) for m in FLOOR},
           verdicts=VRD.to_dict(orient="records"), contrasts=CTD.to_dict(orient="records"),
           auroc=AU.to_dict(orient="records"), n_boot=NB, boot_seed=BSEED)
json.dump(out, open("results/logs/p7c_analysis.json", "w"), indent=1, sort_keys=True, default=lambda o: o.item() if hasattr(o, "item") else str(o))
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(pd.DataFrame(GATES).to_string(index=False))
print(AU[["model", "arm", "auroc", "auroc_ci95_lo", "auroc_ci95_hi", "auprc", "brier"]].to_string(index=False))
print(CTD[["group", "model", "contrast", "delta", "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi", "overall"]].to_string(index=False))
print(VRD.T.to_string())
print(EP.to_string(index=False))
sys.exit(0)
