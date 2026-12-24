"""Paired differences that exist in no committed table (paper_numbers_missing items 1-6), computed AFTER the Phase-7E
results from committed predictions with the registered bootstrap. Descriptive (RF / CNN) or exploratory (linear model,
contrast); no verdict.

Method = scripts/p7e_analyze.py: one row per patient (874, sorted by patient_id), score = mean over the 5 repeats per
model / regime / arm / seed; arm AUROC = mean of seed-level AUROCs; loss = AUROC(correct) - AUROC(arm); one joint subject
bootstrap (ec418.evaluation.metrics.subject_bootstrap, 2,000 resamples, seed 2, from configs/protocol_phase7e.json);
percentile CIs. The resamples depend only on the subject rows, so they equal those of p7e_analyze.py.
Check 1 (reproduction): every committed E5 CNN loss, E6 baseline row and CNN / E6 deployed-arm AUROC is recomputed and
must match the committed table within 1e-9, else RuntimeError.
Check 2 (audit): every quantity that docs/P7E_AUDIT.md reports is compared with it (point and CI bounds); any difference
> 0.002 -> RuntimeError (results are still written, for inspection, to results/paper/paper_extra_vs_audit.csv).
Outputs: results/paper/paper_extra.csv, results/paper/paper_extra_vs_audit.csv.
usage: .venv/bin/python scripts/paper_extra.py
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import p7e_common as C  # verifies the A1 lock and the folds file on import (read-only)

from ec418.evaluation.metrics import subject_bootstrap
from ec418.evaluation.p7_estimands import percentile_ci

OUT = "results/paper"
NB, BSEED = C.CFG["bootstrap"]["n_boot"], C.CFG["bootstrap"]["seed"]
if (NB, BSEED) != (2000, 2):
    raise RuntimeError(f"registered bootstrap is not 2,000 / seed 2: {NB}, {BSEED}")
KS, JS = C.KSEEDS, C.CNN_SEEDS
TOL_AUDIT, TOL_REPRO = 0.002, 1e-9
LEV = [("02", 0.02), ("05", 0.05), ("10", 0.1), ("20", 0.2), ("30", 0.3), ("40", 0.4), ("50", 0.5)]

FT = pd.read_csv(C.CFG["data"]["folds"])
TE = FT[FT.role == "test"][["repeat", "patient_id", "subject_id", "y"]].sort_values(["repeat", "patient_id"]).reset_index(drop=True)
PAT = FT[["patient_id", "subject_id", "y"]].drop_duplicates().sort_values("patient_id").reset_index(drop=True)
COLS = {}


def add(name, d):
    d = d.sort_values(["repeat", "patient_id"]).reset_index(drop=True)
    if not (len(d) == len(PAT) * 5 and d[["repeat", "patient_id", "subject_id", "y"]].astype(int).equals(TE.astype(int))):
        raise RuntimeError(f"G-KEYS: {name} does not match the folds file")
    COLS[name] = d.groupby("patient_id").score.mean()


p6r1, p6r2 = pd.read_csv("results/predictions/p6_r1_predictions.csv"), pd.read_csv("results/predictions/p6_r2_predictions.csv")
p7r1 = pd.read_csv("results/predictions/p7_r1_predictions.csv")
c7 = pd.read_csv("results/predictions/p7c_predictions.csv.gz")
e5 = pd.read_csv("results/predictions/p7e_e5_predictions.csv.gz")
e6 = pd.read_csv("results/predictions/p7e_e6_predictions.csv.gz")
add("RF|R1|A", p6r1[(p6r1.set == "P6A_stft") & (p6r1.clf == "RF")])
add("RF|R1|PF", p7r1[(p7r1.set == "P7PF_stft") & (p7r1.clf == "RF")])
for k in KS:
    add(f"RF|R2|G10k{k}", p6r2[(p6r2.set == f"P6G10k{k}_stft") & (p6r2.clf == "RF")])
CNN7 = {"REF": "REF", "PF": "PF", "R1_SWsd": "R1_SW_sd", "R2_SWsd": "R2_SW_sd", "R1_SWfull": "R1_SW_full", "R2_SWfull": "R2_SW_full",
        "R1_F050": "R1_F050", "R2_F050": "R2_F050", "R2_G05": "R2_G005"}
for nm, arm in CNN7.items():
    for j in JS:
        add(f"CNN|{nm}|j{j}", c7[(c7.arm == arm) & (c7.seed == j)])
for v in ["G02", "G10", "G20", "G30", "G40", "G50", "ms28", "ms56"]:
    for j in JS:
        add(f"CNN|R2_{v}|j{j}", e5[(e5.variant == f"pp:E5{v}k{C.KJ[j]}") & (e5.seed == j)])
for (model, arm, regime), g in e6.groupby(["model", "arm", "regime"]):
    add(f"E6{'c' if model == 'contrast' else 'l'}|{regime}|{arm}", g)
W = pd.concat([PAT] + [pd.Series(s.reindex(PAT.patient_id).values, name=n) for n, s in COLS.items()], axis=1)
if W.isna().any().any():
    raise RuntimeError("missing score in the wide table")
NAMES = list(COLS)
IDX = {n: i for i, n in enumerate(NAMES)}


def metrics(df):
    y = df.y.values
    R = rankdata(df[NAMES].values, axis=0)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return (R[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


PT = metrics(W)
print(f"bootstrap: {NB} resamples x {len(PT)} AUROCs, seed {BSEED}", flush=True)
_, _, BOOT = subject_bootstrap(W, metrics, n_boot=NB, seed=BSEED)
if BOOT.shape != (NB, len(PT)) or not np.isfinite(BOOT).all():
    raise RuntimeError("bootstrap incomplete or non-finite")


def comb(terms):
    """terms: (weight, column list[, transform]); a column list enters as its seed mean; transform 'flip' = 1 - AUROC."""
    p, b = 0.0, np.zeros(NB)
    for t in terms:
        w, cl = t[0], t[1]
        ii = [IDX[c] for c in cl]
        pp, bb = PT[ii].mean(), BOOT[:, ii].mean(axis=1)
        if len(t) > 2 and t[2] == "flip":
            pp, bb = 1 - pp, 1 - bb
        p += w * pp
        b = b + w * bb
    lo95, hi95 = percentile_ci(b, 0.95)
    lo90, hi90 = percentile_ci(b, 0.90)
    return dict(estimate=p, lo95=lo95, hi95=hi95, lo90=lo90, hi90=hi90)


def cnn(arm):
    return [f"CNN|{arm}|j{j}" for j in JS]


def e6arm(model, regime, arm):
    pre = "E6c|R1=R2" if model == "contrast" else f"E6l|{regime}"
    if arm in ("A", "SWsd", "SWfull"):
        return [f"{pre}|{arm}"]
    return [f"{pre}|{arm}k{k}" for k in KS]


A_RF, PF_RF, A_CNN, PF_CNN = ["RF|R1|A"], ["RF|R1|PF"], cnn("REF"), cnn("PF")
A_LIN, A_CON = e6arm("linear", "R1", "A"), e6arm("contrast", None, "A")

# ------------------------------------------------------------------ check 1: reproduce committed values
rep = []


def repro(what, got, want):
    rep.append(dict(check=what, recomputed=got, committed=want, abs_diff=abs(got - want)))


T = "results/tables/p7e/"
e5c = pd.read_csv(T + "e5_curves.csv")
for c, f in LEV + [("ms28", None), ("ms56", None)]:
    arm = f"G{c}" if f is not None else c
    cl = cnn("R2_G05") if arm == "G05" else cnn(f"R2_{arm}")
    r = comb([(1, A_CNN), (-1, cl)])
    row = e5c[(e5c.arm == arm) & (e5c.model == "CNN")].iloc[0]
    for k, kk in [("estimate", "loss"), ("lo95", "loss_lo95"), ("hi95", "loss_hi95")]:
        repro(f"e5_curves CNN {arm} {kk}", r[k], row[kk])
b6 = pd.read_csv(T + "e6_baselines.csv").fillna("")
OTH = {"RF A": A_RF, "CNN REF": A_CNN, "RF PF": PF_RF, "CNN PF": PF_CNN}
for row in b6.itertuples():
    base = A_LIN if row.model == "linear" else A_CON
    if row.kind == "auroc":
        r = comb([(1, base)])
    elif row.kind == "difference":
        r = comb([(1, base), (-1, OTH[row.other])])
    else:
        r = comb([(1, e6arm("linear", "R1", {"SWsd": "SWsd", "SWfull": "SWfull", "F p=0.5": "F050"}[row.other]))])
    for k in ["estimate", "lo95", "hi95", "lo90", "hi90"]:
        repro(f"e6_baselines {row.kind} {row.model} {row.other} {k}", r[k], getattr(row, k))
dep = pd.read_csv(T + "deployed_arms.csv")
DEPMAP = [("CNN", "R2 SWsd", cnn("R2_SWsd")), ("CNN", "R2 SWfull", cnn("R2_SWfull")), ("CNN", "R2 F p=0.5", cnn("R2_F050")),
          ("CNN", "R2 G f=0.05 (7C)", cnn("R2_G05"))] + \
         [("CNN", f"R2 G f={f} (E5)", cnn(f"R2_G{c}")) for c, f in LEV if c != "05"] + \
         [("CNN", "R2 32 ms (E5)", cnn("R2_ms28")), ("CNN", "R2 56 ms (E5)", cnn("R2_ms56"))]
E6A = [("SWsd", "SWsd"), ("SWfull", "SWfull"), ("F p=0.5", "F050")] + [(f"G f={f}", f"G{c}") for c, f in LEV] + \
      [("32 ms", "ms28"), ("56 ms", "ms56")]
for lab, a in E6A:
    DEPMAP += [("E6 linear (exploratory)", f"R2 {lab}", e6arm("linear", "R2", a)), ("E6 contrast (exploratory)", f"{lab} (unfitted)", e6arm("contrast", None, a))]
for model, arm, cl in DEPMAP:
    r = comb([(1, cl)])
    row = dep[(dep.model == model) & (dep.arm == arm)].iloc[0]
    for k, kk in [("estimate", "auroc"), ("lo95", "auroc_lo95"), ("hi95", "auroc_hi95")]:
        repro(f"deployed_arms {model} {arm} {kk}", r[k], row[kk])
REP = pd.DataFrame(rep)
worst = REP.abs_diff.max()
print(f"check 1: {len(REP)} committed values reproduced, max |diff| {worst:.2e}", flush=True)
if not worst <= TOL_REPRO:
    print(REP.sort_values("abs_diff").tail(5).to_string())
    raise RuntimeError(f"check 1 failed: committed values not reproduced (max |diff| {worst:.3g})")

# ------------------------------------------------------------------ the new quantities
NEW = []


def new(id_, item, status, definition, terms):
    NEW.append(dict(id=id_, item=item, status=status, definition=definition, **comb(terms)))


DESC, EXPL = "computed after results, descriptive", "computed after results, exploratory"
new("x_cnn_minus_rf_correct", 1, DESC, "AUROC(CNN REF) - AUROC(RF A), correct phases, paired", [(1, A_CNN), (-1, A_RF)])
new("x_linear_minus_contrast_correct", 2, EXPL, "AUROC(linear) - AUROC(contrast), correct phases, paired", [(1, A_LIN), (-1, A_CON)])
for reg in ["R1", "R2"]:
    new(f"x_cnn_loss_{reg}_F050", 3, DESC, f"CNN {'retrained' if reg == 'R1' else 'deployed'} loss at F p=0.5: AUROC(REF) - AUROC({reg}_F050)",
        [(1, A_CNN), (-1, cnn(f"{reg}_F050"))])
for a, lab in [("SWsd", "SW_sd"), ("SWfull", "SW_full"), ("F050", "F p=0.5")]:
    for reg in ["R1", "R2"]:
        new(f"x_linear_loss_{reg}_{a}", 4, EXPL, f"linear {'retrained' if reg == 'R1' else 'deployed'} loss, {lab}: AUROC(linear A) - AUROC(linear {reg} {lab})",
            [(1, A_LIN), (-1, e6arm("linear", reg, a))])
    new(f"x_contrast_loss_{a}", 4, EXPL, f"contrast loss, {lab} (unfitted, retrained = deployed): AUROC(contrast A) - AUROC(contrast {lab})",
        [(1, A_CON), (-1, e6arm("contrast", None, a))])
for arm, lab in [("R2_G30", "f = 0.3"), ("R2_G40", "f = 0.4"), ("R2_G50", "f = 0.5"), ("R2_SWsd", "SW_sd"), ("R2_SWfull", "SW_full")]:
    new(f"x_cnn_ref_minus_flipped_{arm}", 5, DESC, f"CNN deployed {lab}: AUROC(REF) - (1 - AUROC(arm)) (score turned round)", [(1, A_CNN), (-1, cnn(arm), "flip")])
    new(f"x_cnn_flipped_minus_pf_{arm}", 5, DESC, f"CNN deployed {lab}: (1 - AUROC(arm)) - AUROC(CNN PF)", [(1, cnn(arm), "flip"), (-1, PF_CNN)])
SHIFT = [(f"G{c}", f"f = {f}", cnn("R2_G05") if c == "05" else cnn(f"R2_G{c}")) for c, f in LEV] + \
        [("ms28", "32 ms", cnn("R2_ms28")), ("ms56", "56 ms", cnn("R2_ms56")),
         ("SWsd", "SW_sd", cnn("R2_SWsd")), ("SWfull", "SW_full", cnn("R2_SWfull")), ("F050", "F p=0.5", cnn("R2_F050"))]
for a, lab, ccl in SHIFT:
    if not a.startswith("SW") and a != "F050":
        new(f"x_linear_loss_R2_{a}", 6, EXPL, f"linear deployed loss, {lab}", [(1, A_LIN), (-1, e6arm("linear", "R2", a))])
        new(f"x_contrast_loss_{a}", 6, EXPL, f"contrast loss, {lab} (unfitted)", [(1, A_CON), (-1, e6arm("contrast", None, a))])
    new(f"x_cnn_minus_linear_loss_{a}", 6, EXPL, f"CNN deployed loss - linear deployed loss, {lab}",
        [(1, A_CNN), (-1, ccl), (-1, A_LIN), (1, e6arm("linear", "R2", a))])
new("x_rf_minus_linear_loss_G10", 6, EXPL, "RF deployed loss - linear deployed loss, f = 0.1 (audit M1)",
    [(1, A_RF), (-1, [f"RF|R2|G10k{k}" for k in KS]), (-1, A_LIN), (1, e6arm("linear", "R2", "G10"))])
NEW = pd.DataFrame(NEW)

# ------------------------------------------------------------------ check 2: compare with docs/P7E_AUDIT.md
TXT = open("docs/P7E_AUDIT.md").read().replace("\u2212", "-")
NUM = r"(-?\d+\.\d+)"
CI = NUM + r" \[" + NUM + ", " + NUM + r"\]"


def table_rows(header_start):
    i = TXT.index(header_start)
    rows = []
    for line in TXT[i:].splitlines()[2:]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows


def ci3(cell):
    m = re.fullmatch(CI, cell)
    if not m:
        raise RuntimeError(f"cannot parse audit cell {cell!r}")
    return [float(x) for x in m.groups()]


AUD = {}
ARMKEY = {"SW_sd": "SWsd", "SW_full": "SWfull", "32 ms": "ms28", "56 ms": "ms56"}
for lab, c in [(f"f = {f}", f"G{c}") for c, f in LEV]:
    ARMKEY[lab] = c
for r in table_rows("| deployed arm | linear AUROC"):
    a = ARMKEY[r[0]]
    AUD[f"x_linear_loss_R2_{a}"] = (ci3(r[2]), "section 5 table")
    AUD[f"x_contrast_loss_{a}"] = (ci3(r[4]), "section 5 table")
    AUD[f"x_cnn_minus_linear_loss_{a}"] = (ci3(r[5]), "section 5 table")
for r in table_rows("| deployed arm | 1 - AUROC"):
    a = {"f = 0.3": "R2_G30", "f = 0.4": "R2_G40", "f = 0.5": "R2_G50", "SW_sd": "R2_SWsd", "SW_full": "R2_SWfull"}[r[0]]
    AUD[f"x_cnn_ref_minus_flipped_{a}"] = (ci3(r[2]), "finding M2 table")
    AUD[f"x_cnn_flipped_minus_pf_{a}"] = (ci3(r[3]), "finding M2 table")
for r in table_rows("| paired difference, correct phases"):
    key = {"CNN - RF": "x_cnn_minus_rf_correct", "linear - contrast": "x_linear_minus_contrast_correct"}.get(r[0])
    if key:
        lo90, hi90 = [float(x) for x in re.fullmatch(r"\[" + NUM + ", " + NUM + r"\]", r[2]).groups()]
        AUD[key] = (ci3(r[1]) + [lo90, hi90], "section 5 paired table")
m = re.search(r"RF loses\s+" + CI + r" more than the linear model", TXT)
AUD["x_rf_minus_linear_loss_G10"] = ([float(x) for x in m.groups()], "finding M1")
cmp_rows = []
for id_, (vals, where) in AUD.items():
    r = NEW[NEW.id == id_]
    if len(r) != 1:
        raise RuntimeError(f"audit quantity {id_} not computed")
    r = r.iloc[0]
    for k, v in zip(["estimate", "lo95", "hi95", "lo90", "hi90"], vals):
        cmp_rows.append(dict(id=id_, field=k, computed=r[k], audit=v, abs_diff=abs(r[k] - v), audit_location=f"docs/P7E_AUDIT.md {where}"))
CMP = pd.DataFrame(cmp_rows)
# quantities without an audit value: compare point estimates with committed AUROCs where possible
au7c = pd.read_csv("results/tables/p7c/auroc.csv")
c7c = pd.read_csv("results/tables/p7c/contrasts.csv")
ref = float(au7c[(au7c.model == "CNN") & (au7c.arm == "REF")].auroc.iloc[0])
extra = []
for reg in ["R1", "R2"]:
    v = ref - float(au7c[(au7c.model == "CNN") & (au7c.arm == f"{reg}_F050")].auroc.iloc[0])
    extra.append(dict(id=f"x_cnn_loss_{reg}_F050", field="estimate", computed=float(NEW[NEW.id == f"x_cnn_loss_{reg}_F050"].estimate.iloc[0]),
                      audit=v, abs_diff=None, audit_location="no audit value; results/tables/p7c/auroc.csv REF - arm (committed)"))
d050 = c7c[(c7c.model == "CNN") & c7c.contrast.str.startswith("4 D050")].iloc[0]
xd = comb([(1, cnn("R1_F050")), (-1, cnn("R2_F050"))])
for k, kk in [("estimate", "delta"), ("lo95", "ci95_lo"), ("hi95", "ci95_hi")]:
    extra.append(dict(id="x_cnn_D050 (check only)", field=k, computed=xd[k], audit=float(d050[kk]), abs_diff=None,
                      audit_location="no audit value; results/tables/p7c/contrasts.csv CNN D050 (committed)"))
b6i = pd.read_csv(T + "e6_baselines.csv").fillna("")
lin_a = float(b6i[(b6i.kind == "auroc") & (b6i.model == "linear")].estimate.iloc[0])
for a, lab in [("SWsd", "SWsd"), ("SWfull", "SWfull"), ("F050", "F p=0.5")]:
    v = lin_a - float(b6i[(b6i.kind == "auroc_R1") & (b6i.other == lab)].estimate.iloc[0])
    extra.append(dict(id=f"x_linear_loss_R1_{a}", field="estimate", computed=float(NEW[NEW.id == f"x_linear_loss_R1_{a}"].estimate.iloc[0]),
                      audit=v, abs_diff=None, audit_location="no audit value; results/tables/p7e/e6_baselines.csv auroc - auroc_R1 (committed)"))
EX = pd.DataFrame(extra)
EX["abs_diff"] = (EX.computed - EX.audit).abs()
CMP = pd.concat([CMP, EX], ignore_index=True).rename(columns={"audit": "reference"})
os.makedirs(OUT, exist_ok=True)
CMP.to_csv(f"{OUT}/paper_extra_vs_audit.csv", index=False, lineterminator="\n", float_format="%.17g")
NEW[["id", "item", "status", "definition", "estimate", "lo95", "hi95", "lo90", "hi90"]].to_csv(
    f"{OUT}/paper_extra.csv", index=False, lineterminator="\n", float_format="%.17g")
worst = CMP.abs_diff.max()
print(f"check 2: {len(CMP)} comparisons ({CMP.id.nunique()} quantities), max |diff| {worst:.4f}", flush=True)
if not worst <= TOL_AUDIT:
    print(CMP[CMP.abs_diff > TOL_AUDIT].to_string())
    raise RuntimeError(f"check 2 failed: difference > {TOL_AUDIT} from the audit / committed reference")
print(f"{len(NEW)} quantities -> {OUT}/paper_extra.csv; comparison -> {OUT}/paper_extra_vs_audit.csv")
