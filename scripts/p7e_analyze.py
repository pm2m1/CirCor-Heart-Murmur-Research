"""Phase 7E analysis (docs/PROTOCOL_PHASE7E.md + P7E-A1). Verifies the A1 lock and the frozen inputs, then:

G-KEYS (every arm and seed: 874 patients x 5 repeats, keys / subject / y equal to the folds file), G-FLOOR (recorded).
Main table: one row per patient (874), one column per model / regime / arm / seed = the score averaged over the 5
repeats. One joint subject bootstrap (ec418.evaluation.metrics.subject_bootstrap, 2,000 resamples, seed 2) of the
AUROC of every column (and of the E2 tertile and E1 evaluation-set subsets) is shared by every contrast (E1 leakage,
E2, E3, E5, E6, deployed-arm table). Arm AUROC = mean of its seed-level AUROCs; loss = AUROC(correct) - AUROC(arm).
E1 primary: recording table (mean over the 5 outer-test decodes), its own subject bootstrap (2,000, seed 2).
E4: committed Phase-6 / 7A predictions; Brier, calibration, ECE (point estimates, descriptive); sensitivity and
specificity per repeat and seed at the frozen thresholds, its own subject bootstrap (2,000, seed 2) for deployed - A.
Outputs: results/tables/p7e/{gates.csv, auroc.csv, contrasts.csv, e1_*.csv, e2_*.csv, e3_curve.csv, e4_*.csv,
e5_curves.csv, e6_*.csv, deployed_arms.csv, summary.json, report.md}; stdout -> results/logs/p7e_analysis.log.
usage: .venv/bin/python scripts/p7e_analyze.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import p7e_common as C
from p7e_common import E, check

from ec418.data.circor import load_patients
from ec418.evaluation.metrics import subject_bootstrap
from ec418.evaluation.p7_estimands import brier, calibration, percentile_ci

NB, BSEED = C.CFG["bootstrap"]["n_boot"], C.CFG["bootstrap"]["seed"]
OUT = C.OUT
KS = C.KSEEDS
JS = C.CNN_SEEDS
FT = pd.read_csv(C.CFG["data"]["folds"])
TE = FT[FT.role == "test"][["repeat", "patient_id", "subject_id", "y"]].sort_values(["repeat", "patient_id"]).reset_index(drop=True)
PAT = FT[["patient_id", "subject_id", "y"]].drop_duplicates().sort_values("patient_id").reset_index(drop=True)
N_PAT = len(PAT)
GATES = []


def gate(name, ok, detail):
    GATES.append(dict(gate=name, passed=bool(ok), detail=detail))
    print(f"{name}: {'PASS' if ok else 'FAIL'} - {detail}", flush=True)
    if not ok:
        pd.DataFrame(GATES).to_csv(f"{OUT}/gates.csv", index=False)
        raise RuntimeError(f"gate {name} failed: {detail}")


n_frozen = C.verify_frozen()
gate("G-LOCK", True, "configs/protocol_phase7e_lock_a1.sha256 and the original lock verified")
gate("G-FROZEN", True, f"{n_frozen} frozen inputs equal the manifests")
for f in ["gate_weka.csv", "gate_e5.csv", "gate_codepath_bytes.csv", "gate_codepath_retrain.csv"]:
    g = pd.read_csv(f"{OUT}/{f}")
    col = "passed" if "passed" in g else "identical"
    gate(f"run gates ({f})", bool(g[col].all()), f"{len(g)} rows, all passed")
bf = pd.read_csv(f"{OUT}/build_folds.csv")
gate("G1 (build)", bool(bf.gate_G1_pass.all()), f"max |diff| {bf.detector_max_abs_diff_vs_e4.max():.3g} over 25 folds")
gate("G-LABELS (build)", int(bf.n_checks.sum()) > 0, f"{int(bf.n_checks.sum())} explicit checks passed in scripts/p7e_build.py")

# ------------------------------------------------------------------ predictions -> repeat-averaged columns
p6r1, p6r2 = pd.read_csv("results/predictions/p6_r1_predictions.csv"), pd.read_csv("results/predictions/p6_r2_predictions.csv")
p7r1, p7r2 = pd.read_csv("results/predictions/p7_r1_predictions.csv"), pd.read_csv("results/predictions/p7_r2_predictions.csv")
e1r1, e1r2 = pd.read_csv("results/predictions/p7e_r1_predictions.csv.gz"), pd.read_csv("results/predictions/p7e_r2_predictions.csv.gz")
c7 = pd.read_csv("results/predictions/p7c_predictions.csv.gz")
e5 = pd.read_csv("results/predictions/p7e_e5_predictions.csv.gz")
e6 = pd.read_csv("results/predictions/p7e_e6_predictions.csv.gz")
COLS, PERREP = {}, {}
bad = []


def add(name, d, keep_rep=False):
    d = d.sort_values(["repeat", "patient_id"]).reset_index(drop=True)
    if not (len(d) == N_PAT * 5 and d[["repeat", "patient_id", "subject_id", "y"]].astype(int).equals(TE.astype(int))):
        bad.append(name)
        return
    COLS[name] = d.groupby("patient_id").score.mean()
    if keep_rep:
        PERREP[name] = d


def rf(name, df, s, keep_rep=False):
    add(name, df[(df.set == s) & (df.clf == "RF")], keep_rep)


rf("RF|R1|A", p6r1, "P6A_stft", True)
rf("RF|R1|PF", p7r1, "P7PF_stft", True)
for reg, df in [("R1", p6r1), ("R2", p6r2)]:
    for a, s in [("SWsd", "P6SWsd_stft"), ("SWfull", "P6SWfull_stft")]:
        rf(f"RF|{reg}|{a}", df, s, True)
    for k in KS:
        rf(f"RF|{reg}|SWhalfk{k}", df, f"P6SWhalfk{k}_stft", True)
        for c in ["02", "05", "10", "20", "40"]:
            rf(f"RF|{reg}|G{c}k{k}", df, f"P6G{c}k{k}_stft")
for reg, df in [("R1", p7r1), ("R2", p7r2)]:
    for p in ["010", "025", "050", "075", "090"]:
        for k in KS:
            rf(f"RF|{reg}|F{p}k{k}", df, f"P7F{p}k{k}_stft", True)
for k in KS:
    for c in ["30", "50"]:
        rf(f"RF|R1|G{c}k{k}", e1r1, f"P7EG{c}k{k}_stft")
        rf(f"RF|R2|G{c}k{k}", e1r2, f"P7EG{c}k{k}_stft")
    for d in C.MS:
        rf(f"RF|R1|ms{d}k{k}", e1r1, f"P7Ems{d}k{k}_stft")
        rf(f"RF|R2|ms{d}k{k}", e1r2, f"P7Ems{d}k{k}_stft")
for a, s in [("Q", "P7EQ_stft"), ("QnoHR", "P7EQnoHR_stft"), ("Ahq", "P7EAhq_stft")]:
    rf(f"RF|R1|{a}", e1r1, s)
CNN7 = {"REF": "REF", "PF": "PF", "R1_SWsd": "R1_SW_sd", "R2_SWsd": "R2_SW_sd", "R1_SWfull": "R1_SW_full", "R2_SWfull": "R2_SW_full",
        "R1_F050": "R1_F050", "R2_F050": "R2_F050", "R1_G05": "R1_G005", "R2_G05": "R2_G005"}
for nm, arm in CNN7.items():
    for j in JS:
        add(f"CNN|{nm}|j{j}", c7[(c7.arm == arm) & (c7.seed == j)])
for v in ["G02", "G10", "G20", "G30", "G40", "G50", "ms28", "ms56"]:
    for j in JS:
        add(f"CNN|R2_{v}|j{j}", e5[(e5.variant == f"pp:E5{v}k{C.KJ[j]}") & (e5.seed == j)])
for (model, arm, regime), g in e6.groupby(["model", "arm", "regime"]):
    add(f"E6{'c' if model == 'contrast' else 'l'}|{regime}|{arm}", g)
gate("G-KEYS", not bad, f"{len(COLS)} model x regime x arm x seed blocks: {N_PAT} patients x 5 repeats, keys / subject / y equal "
     f"the folds file ({len(bad)} bad: {bad[:5]})")
W = PAT.copy()
for n, s in COLS.items():
    W[n] = s.reindex(W.patient_id).values
check(not W.isna().any().any(), "missing score in the wide table")
NAMES = list(COLS)
IDX = {n: i for i, n in enumerate(NAMES)}

# subgroups: E2 heart-rate tertiles, E1 high-agreement evaluation set
HRP = pd.read_csv(f"{OUT}/design_hr_patients.csv")
tcol = [c for c in HRP.columns if "tert" in c][0]
W["tertile"] = W.patient_id.map(dict(zip(HRP.patient_id, HRP[tcol])))
check(W.tertile.notna().all() and set(W.tertile) == {"low", "mid", "high"}, "tertile assignment")
HQ = pd.read_csv(f"{OUT}/hq_recordings.csv")
RTB = pd.read_csv(f"{OUT}/e1_rows.csv.gz")[["rec_id", "patient_id"]].drop_duplicates()
hq_pat = set(RTB[RTB.rec_id.isin(HQ[HQ.high_agreement].rec_id)].patient_id)
W["hq_eval"] = W.patient_id.isin(hq_pat)
E2COLS = [n for n in NAMES if n.startswith("RF|") and (n.endswith("|A") or any(f"|{a}k" in n for a in ["G05", "G10", "ms28", "ms56"]))]
HQCOLS = ["RF|R1|A", "RF|R1|Ahq"]
SUBS = [("tert_low", E2COLS), ("tert_mid", E2COLS), ("tert_high", E2COLS), ("hq_eval", HQCOLS)]
OFF = {}
o = len(NAMES)
for sname, cl in SUBS:
    for c in cl:
        OFF[(sname, c)] = o
        o += 1


def auc_mat(S, y):
    R = rankdata(S, axis=0)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return (R[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def metrics(df):
    y = df.y.values
    out = [auc_mat(df[NAMES].values, y)]
    for sname, cl in SUBS:
        m = (df.tertile.values == sname[5:]) if sname.startswith("tert_") else df.hq_eval.values
        out.append(auc_mat(df.loc[m, cl].values, y[m]))
    return np.concatenate(out)


PT = metrics(W)
for n in NAMES[:3] + NAMES[-3:]:
    check(abs(PT[IDX[n]] - roc_auc_score(W.y, W[n])) < 1e-12, n, "vectorised AUROC differs from sklearn")
print(f"bootstrap: {NB} resamples x {len(PT)} AUROCs", flush=True)
_, _, BOOT = subject_bootstrap(W, metrics, n_boot=NB, seed=BSEED)
gate("G-BOOT", BOOT.shape == (NB, len(PT)) and np.isfinite(BOOT).all(), f"{BOOT.shape[0]} resamples, all finite")


def wvec(terms):
    """terms: list of (weight, column-name list, subgroup or None); a column list enters as its mean (seed mean)."""
    p, b = 0.0, np.zeros(NB)
    for w, cl, sub in terms:
        ii = [IDX[c] if sub is None else OFF[(sub, c)] for c in cl]
        p += w * PT[ii].mean()
        b = b + w * BOOT[:, ii].mean(axis=1)
    return p, b


def summ(name, terms, **extra):
    p, b = wvec(terms)
    lo95, hi95 = percentile_ci(b, 0.95)
    lo90, hi90 = percentile_ci(b, 0.90)
    return dict(quantity=name, estimate=p, lo95=lo95, hi95=hi95, lo90=lo90, hi90=hi90, **extra), b


def seeds(prefix, arm, ss=KS, sep="k"):
    return [f"{prefix}|{arm}{sep}{s}" for s in ss]


def cnn(arm):
    return [f"CNN|{arm}|j{j}" for j in JS]


A_RF, PF_RF, A_CNN, PF_CNN = ["RF|R1|A"], ["RF|R1|PF"], cnn("REF"), cnn("PF")
ROWS = []


def rec(name, terms, **extra):
    r, b = summ(name, terms, **extra)
    ROWS.append(r)
    return r, b


floor = summ("RF A AUROC", [(1, A_RF, None)])[0]
gate("G-FLOOR", E.FLOOR <= floor["lo95"], f"Arm A AUROC {floor['estimate']:.4f} [{floor['lo95']:.4f}, {floor['hi95']:.4f}] (recorded; >= {E.FLOOR})")
a6 = pd.read_csv("results/tables/p6/auroc.csv")
a6v = float(a6[(a6.clf == "RF") & (a6.rep == "stft") & (a6.column == "R1:A")].auroc.iloc[0])
gate("G-RF-REPRO", abs(a6v - floor["estimate"]) < 1e-12, f"Arm A AUROC equals results/tables/p6/auroc.csv ({a6v:.10f})")

# ------------------------------------------------------------------ AUROC of every column / arm
AU = pd.DataFrame([dict(column=n, auroc=PT[IDX[n]], lo95=np.percentile(BOOT[:, IDX[n]], 2.5), hi95=np.percentile(BOOT[:, IDX[n]], 97.5))
                   for n in NAMES])
AU.to_csv(f"{OUT}/auroc.csv", index=False)
S = {}

# ------------------------------------------------------------------ E1 leakage
q, _ = rec("E1 quality-only RF AUROC (P7EQ)", [(1, ["RF|R1|Q"], None)])
S["E1_quality"] = dict(q, carries_label=E.e1_quality_carries_label(q["lo95"]))
qn, _ = rec("E1 quality-only RF AUROC without q3, q4 (P7EQnoHR; added after lock, before any 7E outcome)", [(1, ["RF|R1|QnoHR"], None)])
S["E1_quality_noHR"] = qn
ev = W[W.hq_eval]
S["E1_hq_counts"] = dict(recordings_high_agreement=int(HQ.high_agreement.sum()), recordings_total=len(HQ),
                         patients=int(len(ev)), present=int(ev.y.sum()), absent=int((1 - ev.y).sum()),
                         present_all=int(W.y.sum()), absent_all=int((1 - W.y).sum()))
for n, cl in [("A", ["RF|R1|A"]), ("Ahq", ["RF|R1|Ahq"])]:
    rec(f"E1 eval-set AUROC {n}", [(1, cl, "hq_eval")])
hl, _ = rec("E1 high-agreement loss: AUROC(A) - AUROC(Ahq) on the evaluation set", [(1, ["RF|R1|A"], "hq_eval"), (-1, ["RF|R1|Ahq"], "hq_eval")])
S["E1_hq_loss"] = dict(hl, **E.e1_inflation(hl["lo95"], hl["hi95"]))

# ------------------------------------------------------------------ E2
E2 = []
for arm, nm in [("G05", "G005"), ("G10", "G010"), ("ms28", "ms28"), ("ms56", "ms56")]:
    for reg in ["R2", "R1"]:
        cl = seeds(f"RF|{reg}", arm)
        for t in ["low", "mid", "high"]:
            r_, _ = rec(f"E2 {reg} {nm} loss, {t} tertile", [(1, A_RF, f"tert_{t}"), (-1, cl, f"tert_{t}")])
            E2.append(dict(arm=nm, regime=reg, kind=f"loss_{t}", **{k: r_[k] for k in ["estimate", "lo95", "hi95", "lo90", "hi90"]}))
        r_, _ = rec(f"E2 {reg} {nm} slope (high - low)", [(1, A_RF, "tert_high"), (-1, cl, "tert_high"), (-1, A_RF, "tert_low"), (1, cl, "tert_low")])
        E2.append(dict(arm=nm, regime=reg, kind="slope", label=E.e2_slope_label(r_["lo90"], r_["hi90"]),
                       **{k: r_[k] for k in ["estimate", "lo95", "hi95", "lo90", "hi90"]}))
E2 = pd.DataFrame(E2)
E2.to_csv(f"{OUT}/e2_slopes.csv", index=False)
lab2 = {r.arm: r.label for r in E2[(E2.kind == "slope") & (E2.regime == "R2")].itertuples()}
S["E2_labels_R2"] = lab2
S["E2_verdict"] = E.e2_verdict(lab2)
S["E2_tertiles"] = pd.read_csv(f"{OUT}/design_hr_tertiles.csv").to_dict("records")

# ------------------------------------------------------------------ E3 (and the deployed curves used by E5)
LEV = [("02", 0.02), ("05", 0.05), ("10", 0.1), ("20", 0.2), ("30", 0.3), ("40", 0.4), ("50", 0.5)]
ov = pd.read_csv(f"{OUT}/design_overlap.csv")
sd24 = ov[ov.overlap_with == "sd24"].set_index("f").mean_per_row
E3 = []
B3 = {}
for c, f in LEV:
    for reg in ["R1", "R2"]:
        r_, b = rec(f"E3 {reg} loss G f={f}", [(1, A_RF, None), (-1, seeds(f"RF|{reg}", f"G{c}"), None)])
        B3[(reg, f)] = b
        E3.append(dict(f=f, regime=reg, overlap_sd24=float(sd24[f]), known_before=f not in (0.3, 0.5),
                       **{k: r_[k] for k in ["estimate", "lo95", "hi95", "lo90", "hi90"]}))
for reg in ["R1", "R2"]:
    r_, b = rec(f"E3 {reg} SW_sd loss", [(1, A_RF, None), (-1, [f"RF|{reg}|SWsd"], None)])
    B3[(reg, "sw")] = b
    E3.append(dict(f="SW_sd", regime=reg, overlap_sd24=1.0, known_before=True, **{k: r_[k] for k in ["estimate", "lo95", "hi95", "lo90", "hi90"]}))
E3 = pd.DataFrame(E3)
E3.to_csv(f"{OUT}/e3_curve.csv", index=False)
r_, _ = rec("E3 primary: R1 L(0.5) - L(0.2)", [(-1, seeds("RF|R1", "G50"), None), (1, seeds("RF|R1", "G20"), None)])
S["E3_primary"] = dict(r_, verdict=E.e3_supported(r_["hi90"]))
for reg in ["R1", "R2"]:
    pt = {f: E3[(E3.regime == reg) & (E3.f == f)].estimate.iloc[0] for f in [0.2, 0.5]}
    swp = E3[(E3.regime == reg) & (E3.f == "SW_sd")].estimate.iloc[0]
    d = np.abs(B3[(reg, 0.5)] - B3[(reg, "sw")]) - np.abs(B3[(reg, 0.2)] - B3[(reg, "sw")])
    est = abs(pt[0.5] - swp) - abs(pt[0.2] - swp)
    S[f"E3_closer_to_swap_{reg}"] = dict(estimate=est, lo95=percentile_ci(d, 0.95)[0], hi95=percentile_ci(d, 0.95)[1],
                                         lo90=percentile_ci(d, 0.90)[0], hi90=percentile_ci(d, 0.90)[1], closer_at_05=bool(est < 0))

# ------------------------------------------------------------------ E5
lab0T = []
pid = pd.read_csv(f"{OUT}/e1_rows.csv.gz", usecols=["rec_id", "patient_id"]).drop_duplicates().set_index("rec_id").patient_id
for r in range(5):
    for k in range(5):
        z = np.load(f"{C.LAB_ROOT}/r{r}_f{k}.npz")
        te_p = set(FT[(FT.repeat == r) & (FT.outer_fold == k) & (FT.role == "test")].patient_id)
        lab0T += [float(t) for rid, t in zip(z["rec_id"], z["T"]) if pid[str(rid)] in te_p]
lab0T = np.array(lab0T)
REAL = {f: float(np.median(np.maximum(1, np.round(f * lab0T))) * E.MS_PER_COLUMN) for _, f in LEV}
E5 = []
for c, f in LEV + [("ms28", "ms28"), ("ms56", "ms56")]:
    arm = f"G{c}" if not str(c).startswith("ms") else c
    rf_cl = seeds("RF|R2", arm)
    cnn_cl = cnn("R2_G05") if arm == "G05" else cnn(f"R2_{arm}")
    real = REAL[f] if not str(c).startswith("ms") else C.MS_REALISED[int(c[2:])]
    lrf, _ = rec(f"E5 RF deployed loss {arm}", [(1, A_RF, None), (-1, rf_cl, None)])
    lcn, _ = rec(f"E5 CNN deployed loss {arm}", [(1, A_CNN, None), (-1, cnn_cl, None)])
    dif, _ = rec(f"E5 RF - CNN deployed loss {arm}", [(1, A_RF, None), (-1, rf_cl, None), (-1, A_CNN, None), (1, cnn_cl, None)])
    mrf, _ = rec(f"E5 RF deployed AUROC - RF PF {arm}", [(1, rf_cl, None), (-1, PF_RF, None)])
    mcn, _ = rec(f"E5 CNN deployed AUROC - CNN PF {arm}", [(1, cnn_cl, None), (-1, PF_CNN, None)])
    for model, lo, mp in [("RF", lrf, mrf), ("CNN", lcn, mcn)]:
        E5.append(dict(arm=arm, f=f, realised_ms_median=real, model=model, loss=lo["estimate"], loss_lo95=lo["lo95"], loss_hi95=lo["hi95"],
                       loss_lo90=lo["lo90"], loss_hi90=lo["hi90"], minus_pf=mp["estimate"], minus_pf_lo95=mp["lo95"], minus_pf_hi95=mp["hi95"],
                       rf_minus_cnn=dif["estimate"], rf_minus_cnn_lo95=dif["lo95"], rf_minus_cnn_hi95=dif["hi95"],
                       rf_minus_cnn_lo90=dif["lo90"], rf_minus_cnn_hi90=dif["hi90"]))
E5 = pd.DataFrame(E5)
E5.to_csv(f"{OUT}/e5_curves.csv", index=False)
p = E5[(E5.arm == "G10") & (E5.model == "RF")].iloc[0]
S["E5_primary"] = dict(estimate=p.rf_minus_cnn, lo95=p.rf_minus_cnn_lo95, hi95=p.rf_minus_cnn_hi95, lo90=p.rf_minus_cnn_lo90,
                       hi90=p.rf_minus_cnn_hi90, **E.e5_label(p.rf_minus_cnn_lo95, p.rf_minus_cnn_hi95, p.rf_minus_cnn_lo90, p.rf_minus_cnn_hi90))
for model in ["RF", "CNN"]:
    g = E5[(E5.model == model) & E5.arm.str.startswith("G")].sort_values("f")
    S[f"E5_{model}_largest_equivalent_f"] = E.largest_equivalent_shift(list(g.f), list(g.loss_lo90), list(g.loss_hi90))
    S[f"E5_{model}_smallest_below_pf_f"] = E.smallest_below_pf_shift(list(g.f), list(g.minus_pf_hi95))
    gm = E5[(E5.model == model) & E5.arm.str.startswith("ms")]
    S[f"E5_{model}_ms_equivalent"] = {r.arm: bool(r.loss_lo90 > -E.MARGIN and r.loss_hi90 < E.MARGIN) for r in gm.itertuples()}
    S[f"E5_{model}_ms_below_pf"] = {r.arm: bool(r.minus_pf_hi95 < 0) for r in gm.itertuples()}

# ------------------------------------------------------------------ deployed arms: AUROC, max(AUROC, 1 - AUROC), AUROC - PF
DEP = []


def dep(model, arm, cl, pf):
    pt, b = wvec([(1, cl, None)])
    mx = np.maximum(b, 1 - b)
    row = dict(model=model, arm=arm, n_seed_columns=len(cl), auroc=pt, auroc_lo95=percentile_ci(b, 0.95)[0], auroc_hi95=percentile_ci(b, 0.95)[1],
               max_auroc=E.reversal_pair(pt)[1], max_lo95=percentile_ci(mx, 0.95)[0], max_hi95=percentile_ci(mx, 0.95)[1])
    if pf is not None:
        p2, b2 = wvec([(1, cl, None), (-1, pf, None)])
        row.update(minus_pf=p2, minus_pf_lo95=percentile_ci(b2, 0.95)[0], minus_pf_hi95=percentile_ci(b2, 0.95)[1])
    DEP.append(row)


for arm in ["SWsd", "SWfull"]:
    dep("RF", f"R2 {arm}", [f"RF|R2|{arm}"], PF_RF)
dep("RF", "R2 SWhalf (= F p=0.5, Phase 6)", seeds("RF|R2", "SWhalf"), PF_RF)
for pp in ["010", "025", "050", "075", "090"]:
    dep("RF", f"R2 F p={int(pp) / 100:g} (Phase 7A)", seeds("RF|R2", f"F{pp}"), PF_RF)
for c, f in LEV:
    dep("RF", f"R2 G f={f}", seeds("RF|R2", f"G{c}"), PF_RF)
for d in C.MS:
    dep("RF", f"R2 {C.MS_REALISED[d]:.0f} ms", seeds("RF|R2", f"ms{d}"), PF_RF)
for nm, lab in [("R2_SWsd", "R2 SWsd"), ("R2_SWfull", "R2 SWfull"), ("R2_F050", "R2 F p=0.5"), ("R2_G05", "R2 G f=0.05 (7C)")]:
    dep("CNN", lab, cnn(nm), PF_CNN)
for c, f in LEV:
    if c != "05":
        dep("CNN", f"R2 G f={f} (E5)", cnn(f"R2_G{c}"), PF_CNN)
for d in C.MS:
    dep("CNN", f"R2 {C.MS_REALISED[d]:.0f} ms (E5)", cnn(f"R2_ms{d}"), PF_CNN)
E6ARMS = [("SWsd", ["SWsd"]), ("SWfull", ["SWfull"]), ("F p=0.5", [f"F050k{k}" for k in KS])] + \
         [(f"G f={f}", [f"G{c}k{k}" for k in KS]) for c, f in LEV] + [(f"{C.MS_REALISED[d]:.0f} ms", [f"ms{d}k{k}" for k in KS]) for d in C.MS]
for lab, arms in E6ARMS:
    dep("E6 linear (exploratory)", f"R2 {lab}", [f"E6l|R2|{a}" for a in arms], None)
    dep("E6 contrast (exploratory)", f"{lab} (unfitted)", [f"E6c|R1=R2|{a}" for a in arms], None)
DEP = pd.DataFrame(DEP)
DEP.to_csv(f"{OUT}/deployed_arms.csv", index=False)

# ------------------------------------------------------------------ E6 (exploratory)
E6 = []
for nm, cl in [("contrast", ["E6c|R1=R2|A"]), ("linear", ["E6l|R1|A"])]:
    r_, _ = rec(f"E6 {nm} AUROC (correct phases)", [(1, cl, None)])
    E6.append(dict(kind="auroc", model=nm, other="", **{k: r_[k] for k in ["estimate", "lo95", "hi95", "lo90", "hi90"]}))
    for on, ocl in [("RF A", A_RF), ("CNN REF", A_CNN), ("RF PF", PF_RF), ("CNN PF", PF_CNN)]:
        r_, _ = rec(f"E6 {nm} - {on}", [(1, cl, None), (-1, ocl, None)])
        E6.append(dict(kind="difference", model=nm, other=on, **{k: r_[k] for k in ["estimate", "lo95", "hi95", "lo90", "hi90"]}))
for lab, arms in [("SWsd", ["SWsd"]), ("SWfull", ["SWfull"]), ("F p=0.5", [f"F050k{k}" for k in KS])]:
    r_, _ = rec(f"E6 linear R1 AUROC {lab}", [(1, [f"E6l|R1|{a}" for a in arms], None)])
    E6.append(dict(kind="auroc_R1", model="linear", other=lab, **{k: r_[k] for k in ["estimate", "lo95", "hi95", "lo90", "hi90"]}))
E6 = pd.DataFrame(E6)
E6.to_csv(f"{OUT}/e6_baselines.csv", index=False)
S["E6_C_selected"] = e6[e6.model == "linear"].groupby(["arm", "regime"]).C.agg(lambda s: s.value_counts().to_dict()).loc[("A", "R1")]
pd.DataFrame(ROWS).to_csv(f"{OUT}/contrasts.csv", index=False)

# ------------------------------------------------------------------ E1 primary (recording table, own bootstrap)
pts = load_patients(C.CFG["data"]["raw"])
E1 = pd.read_csv(f"{OUT}/e1_rows.csv.gz")
E1["dis"] = np.where(E1.n_joint > 0, E1.n_disagree / E1.n_joint.clip(lower=1), np.nan)
E1["sw13"] = np.where(E1.n_joint > 0, E1.n_swap13 / E1.n_joint.clip(lower=1), np.nan)
E1["sw24"] = np.where(E1.n_joint > 0, E1.n_swap24 / E1.n_joint.clip(lower=1), np.nan)
E1["unm"] = np.where(E1.n_ref_onsets > 0, E1.n_unmatched_onsets / E1.n_ref_onsets.clip(lower=1), np.nan)
R = E1.groupby(["rec_id", "patient_id", "murmur"], as_index=False)[["dis", "sw13", "sw24", "unm"]].mean()
R["subject_id"] = R.patient_id.map(dict(zip(PAT.patient_id, PAT.subject_id)))
for fld in ["systolic_grading", "systolic_timing", "diastolic_timing", "age", "campaign"]:
    R[fld] = R.patient_id.map({p: getattr(v, fld) for p, v in pts.items()})
R["tertile"] = R.patient_id.map(dict(zip(HRP.patient_id, HRP[tcol])))
R["P"] = R.murmur == "Present"
check(set(R.murmur) == {"Present", "Absent"} and len(R) == 3007, "E1 recording table")
RD = R[R.dis.notna()].reset_index(drop=True)
GROUPS = [("primary", RD.P.values)]
nodia = RD.diastolic_timing.isna()
for gname in ["I/VI", "II/VI", "III/VI"]:
    GROUPS.append((f"grade {gname} (no diastolic murmur)", (RD.systolic_grading == gname).values & nodia.values & RD.P.values))
GROUPS.append(("timing holosystolic", (RD.systolic_timing == "Holosystolic").values & RD.P.values))
GROUPS.append(("timing early/mid/late", RD.systolic_timing.isin(["Early-systolic", "Mid-systolic", "Late-systolic"]).values & RD.P.values))
DESC = [("age", a) for a in ["Neonate", "Infant", "Child", "Adolescent"]] + [("tertile", t) for t in ["low", "mid", "high"]] + \
       [("campaign", c) for c in ["CC2014", "CC2015"]]


def e1_metrics(df):
    out = []
    Pm, Am = df.P.values, ~df.P.values
    for col in ["dis", "unm", "sw13", "sw24"]:
        v = df[col].values
        ok = ~np.isnan(v)
        out += [np.mean(v[Pm & ok]), np.mean(v[Am & ok]), np.mean(v[Pm & ok]) - np.mean(v[Am & ok])]
    v = df.dis.values
    absent = np.mean(v[Am])
    for gname, _ in GROUPS[1:]:
        m = df[f"g_{gname}"].values
        out.append(np.mean(v[m]) - absent if m.any() else np.nan)
    for fld, val in DESC:
        m = (df[fld] == val).values
        out.append(np.mean(v[m & Pm]) - np.mean(v[m & Am]) if (m & Pm).any() and (m & Am).any() else np.nan)
    return np.array(out, float)


for gname, m in GROUPS[1:]:
    RD[f"g_{gname}"] = m
E1PT = e1_metrics(RD)
_, _, E1B = subject_bootstrap(RD, e1_metrics, n_boot=NB, seed=BSEED)
check(E1B.shape[0] == NB, "E1 bootstrap lost resamples")
labels = [f"{c} {s}" for c in ["column disagreement", "unmatched onsets", "S1-S2 swap rate", "sys-dia swap rate"] for s in ["Present", "Absent", "Present - Absent"]]
labels += [f"disagreement {g} - Absent" for g, _ in GROUPS[1:]] + [f"disagreement Present - Absent within {f}={v}" for f, v in DESC]
E1T = []
for i, lab in enumerate(labels):
    b = E1B[:, i]
    nnan = int(np.isnan(b).sum())
    bb = b[~np.isnan(b)]
    E1T.append(dict(quantity=lab, estimate=E1PT[i], lo95=np.percentile(bb, 2.5), hi95=np.percentile(bb, 97.5), lo90=np.percentile(bb, 5),
                    hi90=np.percentile(bb, 95), nan_resamples=nnan))
E1T = pd.DataFrame(E1T)
cnt = [dict(group="Present (all)", recordings=int(RD.P.sum()), patients=int(RD[RD.P].patient_id.nunique())),
       dict(group="Absent (all)", recordings=int((~RD.P).sum()), patients=int(RD[~RD.P].patient_id.nunique()))]
cnt += [dict(group=g, recordings=int(m.sum()), patients=int(RD[m].patient_id.nunique())) for g, m in GROUPS[1:]]
cnt += [dict(group=f"{f}={v} Present/Absent", recordings=f"{int(((RD[f] == v) & RD.P).sum())}/{int(((RD[f] == v) & ~RD.P).sum())}",
             patients=f"{RD[(RD[f] == v) & RD.P].patient_id.nunique()}/{RD[(RD[f] == v) & ~RD.P].patient_id.nunique()}") for f, v in DESC]
pd.DataFrame(cnt).to_csv(f"{OUT}/e1_counts.csv", index=False)
E1T.to_csv(f"{OUT}/e1_primary.csv", index=False)
pr = E1T[E1T.quantity == "column disagreement Present - Absent"].iloc[0]
check(pr.nan_resamples == 0, "E1 primary: NaN resample")
pr95 = percentile_ci(E1B[:, labels.index("column disagreement Present - Absent")], 0.95)
S["E1_primary"] = dict(estimate=pr.estimate, lo95=pr95[0], hi95=pr95[1], lo90=pr.lo90, hi90=pr.hi90, **E.e1_primary_label(*pr95),
                       recordings_excluded_no_joint=int(R.dis.isna().sum()))

# ------------------------------------------------------------------ E4 (committed predictions; descriptive)
E4ARMS = [("A", ["RF|R1|A"]), ("PF", ["RF|R1|PF"]), ("SWsd R1", ["RF|R1|SWsd"]), ("SWsd R2", ["RF|R2|SWsd"]),
          ("SWfull R1 (= F p=1)", ["RF|R1|SWfull"]), ("SWfull R2 (= F p=1)", ["RF|R2|SWfull"]),
          ("SWhalf R1", seeds("RF|R1", "SWhalf")), ("SWhalf R2", seeds("RF|R2", "SWhalf"))]
for pp in ["010", "025", "050", "075", "090"]:
    for reg in ["R1", "R2"]:
        E4ARMS.append((f"F p={int(pp) / 100:g} {reg}", seeds(f"RF|{reg}", f"F{pp}")))
cal = []
BIN = {}
for lab, cl in E4ARMS:
    v = dict(arm=lab)
    acc = {"brier": [], "slope": [], "intercept": [], "ece": []}
    for c in cl:
        s = COLS[c].reindex(PAT.patient_id).values
        cb = calibration(PAT.y.values, s)
        acc["brier"].append(brier(PAT.y.values, s))
        acc["slope"].append(cb["cal_slope"])
        acc["intercept"].append(cb["cal_intercept"])
        acc["ece"].append(E.ece(PAT.y.values, s))
        d = PERREP[c]
        for thr in ["thr_spec80", "thr_wacc"]:
            for rr in range(5):
                q_ = d[d.repeat == rr].set_index("patient_id").reindex(PAT.patient_id)
                BIN[(lab, c, thr, rr)] = (q_.score.values >= q_[thr].values).astype(float)
    v.update({k: float(np.mean(x)) for k, x in acc.items()})
    cal.append(v)
BK = list(BIN)
BM = np.column_stack([BIN[k] for k in BK])
W4 = PAT.copy()
for i in range(BM.shape[1]):
    W4[f"b{i}"] = BM[:, i]
BC = [f"b{i}" for i in range(BM.shape[1])]


def e4_metrics(df):
    y = df.y.values.astype(bool)
    X = df[BC].values
    return np.r_[X[y].mean(axis=0), 1 - X[~y].mean(axis=0)]                 # sensitivity, specificity per column


E4PT = e4_metrics(W4)
_, _, E4B = subject_bootstrap(W4, e4_metrics, n_boot=NB, seed=BSEED)
check(E4B.shape[0] == NB and np.isfinite(E4B).all(), "E4 bootstrap")
nb = len(BK)


def e4val(lab, thr, which):
    ii = [i for i, k in enumerate(BK) if k[0] == lab and k[2] == thr]
    off = 0 if which == "sens" else nb
    return E4PT[[off + i for i in ii]].mean(), E4B[:, [off + i for i in ii]].mean(axis=1)


E4T = []
for v in cal:
    for thr in ["thr_spec80", "thr_wacc"]:
        row = dict(v, threshold=thr)
        for which in ["sens", "spec"]:
            p_, b_ = e4val(v["arm"], thr, which)
            pa, ba = e4val("A", thr, which)
            row[which] = p_
            row[f"d_{which}"] = p_ - pa
            row[f"d_{which}_lo95"], row[f"d_{which}_hi95"] = percentile_ci(b_ - ba, 0.95)
        E4T.append(row)
E4T = pd.DataFrame(E4T)
E4T.to_csv(f"{OUT}/e4_calibration_threshold.csv", index=False)
pd.DataFrame(GATES).to_csv(f"{OUT}/gates.csv", index=False)
json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps(S, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)
print("analysis done", flush=True)
