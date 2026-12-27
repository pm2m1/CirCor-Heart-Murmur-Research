"""Phase 6 analysis (docs/PROTOCOL_V5_PREREG.md 1.4 + amendment P6-A1). RF decides, SMO descriptive.

Verifies the governing lock (configs/protocol_v5_lock_a1.sha256), then the gates: G-A (P6A_<rep> R1 == P5A_<rep>:
keys, row count, y, scores, thr_spec80, thr_wacc; no missing value; no duplicate key) and G-R2 (R2 with test arm A ==
P6A_<rep> R1 exactly). If a gate fails only results/tables/p6/gate.csv is written and no number is reported.

AUROC: patient scores averaged over the 5 repeats, roc_auc_score. One joint subject bootstrap per (clf, rep)
(subject_bootstrap, 2000 resamples, seed 2) over every R1 arm, every R2 arm and the five committed Phase-5 B_k;
seed-level AUROCs are averaged, scores never. Consistency check: A and the Phase-5 B_k reproduce the AUROCs and CIs of
results/tables/p5/auroc.csv (same rows, same resamples). Outputs: results/tables/p6/{gate,auroc,contrasts,q1_curve,
tolerance,q4_grade,q5_wacc,agreement_by_level,support_summary}.csv, results/logs/p6_analysis.json,
results/figures/p6_tolerance.png, results/figures/p6_swaps.png.
usage: .venv/bin/python scripts/p6_analyze.py
"""
import hashlib
import json
import os
import re
import subprocess

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CONFIG = "configs/protocol_v5.json"
_c = json.load(open(CONFIG))
for _line in open(_c["governing"]["lock_file"]):
    _h, _p = _line.split()
    if hashlib.sha256(open(_p, "rb").read()).hexdigest() != _h:
        raise SystemExit(f"protocol lock mismatch: {_p}")
CFG = json.load(open(CONFIG))

from ec418.data.circor import load_patients
from ec418.evaluation.metrics import subject_bootstrap, threshold_metrics

T = CFG["outputs"]["tables"].rstrip("/")
os.makedirs(T, exist_ok=True)
AR = CFG["arms"]
LEVELS, GSEEDS, HSEEDS = AR["G"]["levels"], AR["G"]["seeds"], AR["SW_half"]["seeds"]
P5SEEDS = json.load(open("configs/protocol_v4.json"))["shift"]["seeds"]      # Phase-5 B_k seeds (Phase-5 protocol JSON)
NB, BSEED = CFG["bootstrap"]["n_boot"], CFG["bootstrap"]["seed"]
C95, C90 = CFG["bootstrap"]["ci95"], CFG["bootstrap"]["ci90"]
M = CFG["margin"]
SL, EQ = CFG["decision"]["superiority_labels"], CFG["decision"]["equivalence"]
REPS = [CFG["representations"]["primary"]] + CFG["representations"]["secondary"]
CLFS = [CFG["classifiers"]["decides"]] + CFG["classifiers"]["descriptive"]
PCLF, PREP = CLFS[0], REPS[0]
KEY = ["patient_id", "subject_id", "y"]
GKEY = ["patient_id", "clf", "repeat", "fold"]
CODE = {f: f"{int(round(f * 100)):02d}" for f in LEVELS}
ARMS = (["A"] + [f"G{CODE[f]}k{s}" for f in LEVELS for s in GSEEDS] + ["SWsd", "SWfull"] + [f"SWhalfk{s}" for s in HSEEDS])
SETNAME = {a: f"P6{a}" for a in ARMS}
TR_MS = CFG["decision"]["median_T_r_cols"] * CFG["pipeline"]["ms_per_column"]
_gc = subprocess.run(["git", "rev-parse", CFG["governing"]["tag"] + "^{commit}"], capture_output=True, text=True)
GOV_COMMIT = _gc.stdout.strip()
if _gc.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", GOV_COMMIT):
    raise SystemExit("cannot resolve the governing tag")

_FT = pd.read_csv(CFG["data"]["folds"])
N_PAT, N_REP = int(_FT.patient_id.nunique()), int(_FT.repeat.nunique())
ROWS_PER_SET = N_PAT * N_REP * len(CLFS)              # one prediction per patient, repeat and classifier
N_SETS = CFG["weka"]["sets_total"]
r1 = pd.read_csv(CFG["outputs"]["r1_predictions"])
r2 = pd.read_csv(CFG["outputs"]["r2_predictions"])
p5 = pd.read_csv(CFG["data"]["p5_predictions"])
e1 = pd.read_csv(CFG["data"]["e1_predictions"])


# ---------------------------------------------------------------- gates
def compare(a, b, score_tol, thr_tol, exact):
    vcols = ["y", "score", "thr_spec80", "thr_wacc"]
    J = a.merge(b, on=GKEY, suffixes=("_x", "_y"))
    g = dict(rows_a=len(a), rows_b=len(b), matched=len(J),
             max_abs_score_diff=float((J.score_x - J.score_y).abs().max()) if len(J) else np.nan)
    for c in ["thr_spec80", "thr_wacc"]:
        g[f"max_abs_{c}_diff"] = float((J[f"{c}_x"] - J[f"{c}_y"]).abs().max()) if len(J) else np.nan
    g["no_missing"] = not (a[GKEY + vcols].isna().any().any() or b[GKEY + vcols].isna().any().any())
    g["no_duplicate_key"] = not (a.duplicated(GKEY).any() or b.duplicated(GKEY).any())
    g["y_identical"] = len(J) > 0 and bool((J.y_x == J.y_y).all())
    ok_s = g["max_abs_score_diff"] == 0.0 if exact else g["max_abs_score_diff"] < score_tol
    ok_t = all((g[f"max_abs_{c}_diff"] == 0.0) if exact else (g[f"max_abs_{c}_diff"] < thr_tol) for c in ["thr_spec80", "thr_wacc"])
    g["pass"] = bool(g["no_missing"] and g["no_duplicate_key"] and g["y_identical"] and len(J) > 0
                     and g["matched"] == g["rows_a"] == g["rows_b"] and ok_s and ok_t)
    return g


GA = CFG["gates"]["G_A"]
gates = []
for rep in REPS:
    gates.append(dict(gate="G-A", rep=rep, a=f"P6A_{rep} (R1)", b=f"P5A_{rep}",
                      **compare(r1[r1.set == f"P6A_{rep}"], p5[p5.set == f"P5A_{rep}"], GA["max_abs_score_diff_lt"],
                                GA["max_abs_thr_diff_lt"], exact=False)))
    gates.append(dict(gate="G-R2", rep=rep, a=f"P6A_{rep} (R2)", b=f"P6A_{rep} (R1)",
                      **compare(r2[r2.set == f"P6A_{rep}"], r1[r1.set == f"P6A_{rep}"], 0, 0, exact=True)))
G = pd.DataFrame(gates)
G.to_csv(f"{T}/gate.csv", index=False)
print("GATES:")
print(G.to_string(index=False))
if not G["pass"].all():
    raise SystemExit("a gate failed: no Phase-6 number is reported")
n_rows_r1 = r1.groupby("set").size()
if (not (n_rows_r1 == ROWS_PER_SET).all() or len(n_rows_r1) != N_SETS or r2.groupby("set").size().ne(ROWS_PER_SET).any()
        or r2.set.nunique() != N_SETS):
    raise SystemExit(f"prediction files do not contain {N_SETS} sets x {ROWS_PER_SET} rows")


# ---------------------------------------------------------------- wide table and joint bootstrap
def cols(rep):
    c = [(f"R1:{a}", r1, f"{SETNAME[a]}_{rep}") for a in ARMS] + [(f"R2:{a}", r2, f"{SETNAME[a]}_{rep}") for a in ARMS]
    return c + [(f"P5:B{s}", p5, f"P5B{s}_{rep}") for s in P5SEEDS]


def wide(clf, rep, patients=None):
    W = None
    for name, df, s in cols(rep):
        d = df[(df.set == s) & (df.clf == clf)]
        if d.groupby("repeat").patient_id.nunique().tolist() != [N_PAT] * N_REP or d.duplicated(["patient_id", "repeat"]).any():
            raise SystemExit(f"{s} {clf}: not one prediction per patient and repeat")
        d = d.groupby(KEY, as_index=False).score.mean().rename(columns={"score": name})
        W = d if W is None else W.merge(d, on=KEY, validate="one_to_one")
    if patients is not None:
        W = W[W.patient_id.isin(patients)]
    return W.reset_index(drop=True)


NAMES = [n for n, _, _ in cols("stft")]
IDX = {n: i for i, n in enumerate(NAMES)}


def aucs(df):
    return np.array([roc_auc_score(df.y, df[n]) for n in NAMES])


def ci(v, q):
    v = np.asarray(v, float)
    if v.size == 0 or not np.isfinite(v).all():
        raise SystemExit("missing or non-finite bootstrap value")
    return float(np.percentile(v, q[0])), float(np.percentile(v, q[1]))


def mean_of(names):
    ii = [IDX[n] for n in names]
    return lambda x: x[..., ii].mean(axis=-1)


def one(n):
    i = IDX[n]
    return lambda x: x[..., i]


def stats():
    """Every statistic as a function of the AUROC vector."""
    S = {}
    for reg in ["R1", "R2"]:
        S[f"{reg}:A"] = one(f"{reg}:A")
        for f in LEVELS:
            S[f"{reg}:Gbar{CODE[f]}"] = mean_of([f"{reg}:G{CODE[f]}k{s}" for s in GSEEDS])
        S[f"{reg}:SWsd"], S[f"{reg}:SWfull"] = one(f"{reg}:SWsd"), one(f"{reg}:SWfull")
        S[f"{reg}:SWhalf"] = mean_of([f"{reg}:SWhalfk{s}" for s in HSEEDS])
    S["P5:Bbar"] = mean_of([f"P5:B{s}" for s in P5SEEDS])
    return S


ST = stats()


def diff(a, b):
    fa, fb = (ST[a] if a in ST else one(a)), (ST[b] if b in ST else one(b))
    return lambda x: fa(x) - fb(x)


CONTRASTS = []          # (name, regime, kind, labelled_for_RF_stft, fn)
for reg in ["R1", "R2"]:
    for f in LEVELS:
        CONTRASTS.append((f"Delta_f={f} (A - mean_k G_f,k)", reg, "Q1" if reg == "R1" else "Q3", reg == "R1",
                          diff(f"{reg}:A", f"{reg}:Gbar{CODE[f]}")))
        for s in GSEEDS:
            CONTRASTS.append((f"A - G_{f},k{s}", reg, "per_seed", False, diff(f"{reg}:A", f"{reg}:G{CODE[f]}k{s}")))
    CONTRASTS += [(f"A - SW_sd", reg, "Q2" if reg == "R1" else "Q3", reg == "R1", diff(f"{reg}:A", f"{reg}:SWsd")),
                  (f"A - SW_full", reg, "Q2" if reg == "R1" else "Q3", reg == "R1", diff(f"{reg}:A", f"{reg}:SWfull")),
                  (f"A - SW_half", reg, "SW_half" if reg == "R1" else "Q3", reg == "R1", diff(f"{reg}:A", f"{reg}:SWhalf"))]
    for s in HSEEDS:
        CONTRASTS.append((f"A - SW_half_k{s}", reg, "per_seed", False, diff(f"{reg}:A", f"{reg}:SWhalfk{s}")))
CONTRASTS += [("SW_sd - Bbar_P5", "R1", "Q2_secondary", False, diff("R1:SWsd", "P5:Bbar")),
              ("SW_full - Bbar_P5", "R1", "Q2_secondary", False, diff("R1:SWfull", "P5:Bbar")),
              ("SW_half - SW_full", "R1", "SW_half", True, diff("R1:SWhalf", "R1:SWfull")),
              ("SW_half - Bbar_P5", "R1", "SW_half", True, diff("R1:SWhalf", "P5:Bbar")),
              ("A - Bbar_P5", "R1", "reference", False, diff("R1:A", "P5:Bbar"))]


def sup_label(lo, hi):
    if lo > M:
        return SL["lower_gt_margin"]
    if lo > 0:
        return SL["lower_in_0_margin"]
    if hi < 0:
        return SL["upper_lt_0"]
    return SL["otherwise"]


def labels(lo95, hi95, lo90, hi90):
    sl = sup_label(lo95, hi95)
    el = EQ["inside"] if (lo90 > -M and hi90 < M) else EQ["outside"]
    parts = [x for x in [sl if sl != SL["otherwise"] else None, el if el == EQ["inside"] else None] if x]
    return sl, el, "; ".join(parts) if parts else CFG["decision"]["overall_if_none"]


def per_fold(df, s, clf):
    d = df[(df.set == s) & (df.clf == clf)]
    return d.groupby(["repeat", "fold"]).apply(lambda h: roc_auc_score(h.y, h.score), include_groups=False)


arow, crow, R = [], [], {}
for clf in CLFS:
    for rep in REPS:
        W = wide(clf, rep)
        pt = aucs(W)
        _, _, vals = subject_bootstrap(W, aucs, n_boot=NB, seed=BSEED)
        if len(vals) != NB:
            raise SystemExit("bootstrap lost resamples")
        R[(clf, rep)] = (W, pt, vals)
        for n in NAMES:
            lo, hi = ci(vals[:, IDX[n]], C95)
            arow.append(dict(clf=clf, rep=rep, column=n, auroc=float(pt[IDX[n]]), ci95_lo=lo, ci95_hi=hi, n_patients=len(W)))
        for n, fn in ST.items():
            if n in IDX:                              # single columns (A, SW_sd, SW_full) are already listed above
                continue
            lo, hi = ci(fn(vals), C95)
            arow.append(dict(clf=clf, rep=rep, column=n + " (mean of seeds)" if ("bar" in n or "half" in n) else n,
                             auroc=float(fn(pt)), ci95_lo=lo, ci95_hi=hi, n_patients=len(W)))
        fa = {reg: per_fold(df, f"P6A_{rep}", clf) for reg, df in [("R1", r1), ("R2", r2)]}
        for name, reg, kind, lab, fn in CONTRASTS:
            v = fn(vals)
            lo, hi = ci(v, C95)
            lo90, hi90 = ci(v, C90)
            row = dict(clf=clf, rep=rep, regime=reg, kind=kind, contrast=name, delta=float(fn(pt)), ci95_lo=lo, ci95_hi=hi,
                       ci90_lo=lo90, ci90_hi=hi90, n_patients=len(W), n_boot_used=len(v))
            if lab and clf == PCLF and rep == PREP:
                row["superiority"], row["equivalence"], row["overall"] = labels(lo, hi, lo90, hi90)
            m = re.fullmatch(r"A - (G_[\d.]+,k\d+|SW_sd|SW_full|SW_half_k\d+)", name)
            if m:
                tok = m.group(1)
                arm = ("G" + CODE[float(tok[2:tok.index(",")])] + "k" + tok.split(",k")[1]) if tok.startswith("G_") else \
                      {"SW_sd": "SWsd", "SW_full": "SWfull"}.get(tok, tok.replace("SW_half_k", "SWhalfk"))
                df = r1 if reg == "R1" else r2
                fb = per_fold(df, f"{SETNAME[arm]}_{rep}", clf)
                row["folds_A_gt"] = f"{int(((fa[reg] - fb) > 0).sum())}/{len(fb)}"
            crow.append(row)
AUR = pd.DataFrame(arow)
CON = pd.DataFrame(crow)

# consistency with the committed Phase-5 analysis (same rows, same resamples)
ref = pd.read_csv("results/tables/p5/auroc.csv")
for clf in CLFS:
    for rep in REPS:
        rr = ref[(ref.clf == clf) & (ref.rep == rep)].set_index("arm")
        a = AUR[(AUR.clf == clf) & (AUR.rep == rep)].set_index("column")
        for mine, theirs in [("R1:A", "A")] + [(f"P5:B{s}", f"B{s}") for s in P5SEEDS]:
            d = max(abs(a.loc[mine, "auroc"] - rr.loc[theirs, "auroc_repeat_averaged"]), abs(a.loc[mine, "ci95_lo"] - rr.loc[theirs, "ci_lo"]),
                    abs(a.loc[mine, "ci95_hi"] - rr.loc[theirs, "ci_hi"]))
            if d > 1e-12:
                raise SystemExit(f"{clf} {rep} {mine}: differs from results/tables/p5/auroc.csv ({d})")
AUR.to_csv(f"{T}/auroc.csv", index=False)
CON.to_csv(f"{T}/contrasts.csv", index=False)

# ---------------------------------------------------------------- Q1 curve, tolerance threshold, per-seed spread
SLOG = None
for path in [CFG["outputs"]["shift_log"], CFG["outputs"]["shift_log"] + ".gz"]:
    if os.path.exists(path):
        if SLOG is not None:
            raise SystemExit("both plain and .gz shift log exist")
        SLOG = pd.read_csv(path)
st = SLOG[SLOG.role == "test"]
curve = []
for clf in CLFS:
    for rep in REPS:
        c = CON[(CON.clf == clf) & (CON.rep == rep)]
        for reg in ["R1", "R2"]:
            for f in LEVELS:
                r = c[(c.regime == reg) & (c.contrast == f"Delta_f={f} (A - mean_k G_f,k)")].iloc[0]
                ps = c[(c.regime == reg) & c.contrast.str.startswith(f"A - G_{f},k")].delta.values
                curve.append(dict(clf=clf, rep=rep, regime=reg, f=f, ms=f * TR_MS, delta=r.delta, ci95_lo=r.ci95_lo, ci95_hi=r.ci95_hi,
                                  ci90_lo=r.ci90_lo, ci90_hi=r.ci90_hi, superiority=r.get("superiority"), equivalence=r.get("equivalence"),
                                  overall=r.get("overall"), seed_sd=float(np.std(ps, ddof=1)), seed_min=float(ps.min()), seed_max=float(ps.max()),
                                  residual_agreement_test=float(np.mean([st[f"res_G{CODE[f]}k{s}"].mean() for s in GSEEDS]))))
CUR = pd.DataFrame(curve)
CUR.to_csv(f"{T}/q1_curve.csv", index=False)
prim = CUR[(CUR.clf == PCLF) & (CUR.rep == PREP) & (CUR.regime == "R1")].sort_values("f")
met = prim[prim.ci95_lo > M]
if len(met):
    f0 = float(met.f.iloc[0])
    tol_text = f"meaningful loss established at f = {f0} ({f0 * TR_MS:g} ms)"
    later = prim[(prim.f > f0) & ~(prim.ci95_lo > M)]
    monotone_note = "" if later.empty else f"non-monotone: levels {list(later.f)} above f = {f0} do not meet the rule"
else:
    f0, tol_text, monotone_note = None, "no meaningful loss established up to f = 0.4", ""
TOL = pd.DataFrame([dict(rule=CFG["decision"]["tolerance_threshold"], threshold_f=f0,
                         threshold_ms=f0 * TR_MS if f0 is not None else None, text=tol_text, monotonicity=monotone_note)])
TOL.to_csv(f"{T}/tolerance.csv", index=False)

# agreement by level (outer-test recordings)
ag = []
for f in LEVELS:
    for s in GSEEDS:
        ag.append(dict(arm=f"G{CODE[f]}k{s}", f=f, seed=s, residual_mean=float(st[f"res_G{CODE[f]}k{s}"].mean()),
                       d_abs_median=float(st[f"d_G{CODE[f]}k{s}"].abs().median())))
for a in ["SWsd", "SWfull"] + [f"SWhalfk{s}" for s in HSEEDS]:
    ag.append(dict(arm=a, residual_mean=float(st[f"res_{a}"].mean()),
                   share_swapped=float(st[f"swapped_{a}"].mean()) if f"swapped_{a}" in st else np.nan))
AG = pd.DataFrame(ag)
AG.to_csv(f"{T}/agreement_by_level.csv", index=False)

# support audit summary
SA = None
for path in [CFG["outputs"]["support_audit"], CFG["outputs"]["support_audit"] + ".gz"]:
    if os.path.exists(path):
        if SA is not None:
            raise SystemExit("both plain and .gz support audit exist")
        SA = pd.read_csv(path)
sas = []
for rep in REPS:
    e = SA[(SA.rep == rep) & SA.A_has_features]
    for a in [f"G{CODE[f]}k{s}" for f in LEVELS for s in GSEEDS] + ["SWsd", "SWfull"] + [f"SWhalfk{s}" for s in HSEEDS]:
        sas.append(dict(rep=rep, arm=a, rows_with_A_features=len(e), sup_A_median=float(e.sup_A.median()),
                        sup_median=float(e[f"sup_{a}"].median()), jaccard_mean=float(e[f"jac_{a}"].mean()),
                        jaccard_median=float(e[f"jac_{a}"].median()), jaccard_min=float(e[f"jac_{a}"].min()),
                        min_phase_min=int(e[f"minph_{a}"].min()),
                        rows_any_phase_below_10=int((e[f"minph_{a}"] < 10).sum())))
SAS = pd.DataFrame(sas)
SAS.to_csv(f"{T}/support_summary.csv", index=False)

# ---------------------------------------------------------------- Q4 by systolic grade (committed Phase-5 predictions)
PT = load_patients(CFG["data"]["raw"])
GRADE = {"I/VI": "I", "II/VI": "II", "III/VI": "III"}
absent = {p for p, x in PT.items() if x.murmur == "Absent"}
q4 = []
p5names = ["A"] + [f"B{s}" for s in P5SEEDS]


def q4_wide(patients):
    Wq = None
    for n, s in [("A", f"P5A_{PREP}")] + [(f"B{s}", f"P5B{s}_{PREP}") for s in P5SEEDS]:
        d = p5[(p5.set == s) & (p5.clf == PCLF)].groupby(KEY, as_index=False).score.mean().rename(columns={"score": n})
        Wq = d if Wq is None else Wq.merge(d, on=KEY, validate="one_to_one")
    return Wq[Wq.patient_id.isin(patients)].reset_index(drop=True)


def q4_aucs(df):
    a = np.array([roc_auc_score(df.y, df[n]) for n in p5names])
    return np.array([a[0], a[1:].mean(), a[0] - a[1:].mean()])


for g_txt, g in GRADE.items():
    pres = {p for p, x in PT.items() if x.murmur == "Present" and not x.diastolic_timing and x.systolic_grading == g_txt}
    Wq = q4_wide(pres | absent)
    pt4 = q4_aucs(Wq)
    _, _, v4 = subject_bootstrap(Wq, q4_aucs, n_boot=NB, seed=BSEED)
    row = dict(clf=PCLF, rep=PREP, grade=g, n_present=int(Wq.y.sum()), n_absent=int((Wq.y == 0).sum()),
               n_subjects=int(Wq.subject_id.nunique()), n_boot_used=len(v4))
    for j, n in enumerate(["auroc_A", "auroc_Bbar_P5", "delta_A_minus_Bbar"]):
        lo, hi = ci(v4[:, j], C95)
        row.update({n: float(pt4[j]), f"{n}_ci95_lo": lo, f"{n}_ci95_hi": hi})
    q4.append(row)
Q4 = pd.DataFrame(q4)
Q4.to_csv(f"{T}/q4_grade.csv", index=False)

# ---------------------------------------------------------------- Q5 weighted accuracy at thr_wacc (p4 definition)
def wacc_per_repeat(g):
    return np.array([threshold_metrics(h.y.values, (h.score.values >= h.thr_wacc.values).astype(int), 0.5)["weighted_accuracy"]
                     for _, h in g.groupby("repeat")])


q5 = []
for clf in CLFS:
    a = wacc_per_repeat(p5[(p5.set == f"P5A_{PREP}") & (p5.clf == clf)])
    b = [wacc_per_repeat(p5[(p5.set == f"P5B{s}_{PREP}") & (p5.clf == clf)]) for s in P5SEEDS]
    w = wacc_per_repeat(e1[(e1.set == "W_stft") & (e1.clf == clf)])
    q5.append(dict(clf=clf, model="A (P5A_stft = P6A_stft)", wacc_mean=a.mean(), wacc_sd=a.std(ddof=1)))
    q5.append(dict(clf=clf, model="Bbar_P5 (mean over seeds of per-seed means)", wacc_mean=float(np.mean([x.mean() for x in b])),
                   wacc_sd=float(np.mean([x.std(ddof=1) for x in b])), seed_range=f"{min(x.mean() for x in b):.4f}-{max(x.mean() for x in b):.4f}"))
    q5.append(dict(clf=clf, model="W_stft (e1)", wacc_mean=w.mean(), wacc_sd=w.std(ddof=1)))
Q5 = pd.DataFrame(q5)
Q5["note"] = "not comparable with the Challenge leaderboard (hidden 3-class test set; here binary, Unknown excluded, CV on public data)"
Q5.to_csv(f"{T}/q5_wacc.csv", index=False)

# ---------------------------------------------------------------- json
P1 = CFG["part1_measurements"]


def crow_of(name, reg, clf=PCLF, rep=PREP):
    r = CON[(CON.clf == clf) & (CON.rep == rep) & (CON.regime == reg) & (CON.contrast == name)].iloc[0]
    return {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.to_dict().items()}


json.dump(dict(governing=dict(tag=CFG["governing"]["tag"], commit=GOV_COMMIT, lock=CFG["governing"]["lock_file"]),
               gates=gates, n_patients=N_PAT, n_boot=NB, boot_seed=BSEED,
               q1_r1=[crow_of(f"Delta_f={f} (A - mean_k G_f,k)", "R1") for f in LEVELS],
               q3_r2=[crow_of(f"Delta_f={f} (A - mean_k G_f,k)", "R2") for f in LEVELS],
               tolerance=TOL.iloc[0].to_dict(),
               q2=[crow_of(n, "R1") for n in ["A - SW_sd", "A - SW_full", "SW_sd - Bbar_P5", "SW_full - Bbar_P5"]],
               sw_half=[crow_of(n, "R1") for n in ["A - SW_half", "SW_half - SW_full", "SW_half - Bbar_P5"]],
               q3_swaps=[crow_of(n, "R2") for n in ["A - SW_sd", "A - SW_full", "A - SW_half"]],
               agreement_with_reference=dict(pooled_frac_T_median=P1["seg_error_pooled_frac_T_median"],
                                             pooled_frac_T_iqr=[P1["seg_error_pooled_frac_T_p25"], P1["seg_error_pooled_frac_T_p75"]],
                                             pooled_frac_T_p90=P1["seg_error_pooled_frac_T_p90"]),
               q4=json.loads(Q4.to_json(orient="records")), q5=json.loads(Q5.to_json(orient="records"))),
          open(CFG["outputs"]["analysis_json"], "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# ---------------------------------------------------------------- figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BAND = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#eeeeee"
C_R1, C_R2, C_REF = "#257de0", "#f47230", "#8a8a8a"
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, xkey, xlab in [(axes[0], "f", "added misalignment f (fraction of a cardiac cycle, log scale)"),
                       (axes[1], "ms", f"added misalignment (ms, f × median T_r = {TR_MS:g} ms; log scale)")]:
    scale = 1.0 if xkey == "f" else TR_MS
    if xkey == "f":
        # pre-registered JSON copy (6 decimals) of seg_error_summary.csv; kept so the tagged figure reproduces byte-for-byte
        # (docs/P6_AUDIT.md finding 13: documented, not fixed)
        med, lo, hi, p90 = (P1["seg_error_pooled_frac_T_median"], P1["seg_error_pooled_frac_T_p25"],
                            P1["seg_error_pooled_frac_T_p75"], P1["seg_error_pooled_frac_T_p90"])
    else:
        med, lo, hi, p90 = (P1["seg_error_pooled_ms_median"], P1["seg_error_pooled_ms_p25"], P1["seg_error_pooled_ms_p75"],
                            P1["seg_error_pooled_ms_p90"])
    ax.axhspan(-M, M, color=BAND, zorder=0)
    ax.axhline(0, color=INK2, lw=1)
    ax.axvspan(lo, hi, color=C_REF, alpha=0.18, lw=0, zorder=0)
    ax.axvline(med, color=C_REF, lw=1.5)
    ax.axvline(p90, color=C_REF, lw=1.2, ls="--")
    ax.text(med * 1.04, 0.97, "agreement with reference annotations:\nmedian (line), IQR (shaded), 90th pct (dashed)",
            transform=ax.get_xaxis_transform(), va="top", fontsize=7.5, color=INK2)
    for reg, col, dx in [("R1", C_R1, 0.97), ("R2", C_R2, 1.03)]:
        d = CUR[(CUR.clf == PCLF) & (CUR.rep == PREP) & (CUR.regime == reg)].sort_values("f")
        x = d[xkey].values * dx
        ax.plot(x, d.delta, "-", color=col, lw=2, label=f"{reg} ({'retrained' if reg == 'R1' else 'deployed'})")
        ax.vlines(x, d.ci95_lo, d.ci95_hi, color=col, lw=2)
        ax.plot(x, d.delta, "o", ms=7, color=col, mec="white", mew=1.5)
    ax.set_xscale("log")
    ax.set_xticks([f * scale for f in LEVELS], [f"{f:g}" if xkey == "f" else f"{f * scale:g}" for f in LEVELS])
    ax.minorticks_off()
    ax.set_xlabel(xlab, color=INK)
    ax.set_ylabel("Δ AUROC = A − mean_k G_f,k (95 % CI)", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2)
axes[0].legend(frameon=False, fontsize=9, loc="center left")
axes[0].set_title("Tolerance curve, RF, stft (grey band ±0.03)", loc="left", fontsize=11, color=INK)
axes[1].set_title("Same curve in milliseconds", loc="left", fontsize=11, color=INK)
fig.tight_layout()
os.makedirs("results/figures", exist_ok=True)
fig.savefig(CFG["outputs"]["figures"][0], dpi=160)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
COLS = {"A": "#257de0", "SWsd": "#00b894", "SWfull": "#f47230", "SWhalf": "#9b59b6", "Bbar": "#8a8a8a"}
for ax, reg in zip(axes, ["R1", "R2"]):
    items = [("A", f"{reg}:A", "A correct"), ("SWsd", f"{reg}:SWsd", "SW_sd\nsys↔dia"), ("SWfull", f"{reg}:SWfull", "SW_full\nS1↔S2, sys↔dia"),
             ("SWhalf", f"{reg}:SWhalf", "SW_half\n(mean of 5)")] + ([("Bbar", "P5:Bbar", "B̄_P5\nrandom shift")] if reg == "R1" else [])
    W, pt, vals = R[(PCLF, PREP)]
    for i, (k, n, lab) in enumerate(items):
        fn = ST[n]
        lo, hi = ci(fn(vals), C95)
        ax.plot([i, i], [lo, hi], color=COLS[k], lw=2.2, solid_capstyle="round")
        ax.plot(i, fn(pt), "o", ms=9, color=COLS[k], mec="white", mew=2)
        ax.annotate(f"{fn(pt):.3f}", (i, hi), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(items)), [x[2] for x in items], fontsize=8.5, color=INK)
    ax.set_xlim(-0.5, 4.5)
    ax.set_title(f"{reg}: {'retrained on its own labels' if reg == 'R1' else 'deployed (trained on A)'}", loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2)
axes[0].set_ylabel("Patient AUROC (repeat-averaged, 95 % CI), RF, stft", color=INK)
fig.tight_layout()
fig.savefig(CFG["outputs"]["figures"][1], dpi=160)

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 70)
show = CON[(CON.clf == PCLF) & (CON.rep == PREP) & (CON.kind != "per_seed")]
print(show.drop(columns=["clf", "rep", "n_patients", "n_boot_used"]).round(4).to_string(index=False))
print(TOL.to_string(index=False))
print(Q4.round(4).to_string(index=False))
print(Q5.round(4).to_string(index=False))
print(AG.round(4).to_string(index=False))
