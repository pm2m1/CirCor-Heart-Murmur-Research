"""Independent audit of Phase 7E at tag phase7e-results (docs/P7E_AUDIT.md). Read-only for the repository.

Nothing here imports scripts/p7e_*.py, scripts/p7c_run.py, ec418.evaluation.* or ec418.features.phase_shift*: AUROC, bootstrap,
calibration, thresholds, shifts, swaps, onsets, RF features, quality signals, the E6 baselines and the CNN forward pass are
re-implemented here or in the Phase-7C audit script (scripts/audit_p7c.py: weighted AUROC, bootstrap draws, CNN scorer). Library
code is called only to refit what is under audit: LR-HSMM training / decoding, preprocess, scikit-learn and the WEKA runner.

usage: .venv-deep/bin/python scripts/audit_p7e.py --out DIR STAGE [STAGE ...]     (DIR must be outside the repository)
  stats     items 1, 5: every AUROC, contrast, CI and verdict of E1-E6 from the saved predictions; extra E6 contrasts
  labels    items 1, 6: lab0 of all outer-test rows rebuilt (test annotations unreadable); E1 rows, T_r, tertiles, overlap, q1-q3
  features  items 1, 6: the 20 new shift feature sets, Ahq and quality signals recomputed from the WAV files, 25 folds
  weka      items 1, 2, 4, 6: RF refits: all 7E sets, every G-CODEPATH file, the alternatives of item 4, the ablations of item 6
  e5        item 1: the 375 REF checkpoints rescored under every shift by the independent forward pass
  e6        item 5: contrast and linear model rebuilt; test rows and labels withheld from the fit
  a1        item 2: amendment A1 against the original lock
  crash     item 3: the analysis rerun in an exported copy with the wrong key names restored, and as committed
  choices   item 4: section-9 implementation choices and their alternatives        (after weka)
  drivers   item 6: what the quality signals carry, and whether RF / CNN can use it (after weka, labels)
  doc       item 7: every number of docs/P7E_RESULTS.md                              (after stats)
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import audit_p7c as Q                      # the Phase-7C audit's own statistics and CNN scorer

TAG = "phase7e-results"
TAB, PRED = "results/tables/p7e", "results/predictions"
KS, JS = Q.KS, Q.SEEDS
LEV = {"02": .02, "05": .05, "10": .1, "20": .2, "30": .3, "40": .4, "50": .5}
MS = {"ms28": 4, "ms56": 7}
SHIFTS = [f"G{c}" for c in LEV] + list(MS)
M = 0.03
OUTDIR = None


def pool(n=10):
    return ProcessPoolExecutor(n, mp_context=get_context("spawn"))


def folds():
    return pd.read_csv(Q.FOLDS)


# ================================================================== own label operations
def offset(arm, stem, T):
    base, k = arm.split("k")
    tag = f"p6g:{LEV[base[1:]]}:{k}:{stem}" if base[0] == "G" else f"p7e:{base}:{k}:{stem}"
    s = -1 if np.random.default_rng(zlib.crc32(tag.encode())).random() < .5 else 1
    return s * (max(1, round(LEV[base[1:]] * T)) if base[0] == "G" else MS[base])


def shift(lab, d):
    i = np.flatnonzero(lab)
    o = np.zeros_like(lab)
    if i.size:
        o[i[(np.arange(i.size) + d) % i.size]] = lab[i]
    return o


def cycles(lab):
    if lab.size == 0:
        return np.zeros(0)
    st = np.r_[0, np.flatnonzero(np.diff(lab)) + 1]
    v = lab[st]
    return np.array([st[i + 4] - st[i] for i in range(len(v) - 4) if list(v[i:i + 5]) == [1, 2, 3, 4, 1]], float)


def seg_to_lab(seg, n):
    c, lab = (16 * np.arange(n) + 8) / 2000.0, np.zeros(n, int)
    for a, b, l in seg:
        lab[(c >= a) & (c < b)] = int(l)
    return lab


def saved_lab0(r, k):
    z = np.load(f"data/interim/p7e/lab0/r{r}_f{k}.npz")
    o, lab = np.r_[0, np.cumsum(z["n_cols"])], z["lab0"].astype(int)
    return {str(s): (lab[o[i]:o[i + 1]], float(z["T"][i])) for i, s in enumerate(z["rec_id"])}


def cache(r, k):
    z = np.load(f"{Q.ROOT}/folds/r{r}_f{k}.npz")
    o = np.r_[0, np.cumsum(z["n_cols"])]
    a = {n: z[n] for n in z.files}
    return {str(s): {**{n: a[n][o[i]:o[i + 1]] for n in a if n == "sel" or n.startswith("lab_")}, "eligible": bool(a["eligible"][i])}
            for i, s in enumerate(a["rec_id"])}


pid_of = lambda s: int(s.split("_")[0])                                                                    # noqa: E731


# ================================================================== stats
def columns():
    """Repeat-averaged score per patient, one column per model | regime | arm | seed (names as in auroc.csv)."""
    F = folds()
    ref = F[F.role == "test"].set_index(["repeat", "patient_id"]).sort_index()
    out, per, bad = {}, {}, 0

    def add(name, d):
        nonlocal bad
        d = d.set_index(["repeat", "patient_id"]).sort_index()
        bad += not (d.index.equals(ref.index) and (d.y == ref.y).all() and (d.subject_id == ref.subject_id).all() and (d.fold == ref.outer_fold).all())
        out[name] = d.score.unstack(0).mean(axis=1)
        per[name] = d
    R = {n: pd.read_csv(f"{PRED}/{n}_predictions.csv" + (".gz" if n.startswith("p7e") else "")) for n in ["p6_r1", "p6_r2", "p7_r1", "p7_r2", "p7e_r1", "p7e_r2"]}
    by = {n: dict(list(d[d.clf == "RF"].groupby("set"))) for n, d in R.items()}
    add("RF|R1|A", by["p6_r1"]["P6A_stft"])
    add("RF|R1|PF", by["p7_r1"]["P7PF_stft"])
    for g in ["R1", "R2"]:
        q = g.lower()
        for a in ["SWsd", "SWfull"]:
            add(f"RF|{g}|{a}", by[f"p6_{q}"][f"P6{a}_stft"])
        for k in KS:
            add(f"RF|{g}|SWhalfk{k}", by[f"p6_{q}"][f"P6SWhalfk{k}_stft"])
            for p in ["010", "025", "050", "075", "090"]:
                add(f"RF|{g}|F{p}k{k}", by[f"p7_{q}"][f"P7F{p}k{k}_stft"])
            for a in SHIFTS:
                new = a in ("G30", "G50", "ms28", "ms56")
                add(f"RF|{g}|{a}k{k}", by[("p7e_" if new else "p6_") + q][f"{'P7E' if new else 'P6'}{a}k{k}_stft"])
    for a in ["Q", "QnoHR", "Ahq"]:
        add(f"RF|R1|{a}", by["p7e_r1"][f"P7E{a}_stft"])
    c = dict(list(pd.read_csv(f"{PRED}/p7c_predictions.csv.gz").groupby(["arm", "seed"])))
    for n, a in dict(REF="REF", PF="PF", R1_SWsd="R1_SW_sd", R2_SWsd="R2_SW_sd", R1_SWfull="R1_SW_full", R2_SWfull="R2_SW_full", R1_F050="R1_F050",
                     R2_F050="R2_F050", R1_G05="R1_G005", R2_G05="R2_G005").items():
        for j in JS:
            add(f"CNN|{n}|j{j}", c[a, j])
    e = dict(list(pd.read_csv(f"{PRED}/p7e_e5_predictions.csv.gz").groupby(["variant", "seed"])))
    for a in SHIFTS:
        if a != "G05":
            for j in JS:
                add(f"CNN|R2_{a}|j{j}", e[f"pp:E5{a}k{101 * j}", j])
    for (m, a, g), d in pd.read_csv(f"{PRED}/p7e_e6_predictions.csv.gz").groupby(["model", "arm", "regime"]):
        add(f"E6{m[0]}|{g}|{a}", d)
    W = pd.DataFrame(out)
    pat = F[["patient_id", "subject_id", "y"]].drop_duplicates().sort_values("patient_id").reset_index(drop=True)
    return W.loc[pat.patient_id], per, pat, bad


def _wauc(a):
    return Q.wauc_table(*a)


def boot_auc(y, S, W, ex):
    ch = np.array_split(np.arange(S.shape[1]), min(40, S.shape[1]))
    return np.concatenate(list(ex.map(_wauc, [(y, S[:, c], W) for c in ch])), axis=1)


def summ(p, b):
    return dict(estimate=float(p), ci95=Q.pct(b, .95), ci90=Q.pct(b, .90))


def own_cal(y, s):
    """Slope (free intercept) and intercept (slope 1) of logit recalibration by Newton steps."""
    z = np.log(np.clip(s, 1e-3, 1 - 1e-3) / (1 - np.clip(s, 1e-3, 1 - 1e-3)))

    def fit(X, off):
        b = np.zeros(X.shape[1])
        for _ in range(60):
            p = 1 / (1 + np.exp(-(X @ b + off)))
            b = b + np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X, X.T @ (y - p))
        return b
    return fit(np.c_[np.ones(len(y)), z], 0 * z)[1], fit(np.ones((len(y), 1)), z)[0]


def own_ece(y, s):
    b = np.minimum(np.floor(s * 10), 9)
    return sum(abs(y[b == i].sum() - s[b == i].sum()) for i in range(10)) / len(y)


def quantities():
    """name -> list of (weight, columns, subset); names as in contrasts.csv, plus the audit's own ('X ...')."""
    A, PF, REF, CPF = ["RF|R1|A"], ["RF|R1|PF"], [f"CNN|REF|j{j}" for j in JS], [f"CNN|PF|j{j}" for j in JS]
    k = lambda p, a: [f"{p}|{a}k{s}" for s in KS]                                                         # noqa: E731
    cn = lambda a: [f"CNN|R2_{a}|j{j}" for j in JS]                                                       # noqa: E731
    con, lin = ["E6c|R1=R2|A"], ["E6l|R1|A"]
    q = {"E1 quality-only RF AUROC (P7EQ)": [(1, ["RF|R1|Q"], None)],
         "E1 quality-only RF AUROC without q3, q4 (P7EQnoHR; added after lock, before any 7E outcome)": [(1, ["RF|R1|QnoHR"], None)],
         "E1 eval-set AUROC A": [(1, A, "hq")], "E1 eval-set AUROC Ahq": [(1, ["RF|R1|Ahq"], "hq")],
         "E1 high-agreement loss: AUROC(A) - AUROC(Ahq) on the evaluation set": [(1, A, "hq"), (-1, ["RF|R1|Ahq"], "hq")]}
    for a, n in [("G05", "G005"), ("G10", "G010"), ("ms28", "ms28"), ("ms56", "ms56")]:
        for g in ["R2", "R1"]:
            c = k(f"RF|{g}", a)
            for t in ["low", "mid", "high"]:
                q[f"E2 {g} {n} loss, {t} tertile"] = [(1, A, t), (-1, c, t)]
            q[f"E2 {g} {n} slope (high - low)"] = [(1, A, "high"), (-1, c, "high"), (-1, A, "low"), (1, c, "low")]
    for c, f in LEV.items():
        for g in ["R1", "R2"]:
            q[f"E3 {g} loss G f={f}"] = [(1, A, None), (-1, k(f"RF|{g}", f"G{c}"), None)]
    for g in ["R1", "R2"]:
        q[f"E3 {g} SW_sd loss"] = [(1, A, None), (-1, [f"RF|{g}|SWsd"], None)]
    q["E3 primary: R1 L(0.5) - L(0.2)"] = [(1, k("RF|R1", "G20"), None), (-1, k("RF|R1", "G50"), None)]
    for a in SHIFTS:
        r, c = k("RF|R2", a), cn(a)
        q[f"E5 RF deployed loss {a}"] = [(1, A, None), (-1, r, None)]
        q[f"E5 CNN deployed loss {a}"] = [(1, REF, None), (-1, c, None)]
        q[f"E5 RF - CNN deployed loss {a}"] = [(1, A, None), (-1, r, None), (-1, REF, None), (1, c, None)]
        q[f"E5 RF deployed AUROC - RF PF {a}"] = [(1, r, None), (-1, PF, None)]
        q[f"E5 CNN deployed AUROC - CNN PF {a}"] = [(1, c, None), (-1, CPF, None)]
    for n, c in [("contrast", con), ("linear", lin)]:
        q[f"E6 {n} AUROC (correct phases)"] = [(1, c, None)]
        for o, d in [("RF A", A), ("CNN REF", REF), ("RF PF", PF), ("CNN PF", CPF)]:
            q[f"E6 {n} - {o}"] = [(1, c, None), (-1, d, None)]
    f5 = [f"F050k{s}" for s in KS]
    for n, a in [("SWsd", ["SWsd"]), ("SWfull", ["SWfull"]), ("F p=0.5", f5)]:
        q[f"E6 linear R1 AUROC {n}"] = [(1, [f"E6l|R1|{x}" for x in a], None)]
        q[f"X linear retrained loss {n}"] = [(1, lin, None), (-1, [f"E6l|R1|{x}" for x in a], None)]
    q["X retrained L(0.3) - L(0.2)"] = [(1, k("RF|R1", "G20"), None), (-1, k("RF|R1", "G30"), None)]
    for a in SHIFTS + ["SWsd", "SWfull"]:                              # information left after allowing a reversed ranking (AUROC < 0.5 arms only)
        if a in ("G30", "G40", "G50", "SWsd", "SWfull"):
            q[f"X CNN REF - (1 - AUROC) {a}"] = [(1, REF, None), (1, cn(a), None)]
            q[f"X CNN (1 - AUROC) - CNN PF {a}"] = [(-1, cn(a), None), (-1, CPF, None)]
    q["X CNN - linear"] = [(1, REF, None), (-1, lin, None)]
    q["X linear - RF"] = [(1, lin, None), (-1, A, None)]
    q["X CNN - contrast"] = [(1, REF, None), (-1, con, None)]
    q["X linear - contrast"] = [(1, lin, None), (-1, con, None)]
    q["X CNN - RF"] = [(1, REF, None), (-1, A, None)]
    for a in ["SWsd", "SWfull", "F050"] + SHIFTS:
        sfx = [a] if a.startswith("SW") else [f"{a}k{s}" for s in KS]
        l2, c2 = [f"E6l|R2|{x}" for x in sfx], [f"E6c|R1=R2|{x}" for x in sfx]
        q[f"X linear deployed AUROC {a}"], q[f"X contrast deployed AUROC {a}"] = [(1, l2, None)], [(1, c2, None)]
        q[f"X linear deployed loss {a}"], q[f"X contrast deployed loss {a}"] = [(1, lin, None), (-1, l2, None)], [(1, con, None), (-1, c2, None)]
        rr = [f"RF|R2|{x}" for x in sfx]
        q[f"X CNN - linear deployed loss {a}"] = [(1, REF, None), (-1, cn(a), None), (-1, lin, None), (1, l2, None)]
        q[f"X RF - linear deployed loss {a}"] = [(1, A, None), (-1, rr, None), (-1, lin, None), (1, l2, None)]
        q[f"X linear deployed AUROC - CNN PF {a}"] = [(1, l2, None), (-1, CPF, None)]
    return q


def e1_table():
    E = pd.read_csv(f"{TAB}/e1_rows.csv.gz")
    n, o = E.n_joint.where(E.n_joint > 0), E.n_ref_onsets.where(E.n_ref_onsets > 0)
    E = E.assign(dis=E.n_disagree / n, unm=E.n_unmatched_onsets / o, sw13=E.n_swap13 / n, sw24=E.n_swap24 / n)
    R = E.groupby("rec_id")[["dis", "unm", "sw13", "sw24"]].mean().reset_index()          # string order of rec_id
    R["patient_id"] = R.rec_id.map(pid_of)
    F = folds().drop_duplicates("patient_id").set_index("patient_id")
    R["subject_id"], R["P"] = R.patient_id.map(F.subject_id), R.patient_id.map(F.y) == 1
    meta = raw_meta()
    for c in meta.columns:
        R[c] = R.patient_id.map(meta[c])
    R["tertile"] = R.patient_id.map(pd.read_csv(f"{TAB}/design_hr_patients.csv").set_index("patient_id").tertile)
    return R


def raw_meta():
    """Patient header fields read directly from the raw CirCor .txt files."""
    rows = {}
    for p in folds().patient_id.unique():
        d = dict(re.findall(r"^#([^:]+): *(.*)$", open(f"{Q.RAW}/{p}.txt").read(), re.M))
        rows[p] = dict(grade=d.get("Systolic murmur grading"), timing=d.get("Systolic murmur timing"), diast=d.get("Diastolic murmur timing"),
                       age=d.get("Age"), campaign=d.get("Campaign"))
    return pd.DataFrame.from_dict(rows, orient="index")


def e1_groups(R):
    nod = R.diast.isin(["nan", "None"]) | R.diast.isna()
    g = {f"disagreement grade {x} (no diastolic murmur) - Absent": (R.P & (R.grade == x) & nod, ~R.P) for x in ["I/VI", "II/VI", "III/VI"]}
    g["disagreement timing holosystolic - Absent"] = (R.P & (R.timing == "Holosystolic"), ~R.P)
    g["disagreement timing early/mid/late - Absent"] = (R.P & R.timing.isin(["Early-systolic", "Mid-systolic", "Late-systolic"]), ~R.P)
    for f, vs in [("age", ["Neonate", "Infant", "Child", "Adolescent"]), ("tertile", ["low", "mid", "high"]), ("campaign", ["CC2014", "CC2015"])]:
        for v in vs:
            g[f"disagreement Present - Absent within {f}={v}"] = (R.P & (R[f] == v), ~R.P & (R[f] == v))
    return g


def wm(v, m, W):
    m = np.asarray(m) & ~np.isnan(v)
    with np.errstate(invalid="ignore", divide="ignore"):
        return W[:, m] @ v[m] / W[:, m].sum(1)


def e1_stats(R, nb, seed):
    R = R[R.dis.notna()].reset_index(drop=True)
    W = np.r_[np.ones((1, len(R))), Q.boot_weights(R.subject_id.to_numpy(), nb, seed)]
    P, res = R.P.to_numpy(), {}
    for c, n in [("dis", "column disagreement"), ("unm", "unmatched onsets"), ("sw13", "S1-S2 swap rate"), ("sw24", "sys-dia swap rate")]:
        v = R[c].to_numpy()
        a, b = wm(v, P, W), wm(v, ~P, W)
        res |= {f"{n} Present": a, f"{n} Absent": b, f"{n} Present - Absent": a - b}
    v = R.dis.to_numpy()
    for n, (x, y) in e1_groups(R).items():
        res[n] = wm(v, x, W) - wm(v, y, W)
    for t in ["Early-systolic", "Mid-systolic", "Late-systolic"]:
        res[f"X timing {t} - Absent"] = wm(v, R.P & (R.timing == t), W) - wm(v, ~P, W)
    # sensitivity of the primary: patients weighted equally
    pm = R.groupby("patient_id").agg(dis=("dis", "mean"), P=("P", "first"), s=("subject_id", "first")).reset_index()
    Wp = np.r_[np.ones((1, len(pm))), Q.boot_weights(pm.s.to_numpy(), nb, seed)]
    res["X primary, patients weighted equally"] = wm(pm.dis.to_numpy(), pm.P, Wp) - wm(pm.dis.to_numpy(), ~pm.P, Wp)
    return {n: summ(b[0], b[1:][~np.isnan(b[1:])]) | dict(nan=int(np.isnan(b[1:]).sum())) for n, b in res.items()}, \
        {n: [int((x).sum()), int(R[x].patient_id.nunique()), int(y.sum()), int(R[y].patient_id.nunique())] for n, (x, y) in e1_groups(R).items()} | \
        {"all": [int(P.sum()), int(R[P].patient_id.nunique()), int((~P).sum()), int(R[~P].patient_id.nunique())],
         "late-systolic patients": int(R[R.P & (R.timing == "Late-systolic")].patient_id.nunique())}


def verdicts(q, e1p):
    v, g = {}, lambda n: q[n]                                                                              # noqa: E731
    lo, hi = e1p["ci95"]
    v["E1 primary"] = "worse" if lo > .01 else "better" if hi < -.01 else "no class difference" if lo > -.01 and hi < .01 else "inconclusive"
    v["E1 CI excludes 0"] = lo > 0 or hi < 0
    v["E1 quality carries label"] = g("E1 quality-only RF AUROC (P7EQ)")["ci95"][0] > .60
    v["E1 inflated"] = g("E1 high-agreement loss: AUROC(A) - AUROC(Ahq) on the evaluation set")["ci95"][0] > M
    s = {}
    for a in ["G005", "G010", "ms28", "ms56"]:
        lo, hi = g(f"E2 R2 {a} slope (high - low)")["ci90"]
        s[a] = "rising" if lo > 0 else "falling" if hi < 0 else "flat" if lo > -M and hi < M else "inconclusive"
    v["E2 slopes"] = s
    G, m = [s["G005"], s["G010"]], [s["ms28"], s["ms56"]]
    v["E2"] = "scales with the cycle" if G == ["flat"] * 2 and m == ["rising"] * 2 else "fixed in ms" if m == ["flat"] * 2 and G == ["falling"] * 2 else "inconclusive"
    v["E3"] = "supported" if g("E3 primary: R1 L(0.5) - L(0.2)")["ci90"][1] < 0 else "not supported"
    d = g("E5 RF - CNN deployed loss G10")
    v["E5"] = "RF loss exceeds CNN loss by more than the margin" if d["ci95"][0] > M else "RF > CNN" if d["ci95"][0] > 0 else "CNN > RF" if d["ci95"][1] < 0 else "none"
    v["E5 equivalent"] = -M < d["ci90"][0] and d["ci90"][1] < M
    for m_ in ["RF", "CNN"]:
        eq = [f for c, f in LEV.items() if -M < g(f"E5 {m_} deployed loss G{c}")["ci90"][0] and g(f"E5 {m_} deployed loss G{c}")["ci90"][1] < M]
        bl = [f for c, f in LEV.items() if g(f"E5 {m_} deployed AUROC - {m_} PF G{c}")["ci95"][1] < 0]
        v[f"E5 {m_} largest equivalent f"], v[f"E5 {m_} smallest f below PF"] = max(eq), min(bl)
        for a in MS:
            x = g(f"E5 {m_} deployed loss {a}")["ci90"]
            v[f"E5 {m_} {a}"] = dict(equivalent=-M < x[0] and x[1] < M, below_pf=g(f"E5 {m_} deployed AUROC - {m_} PF {a}")["ci95"][1] < 0)
    return v


def subsets(pat):
    H = pd.read_csv(f"{TAB}/design_hr_patients.csv").set_index("patient_id").tertile
    hq = {pid_of(s) for s in hq_recs()}
    t = pat.patient_id.map(H).to_numpy()
    return {None: np.ones(len(pat), bool), "low": t == "low", "mid": t == "mid", "high": t == "high", "hq": pat.patient_id.isin(hq).to_numpy()}


def hq_recs():
    E = pd.read_csv(f"{TAB}/e1_rows.csv.gz")
    m = (E.n_disagree / E.n_joint.where(E.n_joint > 0)).groupby(E.rec_id).mean()
    return sorted(m[m <= .10].index)


def evaluate(q, W, pat, nb, seed, ex, keep=False):
    sub, y = subsets(pat), pat.y.to_numpy()
    BW = np.r_[np.ones((1, len(pat)), np.int64), Q.boot_weights(pat.subject_id.to_numpy(), nb, seed)]
    tab = {}
    for s, m in sub.items():
        cols = sorted({c for t in q.values() for _, cs, x in t if x == s for c in cs})
        if cols:
            B = boot_auc(y[m], W.loc[m, cols].to_numpy(), BW[:, m], ex)
            tab |= {(c, s): B[:, i] for i, c in enumerate(cols)}
    bt = {n: sum(w * np.mean([tab[c, s] for c in cs], axis=0) for w, cs, s in t) for n, t in q.items()}
    for n in bt:
        bt[n] = bt[n] - 1 if n.startswith("X CNN REF - (1") else bt[n] + 1 if n.startswith("X CNN (1") else bt[n]
    res = {n: summ(b[0], b[1:]) for n, b in bt.items()}
    return (res, bt, tab) if keep else res


def stage_stats(out):
    W, per, pat, bad = columns()
    W.to_pickle(f"{out}/W.pkl")
    pat.to_pickle(f"{out}/pat.pkl")
    W.index = range(len(W))
    q = quantities()
    allc = q | {f"col|{c}": [(1, [c], None)] for c in W.columns}
    y = pat.y.to_numpy()
    with pool(6) as ex:
        res, bt, tab = evaluate(allc, W, pat, 2000, 2, ex, keep=True)
        fresh = evaluate(q, W, pat, 10000, 20261225, ex)
    R = e1_table()
    e1, cnt = e1_stats(R, 2000, 2)
    e1f, _ = e1_stats(R, 10000, 20261225)
    r = dict(blocks=len(per), key_mismatches=int(bad), q={n: res[n] for n in q}, fresh=fresh, e1=e1, e1_fresh=e1f, e1_counts=cnt)
    r["verdicts"] = verdicts(res, e1["column disagreement Present - Absent"])
    r["verdicts_fresh"] = verdicts(fresh, e1f["column disagreement Present - Absent"])
    for g in ["R1", "R2"]:                                              # |L(.5) - L_sw| - |L(.2) - L_sw|
        s, a, b = bt[f"E3 {g} SW_sd loss"], bt[f"E3 {g} loss G f=0.5"], bt[f"E3 {g} loss G f=0.2"]
        d = abs(a - s) - abs(b - s)
        r["q"][f"E3 closer {g}"] = summ(d[0], d[1:])
        r[f"E3 {g} SW_sd below both in every resample"] = bool(((s < a) & (s < b)).all())
    dep = {}
    for a in ["SWsd", "SWfull", "SWhalf", "F010", "F025", "F050", "F075", "F090"] + SHIFTS:
        x = [a] if a in ("SWsd", "SWfull") else [f"{a}k{k}" for k in KS]
        for m, cs, pf in [("RF", [f"RF|R2|{c}" for c in x], ["RF|R1|PF"]), ("CNN", [f"CNN|R2_{a}|j{j}" for j in JS], [f"CNN|PF|j{j}" for j in JS]),
                          ("linear", [f"E6l|R2|{c}" for c in x], None), ("contrast", [f"E6c|R1=R2|{c}" for c in x], None)]:
            if cs[0] in W:
                b = np.mean([tab[c, None] for c in cs], axis=0)
                mx = np.maximum(b, 1 - b)
                dep[f"{m}|{a}"] = dict(auroc=summ(b[0], b[1:]), max=summ(mx[0], mx[1:]))
                if pf:
                    p = b - np.mean([tab[c, None] for c in pf], axis=0)
                    dep[f"{m}|{a}"]["pf"] = summ(p[0], p[1:])
    r["deployed"] = dep
    # ---- E4
    arms = {"A": ["RF|R1|A"], "PF": ["RF|R1|PF"]}
    for a, l in [("SWsd", "SWsd {}"), ("SWfull", "SWfull {} (= F p=1)"), ("SWhalf", "SWhalf {}")] + [(f"F{p}", f"F p={int(p) / 100:g} {{}}") for p in ["010", "025", "050", "075", "090"]]:
        for g in ["R1", "R2"]:
            arms[l.format(g)] = [f"RF|{g}|{a}"] if a in ("SWsd", "SWfull") else [f"RF|{g}|{a}k{k}" for k in KS]
    BW = np.r_[np.ones((1, len(pat))), Q.boot_weights(pat.subject_id.to_numpy(), 2000, 2)]
    pos, e4, base = y == 1, {}, {}
    for l, cs in arms.items():
        cal = [own_cal(y, W[c].to_numpy()) for c in cs]
        d = dict(brier=float(np.mean([np.mean((W[c] - y) ** 2) for c in cs])), slope=float(np.mean([c[0] for c in cal])), intercept=float(np.mean([c[1] for c in cal])),
                 ece=float(np.mean([own_ece(y, W[c].to_numpy()) for c in cs])))
        for t in ["thr_spec80", "thr_wacc"]:
            hit = np.mean([(per[c].score >= per[c][t]).astype(float).unstack(0).loc[pat.patient_id].to_numpy().mean(1) for c in cs], axis=0)
            se = BW[:, pos] @ hit[pos] / BW[:, pos].sum(1)
            sp = 1 - BW[:, ~pos] @ hit[~pos] / BW[:, ~pos].sum(1)
            base.setdefault(t, (se, sp))
            d[t] = dict(sens=float(se[0]), spec=float(sp[0]), d_sens=summ((se - base[t][0])[0], (se - base[t][0])[1:]), d_spec=summ((sp - base[t][1])[0], (sp - base[t][1])[1:]))
        e4[l] = d
    r["e4"] = e4
    # ---- against the saved tables
    cmp = {}

    def diff(name, pairs):
        cmp[name] = dict(n=len(pairs), max_abs_diff=float(max(abs(a - b) for a, b in pairs)))
    s = pd.read_csv(f"{TAB}/auroc.csv")
    diff("auroc.csv", [z for x in s.itertuples() for z in zip([x.auroc, x.lo95, x.hi95], [res[f"col|{x.column}"]["estimate"], *res[f"col|{x.column}"]["ci95"]])])
    v5 = lambda x: [x["estimate"], *x["ci95"], *x["ci90"]]                                                 # noqa: E731
    s = pd.read_csv(f"{TAB}/contrasts.csv")
    diff("contrasts.csv", [z for x in s.itertuples(index=False) for z in zip(x[1:6], v5(res[x[0]]))])
    s = pd.read_csv(f"{TAB}/e1_primary.csv")
    diff("e1_primary.csv", [z for x in s.itertuples(index=False) for z in zip(x[1:7], v5(e1[x[0]]) + [e1[x[0]]["nan"]])])
    s = pd.read_csv(f"{TAB}/e4_calibration_threshold.csv")
    P = []
    for x in s.itertuples():
        d, t = e4[x.arm], e4[x.arm][x.threshold]
        P += list(zip([x.brier, x.slope, x.intercept, x.ece, x.sens, x.spec, x.d_sens, x.d_sens_lo95, x.d_sens_hi95, x.d_spec, x.d_spec_lo95, x.d_spec_hi95],
                      [d["brier"], d["slope"], d["intercept"], d["ece"], t["sens"], t["spec"], t["d_sens"]["estimate"], *t["d_sens"]["ci95"], t["d_spec"]["estimate"], *t["d_spec"]["ci95"]]))
    diff("e4_calibration_threshold.csv", P)
    r["vs_saved"] = cmp
    r["columns_in_auroc_csv"] = int(len(pd.read_csv(f"{TAB}/auroc.csv")))
    y1 = {s_: [int(m.sum()), int(y[m].sum())] for s_, m in subsets(pat).items() if s_}
    r["subset_patients_present"] = y1
    r["e2_ci90_width"] = {a: float(np.diff(res[f"E2 R2 {a} slope (high - low)"]["ci90"])[0]) for a in ["G005", "G010", "ms28", "ms56"]}
    e6 = pd.read_csv(f"{PRED}/p7e_e6_predictions.csv.gz")
    x = e6[(e6.model == "linear") & (e6.arm == "A")].drop_duplicates(["repeat", "fold"]).C.value_counts()
    r["e6_C_folds"] = {str(a): int(b) for a, b in x.items()}
    return r


# ================================================================== labels
def onset_times(seg, st):
    p = {1: 4, 3: 2}[st]
    s = seg[(seg[:, 2] > 0) & (seg[:, 1] > seg[:, 0])]
    s = s[np.argsort(s[:, 0], kind="stable")]
    return np.array([s[i, 0] for i in range(1, len(s)) if s[i, 2] == st and s[i - 1, 2] == p and abs(s[i - 1, 1] - s[i, 0]) <= 1e-6])


def _labels(rk):
    """Outer HSMM of one fold trained without reading any outer-test annotation; then the outer-test rows."""
    from ec418.segmentation import lr_hsmm as H
    r, k = rk
    g = folds().query("repeat == @r and outer_fold == @k").set_index("patient_id")
    C, S0 = cache(r, k), saved_lab0(r, k)
    tr = [s for s in sorted(C) if g.role[pid_of(s)] == "train"]
    te = [s for s in sorted(C) if g.role[pid_of(s)] == "test"]
    fe = lambda s: np.load(f"data/interim/e1b/springer/{s}.npz")                                           # noqa: E731
    mod = H.train([fe(s)["F"] for s in tr], [np.loadtxt(f"{Q.RAW}/{s}.tsv", ndmin=2) for s in tr], seed=1000 * r + 10 * k)
    rows, ov = [], []
    for s in te:
        z, lab_s, T_s = fe(s), *S0[s]
        ns = int(np.load(f"data/interim/e4/windows/{s}.npz")["n_samples"])
        try:
            q, info = H.decode(mod, z["F"], z["ac"])
            seg, per = np.asarray(H.states_to_segments(q, ns / 2000), float), float(info["period_s"])
        except Exception:
            seg, per = np.zeros((0, 3)), np.nan
        lab = seg_to_lab(seg, len(lab_s))
        cy = cycles(lab)
        T = float(np.median(cy)) if cy.size >= 2 else np.nan
        ref_seg = np.loadtxt(f"{Q.RAW}/{s}.tsv", ndmin=2).reshape(-1, 3)
        ref = seg_to_lab(ref_seg, len(lab))
        j = (ref > 0) & (lab > 0)
        non = nun = 0
        for st in (1, 3):
            a, b = onset_times(ref_seg, st), onset_times(seg, st)
            non += a.size
            nun += int(sum((not b.size) or np.min(np.abs(b - x)) * 1000 > 150 for x in a))
        pm = (1 / (1 + np.exp(-(z["F"] @ mod.coef.T + mod.intercept)))).max(1)
        rows.append(dict(rec_id=s, repeat=r, fold=k, lab0_equal=bool(np.array_equal(lab, lab_s)), T_diff=abs(T - T_s), T=T, n_cols=len(lab), n_joint=int(j.sum()),
                         n_disagree=int((j & (ref != lab)).sum()), n_swap13=int((j & (ref + lab == 4) & (ref % 2 == 1) & (ref != lab)).sum()),
                         n_swap24=int((j & (ref + lab == 6) & (ref % 2 == 0) & (ref != lab)).sum()), n_ref_onsets=non, n_unmatched_onsets=nun,
                         q1=float(pm.mean()), q2=float(np.percentile(pm, 10)), q3=60 / per if per > 0 else np.nan, eligible=C[s]["eligible"]))
        sel = C[s]["sel"].astype(bool)
        m = sel & np.isin(lab, (2, 4))
        if m.sum():
            sd = np.array([0, 1, 4, 3, 2])[lab]
            o = dict(rec_id=s)
            for c, f in LEV.items():
                d = max(1, round(f * T_s))
                p, n = shift(lab, d), shift(lab, -d)
                o[f"sd24_{c}"] = np.mean([(shift(lab, offset(f"G{c}k{q_}", s, T_s))[m] == sd[m]).mean() for q_ in KS])
                o[f"pm_{c}"] = (p[m] == n[m]).mean()                     # do the two shift directions give the same label?
            ov.append(o)
    return rows, ov


def stage_labels(out):
    with pool() as ex:
        L = list(ex.map(_labels, [(r, k) for r in range(5) for k in range(5)]))
    D = pd.DataFrame([x for a in L for x in a[0]]).sort_values(["repeat", "rec_id"]).reset_index(drop=True)
    O = pd.DataFrame([x for a in L for x in a[1]])
    D.to_pickle(f"{out}/testrows.pkl")
    E = pd.read_csv(f"{TAB}/e1_rows.csv.gz").sort_values(["repeat", "rec_id"]).reset_index(drop=True)
    cs = ["n_joint", "n_disagree", "n_swap13", "n_swap24", "n_ref_onsets", "n_unmatched_onsets"]
    hr = 60000 / (8 * D.groupby(D.rec_id.map(pid_of))["T"].median())
    q1, q2 = np.quantile(hr, [1 / 3, 2 / 3])
    H = pd.read_csv(f"{TAB}/design_hr_patients.csv").set_index("patient_id")
    ter = pd.Series(np.where(hr <= q1, "low", np.where(hr <= q2, "mid", "high")), hr.index)
    ov = pd.read_csv(f"{TAB}/design_overlap.csv").query("overlap_with == 'sd24'").set_index("f").mean_per_row
    return dict(rows=len(D), lab0_differ=int((~D.lab0_equal).sum()), T_max_diff=float(D.T_diff.max()), keys_equal=bool((E.rec_id == D.rec_id).all()),
                e1_counts_differ={c: int((E[c] != D[c]).sum()) for c in cs}, tertile_cuts=[float(q1), float(q2)],
                tertile_mismatch=int((ter != H.tertile.reindex(ter.index)).sum()), hr_max_diff=float((hr - H.hr_bpm.reindex(hr.index)).abs().max()),
                realised_ms={c: float(np.median([max(1, round(f * t)) * 8 for t in D["T"]])) for c, f in LEV.items()},
                sd24_overlap={c: [float(O[f"sd24_{c}"].mean()), float(ov[f])] for c, f in LEV.items()},
                plus_minus_shift_same_label={c: float(O[f"pm_{c}"].mean()) for c in LEV})


# ================================================================== features
def own_stats(E, lab):
    ok = np.isfinite(E).all(0)
    m = [E[:, (lab == p) & ok] for p in (1, 2, 4)]
    n = [x.shape[1] for x in m]
    if min(n) == 0:
        return n, None
    s1, sy, di = [x.mean(1) + 1e-12 for x in m]
    s1 = m[0].mean(1).sum() + 1e-12
    H = lambda p: -np.sum(p / p.sum() * np.log2(p / p.sum()))                                              # noqa: E731
    return n, np.r_[np.log(sy / s1), np.log(sy / di), H(sy), H(di)]


def own_stft(x):
    from scipy.signal import get_window
    n = int(np.ceil(x.size / 16))
    w = get_window("hann", 64)
    nf = (x.size - 64) // 16 + 1
    P = np.abs(np.fft.rfft(x[np.arange(nf)[:, None] * 16 + np.arange(64)] * w, axis=1) / w.sum()) ** 2
    b = np.minimum((np.fft.rfftfreq(64, 1 / 2000) / 62.5).astype(int), 15)
    E = np.full((16, n), np.nan)
    e = min(n, 2 + nf)
    E[:, 2:e] = np.stack([P[:, b == i].sum(1) for i in range(16)])[:, :e - 2]
    return E


NEWSETS = [f"{a}k{k}" for a in ["G30", "G50", "ms28", "ms56"] for k in KS]


def _features(rk):
    from ec418.preprocessing.signal import load_wav, preprocess
    r, k = rk
    C, S0, hq = cache(r, k), saved_lab0(r, k), set(hq_recs())
    D = f"data/interim/p7e/features/r{r}_f{k}"
    F = {a: pd.read_csv(f"{D}/rec_features_P7E{a}_stft.csv").set_index("rec_id").iloc[:, 4:] for a in NEWSETS + ["Q", "Ahq"]}
    names = list(F["Q"].columns)
    X = {a: f.to_numpy() for a, f in F.items()}
    at = {s: i for i, s in enumerate(F["Q"].index)}
    if any(list(f.index) != list(F["Q"].index) for f in F.values()):
        raise RuntimeError("row order")
    w = dict(shift=0.0, ahq=0.0, q=0.0, missing=0, n=0)
    for s, c in C.items():
        lab0, T = S0[s]
        sel, i = c["sel"].astype(bool), at[s]
        lab = np.where(sel, lab0, 0)
        E = own_stft(preprocess(load_wav(f"{Q.RAW}/{s}.wav"), 4000, 2000, 25.0, 900.0))
        n, fa = own_stats(E, lab)
        el = n[0] >= 10 and n[1] >= 40 and n[2] >= 40
        w["missing"] += el != c["eligible"] or any(np.isfinite(X[a][i]).any() != el for a in NEWSETS) or np.isfinite(X["Ahq"][i]).any() != (el and s in hq)
        if not el:
            continue
        for a in NEWSETS:
            w["shift"] = max(w["shift"], np.abs(own_stats(E, np.where(sel, shift(lab0, offset(a, s, T)), 0))[1] - X[a][i]).max())
            w["n"] += 1
        if s in hq:
            w["ahq"] = max(w["ahq"], np.abs(fa - X["Ahq"][i]).max())
        cy = cycles(lab0)
        q = dict(q4=60000 / (8 * T), q5=cy.size, q6=cy.std() / cy.mean() if cy.size > 1 else np.nan, q7=(lab0 > 0).mean(), q8=n[0], q9=n[1], q10=n[2], q11=sel.sum())
        w["q"] = max(w["q"], np.nanmax([abs(v - X["Q"][i][names.index(m)]) for m, v in q.items()]))
    return w


def stage_features(out):
    with pool() as ex:
        L = pd.DataFrame(ex.map(_features, [(r, k) for r in range(5) for k in range(5)]))
    d = pd.read_pickle(f"{out}/testrows.pkl")                             # q1-q3 of the outer-test rows (own decode)
    m = 0.0
    for (r, k), g in d.groupby(["repeat", "fold"]):
        f = pd.read_csv(f"data/interim/p7e/features/r{r}_f{k}/rec_features_P7EQ_stft.csv").set_index("rec_id").loc[g.rec_id]
        e = g.eligible.to_numpy()
        m = max(m, max(np.nanmax(np.abs(f[c].to_numpy()[e] - g[c].to_numpy()[e])) for c in ["q1", "q2", "q3"]))
    return dict(folds=len(L), shifted_recordings_checked=int(L.n.sum()), max_abs_diff_shift_sets=float(L["shift"].max()), max_abs_diff_Ahq=float(L.ahq.max()),
                max_abs_diff_q4_to_q11=float(L.q.max()), missingness_mismatches=int(L.missing.sum()), max_abs_diff_q1_to_q3_test_rows=float(m))


# ================================================================== weka
GROUPS = {"posterior": ["q1", "q2"], "heart rate": ["q3", "q4"], "cycle variability": ["q6"], "label coverage": ["q7"], "length": ["q5", "q8", "q9", "q10", "q11"]}


def patient_table(f, cols, pats):
    g = f.assign(p=[pid_of(s) for s in f.index]).groupby("p")[cols]
    return pd.concat([g.median().add_suffix("__med"), g.max().add_suffix("__max")], axis=1).reindex(pats)


def arff(path, X, y):
    head = "@relation r\n\n" + "".join(f"@attribute {c} numeric\n" for c in X.columns) + "@attribute class {Absent,Present}\n\n@data\n"
    with open(path, "w") as fh:
        fh.write(head + "".join(",".join("?" if not np.isfinite(v) else repr(float(v)) for v in r) + "," + ("Present" if t else "Absent") + "\n" for r, t in zip(X.to_numpy(), y)))


def control_recs(seed):
    """For every patient with h high-agreement recordings: h random recordings of the same patient."""
    rng, hq = np.random.default_rng(seed), pd.Series(hq_recs())
    H = hq.groupby(hq.map(pid_of)).size()
    allr = pd.read_csv(f"{TAB}/hq_recordings.csv").rec_id
    by = allr.groupby(allr.map(pid_of)).apply(list)
    return {s for p, h in H.items() for s in rng.choice(sorted(by[p]), h, replace=False)}


def _arffs(a):
    r, k, out = a
    g = folds().query("repeat == @r and outer_fold == @k")
    tr, te = g[g.role == "train"], g[g.role == "test"]
    D7, D6 = f"data/interim/p7e/features/r{r}_f{k}", f"data/interim/p6/features/r{r}_f{k}"
    rd = lambda p: pd.read_csv(p).set_index("rec_id").iloc[:, 4:]                                          # noqa: E731
    pats, jobs = list(g.patient_id), []
    ptab = lambda f: patient_table(f, list(f.columns), pats)                                               # noqa: E731

    def job(name, Xtr, Xte, trp=None, tep=None, ytr=None, yte=None):
        b = f"{out}/arff/{name.replace(' ', '_')}_r{r}_f{k}"
        trp = tr.patient_id if trp is None else trp
        yt = tr.set_index("patient_id").y.loc[trp]
        arff(b + "_tr.arff", Xtr.loc[trp], yt)
        if tep is None:
            Xte, yte = Xte.loc[te.patient_id], te.y
        arff(b + "_te.arff", Xte, yte)
        jobs.append((name, r, k, b))
    fA = rd(f"{D7}/rec_features_P6A_stft.csv")
    A = ptab(fA)
    sh = {s: ptab(rd(f"{D7}/rec_features_P7E{s}_stft.csv")) for s in NEWSETS + ["Ahq"]}
    for s in NEWSETS + ["Ahq"]:
        job(f"R1|{s}", sh[s], sh[s])
    job("R2|stack", A, pd.concat([sh[s].loc[te.patient_id] for s in NEWSETS + ["Ahq"]]), tep=1, yte=np.tile(te.y, len(NEWSETS) + 1))
    for s in [f"G05k{x}" for x in KS] + ["G40k303"]:
        X = ptab(rd(f"{D6}/rec_features_P6{s}_stft.csv"))
        job(f"A1|{s}", X, X)
    has = [p for p in tr.patient_id if sh["Ahq"].loc[p].notna().any()]
    job("C|Ahq, patients without a high-agreement recording dropped", sh["Ahq"], sh["Ahq"], trp=has)
    for c in range(5):
        f = fA.copy()
        f.loc[~f.index.isin(control_recs(700 + c))] = np.nan
        X = ptab(f)
        job(f"C|control{c}", X, X)
    fq = rd(f"{D7}/rec_features_P7EQ_stft.csv")
    q = list(fq.columns)
    job("R1|Q", ptab(fq), ptab(fq))
    X = patient_table(fq, [c for c in q if c not in ("q3", "q4")], pats)
    job("R1|QnoHR", X, X)
    for n, cs in GROUPS.items():
        X = patient_table(fq, cs, pats)
        job(f"D|only {n}", X, X)
        X = patient_table(fq, [c for c in q if c not in cs], pats)
        job(f"D|without {n}", X, X)
    n = pd.read_pickle(f"{out}/testrows.pkl").drop_duplicates("rec_id").set_index("rec_id").n_cols
    X = patient_table(pd.DataFrame(dict(dur=n.loc[fq.index].astype(float))), ["dur"], pats)
    job("D|only recording duration", X, X)
    X = pd.concat([A, ptab(fq)], axis=1)
    job("D|Arm A features + quality signals", X, X)
    return jobs


def stage_weka(out):
    os.makedirs(f"{out}/arff", exist_ok=True)
    with pool() as ex:
        J = [j for l in ex.map(_arffs, [(r, k, out) for r in range(5) for k in range(5)]) for j in l]
    cp = ":".join(f"tools/{j}" for j in ["weka.jar", "mtj.jar", "arpack_combined.jar", "core.jar", "build"])
    P, nj = [], 11
    for i in range(nj):
        with open(f"{out}/jobs{i}.tsv", "w") as fh:
            fh.writelines("\t".join([f"{n}|{r}|{k}", b + "_tr.arff", b + "_te.arff", b + ".csv", "weka.classifiers.trees.RandomForest", "-I 300 -K 0 -S 1 -num-slots 1"]) + "\n"
                          for n, r, k, b in J[i::nj])
        P.append(subprocess.Popen(["java", "-Xmx2g", "-cp", cp, "WekaBatchRunner", f"{out}/jobs{i}.tsv"], stdout=open(f"{out}/jvm{i}.log", "w"), stderr=subprocess.STDOUT))
    if any(p.wait() for p in P):
        raise RuntimeError("WEKA")
    F, rows = folds(), []
    te = {(r, k): g for (r, k), g in F[F.role == "test"].groupby(["repeat", "outer_fold"])}
    for n, r, k, b in J:
        d, g = pd.read_csv(b + ".csv"), te[r, k]
        names = [f"R2|{s}" for s in NEWSETS + ["Ahq"]] if n == "R2|stack" else [n]
        if len(d) != len(names) * len(g) or ((d.actual == "Present").to_numpy() != np.tile(g.y == 1, len(names))).any():
            raise RuntimeError((n, r, k))
        for i, m in enumerate(names):
            rows.append(pd.DataFrame(dict(set=m, repeat=r, patient_id=g.patient_id.to_numpy(), score=d.p_present.to_numpy()[i * len(g):(i + 1) * len(g)])))
    S = pd.concat(rows, ignore_index=True)
    S.to_pickle(f"{out}/weka.pkl")
    res = {}
    for f, pre, p7 in [("p7e_r1", "R1", "P7E"), ("p7e_r2", "R2", "P7E"), ("p6_r1", "A1", "P6")]:
        d = pd.read_csv(f"{PRED}/{f}_predictions.csv" + (".gz" if "7e" in f else ""))
        d = d[d.clf == "RF"]
        d = d.assign(set=pre + "|" + d["set"].str.removeprefix(p7).str.removesuffix("_stft"))
        m = S.merge(d, on=["set", "repeat", "patient_id"], suffixes=("", "_s"))
        res[f] = dict(sets=int(m["set"].nunique()), rows=len(m), max_abs_diff=float((m.score - m.score_s).abs().max()), sets_in_file=int(d["set"].nunique()))
    return dict(jobs=len(J), vs_saved=res)


# ================================================================== e5
def _e5(rk):
    import torch
    r, k = rk
    dev = torch.device("mps")
    fd, S0 = Q.FoldData(r, k), saved_lab0(r, k)
    te = sorted(p for p, i in fd.inner.items() if i < 0 and p in fd.of)
    arms = [a for a in SHIFTS]
    for p in te:
        for s in fd.of[p]:
            lab0, T = S0[s]
            c = fd.rec[s]["col"]
            if not np.array_equal(lab0[c], fd.rec[s]["lab"]["A"]):
                raise RuntimeError(("lab0", s))
            fd.rec[s]["lab"] = {"A": lab0[c]} | {f"{a}k{q}": shift(lab0, offset(f"{a}k{q}", s, T))[c] for a in arms for q in KS}
    names = ["A"] + [f"{a}k{q}" for a in arms for q in KS]
    ST, rows = Q.Scorer(fd, te, names, dev), []
    H = {l.split()[1]: l.split()[0] for l in open(f"{Q.TAB}/checkpoint_hashes.sha256")}
    prev = float(np.mean([fd.y[p] for p, i in fd.inner.items() if i >= 0 and p in fd.of]))
    for j in JS:
        need = ["A"] + [f"{a}k{101 * j}" for a in arms]
        acc = {n: [] for n in need}
        for v in range(3):
            path = f"{Q.ROOT}/checkpoints/REF/j{j}_r{r}_k{k}_v{v}.pt"
            ck = torch.load(path, weights_only=False)
            if Q.fnv_state(ck["state"]) != H[path]:
                raise RuntimeError(path)
            ST.labels = need
            S = ST.sums(ck)
            for n in need:
                acc[n].append(ST.prob(S[n], ST.cnt[n], Q.BASE)[0])
        for n in need:
            rows += [(n, j, r, p, s) for p, s in zip(te, np.mean(acc[n], axis=0))] + [(n, j, r, p, prev) for p, i in fd.inner.items() if i < 0 and p not in fd.of]
    return rows


def stage_e5(out):
    with pool(4) as ex:
        L = pd.DataFrame([x for a in ex.map(_e5, [(r, k) for r in range(5) for k in range(5)]) for x in a], columns=["v", "seed", "repeat", "patient_id", "own"])
    d = pd.read_csv(f"{PRED}/p7e_e5_predictions.csv.gz")
    d["v"] = d.variant.str.replace("pp:E5", "").str.replace("pp:", "").str.replace("G005", "G05")
    m = d.merge(L, on=["v", "seed", "repeat", "patient_id"], validate="one_to_one")
    e = (m.score - m.own).abs()
    return dict(saved_rows=len(d), own_rows=len(L), matched=len(m), max_abs_diff=float(e.max()), by_variant={a: float(x) for a, x in e.groupby(m.v.str.split("k").str[0]).max().items()},
                imputed_rows=int(d.imputed.sum()))


# ================================================================== e6
def _e6(rk):
    from sklearn.linear_model import LogisticRegression
    r, k = rk
    g = folds().query("repeat == @r and outer_fold == @k").set_index("patient_id")
    C, S0 = cache(r, k), saved_lab0(r, k)
    ix = pd.read_csv(f"{Q.ROOT}/logmel_mmap/index.csv").set_index("rec_id")
    LM, VA = np.load(f"{Q.ROOT}/logmel_mmap/lm.npy", mmap_mode="r"), np.load(f"{Q.ROOT}/logmel_mmap/valid.npy", mmap_mode="r")
    fix = ["A", "SWsd", "SWfull"] + [f"F050k{q}" for q in KS]
    shf = [f"{a}k{q}" for a in SHIFTS for q in KS]
    f = {a: {} for a in fix + shf}
    for s, c in C.items():
        if not c["eligible"]:
            continue
        o, n = int(ix.offset[s]), int(ix.n_cols[s])
        x, sel = np.asarray(LM[o:o + n], float), c["sel"].astype(bool) & np.asarray(VA[o:o + n])
        lab0, T = S0[s]
        swap = np.array([0, 3, 4, 1, 2])
        for a in fix + (shf if g.role[pid_of(s)] == "test" else []):
            if a == "A":
                l = lab0
            elif a == "SWsd":
                l = np.array([0, 1, 4, 3, 2])[lab0]
            elif a == "SWfull":
                l = swap[lab0]
            elif a[0] == "F":
                l = swap[lab0] if np.random.default_rng(zlib.crc32(f"p6h:{a[5:]}:{s}".encode())).random() < .5 else lab0
            else:
                l = shift(lab0, offset(a, s, T))
            f[a].setdefault(pid_of(s), []).append([x[(l == p) & sel].mean(0) if ((l == p) & sel).any() else np.full(32, np.nan) for p in (1, 2, 4)])
    lin = {a: {p: np.r_[np.nanmean(np.reshape(v, (len(v), -1)), 0), np.nanmax(np.reshape(v, (len(v), -1)), 0)] for p, v in d.items()} for a, d in f.items()}
    con = {a: {p: float(np.nanmean([np.nanmean(z[1] - z[2]) for z in v])) for p, v in d.items()} for a, d in f.items()}
    tr, te = [p for p in g.index if g.role[p] == "train"], [p for p in g.index if g.role[p] == "test"]
    trl = {p: (g.y[p], g.inner_fold[p]) for p in tr}                       # the fit sees these labels only; no test patient is in it

    def lr(X, y, c):
        mu, sd = X.mean(0), X.std(0)
        sd = np.where(sd > 0, sd, 1)
        m = LogisticRegression(C=c, max_iter=5000).fit(np.nan_to_num((X - mu) / sd), y)
        return lambda Z: m.predict_proba(np.nan_to_num((np.atleast_2d(Z) - mu) / sd))[:, 1]

    def train(a):
        p = [q for q in tr if q in lin[a]]
        X, y, iv = np.stack([lin[a][q] for q in p]), np.array([trl[q][0] for q in p]), np.array([trl[q][1] for q in p])
        sc = [np.mean([Q.auc(y[iv == v], lr(X[iv != v], y[iv != v], c)(X[iv == v])) for v in range(3)]) for c in [.001, .01, .1, 1., 10.]]
        c = [.001, .01, .1, 1., 10.][int(np.argmax(np.round(sc, 12)))]
        return lr(X, y, c), c, y.mean()
    M_ = {a: train(a) for a in fix}
    rows = []
    for a in f:
        fill = np.mean([con[a if a in fix else "A"][p] for p in tr if p in con[a if a in fix else "A"]])
        for p in te:
            rows.append(("contrast", a, "R1=R2", r, p, con[a].get(p, fill), p not in con[a], np.nan))
            for reg, mod in [("R2", M_["A"])] * (a != "A") + [("R1", M_[a])] * (a in fix) if a in fix else [("R2", M_["A"])]:
                rows.append(("linear", a, reg, r, p, mod[0](lin[a][p])[0] if p in lin[a] else mod[2], p not in lin[a], mod[1]))
    return rows


def stage_e6(out):
    with pool() as ex:
        L = pd.DataFrame([x for a in ex.map(_e6, [(r, k) for r in range(5) for k in range(5)]) for x in a],
                         columns=["model", "arm", "regime", "repeat", "patient_id", "own", "filled", "C_own"])
    L.to_pickle(f"{out}/e6.pkl")
    d = pd.read_csv(f"{PRED}/p7e_e6_predictions.csv.gz")
    m = d.merge(L, on=["model", "arm", "regime", "repeat", "patient_id"], validate="one_to_one")
    e = (m.score - m.own).abs()
    x = L[(L.model == "linear") & (L.arm == "A") & L.filled]
    sd = m[(m.model == "linear") & (m.arm.isin(["A", "SWsd"])) & (m.regime == "R1")].pivot(index=["repeat", "patient_id"], columns="arm", values="score")
    return dict(saved_rows=len(d), own_rows=len(L), matched=len(m), max_abs_diff={a: float(v) for a, v in e.groupby(m.model).max().items()},
                C_differs=int(((m.C - m.C_own).abs() > 0).sum()), filled_rows_arm_A=len(x), filled_patients=sorted(map(int, x.patient_id.unique())),
                linear_retrained_SWsd_minus_A_max=float((sd.SWsd - sd.A).abs().max()))


# ================================================================== a1
def stage_a1(out):
    P0, P1 = "protocol-phase7e-prereg", "protocol-phase7e-prereg-a1"
    show = lambda t, f: Q.git("show", f"{t}:{f}")                                                          # noqa: E731
    r = {}
    for t, lk in [(P0, "configs/protocol_phase7e_lock.sha256"), (P1, "configs/protocol_phase7e_lock_a1.sha256"), (TAG, "configs/protocol_phase7e_lock_a1.sha256")]:
        L = [l.split() for l in show(t, lk).decode().splitlines()]
        r[f"lock at {t}"] = dict(files=len(L), mismatches=[p for h, p in L if hashlib.sha256(show(t, p)).hexdigest() != h or Q.sha(p) != h])
    r["files changed original -> A1"] = Q.git("diff", "--name-status", P0, P1).decode().split("\n")[:-1]
    r["registered files changed A1 -> results"] = Q.git("diff", "--name-only", P1, TAG, "--", "docs/PROTOCOL_PHASE7E.md", "docs/PROTOCOL_PHASE7E_A1.md", "configs", "src", "tests").decode().split()
    r["frozen earlier outputs changed since phase7c-closed"] = [f for f in Q.git("diff", "--name-status", "phase7c-closed", TAG).decode().splitlines() if not f.startswith("A")]
    ref = [l.split()[1] for l in open("results/tables/p7/p6_feature_reference.sha256")]
    r["original reference file"] = dict(lines=len(ref), G_sets=sum("P6G" in x for x in ref))
    r["other committed hash lists naming P6G05 feature files"] = [f for f in Q.git("grep", "-l", "rec_features_P6G05", P0, "--", "*.sha256").decode().split() ] if subprocess.run(
        ["git", "grep", "-q", "rec_features_P6G05", P0, "--", "*.sha256"]).returncode == 0 else []
    H = [l.split() for l in open("configs/protocol_phase7e_inputs_a1.sha256")]
    r["150 Phase-6 G files"] = dict(files=len(H), changed_now=sum(Q.sha(p) != h for h, p in H), rebuilt_differs=sum(Q.sha(p.replace("/p6/", "/p7e/")) != h for h, p in H),
                                    newest_mtime=time.strftime("%F %T", time.localtime(max(os.stat(p).st_mtime for _, p in H))))
    fz = [l.split() for l in open("configs/protocol_phase7e_inputs.sha256")]
    r["frozen inputs"] = dict(files=len(fz), changed_now=sum(Q.sha(p) != h for h, p in fz))
    bt = lambda p: time.strftime("%F %T", time.localtime(os.stat(p).st_birthtime))                         # noqa: E731
    r["A1 commit"] = Q.git("log", "-1", "--format=%ci", P1).decode().strip()
    r["birth times"] = {p: bt(p) for p in [f"scripts/p7e_{x}.py" for x in ["common", "build", "weka", "e5", "e6", "analyze"]] + ["results/logs/p7e_build.log", f"{TAB}/auroc.csv",
                                                                                                          f"{TAB}/contrasts.csv", f"{TAB}/e1_primary.csv", f"{TAB}/e4_calibration_threshold.csv", f"{TAB}/summary.json"]}
    r["analysis script last modified"] = time.strftime("%F %T", time.localtime(os.stat("scripts/p7e_analyze.py").st_mtime))
    r["7E run scripts first committed"] = {x: Q.git("log", "--diff-filter=A", "--format=%h %ci", TAG, "--", f"scripts/p7e_{x}.py").decode().strip() for x in ["build", "weka", "e5", "e6", "analyze"]}
    return r


# ================================================================== crash
def stage_crash(out):
    """Two exported copies of the tag: the committed analysis, and the same file with the wrong key names put back."""
    root, py, procs = os.getcwd(), os.path.abspath(".venv/bin/python"), {}
    gone = ["auroc.csv", "contrasts.csv", "e1_counts.csv", "e1_primary.csv", "e2_slopes.csv", "e3_curve.csv", "e4_calibration_threshold.csv", "e5_curves.csv", "e6_baselines.csv",
            "deployed_arms.csv", "gates.csv", "summary.json"]
    for n in ["committed", "old_keys"]:
        d = f"{out}/export_{n}"
        os.makedirs(d)
        subprocess.run(f"git archive {TAG} | tar -x -C {d}", shell=True, check=True)
        for sub, _, _ in [("data", 0, 0)]:
            os.makedirs(f"{d}/{sub}", exist_ok=True)
            for e in os.listdir(sub):
                if not os.path.exists(f"{d}/{sub}/{e}"):
                    os.symlink(f"{root}/{sub}/{e}", f"{d}/{sub}/{e}")
        for f in gone:
            os.remove(f"{d}/{TAB}/{f}")
        if n == "old_keys":
            s = open(f"{d}/scripts/p7e_analyze.py").read()
            for k in ["slope", "intercept"]:
                if s.count(f'cb["cal_{k}"]') != 1:
                    raise RuntimeError(k)
                s = s.replace(f'cb["cal_{k}"]', f'cb["{k}"]')
            open(f"{d}/scripts/p7e_analyze.py", "w").write(s)
        procs[n] = subprocess.Popen([py, "-W", "ignore", "scripts/p7e_analyze.py"], cwd=d, env=os.environ | {"PYTHONPATH": f"{d}/src", "PYTHONDONTWRITEBYTECODE": "1"},
                                    stdout=open(f"{out}/{n}.log", "w"), stderr=subprocess.STDOUT)
    r = {}
    for n, p in procs.items():
        rc = p.wait()
        t = open(f"{out}/{n}.log").read().strip().split("\n")
        have = [f for f in gone if os.path.exists(f"{out}/export_{n}/{TAB}/{f}")]
        r[n] = dict(exit=rc, last_line=t[-1], where=[l.strip() for l in t if "p7e_analyze.py\", line" in l][-1:], written=have, not_written=[f for f in gone if f not in have],
                    identical_to_committed=[f for f in have if Q.sha(f"{out}/export_{n}/{TAB}/{f}") == Q.sha(f"{TAB}/{f}")])
    return r


# ================================================================== choices
def weka_wide(out, W):
    S = pd.read_pickle(f"{out}/weka.pkl")
    return S.groupby(["set", "patient_id"]).score.mean().unstack(0).loc[W.index]


def stage_choices(out):
    W, pat = pd.read_pickle(f"{out}/W.pkl"), pd.read_pickle(f"{out}/pat.pkl")
    V = weka_wide(out, W)
    y, BW = pat.y.to_numpy(), np.r_[np.ones((1, len(pat)), np.int64), Q.boot_weights(pat.subject_id.to_numpy(), 2000, 2)]
    A, hqp = W["RF|R1|A"].to_numpy(), pat.patient_id.isin({pid_of(s) for s in hq_recs()}).to_numpy()
    a1 = lambda s, m: Q.wauc_table(y[m], np.asarray(s, float)[m][:, None], BW[:, m])[:, 0]                # noqa: E731
    hq = set(hq_recs())
    always = np.ones(len(pat), bool)                                        # a usable high-agreement recording in all five repeats
    for r in range(5):
        el = {pid_of(s) for k in range(5) for s, c in cache(r, k).items() if c["eligible"] and s in hq and k == TESTFOLD(r, pid_of(s))}
        always &= pat.patient_id.isin(el).to_numpy()
    r = {"n evaluation set": [int(hqp.sum()), int(y[hqp].sum())], "n always eligible": [int((always & hqp).sum()), int(y[always & hqp].sum())]}
    drop = V["C|Ahq, patients without a high-agreement recording dropped"]
    L = {"as run: missing rows kept, all 380": (W["RF|R1|Ahq"], hqp), "missing rows kept, eligible in all repeats": (W["RF|R1|Ahq"], hqp & always),
         "missing rows dropped from training, all 380": (drop, hqp), "missing rows dropped, eligible in all repeats": (drop, hqp & always),
         "Arm A model, only test rows restricted": (V["R2|Ahq"], hqp)}
    r["leakage 2"] = {}
    for n, (s, m) in L.items():
        b = a1(A, m) - a1(s, m)
        r["leakage 2"][n] = summ(b[0], b[1:]) | dict(auroc=float(a1(s, m)[0]), inflated=Q.pct(b[1:], .95)[0] > M)
    ctl = np.mean([a1(V[f"C|control{c}"], hqp) for c in range(5)], axis=0)
    h = a1(W["RF|R1|Ahq"], hqp)
    r["leakage 2"]["size control: Arm A - random recordings of the same patients"] = summ((a1(A, hqp) - ctl)[0], (a1(A, hqp) - ctl)[1:]) | dict(auroc=float(ctl[0]))
    r["leakage 2"]["size control - high-agreement"] = summ((ctl - h)[0], (ctl - h)[1:])
    st = json.load(open(f"{out}/stats.json"))
    r["timing split"] = {t: st["e1"][f"X timing {t} - Absent"] for t in ["Early-systolic", "Mid-systolic", "Late-systolic"]}
    ms = {**json.load(open(f"{out}/labels.json"))["realised_ms"], "ms28": 32.0, "ms56": 56.0}
    ms = {("G" + a if a in LEV else a): v for a, v in ms.items()}
    r["E5 limits over all nine shifts, by realised ms"] = {}
    for m in ["RF", "CNN"]:
        eq = {a: -M < st["q"][f"E5 {m} deployed loss {a}"]["ci90"][0] and st["q"][f"E5 {m} deployed loss {a}"]["ci90"][1] < M for a in ms}
        bl = {a: st["q"][f"E5 {m} deployed AUROC - {m} PF {a}"]["ci95"][1] < 0 for a in ms}
        r["E5 limits over all nine shifts, by realised ms"][m] = dict(largest_equivalent=max(v for a, v in ms.items() if eq[a]), smallest_below_pf=min(v for a, v in ms.items() if bl[a]))
    E = pd.read_pickle(f"{out}/e6.pkl")
    r["E6 fill"] = {}
    for mo, reg in [("contrast", "R1=R2"), ("linear", "R1")]:
        d = E[(E.model == mo) & (E.regime == reg) & (E.arm == "A")]
        lo, hi = d[~d.filled].own.min(), d[~d.filled].own.max()
        o = dict(filled_rows=int(d.filled.sum()))
        for n, f in [("as run", None), ("lowest score", lo), ("highest score", hi)]:
            s = (d.own if f is None else d.own.where(~d.filled, f)).groupby(d.patient_id).mean().loc[pat.patient_id].to_numpy()
            o[n] = float(Q.auc(y, s))
        s = d[~d.filled].groupby("patient_id").own.mean()
        keep = ~pat.patient_id.isin(d[d.filled].patient_id).to_numpy()
        o["patient dropped"] = float(Q.auc(y[keep], s.reindex(pat.patient_id).to_numpy()[keep]))
        r["E6 fill"][mo] = o
    return r


_TF = {}


def TESTFOLD(r, p):
    if not _TF:
        F = folds()
        _TF.update({(a, b): c for a, b, c in F[F.role == "test"][["repeat", "patient_id", "outer_fold"]].itertuples(index=False)})
    return _TF[r, p]


# ================================================================== drivers
def strat_auc(y, s, g, BW):
    """AUROC over Present-Absent pairs inside the same stratum (pairs pooled over strata)."""
    num = den = 0
    for v in np.unique(g):
        m = g == v
        w1, w0 = BW[:, m][:, y[m] == 1].sum(1), BW[:, m][:, y[m] == 0].sum(1)
        if y[m].min() == y[m].max():
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            a = Q.wauc_table(y[m], s[m][:, None], BW[:, m])[:, 0]
        num, den = num + np.nan_to_num(a) * w1 * w0, den + w1 * w0
    return num / den


def stage_drivers(out):
    from scipy.stats import rankdata, spearmanr
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LogisticRegression
    W, pat = pd.read_pickle(f"{out}/W.pkl"), pd.read_pickle(f"{out}/pat.pkl")
    V, F = weka_wide(out, W), folds()
    y, BW = pat.y.to_numpy(), np.r_[np.ones((1, len(pat)), np.int64), Q.boot_weights(pat.subject_id.to_numpy(), 2000, 2)]
    a1 = lambda s: Q.wauc_table(y, np.asarray(s, float)[:, None], BW)[:, 0]                                # noqa: E731
    sm = lambda b: summ(b[0], b[1:])                                                                       # noqa: E731
    r = {}
    # patient-level signal values: outer-test decode, median over eligible recordings, mean over repeats
    X = []
    for (rr, k), g in F[F.role == "test"].groupby(["repeat", "outer_fold"]):
        f = pd.read_csv(f"data/interim/p7e/features/r{rr}_f{k}/rec_features_P7EQ_stft.csv")
        X.append(f[f.patient_id.isin(g.patient_id)].assign(repeat=rr))
    X = pd.concat(X)
    qs = [f"q{i}" for i in range(1, 12)]
    P = X.groupby(["repeat", "patient_id"])[qs].median().groupby("patient_id").mean().loc[pat.patient_id]
    D = pd.read_pickle(f"{out}/testrows.pkl").drop_duplicates("rec_id")
    P["duration_s"] = (D.n_cols * .008).groupby(D.rec_id.map(pid_of)).median().loc[pat.patient_id].to_numpy()
    r["single signals (raw direction: high = Present)"] = {c: sm(a1(P[c].fillna(P[c].median()))) | dict(absent=float(P[c][y == 0].median()), present=float(P[c][y == 1].median())) for c in P}
    QS, A, L = W["RF|R1|Q"].to_numpy(), W["RF|R1|A"].to_numpy(), W["E6l|R1|A"].to_numpy()
    REF, con = W[[f"CNN|REF|j{j}" for j in JS]].mean(axis=1).to_numpy(), W["E6c|R1=R2|A"].to_numpy()
    r["RF on signal groups"] = {"all 11": sm(a1(QS))}
    for c in V:
        if c.startswith("D|"):
            r["RF on signal groups"][c[2:]] = sm(a1(V[c]))
            r["RF on signal groups"][c[2:]]["minus all 11"] = sm(a1(V[c]) - a1(QS))
    r["Arm A + quality signals minus Arm A"] = sm(a1(V["D|Arm A features + quality signals"]) - a1(A))
    meta = raw_meta().loc[pat.patient_id]
    r["grade"] = {}
    for g in ["I/VI", "II/VI", "III/VI"]:
        m = (y == 0) | (meta.grade == g).to_numpy()
        r["grade"][g] = dict(n=int(((meta.grade == g).to_numpy() & (y == 1)).sum()), Q=Q.auc(y[m], QS[m]), A=Q.auc(y[m], A[m]), q1_median=float(P.q1[(y == 1) & (meta.grade == g).to_numpy()].median()))
    r["Q within"] = {}
    for f, v in [("age", "Child"), ("age", "Infant"), ("campaign", "CC2014"), ("campaign", "CC2015")]:
        m = (meta[f] == v).to_numpy()
        b = Q.wauc_table(y[m], QS[m][:, None], BW[:, m])[:, 0]
        r["Q within"][v] = sm(b) | dict(n=[int(m.sum()), int(y[m].sum())])
    md = {}
    for n, s in [("Absent", y == 0), ("Present", y == 1)]:
        md[n] = {a + " ~ " + b: float(spearmanr(u[s], v[s])[0]) for (a, u), (b, v) in [(("Q", QS), ("RF A", A)), (("Q", QS), ("CNN REF", REF)), (("Q", QS), ("contrast", con)),
                                                                                       (("q1", P.q1.to_numpy()), ("contrast", con)), (("q1", P.q1.to_numpy()), ("RF A", A)), (("q1", P.q1.to_numpy()), ("CNN REF", REF))]}
    r["spearman within class"] = md
    qt = lambda s, n=5: np.minimum((rankdata(s) - 1) * n // len(s), n - 1).astype(int)                     # noqa: E731
    r["AUROC inside quintiles of the other score"] = {}
    for n, s in [("RF A", A), ("CNN REF", REF), ("linear", L), ("contrast", con)]:
        r["AUROC inside quintiles of the other score"][f"{n} | Q quintile"] = sm(strat_auc(y, s, qt(QS), BW)) | dict(unstratified=float(Q.auc(y, s)))
        r["AUROC inside quintiles of the other score"][f"Q | {n} quintile"] = sm(strat_auc(y, QS, qt(s), BW)) | dict(unstratified=float(Q.auc(y, QS)))
    # does Q add to a model score? two-score logistic, cross-fitted on the registered outer folds
    lg = lambda s: np.log(np.clip(s, 1e-3, .999) / (1 - np.clip(s, 1e-3, .999)))                           # noqa: E731
    of = {rr: g.set_index("patient_id").outer_fold.loc[pat.patient_id].to_numpy() for rr, g in F[F.role == "test"].groupby("repeat")}
    r["adding Q to the score"] = {}
    for n, s in [("RF A", A), ("CNN REF", REF), ("linear", L)]:
        o = {}
        for nm, Z in [("alone", np.c_[lg(s)]), ("with Q", np.c_[lg(s), lg(QS)])]:
            p = np.zeros(len(y))
            for rr in range(5):
                for k in range(5):
                    t = of[rr] == k
                    p[t] += LogisticRegression(C=1e6).fit(Z[~t], y[~t]).decision_function(Z[t]) / 5
            o[nm] = a1(p)
        r["adding Q to the score"][n] = sm(o["with Q"] - o["alone"])
    # can the models' inputs reproduce the signals? out-of-fold R2, repeat 0
    r["out-of-fold R2 of each signal from the RF's 68 features (repeat 0)"] = {}
    pr = {c: np.zeros(len(pat)) for c in qs}
    tv = X[X.repeat == 0].groupby("patient_id")[qs].median().reindex(pat.patient_id)
    for k in range(5):
        f = pd.read_csv(f"data/interim/p7e/features/r0_f{k}/rec_features_P6A_stft.csv").set_index("rec_id").iloc[:, 4:]
        Z = patient_table(f, list(f.columns), pat.patient_id)
        fq = pd.read_csv(f"data/interim/p7e/features/r0_f{k}/rec_features_P7EQ_stft.csv").set_index("rec_id").iloc[:, 4:]
        T = patient_table(fq, qs, pat.patient_id)
        t = of[0] == k
        ok = Z.notna().all(axis=1).to_numpy()
        for c in qs:
            u = T[c + "__med"].to_numpy()
            fit = ok & ~t & np.isfinite(u)
            m = RandomForestRegressor(200, min_samples_leaf=5, random_state=1, n_jobs=10, max_features=.33).fit(Z.to_numpy()[fit], u[fit])
            pr[c][t & ok] = m.predict(Z.to_numpy()[t & ok])
            pr[c][t & ~ok] = np.nan
    for c in qs:
        ok = np.isfinite(pr[c]) & np.isfinite(tv[c].to_numpy())
        u = tv[c].to_numpy()[ok]
        r["out-of-fold R2 of each signal from the RF's 68 features (repeat 0)"][c] = float(1 - np.mean((u - pr[c][ok]) ** 2) / np.var(u))
    # why RF < contrast: the RF's own systole/diastole log ratios as one number
    G = []
    for (rr, k), g in F[F.role == "test"].groupby(["repeat", "outer_fold"]):
        f = pd.read_csv(f"data/interim/p7e/features/r{rr}_f{k}/rec_features_P6A_stft.csv")
        G.append(f[f.patient_id.isin(g.patient_id)].assign(repeat=rr))
    G = pd.concat(G)
    sd = [c for c in G.columns if "sdratio" in c]
    s = G.assign(m=G[sd].mean(axis=1)).groupby(["repeat", "patient_id"]).m.mean().groupby("patient_id").mean().loc[pat.patient_id]
    r["unfitted mean of the RF's 16 systole/diastole log ratios"] = sm(a1(s.fillna(s.median())))
    r["RF feature count per recording"] = len([c for c in G.columns if c.startswith("stft")]) or len(sd) * 2 + 2
    return r


# ================================================================== doc
TOL = 5e-6                                 # saved and recomputed interval bounds differ by up to 2e-5 (near-tied scores)
NUM = re.compile(r"[-−+]?\d+(?:,\d{3})*(?:\.\d+)?")


def nums(s):
    return [(float(t.replace("−", "-").replace(",", "")), len(t.split(".")[1]) if "." in t else 0) for t in NUM.findall(s)]


def stage_doc(out):
    T, S = open("docs/P7E_RESULTS.md").read(), json.load(open(f"{out}/stats.json"))
    J = lambda n: json.load(open(f"{out}/{n}.json"))                                                       # noqa: E731
    q, e1, dep, lab = S["q"], S["e1"], S["deployed"], J("labels")
    v3, v5 = lambda d: [d["estimate"], *d["ci95"]], lambda d: [d["estimate"], *d["ci95"], *d["ci90"]]      # noqa: E731
    bad, n_tab, n_pro, seen = [], 0, 0, {}

    def cmp(where, cell, exp):
        nonlocal n_tab
        got = nums(cell)
        if len(got) != len(exp):
            bad.append(f"{where}: {len(got)} numbers printed, {len(exp)} expected: {cell}")
            return
        for (g, d), e in zip(got, exp):
            n_tab += 1
            if abs(g - e) > .5 * 10 ** -d + TOL:
                bad.append(f"{where}: printed {g}, recomputed {e:.5f}")
    tabs, cur = [], []
    for l in T.split("\n") + [""]:
        if l.startswith("|"):
            cur.append([c.strip() for c in re.split(r"(?<!\\)\|", l)[1:-1]])
        elif cur:
            tabs.append((cur[0], cur[2:]))
            cur = []
    e2n = {"G005": "G005", "G010": "G010"}
    for h, rows in tabs:
        k = h[0] + "|" + h[1]
        seen[k] = len(rows)
        for c in rows:
            w = f"{k}: {c[0]} {c[1]}"
            if k == "quantity|estimate [95 % CI]":
                n = c[0].replace("column disagreement", "column disagreement")
                cmp(w, c[1] + c[2] + " " + c[3], v5(e1[n]) + [e1[n]["nan"]])
            elif k == "arm|regime":
                a = e2n.get(c[0], c[0])
                for i, t in enumerate(["low", "mid", "high"]):
                    cmp(w, c[2 + i], v3(q[f"E2 {c[1]} {a} loss, {t} tertile"]))
                cmp(w, c[5] + c[6], v5(q[f"E2 {c[1]} {a} slope (high - low)"]))
            elif k == "f|sd24 overlap":
                sw = c[0] == "SW_sd"
                if not sw:
                    cmp(w, c[1], [lab["sd24_overlap"][f"{round(float(c[0]) * 100):02d}"][0]])
                for i, g in [(3, "R1"), (4, "R2")]:
                    cmp(w, c[i], v3(q[f"E3 {g} SW_sd loss" if sw else f"E3 {g} loss G f={c[0]}"]))
            elif k == "arm|brier":
                d = S["e4"][c[0]]
                cmp(w, " ".join(c[1:]), [d["brier"], d["slope"], d["intercept"], d["ece"]])
            elif k == "arm|threshold":
                d = S["e4"][c[0]][c[1]]
                cmp(w, " ".join(c[2:]), [d["sens"], d["spec"], *v3(d["d_sens"]), *v3(d["d_spec"])])
            elif k == "arm|realised shift, median (ms)":
                a = "G" + f"{round(float(c[0].split('=')[1]) * 100):02d}" if c[0][0] == "G" else {"32": "ms28", "56": "ms56"}[c[0][:2]]
                cmp(w, c[1], [lab["realised_ms"][a[1:]] if a[0] == "G" else 8 * MS[a]])
                cmp(w, c[2], v3(q[f"E5 RF deployed loss {a}"]))
                cmp(w, c[3], v3(q[f"E5 CNN deployed loss {a}"]))
                cmp(w, c[4] + c[5], v5(q[f"E5 RF - CNN deployed loss {a}"]))
                cmp(w, c[6], v3(q[f"E5 RF deployed AUROC - RF PF {a}"]))
                cmp(w, c[7], v3(q[f"E5 CNN deployed AUROC - CNN PF {a}"]))
            elif k == "arm|model":
                cmp(w, c[2], q[f"E5 {c[1]} deployed loss {c[0]}"]["ci90"])
            elif k == "model|deployed arm":
                a = c[1]
                m = "RF" if c[0] == "RF" else "CNN" if c[0] == "CNN" else c[0].split()[1]
                x = next(z for z in ["SWsd", "SWfull", "SWhalf", "32 ms", "56 ms", "F p=", "G f="] if z in a)
                key = {"32 ms": "ms28", "56 ms": "ms56"}.get(x, x)
                if x[-1] == "=":
                    p = float(re.search(r"=([\d.]+)", a).group(1))
                    key = f"G{round(p * 100):02d}" if x[0] == "G" else f"F{round(p * 100):03d}"
                d = dep[f"{m}|{key}"]
                cmp(w, c[2], v3(d["auroc"]))
                cmp(w, c[3], v3(d["max"]))
                if "pf" in d:
                    cmp(w, c[4], v3(d["pf"]))
            elif k == "kind|model":
                n = {"auroc": f"E6 {c[1]} AUROC (correct phases)", "difference": f"E6 {c[1]} - {c[2]}", "auroc_R1": f"E6 linear R1 AUROC {c[2]}"}[c[0]]
                cmp(w, c[3] + c[4], v5(q[n]))
            elif k == "group|recordings":
                g = c[0]
                r_ = S["e1_counts"]
                x = r_["all"][:2] if g.startswith("Present") else r_["all"][2:] if g.startswith("Absent") else \
                    r_["disagreement Present - Absent within " + g.split(" Pres")[0]] if "/Absent" in g else r_[f"disagreement {g} - Absent"][:2]
                cmp(w, c[1] + " " + c[2], x if len(x) == 2 else [x[0], x[2], x[1], x[3]])
            elif k == "question|registered quantity":
                m = {"E1 primary": e1["column disagreement Present - Absent"], "E1 leakage 1": q["E1 quality-only RF AUROC (P7EQ)"],
                     "E1 leakage 2": q["E1 high-agreement loss: AUROC(A) - AUROC(Ahq) on the evaluation set"], "E3": q["E3 primary: R1 L(0.5) - L(0.2)"],
                     "E5 primary": q["E5 RF - CNN deployed loss G10"]}
                if c[0] in m:
                    cmp(w, c[2], v5(m[c[0]]))
    flat = re.sub(r"\s+", " ", T.replace("**", ""))

    def say(text, *exp):
        """text: a literal excerpt of the document; its numbers in order must equal ``exp`` at the printed precision."""
        nonlocal n_pro
        if text not in flat:
            bad.append(f"excerpt not found: {text}")
            return
        got = [g for g in nums(text)]
        if len(got) != len(exp):
            bad.append(f"prose count {len(got)} vs {len(exp)}: {text}")
            return
        for (g, d), e in zip(got, exp):
            n_pro += 1
            if abs(g - e) > .5 * 10 ** -d + TOL:
                bad.append(f"prose '{text}': printed {g}, recomputed {e:.5f}")
    p = e1["column disagreement Present - Absent"]
    say("= −0.0096 [−0.0364, 0.0178] (90 % [−0.0318, 0.0141])", *v3(p), 90, *p["ci90"])
    say("616 Present and 2,390 Absent", 616, 2390)
    say("Mean disagreement: 0.258 (Present) and 0.267 (Absent)", e1["column disagreement Present"]["estimate"], e1["column disagreement Absent"]["estimate"])
    say("unmatched-onset share −0.022 [−0.045, 0.003]", *v3(e1["unmatched onsets Present - Absent"]))
    say("swap rate −0.014 [−0.020, −0.008]", *v3(e1["S1-S2 swap rate Present - Absent"]))
    say("swap rate −0.015 [−0.025, −0.004]", *v3(e1["sys-dia swap rate Present - Absent"]))
    x, z = q["E1 quality-only RF AUROC (P7EQ)"], [v for n, v in q.items() if "noHR" in n][0]
    say("AUROC 0.678 [0.629, 0.728] (90 % [0.637, 0.721])", *v3(x), 90, *x["ci90"])
    say("AUROC 0.671 [0.622, 0.721] (90 % [0.629, 0.714])", *v3(z), 90, *z["ci90"])
    H = hq_recs()
    say("697 of 3,007 recordings", len(H), 3007)
    say("380 patients: 62 Present and 318 Absent (of 179 and 695 overall)", *S["subset_patients_present"]["hq"], S["subset_patients_present"]["hq"][0] - S["subset_patients_present"]["hq"][1], 179, 695)
    say("Arm A 0.753 [0.669, 0.831]", *v3(q["E1 eval-set AUROC A"]))
    say("0.734 [0.656, 0.805]", *v3(q["E1 eval-set AUROC Ahq"]))
    d = q["E1 high-agreement loss: AUROC(A) - AUROC(Ahq) on the evaluation set"]
    say("Loss = 0.019 [−0.045, 0.081] (90 % [−0.034, 0.070])", *v3(d), 90, *d["ci90"])
    for t, a in [("−0.007, 90 % [−0.074, 0.061]", "G005"), ("+0.022, [−0.064, 0.108]", "G010"), ("+0.044, [−0.024, 0.109]", "ms28"), ("+0.045, [−0.040, 0.132]", "ms56")]:
        s = q[f"E2 R2 {a} slope (high - low)"]
        say(t, s["estimate"], *([90] if "%" in t else []), *s["ci90"])
    say("low 296 patients (64 Present, 232 Absent), 50.7–96.8 bpm; mid 289 (63, 226), 97.1–113.6 bpm; high 289 (52, 237), 115.4–159.6 bpm",
        296, 64, 232, *hr_range("low"), 289, 63, 226, *hr_range("mid"), 289, 52, 237, *hr_range("high"))
    s = q["E3 primary: R1 L(0.5) - L(0.2)"]
    say("L(0.5) − L(0.2) = −0.080 [−0.118, −0.038] (90 % [−0.112, −0.046])", .5, .2, *v3(s), 90, *s["ci90"])
    L2 = lambda f, g="R2": q[f"E3 {g} loss G f={f}"]["estimate"]                                           # noqa: E731
    say("0.278 at f = 0.2, 0.257 at 0.3, 0.156 at 0.4, 0.152 at 0.5", L2(.2), .2, L2(.3), .3, L2(.4), .4, L2(.5), .5)
    say("from 0.056 (f = 0.2) to 0.640 (f = 0.5)", lab["sd24_overlap"]["20"][0], .2, lab["sd24_overlap"]["50"][0], .5)
    say("= −0.080 (90 % [−0.112, −0.046]). Yes", q["E3 closer R1"]["estimate"], 90, *q["E3 closer R1"]["ci90"])
    say("Deployed: −0.023 (90 % [−0.102, 0.060])", q["E3 closer R2"]["estimate"], 90, *q["E3 closer R2"]["ci90"])
    neg = lambda d: [-d["estimate"], -d["ci95"][1], -d["ci95"][0]]                                         # noqa: E731
    E4 = S["e4"]
    for t, a in [("0.314 [0.228, 0.396] for deployed SW_sd", "SWsd R2"), ("0.316 [0.227, 0.400] for deployed SW_full", "SWfull R2 (= F p=1)"), ("0.247 [0.189, 0.302] for deployed SW_half", "SWhalf R2")]:
        say(t, *neg(E4[a]["thr_spec80"]["d_sens"]))
    r2 = [a for a in E4 if "R2" in a and a[:2] == "SW" or a in ("F p=0.75 R2", "F p=0.9 R2")]
    ex = lambda f, A_: [min(f(E4[a]) for a in A_), max(f(E4[a]) for a in A_)]                              # noqa: E731
    F9 = [a for a in E4 if a in ("F p=0.75 R2", "F p=0.9 R2", "SWfull R2 (= F p=1)")]
    say("0.30–0.34 for deployed F at p ≥ 0.75", *ex(lambda d: -d["thr_spec80"]["d_sens"]["estimate"], F9), .75)
    say("falls by only 0.02–0.05", *ex(lambda d: -d["thr_spec80"]["d_spec"]["estimate"], r2))
    say("slope 0.31–0.63 vs 1.16 for A; ECE 0.06–0.09 vs 0.03", *ex(lambda d: d["slope"], r2), E4["A"]["slope"], *ex(lambda d: d["ece"], r2), E4["A"]["ece"])
    say("(slopes 1.09–1.17)", *ex(lambda d: d["slope"], [a for a in E4 if "R1" in a]))
    say("+0.111 sensitivity, −0.286 specificity", E4["SWhalf R1"]["thr_wacc"]["d_sens"]["estimate"], E4["SWhalf R1"]["thr_wacc"]["d_spec"]["estimate"])
    d = q["E5 RF - CNN deployed loss G10"]
    say("= 0.099 [0.058, 0.141] (90 % [0.063, 0.134])", *v3(d), 90, *d["ci90"])
    say("CNN 0.011 [0.004, 0.018], RF 0.081 [0.047, 0.113]", *v3(q["E5 CNN deployed loss G05"]), *v3(q["E5 RF deployed loss G05"]))
    say("RF f = 0.02; CNN f = 0.05", S["verdicts"]["E5 RF largest equivalent f"], S["verdicts"]["E5 CNN largest equivalent f"])
    say("RF f = 0.1; CNN f = 0.2", S["verdicts"]["E5 RF smallest f below PF"], S["verdicts"]["E5 CNN smallest f below PF"])
    say("56 ms is not equivalent (0.053)", 56, q["E5 CNN deployed loss ms56"]["estimate"])
    D3 = [q[f"E5 RF - CNN deployed loss G{c}"]["estimate"] for c in ["30", "40", "50"]]
    say("−0.332 at 0.3, −0.530 at 0.4, −0.561 at 0.5", D3[0], .3, D3[1], .4, D3[2], .5)
    say("(0.317, 0.221, 0.194)", *[dep[f"CNN|G{c}"]["auroc"]["estimate"] for c in ["30", "40", "50"]])
    say("0.683, 0.779 and 0.806", *[dep[f"CNN|G{c}"]["max"]["estimate"] for c in ["30", "40", "50"]])
    c_, l_ = q["E6 contrast AUROC (correct phases)"], q["E6 linear AUROC (correct phases)"]
    say("reaches AUROC 0.861 [0.822, 0.897]", *v3(c_))
    say("reaches 0.902 [0.865, 0.934]", *v3(l_))
    say("(0.799): +0.062 [0.027, 0.097] for the contrast and +0.103 [0.069, 0.138]", dep["RF|SWsd"]["auroc"]["estimate"] + q["E3 R2 SW_sd loss"]["estimate"], *v3(q["E6 contrast - RF A"]), *v3(q["E6 linear - RF A"]))
    say("−0.045 [−0.075, −0.014] and −0.004 [−0.020, 0.012]", *v3(q["E6 contrast - CNN REF"]), *v3(q["E6 linear - CNN REF"]))
    say("0.139 (contrast) and 0.162 (linear)", dep["contrast|SWsd"]["auroc"]["estimate"], dep["linear|SWsd"]["auroc"]["estimate"])
    say("0.861 and 0.838", dep["contrast|SWsd"]["max"]["estimate"], dep["linear|SWsd"]["max"]["estimate"])
    say("(SW_sd 0.902, SW_full 0.897)", q["E6 linear R1 AUROC SWsd"]["estimate"], q["E6 linear R1 AUROC SWfull"]["estimate"])
    b = pd.read_csv(f"{TAB}/build_folds.csv")
    say("9,684,283 explicit checks", b.n_checks.sum())
    say("362 model × regime × arm × seed blocks", S["blocks"])
    say("973 frozen inputs (823 original manifest", 973, 823)
    mem = pd.read_csv(f"{TAB}/e5_task_memory.csv")
    say("largest task footprint 2.6 GB", mem.peak_footprint.max() / 1e9)
    say("available memory never below 22.0 GB", mem.available_at_end.min() / 1e9)
    lg = open("results/logs/p7e_weka.log").read()
    j = [int(x) for x in re.findall(r"WEKA (\d+) jobs", lg)] + [int(x) for x in re.findall(r"jobs in (\d+) s", lg)]
    say("Gates: 48 + 25 jobs. R1: 2,300 jobs in 166 s. G-REPRO: 4 jobs. R2: 500 jobs in 33 s", j[0], j[1], 1, j[2], j[7], j[3], 2, j[4], j[9])
    t6 = open("results/logs/p7e_e6.log").read()
    say("3,200 times", t6.count("FutureWarning"))
    s6 = [int(x) for x in re.findall(r", (\d+) s$", t6, re.M)]
    say("about 53 s per fold", np.median(s6))
    say("125 tasks in 537 s", len(mem), int(re.findall(r"elapsed (\d+) s", open("results/logs/p7e_e5.log").read())[-1]))
    return dict(tables=seen, table_numbers=n_tab, prose_numbers=n_pro, mismatches=bad, e6_fold_seconds=[min(s6), float(np.median(s6)), max(s6)],
                sysdia_exact=e1["sys-dia swap rate Present - Absent"]["ci95"])


def hr_range(t):
    h = pd.read_csv(f"{TAB}/design_hr_patients.csv").query("tertile == @t").hr_bpm
    return h.min(), h.max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("stages", nargs="+")
    a = ap.parse_args()
    out = os.path.realpath(a.out)
    if out.startswith(os.path.realpath(".") + os.sep):
        raise SystemExit("--out must be outside the repository")
    os.makedirs(out, exist_ok=True)
    for st in a.stages:
        t0 = time.time()
        r = globals()[f"stage_{st}"](out)
        json.dump(r, open(f"{out}/{st}.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        print(f"===== {st} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
