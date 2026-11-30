"""Phase-7A analysis (docs/PROTOCOL_PHASE7A.md 3-5 + amendment P7A-A1).

Verifies the governing lock, then the gates BEFORE any outcome number: build gates (G1, byte identity G-F0/F50/F100/
D100, invariants and G-PF from results/logs/p7_build_folds.csv and results/tables/p7/gate_bytes.csv), G-HALF (R1 and
R2 predictions of P7F050k<seed>_<rep> == committed P6SWhalfk<seed>_<rep>), G-R2 (R2 test arm A == P6A R1), G-KEYS. If a
gate fails only results/tables/p7/gate.csv is written and the script exits. Then one joint subject bootstrap per
classifier x representation (subject_bootstrap, 2000, seed 2) over every set (R1, R2, PF, descriptive W and Phase-5 C),
gate G-P6 (Phase-6 arms reproduce results/tables/p6/auroc.csv), and every registered estimand.
Sources: dose 0 = P6A; F at 0.5 = P6SWhalfk<seed>; F at 1.0 = P6SWfull; D at 1.0 = P6SWsd (committed Phase-6
predictions, valid after the byte-identity gates); new doses and PF from results/predictions/p7_r{1,2}_predictions.csv.
usage: .venv/bin/python scripts/p7_analyze.py -> results/tables/p7/{gate,auroc,contrasts,curves,per_seed,pf_contrasts,
       threshold_metrics,calibration,coverage,pair_types}.csv, results/logs/p7_analysis.json, results/figures/p7_dose_response.png
"""
import hashlib
import json
import sys
import multiprocessing as mp

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

CONFIG = "configs/protocol_phase7a.json"
_c = json.load(open(CONFIG))
for _line in open(_c["governing"]["lock_file"]):
    _h, _p = _line.split()
    if hashlib.sha256(open(_p, "rb").read()).hexdigest() != _h:
        raise SystemExit(f"protocol lock mismatch: {_p}")
CFG = json.load(open(CONFIG))

from ec418.evaluation import p7_estimands as M
from ec418.evaluation.metrics import subject_bootstrap
from ec418.features import convention_mix_p7 as C

AS, D_, O = CFG["assignment"], CFG["data"], CFG["outputs"]
SEEDS, INTER = AS["seeds"], AS["intermediate_doses"]
NEW = CFG["estimands"]["primary"]["new_doses"]
WPRIM = CFG["estimands"]["primary"]["weights"]
if len(WPRIM) != len(NEW) or not np.isclose(sum(WPRIM), 1.0):
    raise SystemExit("primary weights do not match the primary doses")
WTRAP = np.array(CFG["estimands"]["secondary_trapezoid"]["weights"])
if not np.allclose(WTRAP, M.trapezoid_weights(INTER)) or NEW != [0.1, 0.25, 0.75, 0.9]:
    raise SystemExit("estimand weights or doses differ from the locked helpers")
CURVE = INTER + [1.0]
REPS = [CFG["representations"]["primary"]] + CFG["representations"]["secondary"]
CLFS = [CFG["classifiers"]["decides"]] + CFG["classifiers"]["descriptive"]
PCLF, PREP = CLFS[0], REPS[0]
NB, BSEED = CFG["bootstrap"]["n_boot"], CFG["bootstrap"]["seed"]
MARGIN = CFG["margin"]
KEY = ["patient_id", "subject_id", "y"]
GKEY = ["patient_id", "clf", "repeat", "fold"]
OUTT = "results/tables/p7"
FT = pd.read_csv(D_["folds"])
N_PAT, N_REP = FT.patient_id.nunique(), FT.repeat.nunique()

rd = lambda p: pd.read_csv(p)
p6r1, p6r2 = rd(D_["p6_r1_predictions"]), rd(D_["p6_r2_predictions"])
p7r1, p7r2 = rd(O["r1_predictions"]), rd(O["r2_predictions"])
p5, e1 = rd(D_["p5_predictions"]), rd(D_["e1_predictions"])
code = C.dose_code

# ================================================================== gates (no outcome number before they pass)
# Build checks (post-results hardening, docs/P7A_AUDIT.md finding 3): the build must have exited 0 and every P7 feature
# file on disk must match the committed hash manifest. Silent on success (the analysis log is unchanged); the result is
# written to results/tables/p7/gate_build_checks.csv.
_blog = [l.strip() for l in open("results/logs/p7_build.log") if l.strip()]
_man = [l.split() for l in open(O["feature_hashes"]) if l.strip()]
_bad = [p for h, p in _man if hashlib.sha256(open(p, "rb").read()).hexdigest() != h]
_n_exp = 25 * len(CFG["representations"]["secondary"] + [CFG["representations"]["primary"]]) * (1 + 2 * 25 + 3)
_bc = pd.DataFrame([dict(check="build log ends with 'exit 0'", passed=_blog[-1] == "exit 0", value=_blog[-1]),
                    dict(check="feature-hash manifest: files and hashes", passed=len(_man) == _n_exp and not _bad,
                         value=f"{len(_man) - len(_bad)}/{len(_man)} match; expected {_n_exp} files")])
_bc.to_csv("results/tables/p7/gate_build_checks.csv", index=False)
if not _bc.passed.all():
    print(_bc.to_string(index=False))
    raise SystemExit("BUILD CHECK FAILED: no outcome number is computed (results/tables/p7/gate_build_checks.csv)")
gates = []


def compare(a, b):
    a, b = a.sort_values(GKEY).reset_index(drop=True), b.sort_values(GKEY).reset_index(drop=True)
    ok = (len(a) == len(b) == N_PAT * N_REP * a.clf.nunique() and a[GKEY].equals(b[GKEY]) and (a.y.values == b.y.values).all()
          and not a.duplicated(GKEY).any() and a[["score", "thr_spec80", "thr_wacc"]].notna().all().all())
    md = {c: float(np.max(np.abs(a[c].values - b[c].values))) if ok else np.nan for c in ["score", "thr_spec80", "thr_wacc"]}
    ok = ok and all(v == 0.0 for v in md.values())
    return ok, md


bf = rd(O["build_folds"])
gb = rd("results/tables/p7/gate_bytes.csv")
gates.append(dict(gate="G1", detail="detector max abs diff vs E4", passed=bool(bf.gate_pass.all() and len(bf) == 25),
                  value=float(bf.detector_max_abs_diff_vs_e4.max())))
for g_, pref in [("G-F0", "P7A"), ("G-F50", "P7F050"), ("G-F100", "P7F100"), ("G-D100", "P7D100")]:
    sub = gb[gb.set.str.startswith(pref)]
    n_exp = 25 * len(REPS) * (5 if pref == "P7F050" else 1)
    gates.append(dict(gate=g_, detail="feature files byte-identical to Phase 6", passed=bool(len(sub) == n_exp and sub.identical.all()),
                      value=f"{int(sub.identical.sum())}/{n_exp}"))
gates.append(dict(gate="invariants+G-PF", detail="explicit checks in scripts/p7_run.py (any failure aborts the build)",
                  passed=bool(len(bf) == 25 and (bf.n_invariant_checks > 0).all()), value=int(bf.n_invariant_checks.sum())))
for rep in REPS:
    for s in SEEDS:
        for reg, a_df, b_df in [("R1", p7r1, p6r1), ("R2", p7r2, p6r2)]:
            ok, md = compare(a_df[a_df.set == f"P7F050k{s}_{rep}"], b_df[b_df.set == f"P6SWhalfk{s}_{rep}"])
            gates.append(dict(gate="G-HALF", detail=f"{reg} P7F050k{s}_{rep} vs P6SWhalfk{s}_{rep}", passed=ok, value=json.dumps(md)))
    ok, md = compare(p7r2[p7r2.set == f"P7A_{rep}"], p6r1[p6r1.set == f"P6A_{rep}"])
    gates.append(dict(gate="G-R2", detail=f"R2 test arm P7A_{rep} vs P6A_{rep} R1", passed=ok, value=json.dumps(md)))
ref_keys = p6r1[p6r1.set == f"P6A_{PREP}"].sort_values(GKEY)[GKEY + ["subject_id", "y"]].reset_index(drop=True)
nk = 0
for reg, df in [("R1", p7r1), ("R2", p7r2)]:
    for (s, cl), g in df.groupby(["set", "clf"]):
        k_ = g.sort_values(GKEY)[GKEY + ["subject_id", "y"]].reset_index(drop=True)
        r_ = ref_keys[ref_keys.clf == cl].reset_index(drop=True)   # classifier-matched reference (deviation 1)
        ok = len(g) == N_PAT * N_REP and k_.equals(r_[k_.columns]) and g.score.notna().all() and not g.duplicated(GKEY).any()
        nk += 1
        if not ok:
            gates.append(dict(gate="G-KEYS", detail=f"{reg} {s} {cl}", passed=False, value=""))
exp_r1 = {f"{n}_{rep}" for rep in REPS for n in [C.set_name("F", p, s) for p in INTER for s in SEEDS]
          + [C.set_name("D", p, s) for p in INTER for s in SEEDS] + ["P7PF"]}
exp_r2 = {f"{n}_{rep}" for rep in REPS for n in [C.set_name("F", p, s) for p in INTER for s in SEEDS]
          + [C.set_name("D", p, s) for p in INTER for s in SEEDS] + ["P7A"]}
okset = set(p7r1.set) == exp_r1 and set(p7r2.set) == exp_r2 and set(p7r1.clf) == set(CLFS) == set(p7r2.clf)
gates.append(dict(gate="G-KEYS", detail=f"{nk} set x classifier x regime blocks; expected set lists", passed=okset and
                  not any(g["gate"] == "G-KEYS" and not g["passed"] for g in gates), value=nk))
G = pd.DataFrame(gates)
G.to_csv(f"{OUTT}/gate.csv", index=False)
if not G.passed.all():
    print(G[~G.passed].to_string(index=False))
    raise SystemExit("GATE FAILED: no outcome number is computed (results/tables/p7/gate.csv)")
print(f"all pre-analysis gates pass ({len(G)} rows)")


# ================================================================== wide table and joint bootstrap
def cols(rep):
    c = [("R1:A", p6r1, f"P6A_{rep}"), ("R2:A", p6r2, f"P6A_{rep}")]
    for reg, n6, n7 in [("R1", p6r1, p7r1), ("R2", p6r2, p7r2)]:
        for fam in ["F", "D"]:
            for p in INTER:
                for s in SEEDS:
                    src = (n6, f"P6SWhalfk{s}_{rep}") if (fam == "F" and p == 0.5) else (n7, f"{C.set_name(fam, p, s)}_{rep}")
                    c.append((f"{reg}:{fam}{code(p)}k{s}", *src))
            c.append((f"{reg}:{fam}100", n6, f"P6SW{'full' if fam == 'F' else 'sd'}_{rep}"))
    c.append(("R1:PF", p7r1, f"P7PF_{rep}"))
    c.append(("X:W", e1, "W_stft" if rep == "stft" else "W_wpd_db4"))
    c.append(("X:C_P5", p5, f"P5C_{rep}"))
    return c


def wide(clf, rep):
    W = None
    for name, df, s in cols(rep):
        d = df[(df.set == s) & (df.clf == clf)]
        if d.groupby("repeat").patient_id.nunique().tolist() != [N_PAT] * N_REP or d.duplicated(["patient_id", "repeat"]).any():
            raise SystemExit(f"{s} {clf}: not one prediction per patient and repeat")
        d = d.groupby(KEY, as_index=False).score.mean().rename(columns={"score": name})
        W = d if W is None else W.merge(d, on=KEY, validate="one_to_one")
    return W.reset_index(drop=True)


NAMES = [n for n, _, _ in cols("stft")]
NC = len(NAMES)
IDX = {n: i for i, n in enumerate(NAMES)}


def metrics(df):
    y = df.y.values
    a = [roc_auc_score(y, df[n].values) for n in NAMES]
    p = [average_precision_score(y, df[n].values) for n in NAMES]
    b = [float(np.mean((df[n].values - y) ** 2)) for n in NAMES]
    return np.array(a + p + b)


def boot(clfrep):
    clf, rep = clfrep
    W = wide(clf, rep)
    pt = metrics(W)
    _, _, vals = subject_bootstrap(W, metrics, n_boot=NB, seed=BSEED)
    if len(vals) != NB or not np.isfinite(vals).all():
        raise SystemExit(f"{clf} {rep}: bootstrap lost resamples or non-finite values")
    return clf, rep, W, pt, vals


def col(n, block=0):
    i = IDX[n] + block * NC
    return lambda x: x[..., i]


def mean_cols(names, block=0):
    ii = [IDX[n] + block * NC for n in names]
    return lambda x: x[..., ii].mean(axis=-1)


def arm(reg, fam, p, block=0):
    if p == 1.0:
        return col(f"{reg}:{fam}100", block)
    return mean_cols([f"{reg}:{fam}{code(p)}k{s}" for s in SEEDS], block)


def loss(reg, fam, p):
    a, b = col("R1:A"), arm(reg, fam, p)
    return lambda x: a(x) - b(x)


def dd(fam, p):
    l2, l1 = loss("R2", fam, p), loss("R1", fam, p)
    return lambda x: l2(x) - l1(x)


def wsum(fns, w):
    return lambda x: sum(wi * f(x) for wi, f in zip(w, fns))


def stats():
    S = {}
    for fam in ["F", "D"]:
        S[f"MD_{fam}"] = ("primary" if fam == "F" else "secondary", wsum([dd(fam, p) for p in NEW], WPRIM))
        S[f"ID_{fam} (trapezoid)"] = ("secondary", wsum([dd(fam, p) for p in INTER], WTRAP))
        S[f"D_{fam}(0.5)"] = ("replication" if fam == "F" else "secondary", dd(fam, 0.5))
        for reg in ["R1", "R2"]:
            il = wsum([loss(reg, fam, p) for p in INTER], WTRAP)
            l1 = loss(reg, fam, 1.0)
            S[f"IL_{reg},{fam}"] = ("secondary", il)
            S[f"H_{reg},{fam}"] = ("secondary", (lambda il_, l1_: (lambda x: il_(x) - 0.5 * l1_(x)))(il, l1))
        g9, g1 = loss("R2", fam, 0.9), loss("R2", fam, 0.1)
        S[f"G_R2,{fam}"] = ("secondary", (lambda a_, b_: (lambda x: a_(x) - b_(x)))(g9, g1))
    for reg in ["R1", "R2"]:
        a_, b_ = S[f"IL_{reg},F"][1], S[f"IL_{reg},D"][1]
        S[f"IL_{reg},F - IL_{reg},D"] = ("secondary", (lambda a__, b__: (lambda x: a__(x) - b__(x)))(a_, b_))
    a_, b_ = S["MD_F"][1], S["MD_D"][1]
    S["MD_F - MD_D"] = ("secondary", lambda x: a_(x) - b_(x))
    a2, b2 = S["ID_F (trapezoid)"][1], S["ID_D (trapezoid)"][1]
    S["ID_F - ID_D (trapezoid)"] = ("secondary", lambda x: a2(x) - b2(x))
    return S


ST = stats()


def ci(v, level):
    return M.percentile_ci(v, level)


if __name__ == "__main__":
    with mp.get_context("fork").Pool(len(CLFS) * len(REPS)) as pool:
        RES = pool.map(boot, [(c_, r_) for c_ in CLFS for r_ in REPS])
    out = {}
    arow, crow, cur, pseed, pfrow, pfseed = [], [], [], [], [], []
    for clf, rep, W, pt, vals in RES:
        out[(clf, rep)] = (W, pt, vals)
        lab_ok = clf == PCLF and rep == PREP
        # per-column metrics
        for n in NAMES:
            r_ = dict(clf=clf, rep=rep, column=n)
            for b_, m_ in enumerate(["auroc", "auprc", "brier"]):
                lo, hi = ci(vals[:, IDX[n] + b_ * NC], 0.95)
                r_.update({m_: float(pt[IDX[n] + b_ * NC]), f"{m_}_ci95_lo": lo, f"{m_}_ci95_hi": hi})
            arow.append(r_)
        for reg in ["R1", "R2"]:
            for fam in ["F", "D"]:
                for p in INTER:
                    r_ = dict(clf=clf, rep=rep, column=f"{reg}:{fam}{code(p)} (mean of seeds)")
                    for b_, m_ in enumerate(["auroc", "auprc", "brier"]):
                        f_ = arm(reg, fam, p, b_)
                        lo, hi = ci(f_(vals), 0.95)
                        r_.update({m_: float(f_(pt)), f"{m_}_ci95_lo": lo, f"{m_}_ci95_hi": hi})
                    arow.append(r_)
        # contrasts
        for name, (kind, fn) in ST.items():
            v = fn(vals)
            lo, hi = ci(v, 0.95)
            lo90, hi90 = ci(v, 0.90)
            row = dict(clf=clf, rep=rep, kind=kind, contrast=name, delta=float(fn(pt)), ci95_lo=lo, ci95_hi=hi,
                       ci90_lo=lo90, ci90_hi=hi90, share_boot_gt0=float((v > 0).mean()), n_patients=len(W), n_boot=len(v))
            if lab_ok and kind in ("primary", "replication") or (lab_ok and name == "ID_F (trapezoid)"):
                row["superiority"] = M.superiority_label(lo, hi, MARGIN)
                row["equivalence"] = M.equivalence_label(lo90, hi90, MARGIN)
                row["overall"] = M.overall_label(lo, hi, lo90, hi90, MARGIN)
                if name == "ID_F (trapezoid)":
                    row["note"] = "secondary (P7A-A1); labels for information only"
            crow.append(row)
        # curves with pointwise CIs and simultaneous bands
        for fam in ["F", "D"]:
            for qname, mk in [("L_R1", lambda p, f=fam: loss("R1", f, p)), ("L_R2", lambda p, f=fam: loss("R2", f, p)),
                              ("D", lambda p, f=fam: dd(f, p))]:
                fns = [mk(p) for p in CURVE]
                th = np.array([f_(pt) for f_ in fns])
                B = np.column_stack([f_(vals) for f_ in fns])
                slo, shi, cval = M.simultaneous_band(th, B, 0.95)
                for j, p in enumerate(CURVE):
                    lo, hi = ci(B[:, j], 0.95)
                    observed = (p == 1.0) or (fam == "F" and p == 0.5)
                    cur.append(dict(clf=clf, rep=rep, family=fam, quantity=qname, dose=p, value=th[j], ci95_lo=lo, ci95_hi=hi,
                                    sim95_lo=slo[j], sim95_hi=shi[j], sim_c=cval,
                                    knot="already observed (Phase 6)" if observed else "new"))
                # per seed (intermediate doses) and SD over seeds
                if qname in ("L_R1", "L_R2"):
                    reg = qname[2:]
                    for p in INTER:
                        per = []
                        for s in SEEDS:
                            f_ = (lambda x, n_=f"{reg}:{fam}{code(p)}k{s}": col("R1:A")(x) - col(n_)(x))
                            v = f_(vals)
                            lo, hi = ci(v, 0.95)
                            per.append(float(f_(pt)))
                            pseed.append(dict(clf=clf, rep=rep, family=fam, regime=reg, dose=p, seed=s, loss=per[-1],
                                              ci95_lo=lo, ci95_hi=hi))
                        pseed.append(dict(clf=clf, rep=rep, family=fam, regime=reg, dose=p, seed="SD over seeds",
                                          loss=float(np.std(per, ddof=1))))
        # phase-free comparisons
        pf = col("R1:PF")
        tgt = [("A", "R1", col("R1:A"))] + [(f"{fam}{code(p)}", reg, arm(reg, fam, p)) for reg in ["R1", "R2"]
                                           for fam in ["F", "D"] for p in CURVE] + [("W (descriptive)", "-", col("X:W")),
                                                                                    ("C_P5 (descriptive)", "-", col("X:C_P5"))]
        for nm, reg, f_ in tgt:
            fn = (lambda x, a_=f_: a_(x) - pf(x))
            v = fn(vals)
            lo, hi = ci(v, 0.95)
            pfrow.append(dict(clf=clf, rep=rep, set=nm, regime=reg, delta_vs_PF=float(fn(pt)), ci95_lo=lo, ci95_hi=hi))
        # post-audit (docs/P7A_AUDIT.md finding 4): every seed-level set against PF, same joint resamples
        for n in [n_ for n_ in NAMES if n_[:3] in ("R1:", "R2:") and n_ != "R1:PF"]:
            fn = (lambda x, a_=col(n): a_(x) - pf(x))
            v = fn(vals)
            lo, hi = ci(v, 0.95)
            pfseed.append(dict(status="post-audit, descriptive (P7A_AUDIT finding 4)", clf=clf, rep=rep, column=n,
                               delta_vs_PF=float(fn(pt)), ci95_lo=lo, ci95_hi=hi))

    AUR, CON, CUR = pd.DataFrame(arow), pd.DataFrame(crow), pd.DataFrame(cur)
    # ---------------------------------------------- G-P6: Phase-6 arms reproduce their committed AUROCs and CIs
    ref = rd(D_["p6_auroc"])
    worst = 0.0
    for clf in CLFS:
        for rep in REPS:
            rr = ref[(ref.clf == clf) & (ref.rep == rep)].set_index("column")
            a = AUR[(AUR.clf == clf) & (AUR.rep == rep)].set_index("column")
            pairs = [(f"{g}:A", f"{g}:A") for g in ["R1", "R2"]] + [(f"{g}:D100", f"{g}:SWsd") for g in ["R1", "R2"]] \
                + [(f"{g}:F100", f"{g}:SWfull") for g in ["R1", "R2"]] \
                + [(f"{g}:F050k{s}", f"{g}:SWhalfk{s}") for g in ["R1", "R2"] for s in SEEDS] \
                + [(f"{g}:F050 (mean of seeds)", f"{g}:SWhalf (mean of seeds)") for g in ["R1", "R2"]]
            for mine, theirs in pairs:
                d = max(abs(a.loc[mine, "auroc"] - rr.loc[theirs, "auroc"]), abs(a.loc[mine, "auroc_ci95_lo"] - rr.loc[theirs, "ci95_lo"]),
                        abs(a.loc[mine, "auroc_ci95_hi"] - rr.loc[theirs, "ci95_hi"]))
                worst = max(worst, d)
    gp6 = dict(gate="G-P6", detail="Phase-6 arms reproduce results/tables/p6/auroc.csv (AUROC, 95 % CI)", passed=worst <= 1e-12,
               value=worst)
    G = pd.concat([G, pd.DataFrame([gp6])], ignore_index=True)
    G.to_csv(f"{OUTT}/gate.csv", index=False)
    if not gp6["passed"]:
        raise SystemExit(f"GATE G-P6 FAILED ({worst}); no outcome table written")

    AUR.to_csv(f"{OUTT}/auroc.csv", index=False)
    CON.to_csv(f"{OUTT}/contrasts.csv", index=False)
    CUR.to_csv(f"{OUTT}/curves.csv", index=False)
    pd.DataFrame(pseed).to_csv(f"{OUTT}/per_seed.csv", index=False)
    pd.DataFrame(pfrow).to_csv(f"{OUTT}/pf_contrasts.csv", index=False)
    pd.DataFrame(pfseed).to_csv(f"{OUTT}/pf_contrasts_per_seed.csv", index=False)

    # ---------------------------------------------- threshold metrics and calibration (no CI)
    trow, crow2 = [], []
    for clf in CLFS:
        for rep in REPS:
            S_ = {name: (df, s) for name, df, s in cols(rep)}
            W = out[(clf, rep)][0]
            groups = {"A (R1)": ["R1:A"], "A (R2)": ["R2:A"], "PF": ["R1:PF"]}
            for reg in ["R1", "R2"]:
                for fam in ["F", "D"]:
                    for p in CURVE:
                        groups[f"{reg}:{fam}{code(p)}"] = ([f"{reg}:{fam}100"] if p == 1.0 else
                                                           [f"{reg}:{fam}{code(p)}k{s}" for s in SEEDS])
            for gname, members in groups.items():
                acc = {f"{t}_{m_}": [] for t in ["spec80", "wacc"] for m_ in ["sens", "spec", "sens_sd", "spec_sd"]}
                cal = []
                for mname in members:
                    df, s = S_[mname]
                    d = df[(df.set == s) & (df.clf == clf)]
                    for t in ["spec80", "wacc"]:
                        se, sp = [], []
                        for _, h in d.groupby("repeat"):
                            pr = h.score.values >= h[f"thr_{t}"].values
                            se.append(pr[h.y.values == 1].mean())
                            sp.append((~pr)[h.y.values == 0].mean())
                        acc[f"{t}_sens"].append(np.mean(se)); acc[f"{t}_spec"].append(np.mean(sp))
                        acc[f"{t}_sens_sd"].append(np.std(se, ddof=1)); acc[f"{t}_spec_sd"].append(np.std(sp, ddof=1))
                    cal.append(M.calibration(W.y.values, W[mname].values, 1e-3))
                trow.append(dict(clf=clf, rep=rep, set=gname, n_seeds=len(members), **{k_: float(np.mean(v_)) for k_, v_ in acc.items()}))
                est = [c_ for c_ in cal if c_["estimable"]]
                crow2.append(dict(clf=clf, rep=rep, set=gname, n_seeds=len(members), n_estimable=len(est),
                                  cal_intercept=float(np.mean([c_["cal_intercept"] for c_ in est])) if est else np.nan,
                                  cal_slope=float(np.mean([c_["cal_slope"] for c_ in est])) if est else np.nan))
    pd.DataFrame(trow).to_csv(f"{OUTT}/threshold_metrics.csv", index=False)
    pd.DataFrame(crow2).to_csv(f"{OUTT}/calibration.csv", index=False)

    # ---------------------------------------------- coverage and pair types
    SA = pd.read_csv(O["support_audit"] + (".gz" if not __import__("os").path.exists(O["support_audit"]) else ""))
    ML = pd.read_csv(O["mix_log"] + (".gz" if not __import__("os").path.exists(O["mix_log"]) else ""))
    te = SA[(SA.role == "test") & (SA.rep == PREP)].merge(ML[["rec_id", "repeat", "fold", "patient_id"]], on=["rec_id", "repeat", "fold"])
    cov = dict(outer_test_rows=len(te), rows_with_features=int(te.A_has_features.sum()),
               recordings_ever_eligible=int(te.groupby("rec_id").A_has_features.any().sum()), recordings=te.rec_id.nunique(),
               patients=te.patient_id.nunique(),
               patients_without_eligible_outer_test_recording_any_repeat=int((~te.groupby(["patient_id", "repeat"]).A_has_features.any()).sum()))
    pd.DataFrame([cov]).to_csv(f"{OUTT}/coverage.csv", index=False)
    elig = te.groupby("rec_id").A_has_features.any()
    flags = ML.drop_duplicates("rec_id").set_index("rec_id")
    W, _, _ = out[(PCLF, PREP)]
    prow = []
    for fam in ["F", "D"]:
        for p in INTER:
            for s in SEEDS:
                fl = flags[f"sw_{s}_{code(p)}"].astype(bool)
                r_ = pd.DataFrame({"sw": fl[elig[elig].index], "pid": flags.loc[elig[elig].index, "patient_id"]})
                frac = r_.groupby("pid").sw.mean()
                stat = pd.Series(np.where(frac == 0, "unswapped", np.where(frac == 1, "swapped", "mixed")), index=frac.index)
                stv = W.patient_id.map(stat).fillna("unswapped").values
                for reg in ["R1", "R2"]:
                    nm = f"{reg}:{fam}{code(p)}k{s}"
                    for row in M.pair_type_decomposition(W.y.values, W[nm].values, stv):
                        prow.append(dict(family=fam, dose=p, seed=s, regime=reg, **row))
    pd.DataFrame(prow).to_csv(f"{OUTT}/pair_types.csv", index=False)

    # ---------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID, BAND = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#eeeeee"
    COL = {"L_R1": "#257de0", "L_R2": "#f47230"}
    LAB = {"L_R1": "R1 retrained", "L_R2": "R2 deployed"}
    cr = CUR[(CUR.clf == PCLF) & (CUR.rep == PREP)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, fam, title in [(axes[0], "F", "Family F: full swap (S1↔S2, systole↔diastole)"),
                           (axes[1], "D", "Family D: systole↔diastole only (support unchanged)")]:
        ax.axhspan(-MARGIN, MARGIN, color=BAND, zorder=0)
        ax.axhline(0, color=INK2, lw=1)
        for q, dx in [("L_R1", -0.008), ("L_R2", 0.008)]:
            d = cr[(cr.family == fam) & (cr.quantity == q)].sort_values("dose")
            x = np.r_[0.0, d.dose.values]
            y = np.r_[0.0, d.value.values]
            ax.fill_between(d.dose.values, d.sim95_lo, d.sim95_hi, color=COL[q], alpha=0.12, lw=0)
            ax.plot(x, y, "-", color=COL[q], lw=2, label=LAB[q])
            ax.vlines(d.dose.values + dx, d.ci95_lo, d.ci95_hi, color=COL[q], lw=2)
            new = d.knot == "new"
            ax.plot(d.dose.values[new] + dx, d.value.values[new], "o", ms=7, color=COL[q], mec="white", mew=1.5)
            ax.plot(d.dose.values[~new] + dx, d.value.values[~new], "o", ms=7, mfc="white", mec=COL[q], mew=2)
            ax.plot([0], [0], "o", ms=5, color=INK2)
        ax.set_xticks([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0], ["0", "0.1", "0.25", "0.5", "0.75", "0.9", "1"])
        ax.set_xlabel("dose p: share of recordings with the swapped convention", color=INK)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK2)
    axes[0].set_ylabel("AUROC loss = A − mean_k arm (95 % CI; band: simultaneous)", color=INK)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    axes[1].text(0.02, 0.97, "filled: new dose · hollow: already observed in Phase 6 · grey band ±0.03",
                 transform=axes[1].transAxes, va="top", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(O["figures"][0], dpi=160)

    # ---------------------------------------------- JSON and log
    prim = CON[(CON.clf == PCLF) & (CON.rep == PREP)].set_index("contrast")
    J = dict(protocol="PROTOCOL_PHASE7A + P7A-A1", gates=G.to_dict("records"),
             primary=prim.loc["MD_F"].to_dict(), replication=prim.loc["D_F(0.5)"].to_dict(),
             secondary_trapezoid=prim.loc["ID_F (trapezoid)"].to_dict(), coverage=cov)
    json.dump(J, open(O["analysis_json"], "w"), indent=1, default=float)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(G.to_string(index=False))
    print("\n== contrasts ==")
    print(CON.to_string(index=False))
    print("\n== curves (RF stft) ==")
    print(CUR[(CUR.clf == PCLF) & (CUR.rep == PREP)].to_string(index=False))
    print("\n== PF ==")
    print(pd.DataFrame(pfrow).to_string(index=False))
    print("\ncoverage:", cov)
