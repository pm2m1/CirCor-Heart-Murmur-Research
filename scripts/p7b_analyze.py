"""Phase-7B analysis (docs/PROTOCOL_PHASE7B.md sections 5-6 + P7B-A1). RF stft decides; SMO and wpd descriptive.

1. G-LOCK (import), build checks (build log 'exit 0'; feature-hash manifest), then the gates BEFORE any outcome number:
   G-KEYS, G-REPRO, G-R2, G-IDENT, G-A1-KEYS, G-A1-IDENT. On failure only results/tables/p7b/gate.csv is written.
2. LOSO (2,871 eligible recordings, one score per recording and arm): per classifier x representation block, one shared
   stratified_cluster_bootstrap (strata = source, clusters = group; 2000 resamples, seed 2). Per arm and resample:
   stratified (primary), pooled and equal-weight AUROC, per-source AUROCs, stratified AUROC excluding training-e, and the
   stratified AUROC within the label-difference and identical-label strata. Contrasts are differences of arm values in
   the same resample; percentile CIs (95 % and 90 %) over the resamples where the value is defined (count reported).
   Equal-weight loss and per-source losses as p7b_a1_estimands (mean of defined per-source differences).
3. Training-b: scores averaged over the 5 repeats per recording; pooled AUROC; joint subject bootstrap
   (ec418.evaluation.metrics.subject_bootstrap, groups = official subject, 2000, seed 2) over all arms.
4. Simulated replication: AUROC(H->H) - AUROC(arm) (seed means of AUROCs, never of scores) in R1 and R2 with achieved
   shifts from results/tables/p7b/p7b_shift_log.csv; registered descriptive checks (i)-(v), operationalised below
   (fixed in this script before any outcome was computed):
   (i)   R1 loss at f = 0.2 minus R1 loss at f = 0.02 > 0 (point estimate; CI of the difference reported)
   (ii)  R1 SW_sd and R1 SW_full each have a 90 % CI inside (-0.03, +0.03)
   (iii) R1 SW_half (seed mean) loss > both R1 consistent-swap losses (point estimates; CIs of the differences)
   (iv)  R2 loss > R1 loss for SW_sd and for SW_full (point estimates; CIs of the differences)
   (v)   R2 loss >= R1 loss at f = 0.1, 0.2 and 0.4 (point estimates; CIs of the differences)
5. Sensitivity / specificity at the frozen inner-fold thresholds (descriptive).
usage: .venv/bin/python scripts/p7b_analyze.py   (stdout -> results/logs/p7b_analysis.log)
"""
import json
import os
import sys
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p7b_common as K  # noqa: E402  (G-LOCK on import)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from ec418.evaluation import p7b_a1_estimands as A  # noqa: E402
from ec418.evaluation import p7b_estimands as M  # noqa: E402
from ec418.evaluation.metrics import subject_bootstrap  # noqa: E402

check, CFG = K.check, K.CFG
OUTT = "results/tables/p7b"
NB = 2000
BSEED = 2
MARGIN = CFG["margin"]
check(MARGIN == M.MARGIN == 0.03 and "2000 resamples, seed 2" in CFG["bootstrap"]["primary"], "bootstrap / margin settings")
SRC = sorted(CFG["units"]["sources"])
PRED = CFG["outputs"]["predictions"]
rd = lambda design, regime: pd.read_csv(PRED.replace("{design}", design).replace("{regime}", regime))
L1, L2 = rd("loso", "r1"), rd("loso", "r2")
LREP = pd.read_csv("results/predictions/p7b_loso_repro_predictions.csv.gz")
T1, T2 = rd("trainingb", "r1"), rd("trainingb", "r2")
EL = K.eligible_table()
LD = dict(zip(EL.rec_id, EL.label_difference.astype(bool)))
SFA = pd.read_csv(f"{OUTT}/p7b_sfull_audit.csv")
SF_ADDS = dict(zip(SFA[SFA.rep == "stft"].rec_id, SFA[SFA.rep == "stft"].sfull_differs))
KEY = ["rec_id", "repeat", "fold", "source", "group", "y"]

# ================================================================== build checks and gates
blog = [l.strip() for l in open("results/logs/p7b_build.log") if l.strip()]
man = [l.split() for l in open(CFG["outputs"]["feature_hashes"]) if l.strip()]
bad = [p for h, p in man if K.sha(p) != h]
gates = [dict(gate="build", detail="build log ends with 'exit 0' (rc 0) and reports G-LOCK/G-DATA/G-VAL/G-GROUP/G-SUPPORT/G-A1-SFULL pass",
              passed=("exit 0" in blog[-2:] and blog[-1] == "rc 0" and sum(("pass" in l and l.startswith(("G-", "G-SUPPORT", "G-A1"))) for l in blog) >= 3),
              value=blog[-2]),
         dict(gate="build", detail="feature-hash manifest (78 files)", passed=len(man) == 78 and not bad, value=f"{len(man) - len(bad)}/{len(man)}")]


def same(a, b, cols=("score", "thr_spec80", "thr_wacc")):
    a = a.sort_values(["rec_id", "repeat", "clf"]).reset_index(drop=True)
    b = b.sort_values(["rec_id", "repeat", "clf"]).reset_index(drop=True)
    ok = len(a) == len(b) > 0 and a[KEY + ["clf"]].equals(b[KEY + ["clf"]])
    md = {c: float(np.max(np.abs(a[c].values - b[c].values))) if ok else np.nan for c in cols}
    return bool(ok and all(v == 0.0 for v in md.values())), md


def keys_ok(df, ref, n):
    k = df.sort_values(["rec_id", "repeat"])[KEY].reset_index(drop=True)
    return len(df) == n and k.equals(ref) and df.score.notna().all() and not df.duplicated(["rec_id", "repeat"]).any()


for design, r1, r2, n_rows in [("loso", L1, L2, 2871), ("trainingb", T1, T2, 368 * 5)]:
    ref = r1[(r1.set == "H_stft") & (r1.clf == "RF")].sort_values(["rec_id", "repeat"])[KEY].reset_index(drop=True)
    exp1 = {f"{s}_{r}" for s in (K.LOSO_R1_SETS if design == "loso" else K.TB_R1_SETS) for r in K.REPS}
    arms = K.LOSO_R2_ARMS if design == "loso" else K.TB_R2_ARMS
    exp2 = {(f"{t}_{r}", f"{a}_{r}") for t, v in arms.items() for a in v for r in K.REPS}
    bad_blocks = [(reg, s, c) for reg, df, by in [("R1", r1, ["set", "clf"]), ("R2", r2, ["train_set", "set", "clf"])]
                  for (*s, c), g in df.groupby(by) if not keys_ok(g, ref, n_rows)]
    okset = set(r1.set) == exp1 and set(zip(r2.train_set, r2.set)) == exp2 and set(r1.clf) == set(r2.clf) == set(K.CLFS)
    gates.append(dict(gate="G-KEYS", detail=f"{design}: identical keys, folds, labels in every set x classifier block; expected set lists",
                      passed=okset and not bad_blocks, value=f"{r1.groupby(['set', 'clf']).ngroups + r2.groupby(['train_set', 'set', 'clf']).ngroups} blocks; bad {bad_blocks[:3]}"))
    for rep in K.REPS:
        ok, md = same(r2[(r2.train_set == f"H_{rep}") & (r2.set == f"H_{rep}")].drop(columns=["train_set"]),
                      r1[r1.set == f"H_{rep}"])
        gates.append(dict(gate="G-R2", detail=f"{design} {rep}: deployed H->H == retrained H->H (RF, SMO)", passed=ok, value=json.dumps(md)))
        hh = r1[r1.set == f"H_{rep}"].set_index(["rec_id", "repeat", "clf"]).score
        hs = r2[(r2.train_set == f"H_{rep}") & (r2.set == f"S_{rep}")].set_index(["rec_id", "repeat", "clf"]).score
        idn = [i for i in hh.index if not LD[i[0]]]
        diff = float(np.max(np.abs(hh.loc[idn].values - hs.loc[idn].values)))
        gates.append(dict(gate="G-IDENT", detail=f"{design} {rep}: identical-label stratum H->S score == H->H score (RF, SMO; {len(idn)} rows)",
                          passed=diff == 0.0 and len(idn) > 0, value=diff))
        if design == "loso":
            sf = r2[(r2.set == f"Sfull_{rep}")]
            thr_ok = same(sf.drop(columns=["train_set"]).assign(score=0.0), r1[r1.set == f"H_{rep}"].assign(score=0.0))[0]
            gates.append(dict(gate="G-A1-KEYS", detail=f"loso {rep}: H->S_full keys/folds/labels == H->H; trained on H; H thresholds",
                              passed=bool(keys_ok(sf[sf.clf == "RF"], ref, n_rows) and keys_ok(sf[sf.clf == "SMO"], ref, n_rows)
                                          and (sf.train_set == f"H_{rep}").all() and thr_ok), value=len(sf)))
            hsf = sf.set_index(["rec_id", "repeat", "clf"]).score
            idf = [i for i in hh.index if not LD[i[0]] and not SF_ADDS[i[0]]]
            d2 = float(np.max(np.abs(hh.loc[idf].values - hsf.loc[idf].values)))
            gates.append(dict(gate="G-A1-IDENT", detail=f"loso {rep}: identical-label, nothing added: H->S_full == H->H (RF, SMO; {len(idf)} rows)",
                              passed=d2 == 0.0 and len(idf) > 0, value=d2))
ok, md = same(LREP, L1[(L1.set == "H_stft")])
gates.append(dict(gate="G-REPRO", detail="H, LOSO, stft, RF and SMO trained twice: identical predictions and thresholds", passed=ok, value=json.dumps(md)))
G = pd.DataFrame(gates)
G.to_csv(f"{OUTT}/gate.csv", index=False)
if not G.passed.all():
    print(G[~G.passed].to_string(index=False))
    raise SystemExit("GATE FAILED: no outcome number is computed (results/tables/p7b/gate.csv)")
print(f"all gates pass ({len(G)} rows): " + ", ".join(sorted(set(G.gate))))

# ================================================================== LOSO wide table
SIM = K.SIM
ARM_SRC = ([("HH", "R1", None, "H"), ("SS", "R1", None, "S"), ("PF", "R1", None, "PF")]
           + [(f"R1:{a}", "R1", None, a) for a in SIM]
           + [("HS", "R2", "H", "S"), ("SH", "R2", "S", "H"), ("HSfull", "R2", "H", "Sfull")]
           + [(f"R2:{a}", "R2", "H", a) for a in SIM])
ARMS = [a[0] for a in ARM_SRC]
STATS = ["strat", "pooled", "eqw", "exclE"] + [f"ps:{s}" for s in SRC] + ["LD", "ID"]
SI = {s: i for i, s in enumerate(STATS)}
BASE = EL.sort_values("rec_id")[["rec_id", "source", "y"]].reset_index(drop=True)
BASE["group"] = BASE.rec_id.map(L1.drop_duplicates("rec_id").set_index("rec_id").group)
BASE["ld"] = BASE.rec_id.map(LD).astype(bool)


def wide(clf, rep):
    W = BASE.copy()
    for name, reg, tr, a in ARM_SRC:
        if reg == "R1":
            d = L1[(L1.set == f"{a}_{rep}") & (L1.clf == clf)]
        else:
            d = L2[(L2.set == f"{a}_{rep}") & (L2.train_set == f"{tr}_{rep}") & (L2.clf == clf)]
        W[name] = W.rec_id.map(d.set_index("rec_id").score)
    check(W[ARMS].notna().all().all(), clf, rep, "missing scores")
    return W


def arm_stats(y, s, src, ld):
    ps = M.per_stratum_auroc(y, s, src)
    v = [M.stratified_auroc(y, s, src), M.pooled_auroc(y, s), M.equal_weight_auroc(y, s, src),
         A.stratified_auroc_excluding(y, s, src)]
    v += [ps[k][0] if k in ps else np.nan for k in SRC]
    v += [M.stratified_auroc(y[ld], s[ld], src[ld]), M.stratified_auroc(y[~ld], s[~ld], src[~ld])]
    return v


def block(args):
    clf, rep = args
    W = wide(clf, rep)
    y, src, ld = W.y.values.astype(int), W.source.values, W.ld.values
    S = W[ARMS].values
    point = np.array([arm_stats(y, S[:, j], src, ld) for j in range(len(ARMS))])
    boots = []
    for idx in M.stratified_cluster_bootstrap(src, W.group.values, NB, BSEED):
        boots.append([arm_stats(y[idx], S[idx, j], src[idx], ld[idx]) for j in range(len(ARMS))])
    return clf, rep, point, np.array(boots), W


BLOCKS = [(c, r) for c in K.CLFS for r in K.REPS]
with mp.get_context("fork").Pool(4) as pool:          # fork, as scripts/p7_analyze.py
    RES = {(c, r): (p, b, w) for c, r, p, b, w in pool.map(block, BLOCKS)}


def ci(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() == 0:
        return [np.nan] * 4 + [0]
    return list(np.percentile(v[ok], [2.5, 97.5, 5, 95])) + [int(ok.sum())]


def arm_val(P, arm, stat):
    return P[..., ARMS.index(arm), SI[stat]]


def seedmean(P, arms, stat):
    return np.mean([arm_val(P, a, stat) for a in arms], axis=0)


auroc_rows = []
for (c, r), (P, B, W) in RES.items():
    for a in ARMS:
        for st in STATS:
            lo, hi, lo9, hi9, n = ci(arm_val(B, a, st))
            auroc_rows.append(dict(design="loso", clf=c, rep=r, arm=a, stat=st, auroc=arm_val(P, a, st), lo95=lo, hi95=hi, n_valid=n))
AU = pd.DataFrame(auroc_rows)

# ------------------------------------------------------------------ contrasts (reference - arm)
DESC_ONLY = A.descriptive_only_sources(BASE.y, BASE.source)
check(DESC_ONLY == CFG["amendment_a1"]["secondaries"]["per_source"]["descriptive_only"], "descriptive-only sources")


def loss_fn(ref, arm, stat):
    """f(P) -> contrast for a point array (arms x stats) or a bootstrap array (B x arms x stats)."""
    def f(P):
        a = arm(P, stat) if callable(arm) else arm_val(P, arm, stat)
        b = ref(P, stat) if callable(ref) else arm_val(P, ref, stat)
        return b - a
    return f


def eqw_loss(ref, arm):
    def f(P):
        d = [arm_val(P, ref, f"ps:{s}") - arm_val(P, arm, f"ps:{s}") for s in SRC]
        return np.nanmean(np.stack(d, axis=-1), axis=-1)
    return f


CONTRASTS = []      # (section, name, fn, labelled_for_RF_stft)


def add(section, name, ref, arm, stat, labelled):
    CONTRASTS.append((section, name, stat, loss_fn(ref, arm, stat), labelled))


for st in ["strat", "pooled", "eqw"]:
    lab = st == "strat"
    add("primary" if st == "strat" else "S4 metric", "DL_HS = H->H - H->S", "HH", "HS", st, lab)
    add("S1 two-by-two", "DL_SH = S->S - S->H", "SS", "SH", st, False)
    add("S1 two-by-two", "H->H - S->S", "HH", "SS", st, False)
    for cell, nm in [("HH", "H->H"), ("HS", "H->S"), ("SS", "S->S"), ("SH", "S->H")]:
        add("S1 PF", f"{nm} - PF", cell, "PF", st, False)
    for f in K.LEVELS:
        for reg in ["R1", "R2"]:
            arms = [f"{reg}:G{K.lcode(f)}k{s}" for s in K.GSEEDS]
            add("S3 simulated", f"{reg} H->H - mean_k G{K.lcode(f)}", "HH", (lambda P, s, arms=arms: seedmean(P, arms, s)), st, False)
            for a in arms:
                add("S3 simulated per seed", f"{reg} H->H - {a.split(':')[1]}", "HH", a, st, False)
    for reg in ["R1", "R2"]:
        add("S3 simulated", f"{reg} H->H - SWsd", "HH", f"{reg}:SWsd", st, False)
        add("S3 simulated", f"{reg} H->H - SWfull", "HH", f"{reg}:SWfull", st, False)
        harms = [f"{reg}:SWhalfk{s}" for s in K.HSEEDS]
        add("S3 simulated", f"{reg} H->H - mean_k SWhalf", "HH", (lambda P, s, harms=harms: seedmean(P, harms, s)), st, False)
        for a in harms:
            add("S3 simulated per seed", f"{reg} H->H - {a.split(':')[1]}", "HH", a, st, False)
    add("A1.3c H->S_full", "DL_HSfull = H->H - H->S_full", "HH", "HSfull", st, lab)
    add("A1.3c H->S_full", "DL_HSfull - DL_HS = H->S - H->S_full", "HS", "HSfull", st, False)
add("S2 strata", "DL_HS label-difference stratum", "HH", "HS", "LD", True)
add("S2 strata", "DL_HS identical-label stratum", "HH", "HS", "ID", False)
for s in SRC:
    add("A1.3a per-source", f"DL_HS {s}", "HH", "HS", f"ps:{s}", s not in DESC_ONLY)
    add("A1.3c per-source", f"DL_HSfull {s}", "HH", "HSfull", f"ps:{s}", s not in DESC_ONLY)
CONTRASTS.append(("A1.3a equal-weight", "DL_HS equal-weight loss", "eqwloss", eqw_loss("HH", "HS"), True))
CONTRASTS.append(("A1.3c equal-weight", "DL_HSfull equal-weight loss", "eqwloss", eqw_loss("HH", "HSfull"), True))
add("A1.3b excluding training-e", "DL_HS excluding training-e", "HH", "HS", "exclE", True)
add("A1.3c excluding training-e", "DL_HSfull excluding training-e", "HH", "HSfull", "exclE", True)

rows = []
for (c, r), (P, B, W) in RES.items():
    lbl_block = (c, r) == ("RF", "stft")
    for sec, name, stat, fn, labelled in CONTRASTS:
        est = float(fn(P))
        lo, hi, lo9, hi9, n = ci(fn(B))
        row = dict(design="loso", section=sec, contrast=name, metric=stat, clf=c, rep=r, estimate=est,
                   lo95=lo, hi95=hi, lo90=lo9, hi90=hi9, n_valid=n, labelled=bool(labelled and lbl_block))
        if row["labelled"]:
            row.update(superiority=M.superiority_label(lo, hi), equivalence=M.equivalence_label(lo9, hi9),
                       overall=M.overall_label(lo, hi, lo9, hi9))
        rows.append(row)
CT = pd.DataFrame(rows)

# point-estimate cross-checks against the locked helpers (explicit errors)
P0, _, W0 = RES[("RF", "stft")]
y0, s0 = W0.y.values, W0.source.values
for arm in ["HS", "HSfull"]:
    e1 = A.equal_weight_loss(y0, W0.HH.values, W0[arm].values, s0)
    e2 = float(CT[(CT.clf == "RF") & (CT.rep == "stft") & (CT.contrast == ("DL_HS equal-weight loss" if arm == "HS" else "DL_HSfull equal-weight loss"))].estimate.iloc[0])
    check(abs(e1 - e2) < 1e-12, "equal-weight loss differs from p7b_a1_estimands", e1, e2)
    pl = A.per_source_losses(y0, W0.HH.values, W0[arm].values, s0)
    for s in SRC:
        check(abs(pl[s] - (arm_val(P0, "HH", f"ps:{s}") - arm_val(P0, arm, f"ps:{s}"))) < 1e-12, "per-source loss", s)
prim = CT[(CT.section == "primary") & (CT.clf == "RF") & (CT.rep == "stft")].iloc[0]
check(abs(prim.estimate - (M.stratified_auroc(y0, W0.HH.values, s0) - M.stratified_auroc(y0, W0.HS.values, s0))) < 1e-15, "primary point")
idn = CT[CT.contrast == "DL_HS identical-label stratum"]
check((idn.estimate == 0).all() and (idn.lo95 == 0).all() and (idn.hi95 == 0).all(), "G-IDENT: identical-stratum loss not exactly 0")

# single-class resamples per source (counted)
SC = pd.DataFrame([dict(source=s, resamples_single_class=int(NB - np.isfinite(arm_val(RES[("RF", "stft")][1], "HH", f"ps:{s}")).sum()))
                   for s in SRC])

# ------------------------------------------------------------------ simulated: achieved shifts and checks
SH = pd.read_csv(f"{OUTT}/p7b_shift_log.csv")
g = SH[SH.f > 0].assign(abs_d=lambda d: d.d.abs())
ACH = g.groupby("f").abs_d.median().rename("median_abs_d_cols").reset_index()
ACH["median_abs_d_ms"] = ACH.median_abs_d_cols * CFG["pipeline"]["ms_per_column"]
ACHS = g.groupby(["f", "seed"]).abs_d.median().rename("median_abs_d_cols").reset_index()
ACHS["median_abs_d_ms"] = ACHS.median_abs_d_cols * CFG["pipeline"]["ms_per_column"]
SWH = SH[SH.f < 0].groupby("seed").d.mean().rename("share_swapped").reset_index()


def cval(name, clf="RF", rep="stft", metric="strat"):
    return CT[(CT.contrast == name) & (CT.clf == clf) & (CT.rep == rep) & (CT.metric == metric)].iloc[0]


def diff_ci(n1, n2, clf="RF", rep="stft", metric="strat"):
    """CI of contrast(n1) - contrast(n2) over the shared resamples."""
    f1 = [x for x in CONTRASTS if x[1] == n1 and x[2] == metric][0][3]
    f2 = [x for x in CONTRASTS if x[1] == n2 and x[2] == metric][0][3]
    P, B, _ = RES[(clf, rep)]
    lo, hi, _, _, n = ci(f1(B) - f2(B))
    return float(f1(P) - f2(P)), lo, hi


checks = []
d, lo, hi = diff_ci("R1 H->H - mean_k G20", "R1 H->H - mean_k G02")
checks.append(dict(check="(i) R1 loss increases from f = 0.02 to f = 0.2", estimate=d, lo95=lo, hi95=hi, holds=d > 0))
sd, sf_ = cval("R1 H->H - SWsd"), cval("R1 H->H - SWfull")
checks.append(dict(check="(ii) R1 consistent swaps within +/-0.03 (90 % CI)", estimate=np.nan, lo95=np.nan, hi95=np.nan,
                   holds=bool(sd.lo90 > -MARGIN and sd.hi90 < MARGIN and sf_.lo90 > -MARGIN and sf_.hi90 < MARGIN),
                   detail=f"SWsd {sd.estimate:+.4f} [90 % {sd.lo90:+.4f}, {sd.hi90:+.4f}]; SWfull {sf_.estimate:+.4f} [90 % {sf_.lo90:+.4f}, {sf_.hi90:+.4f}]"))
h1 = [diff_ci("R1 H->H - mean_k SWhalf", f"R1 H->H - {x}") for x in ["SWsd", "SWfull"]]
checks.append(dict(check="(iii) R1 SW_half exceeds the R1 consistent swaps", estimate=min(x[0] for x in h1), lo95=np.nan, hi95=np.nan,
                   holds=all(x[0] > 0 for x in h1), detail="; ".join(f"SWhalf - {n}: {x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]" for n, x in zip(["SWsd", "SWfull"], h1))))
h4 = [diff_ci(f"R2 H->H - {x}", f"R1 H->H - {x}") for x in ["SWsd", "SWfull"]]
checks.append(dict(check="(iv) R2 consistent swaps exceed their R1 losses", estimate=min(x[0] for x in h4), lo95=np.nan, hi95=np.nan,
                   holds=all(x[0] > 0 for x in h4), detail="; ".join(f"{n} R2 - R1: {x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]" for n, x in zip(["SWsd", "SWfull"], h4))))
h5 = [diff_ci(f"R2 H->H - mean_k G{K.lcode(f)}", f"R1 H->H - mean_k G{K.lcode(f)}") for f in [0.1, 0.2, 0.4]]
checks.append(dict(check="(v) R2 >= R1 for f >= 0.1", estimate=min(x[0] for x in h5), lo95=np.nan, hi95=np.nan,
                   holds=all(x[0] >= 0 for x in h5), detail="; ".join(f"f={f}: R2 - R1 {x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]" for f, x in zip([0.1, 0.2, 0.4], h5))))
CK = pd.DataFrame(checks)

# ================================================================== training-b design
TBA = [("HH", T1, None, "H"), ("SS", T1, None, "S"), ("PF", T1, None, "PF"), ("HS", T2, "H", "S"), ("SH", T2, "S", "H")]
tb_rows, tb_au = [], []
for c in K.CLFS:
    for rep in K.REPS:
        Wb = None
        for name, df, tr, a in TBA:
            d = df[(df.set == f"{a}_{rep}") & (df.clf == c)]
            if tr is not None:
                d = d[d.train_set == f"{tr}_{rep}"]
            check(d.groupby("rec_id").size().eq(5).all() and d.rec_id.nunique() == 368, c, rep, name, "training-b rows")
            m = d.groupby("rec_id", sort=True).agg(score=("score", "mean"), y=("y", "first"), group=("group", "first")).rename(columns={"score": name})
            Wb = m if Wb is None else Wb.join(m[[name]])
        Wb = Wb.reset_index()
        names = [a[0] for a in TBA]
        fn = lambda sub: np.array([roc_auc_score(sub.y.values, sub[n].values) for n in names])
        pt = fn(Wb)
        _, _, vals = subject_bootstrap(Wb, fn, group_col="group", n_boot=NB, seed=BSEED)
        for j, n in enumerate(names):
            lo, hi, _, _, nv = ci(vals[:, j])
            tb_au.append(dict(design="trainingb", clf=c, rep=rep, arm=n, stat="pooled", auroc=pt[j], lo95=lo, hi95=hi, n_valid=nv))
        for nm, a, b in [("DL_HS = H->H - H->S", "HH", "HS"), ("DL_SH = S->S - S->H", "SS", "SH"), ("H->H - S->S", "HH", "SS"),
                         ("H->H - PF", "HH", "PF"), ("H->S - PF", "HS", "PF"), ("S->S - PF", "SS", "PF"), ("S->H - PF", "SH", "PF")]:
            ia, ib = names.index(a), names.index(b)
            lo, hi, lo9, hi9, nv = ci(vals[:, ia] - vals[:, ib])
            row = dict(design="trainingb", section="S5 training-b", contrast=nm, metric="pooled", clf=c, rep=rep,
                       estimate=float(pt[ia] - pt[ib]), lo95=lo, hi95=hi, lo90=lo9, hi90=hi9, n_valid=nv, labelled=(c, rep) == ("RF", "stft"))
            if row["labelled"]:
                row.update(superiority=M.superiority_label(lo, hi), equivalence=M.equivalence_label(lo9, hi9),
                           overall=M.overall_label(lo, hi, lo9, hi9))
            tb_rows.append(row)
CT = pd.concat([CT, pd.DataFrame(tb_rows)], ignore_index=True)
AU = pd.concat([AU, pd.DataFrame(tb_au)], ignore_index=True)

# ================================================================== thresholds (descriptive)
thr_rows = []
for design, r1, r2 in [("loso", L1, L2), ("trainingb", T1, T2)]:
    cells = [("H->H", r1, None, "H"), ("S->S", r1, None, "S"), ("PF", r1, None, "PF"), ("H->S", r2, "H", "S"), ("S->H", r2, "S", "H")]
    if design == "loso":
        cells.append(("H->S_full", r2, "H", "Sfull"))
    for c in K.CLFS:
        for rep in K.REPS:
            for nm, df, tr, a in cells:
                d = df[(df.set == f"{a}_{rep}") & (df.clf == c)]
                if tr is not None:
                    d = d[d.train_set == f"{tr}_{rep}"]
                for t in ["thr_spec80", "thr_wacc"]:
                    p = d.score.values >= d[t].values
                    yy = d.y.values == 1
                    thr_rows.append(dict(design=design, clf=c, rep=rep, cell=nm, threshold=t, sensitivity=float(p[yy].mean()),
                                         specificity=float((~p[~yy]).mean()), n=len(d)))
TH = pd.DataFrame(thr_rows)

# ================================================================== outputs
AU.to_csv(f"{OUTT}/auroc.csv", index=False, float_format="%.10g")
CT.to_csv(f"{OUTT}/contrasts.csv", index=False, float_format="%.10g")
CK.to_csv(f"{OUTT}/simulated_checks.csv", index=False, float_format="%.10g")
ACH.to_csv(f"{OUTT}/achieved_shift.csv", index=False, float_format="%.10g")
ACHS.to_csv(f"{OUTT}/achieved_shift_per_seed.csv", index=False, float_format="%.10g")
SWH.to_csv(f"{OUTT}/swhalf_share.csv", index=False, float_format="%.10g")
SC.to_csv(f"{OUTT}/single_class_resamples.csv", index=False)
TH.to_csv(f"{OUTT}/threshold_metrics.csv", index=False, float_format="%.10g")
pred_txt = CFG["estimands"]["prediction"]
confirmed = bool(prim.lo90 > -MARGIN and prim.hi90 < MARGIN)
J = dict(primary=dict(contrast=prim.contrast, clf="RF", rep="stft", metric="stratified AUROC", estimate=prim.estimate,
                      ci95=[prim.lo95, prim.hi95], ci90=[prim.lo90, prim.hi90], superiority=prim.superiority,
                      equivalence=prim.equivalence, overall=prim.overall, prediction=pred_txt, prediction_confirmed=confirmed,
                      auroc_HH=float(arm_val(P0, "HH", "strat")), auroc_HS=float(arm_val(P0, "HS", "strat"))),
         gates=G.to_dict(orient="records"), simulated_checks=CK.to_dict(orient="records"),
         achieved_shift=ACH.to_dict(orient="records"), single_class_resamples=SC.to_dict(orient="records"),
         n_boot=NB, seed=BSEED, n_loso=len(BASE), n_trainingb=368, descriptive_only_sources=DESC_ONLY)
json.dump(J, open("results/logs/p7b_analysis.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# ------------------------------------------------------------------ figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
C1, C2 = "#2a6fdb", "#d1495b"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "svg.hashsalt": "p7b", "path.simplify": False})
fig, ax = plt.subplots(figsize=(7.2, 3.8))
cells = [("HH", "H→H"), ("HS", "H→S"), ("HSfull", "H→S_full"), ("SS", "S→S"), ("SH", "S→H"), ("PF", "PF")]
for i, (a, nm) in enumerate(cells):
    r_ = AU[(AU.design == "loso") & (AU.clf == "RF") & (AU.rep == "stft") & (AU.arm == a) & (AU.stat == "strat")].iloc[0]
    ax.errorbar(i, r_.auroc, yerr=[[r_.auroc - r_.lo95], [r_.hi95 - r_.auroc]], fmt="o", color=C1 if a != "PF" else MUTED,
                ms=7, lw=2, capsize=4)
    ax.annotate(f"{r_.auroc:.3f}", (i, r_.hi95), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=9, color=INK)
ax.set_xticks(range(len(cells)), [c[1] for c in cells])
ax.set_ylabel("Stratified AUROC (95 % CI)")
ax.set_title("LOSO, RF, stft: real annotation mismatch (2×2), S_full and phase-free baseline", loc="left", fontsize=10, color=INK)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("results/figures/p7b_two_by_two.png", dpi=150, metadata={"Software": None})
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 4.0))
ms = ACH.set_index("f").median_abs_d_ms
for reg, col, off in [("R1", C1, -2), ("R2", C2, 2)]:
    xs, ys, lo_, hi_ = [], [], [], []
    for f in K.LEVELS:
        r_ = cval(f"{reg} H->H - mean_k G{K.lcode(f)}")
        xs.append(ms[f] + off); ys.append(r_.estimate); lo_.append(r_.estimate - r_.lo95); hi_.append(r_.hi95 - r_.estimate)
    ax.errorbar(xs, ys, yerr=[lo_, hi_], fmt="-o", color=col, lw=2, ms=6, capsize=3,
                label=f"{reg} ({'retrained' if reg == 'R1' else 'deployed, trained on H'})")
dl = prim
ax.axhspan(-MARGIN, MARGIN, color=GRID, alpha=0.5, lw=0)
ax.axhline(0, color=MUTED, lw=0.8)
ax.errorbar([0], [dl.estimate], yerr=[[dl.estimate - dl.lo95], [dl.hi95 - dl.estimate]], fmt="s", color=INK, ms=7, capsize=3,
            label="real H→S (DL_HS), plotted at 0 ms")
ax.set_xlabel("Achieved median |shift| (ms); levels f = " + ", ".join(f"{f:g}" for f in K.LEVELS))
ax.set_ylabel("AUROC(H→H) − AUROC(arm), 95 % CI")
ax.set_title("LOSO, RF, stft: simulated graded shifts vs the real mismatch (band = ±0.03)", loc="left", fontsize=10, color=INK)
ax.legend(frameon=False, fontsize=9)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("results/figures/p7b_simulated.png", dpi=150, metadata={"Software": None})
plt.close(fig)

# ------------------------------------------------------------------ log
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 70)
print(f"\nPRIMARY DL_HS (LOSO, RF, stft, stratified AUROC): {prim.estimate:+.4f}  95 % [{prim.lo95:+.4f}, {prim.hi95:+.4f}]"
      f"  90 % [{prim.lo90:+.4f}, {prim.hi90:+.4f}]  AUROC H->H {J['primary']['auroc_HH']:.4f}, H->S {J['primary']['auroc_HS']:.4f}")
print(f"  labels: {prim.overall} | superiority: {prim.superiority} | equivalence: {prim.equivalence}")
print(f"  pre-registered prediction (90 % CI within +/-0.03): {'confirmed' if confirmed else 'not confirmed'}")
sel = CT[(CT.clf == "RF") & (CT.rep == "stft") & ~CT.section.isin(["S3 simulated per seed"]) & CT.metric.isin(["strat", "LD", "ID", "eqwloss", "exclE", "pooled"] + [f"ps:{s}" for s in SRC])]
print("\nRF stft contrasts:")
print(sel[["section", "contrast", "metric", "estimate", "lo95", "hi95", "lo90", "hi90", "n_valid", "overall"]].to_string(index=False))
print("\nsimulated checks:")
print(CK.to_string(index=False))
print("\nachieved shift:")
print(ACH.to_string(index=False))
print("\nsingle-class resamples (RF stft, per source):", SC.to_dict(orient="records"))
print("exit 0")
