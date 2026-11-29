"""Phase 5 analysis (docs/PROTOCOL_V4_PREREG.md section 1.4 + amendments P5-A1, P5-A2). RF decides, SMO descriptive.

Starts by verifying the governing lock (configs/protocol_v4_lock_a2.sha256) and reading the parameters, input and
output paths and the large-log (.gz) rule from configs/protocol_v4.json; fails if the governing tag cannot be resolved.
Gate G-A first (P5A_<rep> == E4q_<rep> of results/predictions/p3_g2_predictions.csv: same rows, no missing values, no
duplicate keys, same y, scores and thresholds): if it fails, only results/tables/p5/gate.csv is written and the script
exits without computing any other number. Any non-finite bootstrap value is a hard failure.

AUROC: patient scores averaged over the 5 repeats, roc_auc_score. One joint subject bootstrap per (clf, rep)
(ec418.evaluation.metrics.subject_bootstrap, 2000 resamples, seed 2) evaluates A, all B_k, all S_k and C on the same
resamples; every contrast and CI comes from these resamples. B and S scores are never averaged across seeds.
Primary: Dbar = mean_k [AUROC(A) - AUROC(B_k)], RF, stft; 95 % and 90 % percentile CIs; superiority, equivalence and
overall labels. Seed sensitivity, P5-A1 subset sensitivity, secondary contrasts, agreement, phase counts, support audit.
usage: .venv/bin/python scripts/p5_analyze.py
-> results/tables/p5/{gate,auroc,primary,secondary,agreement,phase_counts_summary,support_audit_summary}.csv,
   results/logs/p5_analysis.json, results/figures/p5_primary.png
"""
import hashlib
import json
import os
import re
import subprocess

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

GOVERNING_LOCK = "configs/protocol_v4_lock_a2.sha256"
for line in open(GOVERNING_LOCK):
    h, path = line.split()
    if hashlib.sha256(open(path, "rb").read()).hexdigest() != h:
        raise SystemExit(f"protocol lock mismatch: {path} differs from {GOVERNING_LOCK}")
CFG = json.load(open("configs/protocol_v4.json"))

from ec418.evaluation.metrics import subject_bootstrap

T = "results/tables/p5"
os.makedirs(T, exist_ok=True)
SEEDS = CFG["shift"]["seeds"]
M = CFG["margin"]
NB, BSEED = CFG["bootstrap"]["n_boot"], CFG["bootstrap"]["seed"]
C95, C90 = CFG["bootstrap"]["ci95"], CFG["bootstrap"]["ci90"]
GA = CFG["gates"]["G_A"]
REPS = [CFG["representations"]["primary"]] + CFG["representations"]["secondary"]
CLFS = [CFG["classifiers"]["decides"]] + CFG["classifiers"]["descriptive"]
SL = CFG["decision"]["superiority_labels"]
EQ = CFG["decision"]["equivalence"]
KEY = ["patient_id", "subject_id", "y"]
GOV = CFG["governing"]
_gc = subprocess.run(["git", "rev-parse", GOV["tag"] + "^{commit}"], capture_output=True, text=True)
GOV_COMMIT = _gc.stdout.strip()
if _gc.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", GOV_COMMIT):
    raise SystemExit(f"cannot resolve governing tag {GOV['tag']!r} to a commit (git: {_gc.stderr.strip()!r})")


def large_log_path(path):
    """The JSON's large_log_rule: a table above the limit is stored as <path>.gz. Exactly one of the two must exist."""
    m = re.search(r"plus (\.gz)\b", CFG["large_log_rule"])
    if not m:
        raise SystemExit(f"cannot parse large_log_rule: {CFG['large_log_rule']!r}")
    have = [p for p in (path, path + m.group(1)) if os.path.exists(p)]
    if len(have) != 1:
        raise SystemExit(f"expected exactly one of {path} / {path + m.group(1)}, found {have}")
    return have[0]

pred = pd.read_csv(CFG["outputs"]["predictions"])
g2 = pd.read_csv(CFG["data"]["g2_predictions"])

# ---- gate G-A: Arm A == G2 E4q (same rows, scores and thresholds), RF and SMO, stft and wpd
gate_rows = []
for rep in REPS:
    a = pred[pred.set == f"P5A_{rep}"]
    b = g2[g2.set == f"E4q_{rep}"]
    gkey = ["patient_id", "clf", "repeat", "fold"]
    vcols = ["y", "score"] + GA["thr_columns"]
    J = a.merge(b, on=gkey, suffixes=("_p5", "_g2"))
    g = dict(rep=rep, rows_p5=len(a), rows_g2=len(b), matched=len(J),
             max_abs_score_diff=float((J.score_p5 - J.score_g2).abs().max()))
    for c in GA["thr_columns"]:
        g[f"max_abs_{c}_diff"] = float((J[f"{c}_p5"] - J[f"{c}_g2"]).abs().max())
    # hard conditions not shown as columns (gate.csv layout unchanged): no missing value, no duplicate key, same y
    strict = {"no missing value": not (a[gkey + vcols].isna().any().any() or b[gkey + vcols].isna().any().any()),
              "no duplicate key": not (a.duplicated(gkey).any() or b.duplicated(gkey).any()),
              "y identical": len(J) > 0 and bool((J.y_p5 == J.y_g2).all())}
    g["pass"] = bool(all(strict.values()) and g["matched"] == g["rows_p5"] == g["rows_g2"]
                     and g["max_abs_score_diff"] < GA["max_abs_score_diff_lt"]
                     and all(g[f"max_abs_{c}_diff"] < GA["max_abs_thr_diff_lt"] for c in GA["thr_columns"]))
    if not all(strict.values()):
        print(f"G-A {rep}: failed conditions:", [k for k, v in strict.items() if not v])
    gate_rows.append(g)
G = pd.DataFrame(gate_rows)
G.to_csv(f"{T}/gate.csv", index=False)
print("GATE G-A (P5A == E4q):")
print(G.to_string(index=False))
if not G["pass"].all():
    raise SystemExit("gate G-A failed: no Phase-5 number is reported")


# ---- helpers
def arms(rep):
    return ([("A", f"P5A_{rep}")] + [(f"B{s}", f"P5B{s}_{rep}") for s in SEEDS] + [(f"S{s}", f"P5S{s}_{rep}") for s in SEEDS]
            + [("C", f"P5C_{rep}")])


ARMNAMES = [a for a, _ in arms("stft")]


def wide(clf, rep, patients=None):
    W = None
    for a, s in arms(rep):
        d = pred[(pred.set == s) & (pred.clf == clf)].groupby(KEY, as_index=False).score.mean().rename(columns={"score": a})
        W = d if W is None else W.merge(d, on=KEY, validate="one_to_one")
    if patients is not None:
        W = W[W.patient_id.isin(patients)]
    return W.reset_index(drop=True)


def aucs(df):
    return np.array([roc_auc_score(df.y, df[a]) for a in ARMNAMES])


IDX = {a: i for i, a in enumerate(ARMNAMES)}
B = [IDX[f"B{s}"] for s in SEEDS]
S = [IDX[f"S{s}"] for s in SEEDS]


def boot(W):
    _, _, vals = subject_bootstrap(W, aucs, n_boot=NB, seed=BSEED)
    return aucs(W), vals                 # point (n_arms,), resamples (n_ok, n_arms)


def ci(v, q):
    v = np.asarray(v, float)
    if v.size == 0 or not np.isfinite(v).all():
        raise SystemExit("missing or non-finite bootstrap value: no CI is reported")
    return float(np.percentile(v, q[0])), float(np.percentile(v, q[1]))


def contrasts(pt, vals):
    """Every contrast as (point, resample vector)."""
    out = {}
    f = {"Dbar": lambda x: x[..., IDX["A"]] - x[..., B].mean(axis=-1),
         "A-C": lambda x: x[..., IDX["A"]] - x[..., IDX["C"]],
         "Bbar-C": lambda x: x[..., B].mean(axis=-1) - x[..., IDX["C"]],
         "A-Sbar": lambda x: x[..., IDX["A"]] - x[..., S].mean(axis=-1),
         "Sbar-Bbar": lambda x: x[..., S].mean(axis=-1) - x[..., B].mean(axis=-1)}
    for j, s in enumerate(SEEDS):
        f[f"A-B{s}"] = (lambda i: lambda x: x[..., IDX["A"]] - x[..., i])(B[j])
        f[f"A-S{s}"] = (lambda i: lambda x: x[..., IDX["A"]] - x[..., i])(S[j])
        f[f"S{s}-B{s}"] = (lambda i, k: lambda x: x[..., i] - x[..., k])(S[j], B[j])
        keep = [b for b in B if b != B[j]]
        f[f"Dbar_without_{s}"] = (lambda kk: lambda x: x[..., IDX["A"]] - x[..., kk].mean(axis=-1))(keep)
    for k, fn in f.items():
        out[k] = (float(fn(pt)), fn(vals))
    return out


def sup_label(lo, hi):
    if lo > M:
        return SL["lower_gt_margin"]
    if lo > 0:
        return SL["lower_in_0_margin"]
    if hi < 0:
        return SL["upper_lt_0"]
    return SL["otherwise"]


def eq_label(lo90, hi90):
    return EQ["inside"] if (lo90 > -M and hi90 < M) else EQ["outside"]


def labels(lo95, hi95, lo90, hi90):
    sl, el = sup_label(lo95, hi95), eq_label(lo90, hi90)
    parts = [x for x in [sl if sl != SL["otherwise"] else None, el if el == EQ["inside"] else None] if x]
    return sl, el, "; ".join(parts) if parts else "inconclusive"


def per_fold_auc(set_name, clf):
    d = pred[(pred.set == set_name) & (pred.clf == clf)]
    return d.groupby(["repeat", "fold"]).apply(lambda h: roc_auc_score(h.y, h.score), include_groups=False)


# ---- main computation: one joint bootstrap per (clf, rep)
auroc_rows, sec_rows, R = [], [], {}
for clf in CLFS:
    for rep in REPS:
        W = wide(clf, rep)
        pt, vals = boot(W)
        R[(clf, rep)] = (pt, vals, contrasts(pt, vals), len(W), len(vals))
        for a, s in arms(rep):
            d = pred[(pred.set == s) & (pred.clf == clf)]
            rr = [roc_auc_score(h.y, h.score) for _, h in d.groupby("repeat")]
            lo, hi = ci(vals[:, IDX[a]], C95)
            auroc_rows.append(dict(set=s, arm=a, clf=clf, rep=rep, n_patients=len(W), auroc_mean_of_repeats=np.mean(rr),
                                   sd=np.std(rr, ddof=1), auroc_repeat_averaged=pt[IDX[a]], ci_lo=lo, ci_hi=hi))
        fa = per_fold_auc(f"P5A_{rep}", clf)
        for name, (p, v) in R[(clf, rep)][2].items():
            lo, hi = ci(v, C95)
            lo90, hi90 = ci(v, C90)
            row = dict(clf=clf, rep=rep, contrast=name, delta=p, ci95_lo=lo, ci95_hi=hi, ci90_lo=lo90, ci90_hi=hi90,
                       n_boot_used=len(v))
            if name.startswith("A-B"):
                fb = per_fold_auc(f"P5B{name[3:]}_{rep}", clf)
                row["folds_A_gt"] = f"{int(((fa - fb) > 0).sum())}/{len(fa)}"
            sec_rows.append(row)
A = pd.DataFrame(auroc_rows)
A.to_csv(f"{T}/auroc.csv", index=False)
SEC = pd.DataFrame(sec_rows)

# ---- primary (RF, stft) + seed sensitivity + subset sensitivity
pclf, prep = CFG["classifiers"]["decides"], CFG["representations"]["primary"]
pt, vals, CT, n_pat, n_ok = R[(pclf, prep)]
prim = []


def label_row(kind, name, p, v, n, extra=None):
    lo, hi = ci(v, C95)
    lo90, hi90 = ci(v, C90)
    sl, el, ov = labels(lo, hi, lo90, hi90)
    r = dict(kind=kind, contrast=name, n_patients=n, delta=p, ci95_lo=lo, ci95_hi=hi, ci90_lo=lo90, ci90_hi=hi90,
             superiority=sl, equivalence=el, overall=ov, n_boot_used=len(v))
    r.update(extra or {})
    prim.append(r)
    return r


P0 = label_row("primary", "Dbar = mean_k AUROC(A) - AUROC(B_k)", *CT["Dbar"], n_pat)
dk = np.array([CT[f"A-B{s}"][0] for s in SEEDS])
for s in SEEDS:
    lo, hi = ci(CT[f"A-B{s}"][1], C95)
    prim.append(dict(kind="per_seed", contrast=f"A - B{s}", n_patients=n_pat, delta=CT[f"A-B{s}"][0], ci95_lo=lo, ci95_hi=hi,
                     folds_A_gt=SEC[(SEC.clf == pclf) & (SEC.rep == prep) & (SEC.contrast == f"A-B{s}")].folds_A_gt.iloc[0]))
loso = [label_row("leave_one_seed_out", f"Dbar without seed {s}", *CT[f"Dbar_without_{s}"], n_pat) for s in SEEDS]
labels_change = any((r["superiority"], r["equivalence"]) != (P0["superiority"], P0["equivalence"]) for r in loso)

# P5-A1 subset sensitivity (phase counts, primary representation, outer-test recordings)
PC = pd.read_csv(CFG["outputs"]["phase_counts"])
pcs = PC[(PC.rep == prep) & (PC.role == "test")]
bpass = pcs[[f"B{s}_pass" for s in SEEDS]].all(axis=1)
flag = pcs.A_pass & ~bpass
excluded = set(pcs.patient_id[flag])
strict_bad = set(pcs.patient_id[~(pcs.A_pass & bpass)])
all_pat = set(pred.patient_id)
sub_rows = {}
for kind, keep in [("sensitivity_subset", all_pat - excluded), ("strict_subset_descriptive", all_pat - strict_bad)]:
    Ws = wide(pclf, prep, keep)
    pts, vs = boot(Ws)
    c = contrasts(pts, vs)
    r = label_row(kind, "Dbar on subset", *c["Dbar"], len(Ws),
                  dict(n_patients_excluded=len(all_pat) - len(Ws), positives=int(Ws.y.sum())))
    if kind == "strict_subset_descriptive":
        r.update(superiority="descriptive", equivalence="descriptive", overall="descriptive")
    sub_rows[kind] = r
PR = pd.DataFrame(prim)
PR.to_csv(f"{T}/primary.csv", index=False)
SEC.to_csv(f"{T}/secondary.csv", index=False)

# ---- phase-count summary (P5-A1 a)
pc_rows = []
for rep in REPS:
    for role in ["all", "test"]:
        d = PC[PC.rep == rep] if role == "all" else PC[(PC.rep == rep) & (PC.role == "test")]
        hasA = d[d.A_pass]
        row = dict(rep=rep, role=role, rows=len(d), rows_with_A_features=len(hasA))
        for s in SEEDS:
            row[f"B{s}_below_min"] = int((~hasA[f"B{s}_pass"]).sum())
        row["any_B_below_min"] = int((~hasA[[f"B{s}_pass" for s in SEEDS]].all(axis=1)).sum())
        row["share_any_B_below_min"] = row["any_B_below_min"] / max(1, len(hasA))
        pc_rows.append(row)
PCS = pd.DataFrame(pc_rows)
PCS.to_csv(f"{T}/phase_counts_summary.csv", index=False)

# ---- agreement (outer-test recordings), by seed and murmur class
SLOG = pd.read_csv(CFG["outputs"]["shift_log"])
st = SLOG[SLOG.role == "test"]
AG = pd.concat([st.groupby(["seed", "murmur"]).agg(n=("rec_id", "size"), residual=("residual", "mean"), chance=("chance", "mean"),
                                                   residual_B_124=("residual_B_124", "mean"), residual_S_124=("residual_S_124", "mean"),
                                                   d_r_median=("d_r", "median"), T_r_median=("T_r", "median")).reset_index(),
                st.groupby(["seed"]).agg(n=("rec_id", "size"), residual=("residual", "mean"), chance=("chance", "mean"),
                                         residual_B_124=("residual_B_124", "mean"), residual_S_124=("residual_S_124", "mean"),
                                         d_r_median=("d_r", "median"), T_r_median=("T_r", "median")).reset_index().assign(murmur="all")])
AG.to_csv(f"{T}/agreement.csv", index=False)

# ---- support audit summary (P5-A2 item 3)
SA = pd.read_csv(large_log_path(CFG["outputs"]["support_audit"]))
# S_support_identical_to_A compares column SETS: the build compares S's and A's effective-support column sets in every
# (recording, rep, seed) row (hard failure otherwise) and logs how many rows it compared; require that every row of the
# support audit was compared and every fold passed, in addition to equal column counts.
BF = pd.read_csv(CFG["outputs"]["build_folds"])
if "n_S_support_set_compared" not in BF.columns:
    raise SystemExit(f"{CFG['outputs']['build_folds']} has no set-level S support check (rebuild with scripts/p5_run.py)")
S_SET_OK = bool(BF.invariants_pass.all() and int(BF.n_S_support_set_compared.sum()) == len(SA))
sa_rows = []
for (rep, seed), d in SA.groupby(["rep", "seed"]):
    e = d[d.A_has_features]
    sa_rows.append(dict(rep=rep, seed=seed, rows=len(d), rows_with_A_features=len(e),
                        S_support_identical_to_A=S_SET_OK and bool((d.sup_S == d.sup_A).all()),
                        n_selected_median=float(e.n_selected.median()), sup_A_median=float(e.sup_A.median()),
                        sup_B_median=float(e.sup_B.median()), share_sup_B_ne_A=float((e.sup_B != e.sup_A).mean()),
                        jaccard_AB_mean=float(e.jaccard_AB.mean()), jaccard_AB_p05=float(e.jaccard_AB.quantile(0.05)),
                        jaccard_AB_median=float(e.jaccard_AB.median()), jaccard_AB_min=float(e.jaccard_AB.min())))
SAS = pd.DataFrame(sa_rows)
SAS.to_csv(f"{T}/support_audit_summary.csv", index=False)

# ---- json
agr = st.groupby("seed")[["residual", "chance", "residual_B_124", "residual_S_124"]].mean()
json.dump(dict(governing=dict(tag=GOV["tag"], commit=GOV_COMMIT, lock=GOV["lock_file"]),
               gate_G_A=gate_rows,
               primary=dict(clf=pclf, rep=prep, n_patients=n_pat, n_boot_used=P0["n_boot_used"], delta_bar=P0["delta"],
                            ci95=[P0["ci95_lo"], P0["ci95_hi"]], ci90=[P0["ci90_lo"], P0["ci90_hi"]],
                            superiority=P0["superiority"], equivalence=P0["equivalence"], overall=P0["overall"]),
               per_seed={str(s): dict(delta=float(dk[j]), ci95=list(ci(CT[f"A-B{s}"][1], C95)),
                                      residual_agreement=float(agr.loc[s, "residual"]), chance_agreement=float(agr.loc[s, "chance"]))
                         for j, s in enumerate(SEEDS)},
               seed_sd=float(np.std(dk, ddof=1)), seed_range=[float(dk.min()), float(dk.max())],
               leave_one_seed_out=[dict(dropped=s, delta=r["delta"], superiority=r["superiority"], equivalence=r["equivalence"])
                                   for s, r in zip(SEEDS, loso)],
               sensitive_to_shift_realization=bool(labels_change),
               subset_sensitivity={k: {kk: v[kk] for kk in ["n_patients", "n_patients_excluded", "delta", "ci95_lo", "ci95_hi",
                                                             "ci90_lo", "ci90_hi", "superiority", "equivalence", "overall"]}
                                   for k, v in sub_rows.items()}),
          open("results/logs/p5_analysis.json", "w"), indent=2, default=float)

# ---- figure (RF, stft): arm AUROCs with 95 % CIs; Dbar with 90 % (and 95 %) CI against the +/-0.03 band
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"A": "#257de0", "B": "#f47230", "S": "#00b894", "C": "#8a8a8a"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1.6, 1]))
names = ARMNAMES
for i, a in enumerate(names):
    lo, hi = ci(vals[:, IDX[a]], C95)
    c = COL[a[0]]
    ax1.plot([i, i], [lo, hi], color=c, lw=2, solid_capstyle="round")
    ax1.plot(i, pt[IDX[a]], "o", ms=8, color=c, mec="white", mew=2)
ax1.set_xticks(range(len(names)), [n.replace("B", "B ").replace("S", "S ") for n in names], fontsize=9, color=INK)
ax1.set_ylabel("AUROC (repeat-averaged, 95 % CI)", color=INK)
ax1.set_title("Arms, RF, stft", loc="left", color=INK, fontsize=11)
lo_, hi_ = ax1.get_ylim()
ax1.set_ylim(lo_, hi_ + 0.035)
for x, t in [(0, "A correct"), (3, "B shifted"), (8, "S support-preserving"), (11, "C pooled")]:
    ax1.annotate(t, (x, ax1.get_ylim()[1]), xytext=(0, -12), textcoords="offset points", ha="center", fontsize=8, color=INK2)
ys = [("Dbar", "Δ̄ = A − B̄ (primary)")] + [(f"A-B{s}", f"A − B {s}") for s in SEEDS] + [("A-Sbar", "A − S̄ (grouping)"), ("Sbar-Bbar", "S̄ − B̄ (S2 location)")]
ax2.axvspan(-M, M, color="#eeeeee", zorder=0)
ax2.axvline(0, color=INK2, lw=1)
for j, (k, lab) in enumerate(ys):
    p, v = CT[k]
    y = len(ys) - 1 - j
    lo, hi = ci(v, C95)
    ax2.plot([lo, hi], [y, y], color=INK2 if j else INK, lw=1, alpha=0.6)
    if j == 0:
        lo90, hi90 = ci(v, C90)
        ax2.plot([lo90, hi90], [y, y], color=COL["A"], lw=4, solid_capstyle="round")
    ax2.plot(p, y, "o", ms=8 if j == 0 else 6, color=COL["A"] if j == 0 else INK2, mec="white", mew=1.5)
ax2.set_yticks(range(len(ys)), [l for _, l in ys][::-1], fontsize=9, color=INK)
ax2.set_xlabel("ΔAUROC (thin: 95 % CI; thick: 90 % CI)", color=INK)
ax2.set_title("Contrasts; grey band = ±0.03 margin", loc="left", color=INK, fontsize=11)
for ax in (ax1, ax2):
    ax.grid(axis="x" if ax is ax2 else "y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2)
fig.tight_layout()
os.makedirs("results/figures", exist_ok=True)
fig.savefig(CFG["outputs"]["figure"], dpi=160)

pd.set_option("display.width", 250)
print(A.round(4).to_string(index=False))
print(PR.round(4).to_string(index=False))
print(SEC[SEC.clf == pclf].round(4).to_string(index=False))
print(PCS.to_string(index=False))
print(AG.round(4).to_string(index=False))
print(SAS.round(4).to_string(index=False))
print("labels change under leave-one-seed-out:", labels_change)
