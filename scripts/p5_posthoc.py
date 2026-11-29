"""POST-HOC analysis of Phase 5 (NOT pre-registered). Written after the Phase-5 results (tag phase5-results) and the
audit (docs/P5_AUDIT.md); it changes no tagged result and no locked file and makes no confirmatory claim.

1. RF, stft, the same 874 patients: repeat-averaged patient scores, one joint subject bootstrap (2000 resamples, seed 2,
   ec418.evaluation.metrics.subject_bootstrap) over A, B_k, S_k, C (results/predictions/p5_predictions.csv), the
   whole-signal baseline W_stft (results/predictions/e1_predictions.csv) and W_stft + SC_q (G2_Wstft_SCq,
   results/predictions/p3_g2_predictions.csv). B-bar / S-bar = mean_k AUROC(B_k) / AUROC(S_k) (scores never averaged
   across seeds). Paired contrasts A - W_stft, C - W_stft (and against W_stft + SC_q). Consistency check: the rows and
   resamples are those of scripts/p5_analyze.py, so A's and C's AUROC and CI must equal results/tables/p5/auroc.csv.
2. Descriptive univariate patient-level AUROC (murmur Present vs Absent) of each of Arm A's 68 stft patient features
   (34 recording features x {median, max} over a patient's recordings, ec418.features.extract.aggregate_patient) and of
   the same features under B_k (B_101 named in the request; all five seeds reported). Features are fold-specific: a
   patient's value in repeat r is taken from the outer fold in which the patient is a test patient, then averaged over
   the 5 repeats (as the scores are). AUROC is oriented by Arm A's direction (A's AUROC >= 0.5; B uses A's orientation,
   so B < 0.5 means the association reversed); B is also reported direction-free, max(AUROC, 1 - AUROC), because a
   classifier can use a reversed feature.
   For the C-vs-W explanation the same is computed for C (17 x 2) and W_stft (34 x 2; not fold-specific).
3. Figure: AUROC with 95 % CI of W_stft, C, B-bar, S-bar and A.
usage: .venv/bin/python scripts/p5_posthoc.py
-> results/tables/p5_posthoc/{auroc,contrasts,univariate_features,univariate_groups}.csv,
   results/logs/p5_posthoc.json, results/figures/p5_posthoc_auroc.png
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ec418.evaluation.metrics import subject_bootstrap
from ec418.features.extract import aggregate_patient

STATUS = "post-hoc (not pre-registered)"
CFG = json.load(open("configs/protocol_v4.json"))
SEEDS = CFG["shift"]["seeds"]
NB, BSEED = CFG["bootstrap"]["n_boot"], CFG["bootstrap"]["seed"]
C95 = CFG["bootstrap"]["ci95"]
CLF, REP = "RF", "stft"
KEY = ["patient_id", "subject_id", "y"]
T = "results/tables/p5_posthoc"
os.makedirs(T, exist_ok=True)
FT = pd.read_csv(CFG["data"]["folds"])

# ---------------------------------------------------------------- 1. AUROC on the same patients, joint bootstrap
pred = pd.read_csv(CFG["outputs"]["predictions"])
e1 = pd.read_csv("results/predictions/e1_predictions.csv")
g2 = pd.read_csv(CFG["data"]["g2_predictions"])
SRC = ([("A", pred, f"P5A_{REP}")] + [(f"B{s}", pred, f"P5B{s}_{REP}") for s in SEEDS]
       + [(f"S{s}", pred, f"P5S{s}_{REP}") for s in SEEDS] + [("C", pred, f"P5C_{REP}")])
P5ARMS = [a for a, _, _ in SRC]
SRC += [("W_stft", e1, "W_stft"), ("W_stft+SC_q", g2, "G2_Wstft_SCq")]
NAMES = [a for a, _, _ in SRC]
W = None
for a, df, s in SRC:
    d = df[(df.set == s) & (df.clf == CLF)]
    if d.groupby("repeat").patient_id.nunique().tolist() != [874] * 5 or d.duplicated(["patient_id", "repeat"]).any():
        raise SystemExit(f"{s}: not exactly one prediction per patient and repeat for 874 patients")
    d = d.groupby(KEY, as_index=False).score.mean().rename(columns={"score": a})
    W = d if W is None else W.merge(d, on=KEY, how="inner", validate="one_to_one")
if len(W) != 874 or W[NAMES].isna().any().any():
    raise SystemExit("the sets do not cover the same 874 patients")
IDX = {a: i for i, a in enumerate(NAMES)}
B = [IDX[f"B{s}"] for s in SEEDS]
S = [IDX[f"S{s}"] for s in SEEDS]


def aucs(df):
    return np.array([roc_auc_score(df.y, df[a]) for a in NAMES])


pt = aucs(W)
_, _, vals = subject_bootstrap(W, aucs, n_boot=NB, seed=BSEED)
if len(vals) != NB or not np.isfinite(vals).all():
    raise SystemExit("bootstrap produced missing values")


def ci(v):
    return float(np.percentile(v, C95[0])), float(np.percentile(v, C95[1]))


stat = {a: (lambda i: lambda x: x[..., i])(IDX[a]) for a in NAMES}
stat["Bbar"] = lambda x: x[..., B].mean(axis=-1)
stat["Sbar"] = lambda x: x[..., S].mean(axis=-1)
LABEL = {"A": "A correct phases (34 aligned features)", "Bbar": "B-bar shifted phases (mean of 5 seeds)",
         "Sbar": "S-bar support-preserving regrouping (mean of 5 seeds)", "C": "C pooled selected audio (17 features)",
         "W_stft": "W_stft whole signal (34 features)", "W_stft+SC_q": "W_stft + SC_q (37 features)"}
arow = []
for a in ["W_stft", "W_stft+SC_q", "C", "Bbar", "Sbar", "A"] + [f"B{s}" for s in SEEDS] + [f"S{s}" for s in SEEDS]:
    lo, hi = ci(stat[a](vals))
    arow.append(dict(status=STATUS, clf=CLF, rep=REP, arm=a, description=LABEL.get(a, ""), n_patients=len(W),
                     auroc=float(stat[a](pt)), ci95_lo=lo, ci95_hi=hi))
AUR = pd.DataFrame(arow)
# consistency with the tagged results (same rows, same resamples)
ref = pd.read_csv("results/tables/p5/auroc.csv")
ref = ref[(ref.clf == CLF) & (ref.rep == REP)].set_index("arm")
for a in P5ARMS:
    r = AUR.set_index("arm").loc[a]
    if max(abs(r.auroc - ref.loc[a, "auroc_repeat_averaged"]), abs(r.ci95_lo - ref.loc[a, "ci_lo"]),
           abs(r.ci95_hi - ref.loc[a, "ci_hi"])) > 1e-12:
        raise SystemExit(f"{a}: differs from results/tables/p5/auroc.csv (resamples not identical)")
CON = [("A - W_stft", "A", "W_stft"), ("C - W_stft", "C", "W_stft"), ("A - (W_stft+SC_q)", "A", "W_stft+SC_q"),
       ("C - (W_stft+SC_q)", "C", "W_stft+SC_q"), ("Bbar - W_stft", "Bbar", "W_stft"), ("Sbar - W_stft", "Sbar", "W_stft"),
       ("W_stft+SC_q - W_stft", "W_stft+SC_q", "W_stft")]
crow = []
for name, x, y in CON:
    v = stat[x](vals) - stat[y](vals)
    lo, hi = ci(v)
    crow.append(dict(status=STATUS, clf=CLF, rep=REP, contrast=name, n_patients=len(W),
                     delta=float(stat[x](pt) - stat[y](pt)), ci95_lo=lo, ci95_hi=hi, share_resamples_gt0=float((v > 0).mean())))
CONT = pd.DataFrame(crow)
AUR.to_csv(f"{T}/auroc.csv", index=False)
CONT.to_csv(f"{T}/contrasts.csv", index=False)


# ---------------------------------------------------------------- 2. univariate patient-level feature AUROC
def patient_features(set_name, fold_specific=True):
    """Patient x feature matrix: per repeat the outer-test value (fold-specific sets), averaged over repeats."""
    if not fold_specific:
        rec = pd.read_csv(f"data/processed/rec_features_{set_name}.csv")
        return aggregate_patient(rec, [c for c in rec.columns if c not in META])
    reps = []
    for r in sorted(FT.repeat.unique()):
        parts = []
        for k in sorted(FT.outer_fold.unique()):
            test = set(FT[(FT.repeat == r) & (FT.outer_fold == k) & (FT.role == "test")].patient_id)
            rec = pd.read_csv(CFG["outputs"]["features"].format(r=r, k=k, SET=set_name))
            P = aggregate_patient(rec, [c for c in rec.columns if c not in META])
            parts.append(P[P.index.isin(test)])
        Pr = pd.concat(parts)
        if Pr.index.duplicated().any():
            raise SystemExit(f"{set_name} r{r}: patient in more than one outer test fold")
        reps.append(Pr)
    return pd.concat(reps).groupby(level=0).mean()      # NaN-aware mean over repeats


META = ["rec_id", "patient_id", "subject_id", "location", "murmur"]
y = W.set_index("patient_id").y


def uni(P):
    out = {}
    for c in P.columns:
        v = P[c].reindex(y.index)
        ok = v.notna()
        out[c] = (roc_auc_score(y[ok], v[ok]), int(ok.sum()))
    return out


def group_of(feat):
    base = feat.split("_", 1)[1].rsplit("__", 1)[0]
    agg = feat.rsplit("__", 1)[1]
    if base.startswith("sysrel"):
        g = "cross-phase: systole / S1 (sysrel, 16 bands)"
    elif base.startswith("sdratio"):
        g = "cross-phase: systole / diastole (sdratio, 16 bands)"
    elif base == "sys_entropy":
        g = "systole only (systolic spectral entropy)"
    elif base == "dia_entropy":
        g = "diastole only (diastolic spectral entropy)"
    elif base.startswith("poolrel"):
        g = "C: pooled band share (poolrel, 16 bands)"
    elif base == "pool_entropy":
        g = "C: pooled spectral entropy"
    elif base.startswith("rel"):
        g = "W: whole-signal band share (rel, 16 bands)"
    elif base.startswith("burst"):
        g = "W: within-band burstiness q90/q50 (burst, 16 bands)"
    else:
        g = "W: spectral / frame entropy"
    band = int(base[-2:]) if base[-2:].isdigit() else np.nan
    return g, agg, band


PA = patient_features(f"P5A_{REP}")
PB = {s: patient_features(f"P5B{s}_{REP}") for s in SEEDS}
PC = patient_features(f"P5C_{REP}")
PW = patient_features("W_stft", fold_specific=False)
if len(PA.columns) != 68 or any(list(PB[s].columns) != list(PA.columns) for s in SEEDS):
    raise SystemExit("Arm A / B feature sets are not the expected 68 identical patient features")
uA, uB, uC, uW = uni(PA), {s: uni(PB[s]) for s in SEEDS}, uni(PC), uni(PW)
frow = []
for c, (a, n) in uA.items():
    g, agg, band = group_of(c)
    sign = 1 if a >= 0.5 else -1
    orient = (lambda v: v) if sign > 0 else (lambda v: 1 - v)
    r = dict(status=STATUS, arm="A", feature=c, group=g, aggregation=agg, band=band, n_patients=n, auroc_raw=a,
             direction="higher in Present" if sign > 0 else "lower in Present", auroc_A=orient(a))
    for s in SEEDS:
        r[f"auroc_B{s}"] = orient(uB[s][c][0])
    r["auroc_Bbar"] = float(np.mean([r[f"auroc_B{s}"] for s in SEEDS]))
    r["dirfree_A"] = max(a, 1 - a)
    r["dirfree_B101"] = max(uB[101][c][0], 1 - uB[101][c][0])
    r["dirfree_Bbar"] = float(np.mean([max(uB[s][c][0], 1 - uB[s][c][0]) for s in SEEDS]))
    r["loss_B101"] = r["auroc_A"] - r["auroc_B101"]
    r["loss_Bbar"] = r["auroc_A"] - r["auroc_Bbar"]
    frow.append(r)
for arm, u in [("C", uC), ("W_stft", uW)]:
    for c, (a, n) in u.items():
        g, agg, band = group_of(c)
        frow.append(dict(status=STATUS, arm=arm, feature=c, group=g, aggregation=agg, band=band, n_patients=n,
                         auroc_raw=a, direction="higher in Present" if a >= 0.5 else "lower in Present",
                         auroc_A=max(a, 1 - a)))
UF = pd.DataFrame(frow).rename(columns={"auroc_A": "auroc_oriented"})
UF.to_csv(f"{T}/univariate_features.csv", index=False)


def gsum(d):
    def med(col):
        return d[col].median() if col in d and d[col].notna().all() else np.nan
    return pd.Series(dict(n_features=len(d), median_auroc=d.auroc_oriented.median(), max_auroc=d.auroc_oriented.max(),
                          best_feature=d.loc[d.auroc_oriented.idxmax(), "feature"],
                          median_auroc_B101=d.auroc_B101.median() if "auroc_B101" in d and d.auroc_B101.notna().all() else np.nan,
                          max_auroc_B101=d.auroc_B101.max() if "auroc_B101" in d and d.auroc_B101.notna().all() else np.nan,
                          median_auroc_Bbar=d.auroc_Bbar.median() if "auroc_Bbar" in d and d.auroc_Bbar.notna().all() else np.nan,
                          median_loss_B101=d.loss_B101.median() if "loss_B101" in d and d.loss_B101.notna().all() else np.nan,
                          median_loss_Bbar=d.loss_Bbar.median() if "loss_Bbar" in d and d.loss_Bbar.notna().all() else np.nan,
                          n_reversed_B101=int((d.auroc_B101 < 0.5).sum()) if "auroc_B101" in d and d.auroc_B101.notna().all() else np.nan,
                          median_dirfree_B101=med("dirfree_B101"), median_dirfree_Bbar=med("dirfree_Bbar"),
                          median_dirfree_loss_B101=(d.dirfree_A - d.dirfree_B101).median() if "dirfree_B101" in d and d.dirfree_B101.notna().all() else np.nan))


UG = UF.groupby(["arm", "group"], sort=False).apply(gsum, include_groups=False).reset_index()
UG.insert(0, "status", STATUS)
UG.to_csv(f"{T}/univariate_groups.csv", index=False)

# ---------------------------------------------------------------- json + figure
missingA = int(PA.reindex(y.index).isna().all(axis=1).sum())
json.dump(dict(status=STATUS, clf=CLF, rep=REP, n_patients=len(W), n_positive=int(W.y.sum()), n_subjects=int(W.subject_id.nunique()),
               n_boot=len(vals), boot_seed=BSEED, patients_without_A_features=missingA,
               auroc={r.arm: dict(auroc=r.auroc, ci95=[r.ci95_lo, r.ci95_hi]) for r in AUR.itertuples()},
               contrasts={r.contrast: dict(delta=r.delta, ci95=[r.ci95_lo, r.ci95_hi]) for r in CONT.itertuples()},
               consistency_with_p5_auroc_csv="A, B_k, S_k and C AUROC and 95 % CI identical (same rows and resamples)"),
          open("results/logs/p5_posthoc.json", "w"), indent=2)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
order = [("W_stft", "W_stft\nwhole signal", "#8a8a8a"), ("C", "C\npooled selected", "#8a8a8a"),
         ("Bbar", "B̄\nshifted phases", "#f47230"), ("Sbar", "S̄\nregrouped", "#00b894"), ("A", "A\ncorrect phases", "#257de0")]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
A_ = AUR.set_index("arm")
for i, (a, lab, col) in enumerate(order):
    r = A_.loc[a]
    ax.plot([i, i], [r.ci95_lo, r.ci95_hi], color=col, lw=2.2, solid_capstyle="round")
    ax.plot(i, r.auroc, "o", ms=9, color=col, mec="white", mew=2)
    ax.annotate(f"{r.auroc:.3f}", (i, r.ci95_hi), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(len(order)), [o[1] for o in order], fontsize=9, color=INK)
ax.set_ylabel("Patient AUROC (repeat-averaged, 95 % CI)", color=INK)
ax.set_title("Post-hoc (not pre-registered): RF, stft, 874 patients, joint subject bootstrap",
             loc="left", fontsize=10, color=INK)
lo_, hi_ = ax.get_ylim()
ax.set_ylim(lo_, hi_ + 0.02)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
for sp in ["left", "bottom"]:
    ax.spines[sp].set_color(GRID)
ax.tick_params(colors=INK2)
fig.tight_layout()
fig.savefig("results/figures/p5_posthoc_auroc.png", dpi=160)

pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 60)
print(f"*** {STATUS} ***")
print(AUR.drop(columns=["status", "description"]).round(4).to_string(index=False))
print(CONT.drop(columns="status").round(4).to_string(index=False))
print(UG.drop(columns="status").round(3).to_string(index=False))
print("patients without A features:", missingA)
