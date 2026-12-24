"""Phase 7D-1 analysis (docs/PROTOCOL_PHASE7D1.md + P7D1-A1). Written and committed before any score was looked at.

One row per patient (874); one column per model x arm (x CNN seed) = score averaged over the 5 repeats. One joint linked-subject
bootstrap (subject_bootstrap, 2,000 resamples, seed 2) gives every AUROC, subset AUROC, sensitivity and specificity, so all
contrasts share the resamples. Arm AUROC = mean of the seed-level AUROCs (A1). Subsets: heart-rate groups (A1), the 838
patients of the expert-label arm, tertiles of the patient's mean column disagreement (numpy quantile 1/3, 2/3).
Sensitivity / specificity at the frozen thresholds: mean over repeats (and seeds) of the per-repeat values.
Outputs: results/tables/p7d/res_{gates,auroc,primary,below_pf,secondary,sens_spec,hr,tertiles,murmur,maxauc}.csv,
res_summary.json. usage: .venv/bin/python scripts/p7d_analyze.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import p7d_run_common as R
from p7d_run_common import A1, E, check
from ec418.evaluation.metrics import subject_bootstrap

OUT, NB = R.OUT, 2000
G = "res_gates.csv"
if os.path.exists(f"{OUT}/{G}"):
    os.remove(f"{OUT}/{G}")
R.gate("G-LOCK, G-FROZEN (analysis)", True, f"locks verified; {R.verify_inputs()} files equal the manifests", G)
for f in ["run_gates_rf.csv", "run_gates_linear.csv", "run_gates_cnn.csv"]:
    g = pd.read_csv(f"{OUT}/{f}")
    R.gate(f"run gates: {f}", g.passed.all(), f"{int(g.passed.sum())}/{len(g)} passed", G)
c = pd.read_csv(f"{OUT}/a1_gate_check.csv")
R.gate("G-CINC", bool(c[c.gate == "G-CINC"].ok.all()), str(c[c.gate == "G-CINC"].checked.iloc[0]), G)

TE = R.FT[R.FT.role == "test"][["repeat", "patient_id", "subject_id", "y"]].sort_values(["repeat", "patient_id"]).reset_index(drop=True)
W = R.FT[["patient_id", "subject_id", "y"]].drop_duplicates().sort_values("patient_id").reset_index(drop=True)
COL, HIT, bad = {}, {}, []


def add(model, arm, seed, d):
    d = d.sort_values(["repeat", "patient_id"]).reset_index(drop=True)
    if len(d) != len(TE) or not d[["repeat", "patient_id", "subject_id", "y"]].astype(int).equals(TE.astype(int)) or d.score.isna().any():
        bad.append((model, arm, seed))
        return
    COL[(model, arm, seed)] = d.groupby("patient_id").score.mean()
    if "thr_spec80" in d and d.thr_spec80.notna().all():
        for t in ["thr_spec80", "thr_wacc"]:
            HIT[(model, arm, seed, t)] = (d.score >= d[t]).astype(float).groupby(d.patient_id).mean()


rf, li, cn = (pd.read_csv(f"results/predictions/p7d_{x}_predictions.csv.gz") for x in ["rf", "linear", "cnn"])
o6, o7, oc = pd.read_csv("results/predictions/p6_r1_predictions.csv"), pd.read_csv("results/predictions/p7_r1_predictions.csv"), pd.read_csv("results/predictions/p7c_predictions.csv.gz")
add("RF", "REFfull", 0, o6[(o6.set == "P6A_stft") & (o6.clf == "RF")])
add("RF", "PFfull", 0, o7[(o7.set == "P7PF_stft") & (o7.clf == "RF")])
for a, d in rf.groupby("arm"):
    add("RF", a, 0, d)
for (m, a), d in li.groupby(["model", "arm"]):
    add(m, a, 0, d)
for j in range(1, 6):
    for a, b in [("REFfull", "REF"), ("PFfull", "PF")]:
        add("CNN", a, j, oc[(oc.arm == b) & (oc.seed == j)])
    for a in sorted(set(cn.arm) - {"REFfull", "PFfull"}):
        add("CNN", a, j, cn[(cn.arm == a) & (cn.seed == j)])
R.gate("G-KEYS", not bad and len(COL) == 9 + 7 + 6 + 45, f"{len(COL)} model x arm x seed blocks: 874 patients x 5 repeats equal to the folds file; bad: {bad[:4]}", G)
for a in sorted({k[1] for k in COL if k[0] == "CNN"}):
    COL[("CNN", a, "avg")] = pd.concat([COL[("CNN", a, j)] for j in range(1, 6)], axis=1).mean(axis=1)
NAMES, HN = list(COL), list(HIT)
S = np.column_stack([COL[n].reindex(W.patient_id).values for n in NAMES])
H = np.column_stack([HIT[n].reindex(W.patient_id).values for n in HN])
check(np.isfinite(S).all() and np.isfinite(H).all(), "missing score")

HR = pd.read_csv("results/tables/p7e/design_hr_patients.csv").set_index("patient_id")
W["hr"] = A1.hr_group(HR.hr_bpm.reindex(W.patient_id).values)
AG = pd.read_csv(f"{OUT}/agreement_rows.csv.gz")
AG["dis"] = AG.n_disagree / AG.n_cs
W["dis"] = AG.groupby("patient_id").dis.mean().reindex(W.patient_id).values
q = np.quantile(W.dis, [1 / 3, 2 / 3])
W["ter"] = np.where(W.dis <= q[0], "low", np.where(W.dis <= q[1], "mid", "high"))
AG["ok"] = AG.eligible_es_auto & AG.eligible_es_expert
n = AG[AG.ok].groupby("patient_id")["repeat"].nunique()
W["es"] = W.patient_id.isin(n.index[n == 5])
check(int(W.es.sum()) == 838, "expert-label evaluation set")
SUB = {"all": np.ones(len(W), bool), "within": W.hr.values == "within", "above": W.hr.values == "above", "es": W.es.values, **{t: W.ter.values == t for t in ["low", "mid", "high"]}}
W["row"] = np.arange(len(W))


def auc(X, y):
    r = rankdata(X, axis=0)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        raise RuntimeError("one class only in a resample")
    return (r[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def metric(df):
    i, y = df.row.values, df.y.values
    out = [auc(S[i[m[i]]], y[m[i]]) for m in SUB.values()]
    return np.concatenate(out + [H[i[y == 1]].mean(axis=0), 1 - H[i[y == 0]].mean(axis=0)])


PT = metric(W)
for i, nme in enumerate(NAMES):
    check(abs(PT[i] - roc_auc_score(W.y, S[:, i])) < 1e-12, nme, "AUROC differs from sklearn")
_, _, B = subject_bootstrap(W, metric, n_boot=NB, seed=2)
R.gate("G-BOOT", B.shape == (NB, len(PT)) and np.isfinite(B).all(), f"{B.shape[0]} joint resamples, all finite", G)
OFF = {s: i * len(NAMES) for i, s in enumerate(SUB)}


def a_(model, arm, sub="all", avg=False):
    ix = [OFF[sub] + i for i, x in enumerate(NAMES) if x[0] == model and x[1] == arm and ((x[2] == "avg") == avg)]
    check(len(ix) == (5 if model == "CNN" and not avg else 1), model, arm, "seed columns")
    A1.seed_mean_auroc(PT[ix])
    return np.r_[PT[ix].mean(), B[:, ix].mean(axis=1)]


def h_(model, arm, t, which):
    ix = [len(SUB) * len(NAMES) + (0 if which == "sens" else len(HN)) + i for i, x in enumerate(HN) if x[0] == model and x[1] == arm and x[3] == t]
    check(len(ix) == (5 if model == "CNN" else 1), model, arm, t)
    return np.r_[PT[ix].mean(), B[:, ix].mean(axis=1)]


def ci(v):
    p = np.percentile(v[1:], [2.5, 97.5, 1.25, 98.75])
    return dict(estimate=v[0], lo95=p[0], hi95=p[1], lo975=p[2], hi975=p[3])


def save(rows, name):
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/res_{name}.csv", index=False)
    print(f"\n== {name}\n" + d.round(4).to_string(index=False), flush=True)
    return d


au = save([dict(model=m, arm=a, **ci(a_(m, a))) for m in ["RF", "CNN", "linear", "contrast"] for a in ["REFfull", "REFcs", "DEPcs", "RETcs", "PFfull", "PFcs", "DEPall"] if any(x[:2] == (m, a) for x in NAMES)], "auroc")
for m, f, col in [("RF", "results/tables/p6/auroc.csv", None), ("CNN", "results/tables/p7c/auroc.csv", "REF")]:
    v = float(pd.read_csv(f).query("arm == 'REF' and model == 'CNN'").auroc.iloc[0]) if col else float(pd.read_csv(f"{OUT}/forecast.csv").set_index("model").auroc_correct_frozen["RF"])
    check(abs(a_(m, "REFfull")[0] - v) < 1e-9, m, "full-support AUROC differs from the committed value")
fc = pd.read_csv(f"{OUT}/forecast.csv").set_index("model")
pr, lab = [], {}
for m in ["RF", "CNN"]:
    d = ci(a_(m, "REFcs") - a_(m, "DEPcs"))
    fl = ci(a_(m, "REFcs"))["lo95"]
    lab[m] = E.endpoint(d["lo975"], d["lo95"], d["hi95"], fl)
    pr.append(dict(model=m, REFcs=a_(m, "REFcs")[0], REFcs_lo95=fl, DEPcs=a_(m, "DEPcs")[0], **d, label=lab[m]["label"], predicted_low=fc.predicted_low[m], predicted_high=fc.predicted_high[m]))
save(pr, "primary")
save([dict(model=m, contrast="PF-cs - DEP-cs", **(d := ci(a_(m, "PFcs") - a_(m, "DEPcs"))), below_phase_free=E.below_phase_free(d["lo975"])) for m in ["RF", "CNN"]], "below_pf")
sec = []
for m in ["RF", "CNN"]:
    sec += [dict(group="RET-cs loss", model=m, **ci(a_(m, "REFcs") - a_(m, "RETcs"))), dict(group="deployed minus retrained loss", model=m, **ci(a_(m, "RETcs") - a_(m, "DEPcs")))]
for m in ["linear", "contrast"]:
    sec.append(dict(group="deployed loss", model=m, **ci(a_(m, "REFcs") - a_(m, "DEPcs"))))
sec += [dict(group="RET-cs loss", model="linear", **ci(a_("linear", "REFcs") - a_("linear", "RETcs"))), dict(group="deployed minus retrained loss", model="linear", **ci(a_("linear", "RETcs") - a_("linear", "DEPcs")))]
for m in ["RF", "CNN", "linear", "contrast"]:
    sec += [dict(group="expert labels: REF-es", model=m, **ci(a_(m, "REFes", "es"))), dict(group="expert labels: DEP-es", model=m, **ci(a_(m, "DEPes", "es"))),
            dict(group="expert labels: loss", model=m, **ci(a_(m, "REFes", "es") - a_(m, "DEPes", "es")))]
for m in ["RF", "CNN", "linear", "contrast"]:
    sec.append(dict(group="deployment without exclusions: loss", model=m, **ci(a_(m, "REFfull") - a_(m, "DEPall"))))
for x, y in [("REFcs", "DEPcs"), ("REFcs", "RETcs"), ("PFcs", "DEPcs"), ("REFfull", "DEPall")]:
    sec.append(dict(group=f"sensitivity (scores averaged over seeds): {x} - {y}", model="CNN", **ci(a_("CNN", x, avg=True) - a_("CNN", y, avg=True))))
save(sec, "secondary")
mx = []
for m in ["RF", "CNN", "linear", "contrast"]:
    for a, s in [("DEPcs", "all"), ("DEPall", "all"), ("DEPes", "es")]:
        v = a_(m, a, s)
        mx.append(dict(model=m, arm=a, auroc=v[0], **ci(np.maximum(v, 1 - v))))
save(mx, "maxauc")
ss = []
for m in ["RF", "CNN"]:
    for t in ["thr_spec80", "thr_wacc"]:
        for w in ["sens", "spec"]:
            x, y = h_(m, "REFcs", t, w), h_(m, "DEPcs", t, w)
            ss.append(dict(model=m, threshold=t, measure=w, REFcs=x[0], DEPcs=y[0], **{f"change_{k}": v for k, v in ci(y - x).items() if "975" not in k}))
save(ss, "sens_spec")
for name, keys in [("hr", ["within", "above"]), ("tertiles", ["low", "mid", "high"])]:
    rows = []
    for s in keys:
        k = SUB[s]
        for m in ["RF", "CNN"]:
            rows.append(dict(group=s, patients=int(k.sum()), present=int(W.y[k].sum()), absent=int((1 - W.y[k]).sum()), disagreement_mean=float(W.dis[k].mean()), model=m,
                             REFcs=a_(m, "REFcs", s)[0], DEPcs=a_(m, "DEPcs", s)[0], **{a: b for a, b in ci(a_(m, "REFcs", s) - a_(m, "DEPcs", s)).items() if "975" not in a}))
    save(rows, name)
# agreement by murmur status: after the primary, descriptive
AG["un"] = (AG.n_un1 + AG.n_un3) / (AG.n_on1 + AG.n_on3)
AG["sw"] = AG.n_swap24 / AG.n_cs
AG["half"] = (AG.dis > .5).astype(float)
Q = AG.groupby(["patient_id", "rec_id"])[["dis", "un", "sw", "half"]].mean().reset_index().merge(W[["patient_id", "subject_id", "y"]], on="patient_id")
f = lambda d: (d.loc[d.y == 1, ["dis", "un", "sw", "half"]].mean() - d.loc[d.y == 0, ["dis", "un", "sw", "half"]].mean()).values            # noqa: E731
_, _, b = subject_bootstrap(Q, f, n_boot=NB, seed=2)
save([dict(measure=n, present=Q[Q.y == 1][c].mean(), absent=Q[Q.y == 0][c].mean(), difference=f(Q)[i], lo95=np.percentile(b[:, i], 2.5), hi95=np.percentile(b[:, i], 97.5))
      for i, (c, n) in enumerate([("dis", "column disagreement"), ("un", "unmatched onsets"), ("sw", "systole/diastole swaps"), ("half", "share with disagreement > 0.5")])], "murmur")
M = E.meanings(lab["RF"], lab["CNN"])
json.dump(dict(labels={m: lab[m]["label"] for m in lab}, meanings=M, disagreement_tertile_bounds=q.tolist()), open(f"{OUT}/res_summary.json", "w"), indent=1)
print("\nlabels:", {m: lab[m]["label"] for m in lab}, "\nregistered meaning:", M or "none applies; each endpoint is reported by itself")
