"""Independent audit of Phase 7C at tag phase7c-results (docs/P7C_AUDIT.md). Read-only for the repository.

Nothing here imports scripts/p7c_analyze.py, ec418.evaluation.* or ec418.deep.bind: AUROC, AUPRC, bootstrap, thresholds, labels,
mask construction, normalisation, the CNN forward pass and the fingerprints are re-implemented below. Library code under
audit is called only where the audit question is "does this code reproduce the saved artefact": ec418.deep.model.train
(refits), the LR-HSMM and span-detector fitting functions (rebuild with an access guard), and preprocess.

usage: .venv-deep/bin/python scripts/audit_p7c.py --out DIR STAGE [STAGE ...]
stages (each writes DIR/<stage>.json and prints it; no file inside the repository is written):
  stats      item 1 / 6: every AUROC, AUPRC, Brier, contrast, CI, verdict, threshold metric, seed table; RF columns
  folds      item 2: subjects vs raw headers, outer / inner folds, labels
  rebuild    item 2: log-mel from the raw WAVs; HSMM, E4q and labels rebuilt with outer-test annotations made unreadable
  rescore    items 1-3: every one of the 2,250 checkpoints re-scored by an independent forward pass; normalisation,
             early stopping and thresholds re-derived; label-swap variants and one-pool counterfactuals
  why        items 2-3: metadata-only and linear baselines, per-phase inputs, deployed-swap inversion
  null       item 2: refit with permuted training labels (repeat 0, all five folds)
  locks      item 4: lock files vs tags, diffs, run segments, interruptions
  refit      item 4: fits of every run segment refitted with the A1 code and with the A3 code
  device     item 5: REF j1 r0 k0 and every other arm of that fold on CPU and MPS
  perturb    item 5: the same MPS fit after a 1e-7 relative change of the initial weights
  doc        item 7: numbers of docs/P7C_RESULTS.md against the saved outputs and the recomputation
"""
import argparse
import glob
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

import numpy as np
import pandas as pd

ROOT = "data/interim/p7c"
RAW = "data/raw/circor_training_data"
FOLDS = "configs/folds_patient_level.csv"
TAB = "results/tables/p7c"
SEEDS, KS = [1, 2, 3, 4, 5], [101, 202, 303, 404, 505]
KJ = dict(zip(SEEDS, KS))
TRAINED = ["REF", "R1_SW_full", "R1_SW_sd", "R1_F050", "R1_G005", "PF"]
PROBES = ["SDY", "YSD", "YDS", "DSY", "DYS"]
CNN = TRAINED + ["R2_SW_full", "R2_SW_sd", "R2_F050", "R2_G005", "probe_uniform"] + [f"probe_perm_{p}" for p in PROBES]
MARGIN = 0.03


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, check=True).stdout


# ================================================================== own statistics
def wauc_table(y, S, W):
    """AUROC of every column of S (n, c) under every weight row of W (b, n): weighted Mann-Whitney with ties = 1/2."""
    out = np.empty((W.shape[0], S.shape[1]))
    for c in range(S.shape[1]):
        u, inv = np.unique(S[:, c], return_inverse=True)
        o = np.argsort(inv, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(inv[o]) > 0])
        pos = np.add.reduceat(W[:, o] * (y[o] == 1), starts, axis=1)
        neg = np.add.reduceat(W[:, o] * (y[o] == 0), starts, axis=1)
        below = np.cumsum(neg, axis=1) - neg
        out[:, c] = (pos * (below + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))
    return out


def wap_table(y, S, W):
    """Average precision (step-wise, tied scores grouped) under weights."""
    out = np.empty((W.shape[0], S.shape[1]))
    for c in range(S.shape[1]):
        u, inv = np.unique(-S[:, c], return_inverse=True)
        o = np.argsort(inv, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(inv[o]) > 0])
        pos = np.add.reduceat(W[:, o] * (y[o] == 1), starts, axis=1)
        al = np.add.reduceat(W[:, o].astype(float), starts, axis=1)
        tp, n = np.cumsum(pos, 1), np.cumsum(al, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            prec = np.where(n > 0, tp / n, 0.0)
        out[:, c] = (pos * prec).sum(1) / pos.sum(1)
    return out


def boot_weights(subject, n_boot, seed):
    """Subject multiplicities; the draw order (uniform integers over subjects in order of appearance) is the registered one."""
    subs, inv = np.unique(subject, return_inverse=True)
    first = pd.Series(subject).drop_duplicates().to_numpy()
    where = {s: i for i, s in enumerate(first)}
    col = np.array([where[s] for s in subject])
    rng = np.random.default_rng(seed)
    W = np.empty((n_boot, len(subject)), dtype=np.int64)
    for b in range(n_boot):
        W[b] = np.bincount(rng.integers(0, len(first), size=len(first)), minlength=len(first))[col]
    return W


def pct(v, lv):
    a = 100 * (1 - lv) / 2
    return [float(np.percentile(v, a)), float(np.percentile(v, 100 - a))]


def auc(y, s):
    return float(wauc_table(np.asarray(y), np.asarray(s, float)[:, None], np.ones((1, len(y))))[0, 0])


def thr_spec(y, s, target=0.80):
    """Smallest cut-off above the ceil(target * n_neg)-th smallest negative score."""
    neg = np.sort(np.asarray(s)[np.asarray(y) == 0])
    return float(np.nextafter(neg[min(max(int(np.ceil(target * len(neg))) - 1, 0), len(neg) - 1)], np.inf))


def thr_wacc(y, s):
    """First maximiser (ascending) of (5 TP + TN) / (5 P + N) over the observed scores and +inf."""
    y, s = np.asarray(y), np.asarray(s)
    c = np.r_[np.unique(s), np.inf]
    w = [(5 * np.sum((s >= t) & (y == 1)) + np.sum((s < t) & (y == 0))) / (5 * np.sum(y == 1) + np.sum(y == 0)) for t in c]
    return float(c[int(np.argmax(w))])


def rf_columns():
    f = {n: pd.read_csv(f"results/predictions/{n}_predictions.csv") for n in ["p6_r1", "p6_r2", "p7_r1"]}
    spec = {"A": [("p6_r1", "P6A_stft")], "PF": [("p7_r1", "P7PF_stft")],
            "R1F": [("p6_r1", "P6SWfull_stft")], "R2F": [("p6_r2", "P6SWfull_stft")],
            "R1D": [("p6_r1", "P6SWsd_stft")], "R2D": [("p6_r2", "P6SWsd_stft")],
            "R1H": [("p6_r1", f"P6SWhalfk{k}_stft") for k in KS], "R2H": [("p6_r2", f"P6SWhalfk{k}_stft") for k in KS],
            "R1G": [("p6_r1", f"P6G05k{k}_stft") for k in KS], "R2G": [("p6_r2", f"P6G05k{k}_stft") for k in KS]}
    out = {}
    for a, lst in spec.items():
        cs = []
        for file, st in lst:
            d = f[file]
            d = d[(d["set"] == st) & (d.clf == "RF")]
            p = d.pivot(index="patient_id", columns="repeat", values="score")
            if p.shape != (874, 5) or p.isna().any().any():
                raise RuntimeError((a, st, p.shape))
            cs.append(p.mean(axis=1))
        out[a] = pd.concat(cs, axis=1)
    return out


ROLE = dict(A="REF", PF="PF", R1F="R1_SW_full", R2F="R2_SW_full", R1D="R1_SW_sd", R2D="R2_SW_sd", R1H="R1_F050", R2H="R2_F050",
            R1G="R1_G005", R2G="R2_G005")
CONTR = {"deployed SW_full loss": ("A", "R2F"), "upside": ("A", "PF"), "PF - deployed SW_full": ("PF", "R2F"),
         "retrained SW_full loss": ("A", "R1F"), "D050": ("R1H", "R2H"), "retrained SW_sd loss": ("A", "R1D"),
         "deployed SW_sd loss": ("A", "R2D"), "retrained G005 loss": ("A", "R1G"), "deployed G005 loss": ("A", "R2G"),
         "D_G005": ("R1G", "R2G"), "retrained F050 loss": ("A", "R1H"), "deployed F050 loss": ("A", "R2H"),
         "PF - deployed SW_sd": ("PF", "R2D"), "PF - deployed F050": ("PF", "R2H"), "PF - deployed G005": ("PF", "R2G"),
         "PF - retrained SW_full": ("PF", "R1F"), "PF - retrained SW_sd": ("PF", "R1D"), "PF - retrained F050": ("PF", "R1H"),
         "PF - retrained G005": ("PF", "R1G")}


def verdict(st):
    a, b = st["A"][0] >= 0.65, st["b"] > 0
    c, d = -MARGIN < st["c"][0] and st["c"][1] < MARGIN, st["d"] > 0
    v = "DESCRIPTIVE ONLY" if not a else "NOT REPLICATED" if not b else "REPLICATED" if c and d else "PARTIALLY REPLICATED"
    return dict(a=bool(a), b=bool(b), c=bool(c), d=bool(d), verdict=v)


def stage_stats(out):
    P = pd.read_csv("results/predictions/p7c_predictions.csv.gz")
    F = pd.read_csv(FOLDS)
    T = F[F.role == "test"].drop_duplicates("patient_id").sort_values("patient_id")
    ids, y, sub = T.patient_id.to_numpy(), T.y.to_numpy(), T.subject_id.to_numpy()
    res = dict(n_rows=len(P), n_patients=len(ids), n_subjects=int(len(np.unique(sub))), n_present=int(y.sum()),
               predictions_sha256=sha("results/predictions/p7c_predictions.csv.gz"))
    exp = F[F.role == "test"].set_index(["repeat", "patient_id"])[["subject_id", "y", "outer_fold"]]
    j = P.set_index(["repeat", "patient_id"]).join(exp.add_suffix("_f"), how="left")
    res["key_mismatches"] = int((j.subject_id != j.subject_id_f).sum() + (j.y != j.y_f).sum() + (j.fold != j.outer_fold_f).sum())
    cnt = P.groupby(["arm", "seed"]).size()
    res["blocks"] = [int(len(cnt)), int(cnt.min()), int(cnt.max()), int(P.duplicated(["arm", "seed", "repeat", "patient_id"]).sum())]
    cols, names = [], []
    for a in CNN:
        for s in SEEDS:
            p = P[(P.arm == a) & (P.seed == s)].pivot(index="patient_id", columns="repeat", values="score")
            cols.append(p.loc[ids].mean(axis=1).to_numpy())
            names.append((a, s))
    rf = rf_columns()
    for a, d in rf.items():
        for i in range(d.shape[1]):
            cols.append(d.loc[ids].iloc[:, i].to_numpy())
            names.append(("RF:" + a, i))
    S = np.column_stack(cols)
    ix = {a: [i for i, n in enumerate(names) if n[0] == a] for a in dict.fromkeys(n[0] for n in names)}
    one = np.ones((1, len(y)), dtype=np.int64)
    R = {}
    for label, nb, seed in [("registered", 2000, 2), ("fresh", 10000, 20261224)]:
        W = boot_weights(sub, nb, seed)
        R[label] = [wauc_table(y, S, W)]
        if label == "registered":
            R[label] += [wap_table(y, S, W), np.column_stack([(W * (S[:, c] - y) ** 2).sum(1) / W.sum(1) for c in range(S.shape[1])])]
    PT = [wauc_table(y, S, one)[0], wap_table(y, S, one)[0], ((S - y[:, None]) ** 2).mean(0)]
    res["arms"] = {a: {m: [float(PT[k][ii].mean())] + pct(R["registered"][k][:, ii].mean(1), .95)
                       for k, m in enumerate(["auroc", "auprc", "brier"])} | dict(
        seeds=[float(PT[0][i]) for i in ii], fresh95=pct(R["fresh"][0][:, ii].mean(1), .95)) for a, ii in ix.items()}
    res["contrasts"], keep = {}, {}
    for m in ["CNN", "RF"]:
        nm = lambda r: ROLE[r] if m == "CNN" else "RF:" + r   # noqa: E731
        for c, (a, b) in CONTR.items():
            v = float(PT[0][ix[nm(a)]].mean() - PT[0][ix[nm(b)]].mean())
            d = {k: R[k][0][:, ix[nm(a)]].mean(1) - R[k][0][:, ix[nm(b)]].mean(1) for k in R}
            keep[(m, c)] = (v, d["registered"])
            res["contrasts"][f"{m}|{c}"] = dict(delta=v, ci95=pct(d["registered"], .95), ci90=pct(d["registered"], .90),
                                               fresh95=pct(d["fresh"], .95), fresh90=pct(d["fresh"], .90))
    for c in CONTR:
        v = keep[("CNN", c)][0] - keep[("RF", c)][0]
        d = keep[("CNN", c)][1] - keep[("RF", c)][1]
        res["contrasts"][f"CNN-RF|{c}"] = dict(delta=v, ci95=pct(d, .95), ci90=pct(d, .90))
    for a in CNN[10:]:
        d = R["registered"][0][:, ix["REF"]].mean(1) - R["registered"][0][:, ix[a]].mean(1)
        res["contrasts"][f"CNN|REF - {a}"] = dict(delta=float(PT[0][ix["REF"]].mean() - PT[0][ix[a]].mean()), ci95=pct(d, .95), ci90=pct(d, .90))
    for m in ["CNN", "RF"]:
        for tag, k95, k90 in [("registered", "ci95", "ci90"), ("fresh", "fresh95", "fresh90")]:
            g = lambda c: res["contrasts"][f"{m}|{c}"]        # noqa: E731, B023
            arm = res["arms"]["REF" if m == "CNN" else "RF:A"]
            res[f"verdict|{m}|{tag}"] = verdict(dict(A=arm["auroc"][1:] if tag == "registered" else arm["fresh95"], b=g("deployed SW_full loss")[k95][0],
                                                     c=g("retrained SW_full loss")[k90], d=g("D050")[k95][0]))
        q = {c: res["contrasts"][f"{m}|{c}"] for c in CONTR}   # the rule that P7C-A1 replaced (protocol tag protocol-phase7c-prereg, 4.5)
        res[f"original_rule|{m}"] = dict(upside=q["upside"]["ci95"][0] > 0, retrained_equivalent=-MARGIN < q["retrained SW_full loss"]["ci90"][0] and
                                         q["retrained SW_full loss"]["ci90"][1] < MARGIN, deployed=q["deployed SW_full loss"]["ci95"][0] > MARGIN and
                                         q["PF - deployed SW_full"]["ci95"][0] > 0)
    # thresholds as saved
    tm = []
    for (a, s, r), g in P.groupby(["arm", "seed", "repeat"]):
        for t in ["thr_spec80", "thr_wacc"]:
            hit = g.score.to_numpy() >= g[t].to_numpy()
            tm.append((a, t, hit[g.y == 1].mean(), 1 - hit[g.y == 0].mean()))
    tm = pd.DataFrame(tm, columns=["arm", "t", "sens", "spec"]).groupby(["arm", "t"]).agg(["mean", "std"])
    res["threshold_metrics"] = {f"{a}|{t}": [float(x) for x in v] for (a, t), v in zip(tm.index, tm.to_numpy())}
    # against the committed tables
    A = pd.read_csv(f"{TAB}/auroc.csv").set_index("arm")
    rfn = {"RF:R1:A": "A", "RF:R1:PF": "PF", "RF:R1:F100": "R1F", "RF:R2:F100": "R2F", "RF:R1:D100": "R1D", "RF:R2:D100": "R2D",
           "RF:R1:F050": "R1H", "RF:R2:F050": "R2H", "RF:R1:G05": "R1G", "RF:R2:G05": "R2G"}
    mx = 0.0
    for a in A.index:
        for m in ["auroc", "auprc", "brier"]:
            mx = max(mx, np.abs(np.array(res["arms"]["RF:" + rfn[a] if a in rfn else a][m])
                                - A.loc[a, [m, f"{m}_ci95_lo", f"{m}_ci95_hi"]].to_numpy(float)).max())
    res["max_abs_diff_vs_auroc_csv"] = float(mx)
    C = pd.read_csv(f"{TAB}/contrasts.csv")
    m2 = {"primary: deployed SW_full loss": "deployed SW_full loss", "1 upside: correct - phase-free": "upside",
          "2 below phase-free: PF - deployed SW_full": "PF - deployed SW_full", "3 retrained SW_full loss": "retrained SW_full loss",
          "4 D050 = deployed - retrained loss at p = 0.5": "D050", "D_G005 = deployed - retrained loss at G005": "D_G005"}
    mx, n = 0.0, 0
    for x in C.itertuples():
        key = f"CNN|REF - {x.second}" if x.group == "probe" else f"{x.model.replace(' ', '')}|{m2.get(x.contrast, x.contrast)}"
        q = res["contrasts"][key]
        mx = max(mx, np.abs(np.array([q["delta"], *q["ci95"], *q["ci90"]]) - np.array([x.delta, x.ci95_lo, x.ci95_hi, x.ci90_lo, x.ci90_hi])).max())
        n += 1
    res["max_abs_diff_vs_contrasts_csv"], res["contrast_rows_compared"] = float(mx), n
    TM = pd.read_csv(f"{TAB}/threshold_metrics.csv")
    res["max_abs_diff_vs_threshold_csv"] = float(max(np.abs(np.array(res["threshold_metrics"][f"{x.arm}|{x.threshold}"]) - np.array(
        [x.sens_mean, x.sens_sd, x.spec_mean, x.spec_sd])).max() for x in TM.itertuples()))
    # repeat-level scores (no averaging over repeats) as a sensitivity check
    res["single_repeat_auroc"] = {a: float(np.mean([auc(g.y, g.score) for _, g in P[P.arm == a].groupby(["seed", "repeat"])])) for a in CNN[:10]}
    return res


# ================================================================== raw data, own readers
def raw_patients():
    """patient_id -> dict(murmur, additional, recs=[(loc, stem)]) from the <id>.txt headers."""
    out = {}
    for p in glob.glob(f"{RAW}/*.txt"):
        if not os.path.basename(p)[:-4].isdigit():
            continue
        L = open(p).read().splitlines()
        pid, n = int(L[0].split()[0]), int(L[0].split()[1])
        tag = dict(re.match(r"#([^:]+):\s*(.*)", x).groups() for x in L if x.startswith("#"))
        ad = tag.get("Additional ID", "nan").strip()
        out[pid] = dict(murmur=tag["Murmur"].strip(), additional=None if ad.lower() in ("", "nan", "none") else int(float(ad)),
                        recs=[(x.split()[0], x.split()[2][:-4]) for x in L[1:1 + n]])
    return out


def stage_folds(out):
    R, F = raw_patients(), pd.read_csv(FOLDS)
    adj = {p: set() for p in R}
    for p, v in R.items():
        if v["additional"] is not None:
            adj[p].add(v["additional"])
            adj.setdefault(v["additional"], set()).add(p)
    comp = {}
    for p in adj:                                         # connected components by graph search
        if p not in comp:
            stack, seen = [p], {p}
            while stack:
                for q in adj[stack.pop()] - seen:
                    seen.add(q)
                    stack.append(q)
            for q in seen:
                comp[q] = min(seen)
    study = {p for p, v in R.items() if v["murmur"] in ("Present", "Absent")}
    res = dict(folds_sha256=sha(FOLDS), raw_patients=len(R), study=len(study), study_equals_folds=study == set(F.patient_id),
               label_mismatches=int(sum(R[p]["murmur"] != ("Present" if y else "Absent") for p, y in zip(F.patient_id, F.y))),
               subject_groups=len({comp[p] for p in study}), linked_groups_in_study=int(sum(v > 1 for v in pd.Series([comp[p] for p in study]).value_counts())),
               subject_id_mismatches=int(sum(comp[p] != s for p, s in zip(F.patient_id, F.subject_id))))
    F["comp"] = F.patient_id.map(comp)
    oc = ic = bad = 0
    for (r, k), g in F.groupby(["repeat", "outer_fold"]):
        tr, te = g[g.role == "train"], g[g.role == "test"]
        oc += len(set(tr.comp) & set(te.comp))
        ic += int((tr.groupby("comp").inner_fold.nunique() > 1).sum())
        bad += int(len(g) != 874 or g.patient_id.duplicated().any() or set(tr.inner_fold) != {0, 1, 2} or set(te.inner_fold) != {-1})
    tst = F[F.role == "test"].groupby(["repeat", "patient_id"]).size()
    res.update(outer_crossings=oc, inner_crossings=ic, malformed_folds=bad, tested_once_per_repeat=bool((tst == 1).all() and len(tst) == 4370))
    # identical audio under two unlinked patients would be an undeclared link
    h = {}
    for p in study:
        for _, s in R[p]["recs"]:
            h.setdefault(sha(f"{RAW}/{s}.wav"), set()).add(comp[p])
    res["wav_files"] = int(sum(len(R[p]["recs"]) for p in study))
    res["identical_wavs_across_subjects"] = [sorted(v) for v in h.values() if len(v) > 1]
    return res


# ================================================================== rebuild with an access guard
def own_logmel(x):
    import librosa
    mel = librosa.filters.mel(sr=2000, n_fft=128, n_mels=32, fmin=25.0, fmax=900.0).astype(float)
    n = -(-x.size // 16)
    z = np.r_[np.zeros(24), x, np.zeros(200)]
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(64) / 64)
    fr = np.lib.stride_tricks.sliding_window_view(z, 64)[::16][:n] * w
    return np.log((np.abs(np.fft.rfft(fr, 128, axis=1)) ** 2) @ mel.T + 1e-6)


def _lm(stem):
    from ec418.preprocessing.signal import load_wav, preprocess
    x = preprocess(load_wav(f"{RAW}/{stem}.wav"), 4000, 2000, 25.0, 900.0)
    z = np.load(f"{ROOT}/logmel/{stem}.npz")
    a = own_logmel(x)
    d = float(np.abs(a - z["lm"]).max()) if a.shape == z["lm"].shape else np.inf
    from ec418.segmentation import lr_hsmm as H
    from ec418.segmentation import spans as SP
    import soundfile as sf
    c = np.load(f"data/interim/e1b/springer/{stem}.npz")
    Fh, ac = H.springer_features(load_wav(f"{RAW}/{stem}.wav"))
    w = np.load(f"data/interim/e4/windows/{stem}.npz")
    X = SP.signal_window_features(sf.read(f"{RAW}/{stem}.wav", dtype="int16")[0], x, a.shape[0])
    return (stem, d, float(np.abs(Fh - c["F"]).max()), float(np.abs(ac[:c["ac"].size] - c["ac"]).max()),
            float(np.nanmax(np.abs(X - w["X"]))) if X.size else 0.0)


class Forbidden(RuntimeError):
    pass


def _rebuild(rk):
    """Labels and masks of one outer fold; annotations are only reachable through ``ann``, which refuses outer-test patients
    and, for a cross-fitted model, the patients that model will label."""
    from ec418.segmentation import lr_hsmm as H
    from ec418.segmentation import spans as SP
    r, k = rk
    R, F = raw_patients(), pd.read_csv(FOLDS)
    g = F[(F.repeat == r) & (F.outer_fold == k)]
    inner = {p: i for p, i in zip(g.patient_id, g.inner_fold)}
    z = np.load(f"{ROOT}/folds/r{r}_f{k}.npz")
    owner = {s: p for p, v in R.items() for _, s in v["recs"]}
    stems = [str(s) for s in z["rec_id"]]
    reads = [0]

    def ann(stem, banned):
        if inner[owner[stem]] in banned:
            raise Forbidden(stem)
        reads[0] += 1
        t = np.loadtxt(f"{RAW}/{stem}.tsv", ndmin=2)
        n = int(np.load(f"data/interim/e4/windows/{stem}.npz")["n_cols"])
        lab = np.zeros(n, int)
        c = (16 * np.arange(n) + 8) / 2000.0
        for a, b, l in t:
            lab[(c >= a) & (c < b)] = int(l)
        nw = np.load(f"data/interim/e4/windows/{stem}.npz")["X"].shape[0]
        return t, np.array([(lab[125 * w:125 * (w + 1)] > 0).mean() >= .5 for w in range(nw)], int)

    fe = {s: (lambda q: (q["F"], q["ac"]))(np.load(f"data/interim/e1b/springer/{s}.npz")) for s in stems}
    win = {s: (lambda q: (q["X"], int(q["n_samples"])))(np.load(f"data/interim/e4/windows/{s}.npz")) for s in stems}
    models, dets, conf = {}, {}, {}
    for m, banned in [(-1, {-1})] + [(i, {-1, i}) for i in range(3)]:
        tr = [s for s in sorted(stems) if inner[owner[s]] not in banned]
        models[m] = H.train([fe[s][0] for s in tr], [ann(s, banned)[0] for s in tr], seed=1000 * r + 10 * k + m + 1)
    for s in stems:
        nw = win[s][0].shape[0]
        conf[s] = np.column_stack([win[s][0], SP.hsmm_window_confidence(H.state_probabilities(models[inner[owner[s]]], fe[s][0]), nw)])
    for m, banned in [(-1, {-1})] + [(i, {-1, i}) for i in range(3)]:
        tr = [s for s in stems if inner[owner[s]] not in banned]
        dets[m] = SP.fit_detector(np.vstack([conf[s] for s in tr]), np.concatenate([ann(s, banned)[1] for s in tr]))
    off = np.r_[0, np.cumsum(z["n_cols"])]
    sel_bad = lab_bad = 0
    swap = np.array([0, 3, 4, 1, 2])
    sd = np.array([0, 1, 4, 3, 2])
    var_bad = {a: 0 for a in ["SWfull", "SWsd", "F050"]}
    zlab = {n: z["lab_" + n] for n in ["A", "SWfull", "SWsd"] + [f"F050k{q}" for q in KS]}
    zsel = z["sel"]
    for i, s in enumerate(stems):
        m = inner[owner[s]]
        sl = slice(off[i], off[i + 1])
        n = off[i + 1] - off[i]
        try:
            seg = H.states_to_segments(H.decode(models[m], *fe[s])[0], win[s][1] / 2000)
        except Exception:
            seg = np.zeros((0, 3))
        lab = np.zeros(n, int)
        c = (16 * np.arange(n) + 8) / 2000.0
        for a, b, l in seg:
            lab[(c >= a) & (c < b)] = int(l)
        p = dets[m].proba(conf[s])
        q = dets[m].train_annotated_frac
        keep = 0 if p.size == 0 else int(min(p.size, max(1, np.floor(q * p.size + .5))))
        mask = np.zeros(n, bool)
        for w in np.argsort(-p, kind="stable")[:keep]:
            mask[125 * w:125 * (w + 1)] = True
        lab[~mask] = 0
        sel_bad += not np.array_equal(mask, zsel[sl])
        lab_bad += not np.array_equal(lab, zlab["A"][sl])
        var_bad["SWfull"] += not np.array_equal(swap[lab], zlab["SWfull"][sl])
        var_bad["SWsd"] += not np.array_equal(sd[lab], zlab["SWsd"][sl])
        for q_ in KS:
            u = np.random.default_rng(zlib.crc32(f"p6h:{q_}:{s}".encode())).random()
            var_bad["F050"] += not np.array_equal(swap[lab] if u < .5 else lab, zlab[f"F050k{q_}"][sl])
    try:                                                   # the guard itself must fire
        ann(next(s for s in stems if inner[owner[s]] == -1), {-1})
        fired = False
    except Forbidden:
        fired = True
    return dict(repeat=r, fold=k, recordings=len(stems), selection_differs=int(sel_bad), labels_differ=int(lab_bad), **{f"{a}_differ": int(v) for a, v in var_bad.items()},
                annotation_reads=reads[0], guard_fires=fired)


def stage_rebuild(out):
    F = set(pd.read_csv(FOLDS).patient_id)
    stems = sorted(s for p, v in raw_patients().items() if p in F for _, s in v["recs"])
    with ProcessPoolExecutor(10, mp_context=get_context("spawn")) as ex:
        L = list(ex.map(_lm, stems, chunksize=20))
        B = list(ex.map(_rebuild, [(r, k) for r in range(5) for k in range(5)]))
    a = np.array([x[1:] for x in L])
    mm = np.load(f"{ROOT}/logmel_mmap/lm.npy", mmap_mode="r")
    idx = pd.read_csv(f"{ROOT}/logmel_mmap/index.csv")
    same = sum(np.array_equal(mm[o:o + n], np.load(f"{ROOT}/logmel/{s}.npz")["lm"]) for s, o, n in zip(idx.rec_id, idx.offset, idx.n_cols))
    B = pd.DataFrame(B)
    return dict(recordings=len(L), logmel_max_abs_diff_from_wav=float(a[:, 0].max()), hsmm_features_max_abs_diff_from_wav=float(a[:, 1:3].max()),
                window_features_max_abs_diff_from_wav=float(a[:, 3].max()), mmap_equals_per_recording=int(same), folds=len(B),
                totals={c: int(B[c].sum()) for c in B.columns if c.endswith("differ") or c.endswith("differs")},
                recordings_per_fold=int(B.recordings.min()), guard_fires_everywhere=bool(B.guard_fires.all()), annotation_reads=int(B.annotation_reads.sum()))


# ================================================================== independent scorer
class FoldData:
    """Encoder input and pool indices of one (repeat, fold); holds no label and no ID beyond the bookkeeping arrays."""

    def __init__(self, r, k):
        z = np.load(f"{ROOT}/folds/r{r}_f{k}.npz")
        F = pd.read_csv(FOLDS)
        g = F[(F.repeat == r) & (F.outer_fold == k)]
        self.inner = dict(zip(g.patient_id, g.inner_fold))
        self.y = dict(zip(g.patient_id, g.y))
        lm = np.load(f"{ROOT}/logmel_mmap/lm.npy", mmap_mode="r")
        va = np.load(f"{ROOT}/logmel_mmap/valid.npy", mmap_mode="r")
        ix = pd.read_csv(f"{ROOT}/logmel_mmap/index.csv")
        at = {s: (o, n) for s, o, n in zip(ix.rec_id, ix.offset, ix.n_cols)}
        off = np.r_[0, np.cumsum(z["n_cols"])]
        labs = {n[4:]: z[n] for n in z.files if n.startswith("lab_")}
        sel = z["sel"]
        self.rec = {}
        for i, s in enumerate(z["rec_id"]):
            s = str(s)
            if not z["eligible"][i]:
                continue
            o, n = at[s]
            act = sel[off[i]:off[i + 1]] & np.asarray(va[o:o + n])
            c = np.flatnonzero(act)
            self.rec[s] = dict(x=np.asarray(lm[o:o + n])[c], col=c, lab={a: v[off[i]:off[i + 1]][c] for a, v in labs.items()})
        self.of = {}
        for s in sorted(self.rec):
            self.of.setdefault(int(s.split("_")[0]), []).append(s)

    def layout(self, pats, chunk=60):
        """Chunks of recordings: padded input rows, output positions, recording index."""
        recs = [s for p in pats for s in self.of[p]]
        out = []
        for a in range(0, len(recs), chunk):
            xs, pos, rid, cur = [], [], [], 0
            for q, s in enumerate(recs[a:a + chunk]):
                d = self.rec[s]
                br = np.flatnonzero(np.diff(d["col"]) != 1) + 1
                for run in np.split(np.arange(d["col"].size), br):
                    xs += [np.zeros((6, 32), np.float32), d["x"][run], np.zeros((6, 32), np.float32)]
                    pos.append(np.arange(cur + 6, cur + 6 + run.size))
                    rid.append(np.full(run.size, a + q))
                    cur += run.size + 12
            out.append((np.concatenate(xs), np.concatenate(pos), np.concatenate(rid)))
        return recs, out


def fnv_state(st):
    h = hashlib.sha256()
    for n in sorted(st):
        t = st[n].contiguous()
        h.update(f"{n}|{t.dtype}|{tuple(t.shape)}".encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


class Scorer:
    def __init__(self, fd, pats, labels, dev):
        import torch
        self.t, self.dev, self.pats = torch, dev, pats
        self.recs, lay = fd.layout(pats)
        self.lay = [(torch.from_numpy(x).to(dev), torch.from_numpy(p).to(dev)) for x, p, _ in lay]
        self.labels = labels
        self.nr = len(self.recs)
        self.idx, self.cnt = {}, {}
        lay_rid = [r for _, _, r in lay]
        for a in labels:
            L = np.concatenate([fd.rec[s]["lab"][a] for s in self.recs])
            G, o = [], 0
            for r in lay_rid:
                G.append(torch.from_numpy((r - r.min()) * 5 + L[o:o + r.size]).to(dev))
                o += r.size
            self.idx[a] = G
            self.cnt[a] = np.bincount(np.concatenate(lay_rid) * 5 + L, minlength=self.nr * 5).reshape(self.nr, 5).astype(float)
        self.nrec = [int(r.max() - r.min() + 1) for r in lay_rid]
        b = np.cumsum([0] + [len(fd.of[p]) for p in pats])
        self.bounds = list(zip(b[:-1], b[1:]))

    def sums(self, ck):
        """(n_rec, 5, 32) sums of the 32 embeddings per recording and label value, for every requested labelling."""
        t = self.t
        st = {k: v.to(self.dev) for k, v in ck["state"].items()}
        mu, sd = t.from_numpy(ck["mu"]).to(self.dev), t.from_numpy(ck["sd"]).to(self.dev)
        out = {a: [] for a in self.labels}
        for c, (x, pos) in enumerate(self.lay):
            xn = t.zeros_like(x)
            xn[pos] = (x[pos] - mu) / sd
            h = xn.T[None]
            for l in (0, 2, 4, 6):
                h = t.relu(t.nn.functional.conv1d(h, st[f"encoder.net.{l}.weight"], st[f"encoder.net.{l}.bias"]))
            e = h[0].T[pos - 6]
            for a in self.labels:
                out[a].append(t.zeros((self.nrec[c] * 5, 32), device=self.dev).index_add_(0, self.idx[a][c], e).cpu().numpy().reshape(-1, 5, 32))
        self.head = [ck["state"][f"head.{n}"].numpy().astype(float) for n in ["0.weight", "0.bias", "2.weight", "2.bias"]]
        return {a: np.concatenate(v).astype(float) for a, v in out.items()}

    def prob(self, S, C, pools):
        """pools: one tuple of label values per head block, or an array (n_rec, blocks) of single label values."""
        if isinstance(pools, np.ndarray):
            ii = np.arange(self.nr)
            v = np.concatenate([S[ii, pools[:, b]] / C[ii, pools[:, b]][:, None] for b in range(pools.shape[1])], axis=1)
        else:
            v = np.concatenate([S[:, list(p)].sum(1) / C[:, list(p)].sum(1)[:, None] for p in pools], axis=1)
        pv = np.stack([np.r_[v[a:b].mean(0), v[a:b].max(0)] for a, b in self.bounds])
        W0, b0, W1, b1 = self.head
        lo = (np.maximum(pv @ W0.T + b0, 0) @ W1.T + b1)[:, 0]
        return 1 / (1 + np.exp(-lo)), lo


BASE = ((1,), (2,), (4,))
SYD = dict(S=(1,), Y=(2,), D=(4,))
VAR = {"REF": BASE, "R2_SW_full": ((3,), (4,), (2,)), "R2_SW_sd": ((1,), (4,), (2,)), "probe_uniform": ((1, 2, 4),) * 3,
       **{f"probe_perm_{p}": tuple(SYD[c] for c in p) for p in PROBES},
       "only S1<-S2": ((3,), (2,), (4,)), "only systole<-diastole": ((1,), (4,), (4,)), "only diastole<-systole": ((1,), (2,), (2,))}


def wbce(y, lo, pw):
    y = np.asarray(y, float)
    return float(np.mean(pw * y * np.logaddexp(0, -lo) + (1 - y) * np.logaddexp(0, lo)))


def _rescore(rk):
    import torch
    r, k = rk
    dev = torch.device("mps")
    fd = FoldData(r, k)
    tr = sorted(p for p, i in fd.inner.items() if i >= 0 and p in fd.of)
    te = sorted(p for p, i in fd.inner.items() if i < 0 and p in fd.of)
    ag = {}
    for p in tr + te:                                     # per-patient sufficient statistics for normalisation
        x = np.concatenate([fd.rec[s]["x"] for s in fd.of[p]]).astype(float)
        ag[p] = (x.shape[0], x.sum(0), (x ** 2).sum(0))

    def norm(ps):
        n, s, q = sum(ag[p][0] for p in ps), sum(ag[p][1] for p in ps), sum(ag[p][2] for p in ps)
        return s / n, np.sqrt(np.maximum(q / n - (s / n) ** 2, 0))
    labels = ["A"] + [f"F050k{q}" for q in KS] + [f"G005k{q}" for q in KS]
    ST = Scorer(fd, te, ["A"] + labels[6:], dev)
    val = {v: [p for p in tr if fd.inner[p] == v] for v in range(3)}
    SV = {v: Scorer(fd, val[v], ["A"] + labels[6:], dev) for v in range(3)}
    flag = {}
    for q in KS:
        flag[q] = {s: np.random.default_rng(zlib.crc32(f"p6h:{q}:{s}".encode())).random() < .5 for s in fd.rec}
    hashes = {}
    for ln in open(f"{TAB}/checkpoint_hashes.sha256"):
        h, p = ln.split()
        hashes[p] = h
    names = dict(R1_SW_full=((3,), (4,), (2,)), R1_SW_sd=((1,), (4,), (2,)), REF=BASE, PF=((1, 2, 3, 4),))

    def variants(arm, j, sc, S):
        q = KJ[j]
        half = lambda: np.array([[3, 4, 2] if flag[q][s] else [1, 2, 4] for s in sc.recs])   # noqa: E731
        if arm == "R1_F050":
            return {arm: ("A", half())}
        if arm == "R1_G005":
            return {arm: (f"G005k{q}", BASE)}
        if arm != "REF" or sc is not ST:
            return {arm: ("A", names[arm])}
        return {v: ("A", p) for v, p in VAR.items()} | {"R2_F050": ("A", half()), "R2_G005": (f"G005k{q}", BASE)}
    rows, chk = [], []
    for arm in TRAINED:
        for j in SEEDS:
            acc, oof = {}, {}
            for v in range(3):
                path = f"{ROOT}/checkpoints/{arm}/j{j}_r{r}_k{k}_v{v}.pt"
                ck = torch.load(path, weights_only=False)
                fit_p = [p for p in tr if fd.inner[p] != v]
                mu, sd = norm(fit_p)
                need = ["A"] + ([f"G005k{KJ[j]}"] if arm in ("REF", "R1_G005") else [])
                for s_ in (ST, SV[v]):
                    s_.labels = need
                S = ST.sums(ck)
                for n, (lab, pools) in variants(arm, j, ST, S).items():
                    acc.setdefault(n, []).append(ST.prob(S[lab], ST.cnt[lab], pools)[0])
                Sv = SV[v].sums(ck)
                (lab, pools), = variants(arm, j, SV[v], Sv).values()
                p_, lo = SV[v].prob(Sv[lab], SV[v].cnt[lab], pools)
                oof.update(zip(val[v], p_))
                yt = np.array([fd.y[p] for p in fit_p])
                pw = (yt == 0).sum() / (yt == 1).sum()
                h = [e["val_loss"] for e in ck["history"]]
                lab, pools = variants(arm, j, ST, S)[arm]
                lt = ST.prob(S[lab], ST.cnt[lab], pools)[1]
                chk.append(dict(arm=arm, seed=j, v=v, hash_ok=fnv_state(ck["state"]) == hashes[path], mu=float(np.abs(mu - ck["mu"]).max()),
                                sd=float(np.abs(sd - ck["sd"]).max()), best_is_argmin=int(np.argmin(h)) == ck["best_epoch"],
                                stop_ok=len(h) == min(30, ck["best_epoch"] + 7), val_loss_diff=abs(wbce([fd.y[p] for p in val[v]], lo, pw) - min(h)),
                                test_loss_diff=abs(wbce([fd.y[p] for p in te], lt, pw) - min(h)),
                                mu_if_test_included=float(np.abs(norm(fit_p + te)[0] - ck["mu"]).max()), val_auc=auc([fd.y[p] for p in val[v]], p_)))
            yo, so = np.array([fd.y[p] for p in oof]), np.array(list(oof.values()))
            t1, t2 = thr_spec(yo, so), thr_wacc(yo, so)
            for n, lst in acc.items():
                m = np.mean(lst, axis=0)
                rows += [(n, j, r, k, p, fd.y[p], m_, t1, t2) for p, m_ in zip(te, m)]
    prev = float(np.mean([fd.y[p] for p in tr]))
    miss = [(p, prev) for p, i in fd.inner.items() if i < 0 and p not in fd.of]
    return pd.DataFrame(rows, columns=["arm", "seed", "repeat", "fold", "patient_id", "y", "own", "t1", "t2"]), pd.DataFrame(chk).assign(repeat=r, fold=k), \
        [(r, p, q) for p, q in miss]


def stage_rescore(out):
    jobs = [(r, k) for r in range(5) for k in range(5)]
    D, C, M = [], [], []
    with get_context("spawn").Pool(5, maxtasksperchild=1) as pool:
        for d, c, m in pool.imap_unordered(_rescore, jobs, chunksize=1):
            D.append(d)
            C.append(c)
            M += m
            print(f"  rescored fold {len(D)}/25", flush=True)
    D, C = pd.concat(D), pd.concat(C)
    D.to_pickle(f"{out}/rescored.pkl")
    C.to_pickle(f"{out}/rescore_checks.pkl")
    P = pd.read_csv("results/predictions/p7c_predictions.csv.gz")
    J = P[~P.imputed].merge(D.drop(columns=["y", "fold"]), on=["arm", "seed", "repeat", "patient_id"], how="left", validate="one_to_one")
    d = (J.score - J.own).abs()
    im = P[P.imputed].drop_duplicates(["repeat", "patient_id"])
    prev = {(r, p): q for r, p, q in M}
    d2 = P[P.imputed]
    fp = P.groupby(["repeat", "patient_id"]).frames_sha256.nunique()
    q = P[P.arm.isin(["REF", "R2_SW_full"])].pivot(index=["seed", "repeat", "patient_id"], columns="arm", values="input_sha256")
    im_ids = set(zip(im.repeat, im.patient_id))
    ne = np.array([(r, p) not in im_ids for _, r, p in q.index])
    return dict(rows_compared=len(J), missing=int(J.own.isna().sum()), max_abs_score_diff=float(d.max()),
                max_by_arm={a: float(x) for a, x in d.groupby(J.arm).max().items()},
                max_threshold_diff=[float((J.thr_spec80 - J.t1).abs().max()), float((J.thr_wacc - J.t2).abs().max())],
                threshold_rows_over_1e_5=[int(((J.thr_spec80 - J.t1).abs() > 1e-5).sum()), int(((J.thr_wacc - J.t2).abs() > 1e-5).sum())],
                imputed=dict(repeat_patients=[[int(r), int(p)] for r, p in sorted(im_ids)], max_diff_vs_train_prevalence=float(max(
                    abs(s - prev[(r, p)]) for r, p, s in zip(d2.repeat, d2.patient_id, d2.score)))),
                fits=len(C), checkpoint_hash_ok=int(C.hash_ok.sum()), norm_mu_max_diff=float(C.mu.max()), norm_sd_max_diff=float(C.sd.max()),
                norm_mu_min_diff_if_test_included=float(C.mu_if_test_included.min()), best_epoch_is_argmin_val=int(C.best_is_argmin.sum()),
                stop_rule_ok=int(C.stop_ok.sum()), val_loss_max_diff=float(C.val_loss_diff.max()),
                val_loss_vs_outer_test_loss_median_gap=float(C.test_loss_diff.median()), fits_whose_test_loss_equals_saved_val_loss=int((C.test_loss_diff < 1e-4).sum()),
                mean_inner_val_auroc={a: float(x) for a, x in C.groupby("arm").val_auc.mean().items()},
                encoder_input_fingerprints_per_repeat_patient=int(fp.max()),
                ref_vs_r2swfull_full_fingerprint_differs=[int((q.REF != q.R2_SW_full)[ne].sum()), int(ne.sum())])


# ================================================================== why REF is high and the deployed swap is inverted
def _why(rk):
    from sklearn.linear_model import LogisticRegression
    r, k = rk
    fd = FoldData(r, k)
    pats = sorted(fd.of)
    tr, te = [p for p in pats if fd.inner[p] >= 0], [p for p in pats if fd.inner[p] < 0]
    y = np.array([fd.y[p] for p in pats])
    m = np.array([fd.inner[p] >= 0 for p in pats])
    fr = np.concatenate([fd.rec[s]["x"] for p in tr for s in fd.of[p]])
    mu, sd = fr.mean(0, dtype=float), fr.std(0, dtype=float)
    ph = {p: np.stack([[((d["x"][d["lab"]["A"] == q] - mu) / sd).mean(0) for q in (1, 2, 3, 4)] for d in (fd.rec[s] for s in fd.of[p])]) for p in pats}
    allp = {p: np.stack([((d["x"][d["lab"]["A"] > 0] - mu) / sd).mean(0) for d in (fd.rec[s] for s in fd.of[p])])[:, None] for p in pats}

    def feat(src, pools):
        return np.stack([(lambda v: np.r_[v.mean(0), v.max(0)])(src[p][:, pools].reshape(len(src[p]), -1)) for p in pats])
    X = feat(ph, [0, 1, 3])
    c, s = X[m].mean(0), X[m].std(0)
    lr = LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced").fit((X[m] - c) / s, y[m])
    out = {"patient_id": te, "y": y[~m]}
    for n, pools in [("linear correct", [0, 1, 3]), ("linear deployed SW_full", [2, 3, 1]), ("linear deployed SW_sd", [0, 3, 1])]:
        out[n] = lr.decision_function((feat(ph, pools)[~m] - c) / s)
    Xp = feat(allp, [0])
    c, s = Xp[m].mean(0), Xp[m].std(0)
    out["linear phase-free"] = LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced").fit((Xp[m] - c) / s, y[m]).decision_function((Xp[~m] - c) / s)
    out["n eligible recordings"] = [len(fd.of[p]) for p in te]
    out["selected frames"] = [sum(fd.rec[s]["col"].size for s in fd.of[p]) for p in te]
    for i, n in enumerate(["S1", "systole", "S2", "diastole"]):
        out[f"level {n}"] = [ph[p][:, i].mean() for p in te]
    out["systole - diastole level"] = np.array(out["level systole"]) - np.array(out["level diastole"])
    out["diastole - systole level"] = -out["systole - diastole level"]
    return pd.DataFrame(out).assign(repeat=r)


def stage_why(out):
    with ProcessPoolExecutor(8, mp_context=get_context("spawn")) as ex:
        D = pd.concat(ex.map(_why, [(r, k) for r in range(5) for k in range(5)]))
    A = D.groupby("patient_id").mean()
    res = {"n_patients": len(A), "auroc_repeat_averaged": {c: auc(A.y.astype(int), A[c]) for c in A.columns if c not in ("y", "repeat")},
           "class_mean_level": {c: {"Absent": float(A[A.y == 0][c].mean()), "Present": float(A[A.y == 1][c].mean())}
                                for c in A.columns if c.startswith("level") or c.startswith("systole -")}}
    R = pd.read_pickle(f"{out}/rescored.pkl")
    G = R.groupby(["arm", "seed", "patient_id"]).agg(y=("y", "first"), s=("own", "mean")).reset_index()
    res["variant_auroc_eligible_patients"] = {a: float(np.mean([auc(h.y, h.s) for _, h in g.groupby("seed")])) for a, g in G.groupby("arm")}
    q = G.groupby(["arm", "patient_id"]).agg(y=("y", "first"), s=("s", "mean")).reset_index()
    res["median_score_by_class"] = {a: {"Absent": float(g[g.y == 0].s.median()), "Present": float(g[g.y == 1].s.median())} for a, g in q.groupby("arm")}
    w = q.pivot(index="patient_id", columns="arm", values="s")
    yy = q.drop_duplicates("patient_id").set_index("patient_id").y
    rk = lambda v: v.rank().corr(w.loc[v.index, "R2_SW_full"].rank())     # noqa: E731
    res["spearman_REF_vs_R2_SW_full"] = dict(all=float(rk(w.REF)), Present=float(rk(w.REF[yy == 1])), Absent=float(rk(w.REF[yy == 0])))
    contrast = A.loc[w.index, "systole - diastole level"]
    res["spearman_level_contrast_vs"] = {a: float(contrast.rank().corr(w[a].rank())) for a in ["REF", "R2_SW_full", "R2_SW_sd"]}
    return res


# ================================================================== refits
def _patients(r, k, arm, j, src):
    from ec418.deep import model as M
    z = np.load(f"{ROOT}/folds/r{r}_f{k}.npz")
    F = pd.read_csv(FOLDS)
    g = F[(F.repeat == r) & (F.outer_fold == k)].set_index("patient_id")
    name = dict(REF="A", PF="A", R1_SW_full="SWfull", R1_SW_sd="SWsd", R1_F050=f"F050k{KJ[j]}", R1_G005=f"G005k{KJ[j]}")[arm]
    off = np.r_[0, np.cumsum(z["n_cols"])]
    sel, lab, el = z["sel"], z["lab_" + name], z["eligible"]
    if src == "mmap":
        lm, va, ix = np.load(f"{ROOT}/logmel_mmap/lm.npy", mmap_mode="r"), np.load(f"{ROOT}/logmel_mmap/valid.npy"), pd.read_csv(f"{ROOT}/logmel_mmap/index.csv")
        at = dict(zip(ix.rec_id, zip(ix.offset, ix.n_cols)))
    P = {}
    for i, s in enumerate(z["rec_id"]):
        s = str(s)
        p = int(s.split("_")[0])
        if not el[i] or g.inner_fold[p] < 0:
            continue
        if src == "mmap":
            o, n = at[s]
            x, v = lm[o:o + n], va[o:o + n]
        else:
            q = np.load(f"{ROOT}/logmel/{s}.npz")
            x, v = q["lm"], q["valid"]
        l = lab[off[i]:off[i + 1]]
        mk = ((l > 0) & v)[None] if arm == "PF" else np.stack([(l == c) & v for c in (1, 2, 4)])
        P.setdefault(p, []).append((s, x, sel[off[i]:off[i + 1]] & v, mk))
    # recording order inside a patient: rec_id order, as the recording table
    return {p: M.Patient(p, int(g.y[p]), [M.Rec(s, x, a, {"m": mk}) for s, x, a, mk in sorted(v, key=lambda t: t[0])]) for p, v in P.items()}, g.inner_fold


def _use(path, threads):
    if path:
        sys.path.insert(0, path)
    if threads:
        import torch
        torch.set_num_threads(threads)


def _fit(a):
    """One refit with whichever ec418.deep.model is first on sys.path. perm: seed for permuting the training labels."""
    arm, j, r, k, v, device, src, perm, save = a
    import torch
    from ec418.deep import model as M
    torch.use_deterministic_algorithms(True)
    P, inner = _patients(r, k, arm, j, src)
    if perm is not None:
        ids = sorted(P)
        for p, y in zip(ids, np.random.default_rng([perm, r, k]).permutation([P[p].y for p in ids])):
            P[p].y = int(y)
    kw = {}
    if "after_epoch" in M.train.__code__.co_varnames:
        import gc
        kw["after_epoch"] = lambda e: (gc.collect(), torch.mps.empty_cache() if device == "mps" else None)
    t0 = time.time()
    f = M.train("pf" if arm == "PF" else "pp", [q for p, q in P.items() if inner[p] != v], [q for p, q in P.items() if inner[p] == v], "m",
                (j, r, k, v), torch.device(device), **kw)
    ck = dict(state=f.state, mu=f.mu, sd=f.sd, best_epoch=f.best_epoch, history=f.history)
    if save:
        torch.save(ck, save)
    return dict(arm=arm, seed=j, repeat=r, fold=k, v=v, model_file=M.__file__, sha=fnv_state(f.state), best=f.best_epoch, run=f.epochs_run,
                seconds=round(time.time() - t0, 1))


def segments():
    """Run segment of every saved fit from the checkpoint times and the four logged restarts."""
    st = [time.mktime(time.strptime(x, "%Y-%m-%dT%H:%M:%S")) for x in ["2026-12-02T22:14:51", "2026-12-24T04:00:35", "2026-12-24T04:28:08", "2026-12-24T05:33:11"]]
    rows = []
    for p in glob.glob(f"{ROOT}/checkpoints/*/*.pt"):
        j, r, k, v = (int(x[1:]) for x in os.path.basename(p)[:-3].split("_"))
        t = os.path.getmtime(p)
        rows.append((1 + sum(t >= x for x in st), t, p.split("/")[-2], j, r, k, v))
    return pd.DataFrame(rows, columns=["segment", "t", "arm", "seed", "repeat", "fold", "v"]).sort_values("t")


def stage_refit(out):
    S = segments()
    pick = []
    for s, g in S.groupby("segment"):
        for a, h in g.groupby("arm"):
            h = h.sample(min(2 if s < 5 else 1, len(h)), random_state=7)
            pick += [(s, x.arm, x.seed, x.repeat, x.fold, x.v) for x in h.itertuples()]
    a1 = f"{out}/a1src"
    os.makedirs(a1, exist_ok=True)
    subprocess.run(["tar", "-x", "-C", a1], input=git("archive", "protocol-phase7c-prereg-a1", "src"), check=True)
    saved = {}
    for ln in open(f"{TAB}/checkpoint_hashes.sha256"):
        h, p = ln.split()
        saved[p] = h
    rows = []
    exs = {"A1 code, per-recording cache": (f"{a1}/src", "npz"), "A3 code, memory map": (None, "mmap")}
    ctx = get_context("spawn")
    pools = {n: ProcessPoolExecutor(3, mp_context=ctx, initializer=_use, initargs=(p, 0), max_tasks_per_child=1) for n, (p, _) in exs.items()}
    fut = [(n, q, pools[n].submit(_fit, (*q[1:], "mps", exs[n][1], None, None))) for q in pick for n in exs]
    for n, q, f in fut:
        d = f.result()
        rows.append(dict(code=n, segment=int(q[0]), **d, equal=d["sha"] == saved[f"{ROOT}/checkpoints/{q[1]}/j{q[2]}_r{q[3]}_k{q[4]}_v{q[5]}.pt"]))
    D = pd.DataFrame(rows)
    D.to_csv(f"{out}/refit.csv", index=False)
    return dict(refits=len(D), equal=int(D.equal.sum()), by_segment_and_code={f"segment {s}, {c}": f"{int(g.equal.sum())}/{len(g)}" for (s, c), g in D.groupby(["segment", "code"])},
                model_files=sorted(set(D.model_file)), fits_per_segment={int(s): int(n) for s, n in S.groupby("segment").size().items()},
                segment_first_last={int(s): [time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)) for t in (g.t.min(), g.t.max())] for s, g in S.groupby("segment")},
                arms_per_segment={int(s): {a: int(n) for a, n in g.groupby("arm").size().items()} for s, g in S.groupby("segment")})


def stage_null(out):
    """A label path from test to model would push every permutation above 0.5; without one, fold AUROCs scatter around 0.5."""
    import torch
    perms = [99, 100, 101, 102]
    name = lambda q, k, v: f"{out}/null_p{q}_k{k}_v{v}.pt"                 # noqa: E731
    jobs = [("REF", 1, 0, k, v, "mps", "mmap", q, name(q, k, v)) for q in perms for k in range(5) for v in range(3)]
    with ProcessPoolExecutor(5, mp_context=get_context("spawn"), max_tasks_per_child=1) as ex:
        list(ex.map(_fit, [q for q in jobs if not os.path.exists(q[-1])]))
    sc = {q: ([], []) for q in perms}
    fa = {q: [] for q in perms}
    for k in range(5):
        fd = FoldData(0, k)
        te = sorted(p for p in fd.of if fd.inner[p] < 0)
        S = Scorer(fd, te, ["A"], torch.device("mps"))
        y = [fd.y[p] for p in te]
        for q in perms:
            s = np.mean([S.prob(S.sums(torch.load(name(q, k, v), weights_only=False))["A"], S.cnt["A"], BASE)[0] for v in range(3)], axis=0)
            fa[q].append(auc(y, s))
            sc[q][0].extend(y)
            sc[q][1].extend(s)
    a = np.concatenate([fa[q] for q in perms])
    return dict(design="training and early-stopping labels permuted within each outer-training set; REF seed 1, repeat 0, 5 folds x 3 inner fits, 4 permutations; true labels at test",
                pooled_auroc_by_permutation={q: auc(*map(np.array, sc[q])) for q in perms}, fold_aurocs=fa, mean_fold_auroc=float(a.mean()),
                sd_fold_auroc=float(a.std(ddof=1)), se=float(a.std(ddof=1) / np.sqrt(a.size)), n_fold_values=int(a.size))


def stage_device(out):
    import torch
    jobs = [(a, 1, 0, 0, v, "cpu", "mmap", None, f"{out}/cpu_{a}_v{v}.pt") for a in TRAINED for v in range(3)]
    with ProcessPoolExecutor(3, mp_context=get_context("spawn"), initializer=_use, initargs=(None, 4), max_tasks_per_child=1) as ex:
        list(ex.map(_fit, jobs))
    fd = FoldData(0, 0)
    te = sorted(p for p in fd.of if fd.inner[p] < 0)
    y = np.array([fd.y[p] for p in te])
    P = pd.read_csv("results/predictions/p7c_predictions.csv.gz")
    P = P[(P.repeat == 0) & (P.fold == 0)]
    P1 = P[(P.seed == 1) & ~P.imputed]
    ld = lambda p: torch.load(p, weights_only=False)      # noqa: E731
    sc = {d: Scorer(fd, te, ["A", "G005k101"], torch.device(d)) for d in ["cpu", "mps"]}
    fl = np.array([[3, 4, 2] if np.random.default_rng(zlib.crc32(f"p6h:101:{s}".encode())).random() < .5 else [1, 2, 4] for s in sc["cpu"].recs])
    V = {"REF": {a: ("A", VAR[a]) for a in VAR if not a.startswith("only")} | {"R2_F050": ("A", fl), "R2_G005": ("G005k101", BASE)},
         "R1_SW_full": {"R1_SW_full": ("A", VAR["R2_SW_full"])}, "R1_SW_sd": {"R1_SW_sd": ("A", VAR["R2_SW_sd"])},
         "R1_F050": {"R1_F050": ("A", fl)}, "R1_G005": {"R1_G005": ("G005k101", BASE)}, "PF": {"PF": ("A", ((1, 2, 3, 4),))}}

    def run(cks, dev):
        z = {}
        for ck in cks:
            S = sc[dev].sums(ck)
            for n, (l, p) in V[arm].items():
                z.setdefault(n, []).append(sc[dev].prob(S[l], sc[dev].cnt[l], p)[0])
        return z
    rows, traj = {}, {}
    for arm in TRAINED:
        c, m = [ld(f"{out}/cpu_{arm}_v{v}.pt") for v in range(3)], [ld(f"{ROOT}/checkpoints/{arm}/j1_r0_k0_v{v}.pt") for v in range(3)]
        zc, zm, zx = run(c, "cpu"), run(m, "mps"), run(m, "cpu")
        for n in V[arm]:
            sv = P1[P1.arm == n].set_index("patient_id").score.loc[te].to_numpy()
            d = np.abs(np.mean(zc[n], 0) - sv)
            rows[n] = dict(auroc_mps=auc(y, sv), auroc_cpu=auc(y, np.mean(zc[n], 0)), max_abs_diff=float(d.max()), median_abs_diff=float(np.median(d)),
                           patient_of_max=int(te[int(d.argmax())]), max_diff_same_weights_cpu_vs_mps=float(max(np.abs(np.array(zx[n]) - np.array(zm[n])).max(), 0)),
                           spearman=float(pd.Series(np.mean(zc[n], 0)).rank().corr(pd.Series(sv).rank())))
            o = P[(P.arm == n) & ~P.imputed].pivot(index="patient_id", columns="seed", values="score").loc[te].to_numpy()
            rows[n]["max_abs_diff_between_mps_seeds"] = float((o.max(1) - o.min(1)).max())
            rows[n]["seed_pair_max_diffs"] = [float(np.abs(o[:, 0] - o[:, i]).max()) for i in range(1, 5)]
            rows[n]["mps_seed_aurocs"] = [auc(y, o[:, i]) for i in range(5)]
        traj[arm] = [dict(best_cpu=c[v]["best_epoch"], best_mps=m[v]["best_epoch"], epochs_cpu=len(c[v]["history"]), epochs_mps=len(m[v]["history"]),
                          val_loss_gap_by_epoch=[float(f"{abs(a['val_loss'] - b['val_loss']):.2e}") for a, b in zip(c[v]["history"], m[v]["history"])]) for v in range(3)]
        if arm == "REF":
            i = int(np.argmax(np.abs(np.mean(zc["REF"], 0) - np.mean(zm["REF"], 0))))
            detail = dict(patient=int(te[i]), y=int(y[i]), cpu_fits=[float(q[i]) for q in zc["REF"]], mps_fits=[float(q[i]) for q in zm["REF"]])
    b = pd.read_csv(f"{ROOT}/repro_cpu/jobs/REF_j1_r0_k0.csv.gz")
    b = b[~b.imputed]
    chk = {n: float(np.abs(b[b.arm == n].set_index("patient_id").score.loc[te].to_numpy() - P1[P1.arm == n].set_index("patient_id").score.loc[te].to_numpy()).max()) for n in V["REF"]}
    same = [fnv_state(ld(f"{out}/cpu_REF_v{v}.pt")["state"]) == fnv_state(ld(f"{ROOT}/repro_cpu/checkpoints/REF/j1_r0_k0_v{v}.pt")["state"]) for v in range(3)]
    ba = {n: auc(b[b.arm == n].y, b[b.arm == n].score) for n in V["REF"]}
    return dict(n_test=len(te), n_present=int(y.sum()), arms=rows, trajectories=traj, largest_REF_difference=detail, saved_cpu_rerun=dict(
        max_abs_diff_by_arm=chk, max_over_arms=max(chk.values()), auroc=ba, my_cpu_refit_has_same_weights=same))


def _fit_nudged(a):
    """The same MPS fit with every initial weight multiplied by 1 + 1e-7 * N(0, 1)."""
    import torch
    from ec418.deep import model as M
    base = M.PhaseNet

    def nudged(kind):
        m = base(kind)
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for q in m.parameters():
                q.mul_(1 + 1e-7 * torch.randn(q.shape, generator=g))
        return m
    M.PhaseNet = nudged
    return _fit(a)


def stage_perturb(out):
    import torch
    with ProcessPoolExecutor(3, mp_context=get_context("spawn"), max_tasks_per_child=1) as ex:
        list(ex.map(_fit_nudged, [("REF", 1, 0, 0, v, "mps", "mmap", None, f"{out}/nudge_v{v}.pt") for v in range(3)]))
    fd = FoldData(0, 0)
    te = sorted(p for p in fd.of if fd.inner[p] < 0)
    y = [fd.y[p] for p in te]
    S = Scorer(fd, te, ["A"], torch.device("mps"))
    ld = lambda p: torch.load(p, weights_only=False)                       # noqa: E731
    z, m = [ld(f"{out}/nudge_v{v}.pt") for v in range(3)], [ld(f"{ROOT}/checkpoints/REF/j1_r0_k0_v{v}.pt") for v in range(3)]
    sc = {}
    for t, cks in [("nudged", z), ("saved", m)]:
        T = [(S.sums(c)["A"], S.head) for c in cks]
        for n in ["REF", "R2_SW_full", "probe_perm_YDS"]:
            pr = []
            for u, h in T:
                S.head = h
                pr.append(S.prob(u, S.cnt["A"], VAR[n])[0])
            sc[t, n] = np.mean(pr, axis=0)
    return dict(best_epochs=dict(nudged=[c["best_epoch"] for c in z], saved=[c["best_epoch"] for c in m]),
                val_loss_gap_first_epochs=[[float(f"{abs(a['val_loss'] - b['val_loss']):.1e}") for a, b in zip(c["history"], d["history"])][:4] for c, d in zip(z, m)],
                max_abs_diff={n: float(np.abs(sc["nudged", n] - sc["saved", n]).max()) for n in ["REF", "R2_SW_full", "probe_perm_YDS"]},
                auroc={n: dict(saved=auc(y, sc["saved", n]), nudged=auc(y, sc["nudged", n])) for n in ["REF", "R2_SW_full", "probe_perm_YDS"]})


# ================================================================== locks
def stage_locks(out):
    T = {"original": ("protocol-phase7c-prereg", "configs/protocol_phase7c_lock.sha256")} | {
        f"A{i}": (f"protocol-phase7c-prereg-a{i}", f"configs/protocol_phase7c_lock_a{i}.sha256") for i in (1, 2, 3)}
    res, ent = {}, {}
    for n, (tag, lock) in T.items():
        L = dict(reversed(x.split()) for x in open(lock).read().splitlines())
        ent[n] = L
        res[n] = dict(tag=tag, lock_sha256=sha(lock), files=len(L), hash_mismatches_at_tag=[p for p, h in L.items() if hashlib.sha256(git("show", f"{tag}:{p}")).hexdigest() != h],
                      lock_unchanged_since_tag=git("show", f"{tag}:{lock}") == open(lock, "rb").read(), committed=git("log", "-1", "--format=%cI", tag).decode().strip())
    for a, b in [("original", "A1"), ("A1", "A2"), ("A2", "A3")]:
        res[f"{a} -> {b}"] = dict(changed=[p for p in ent[a] if ent[b].get(p) != ent[a][p]], added=[p for p in ent[b] if p not in ent[a]])
    c = [json.loads(git("show", f"{t}:configs/protocol_phase7c.json")) for t, _ in T.values()]
    for i, n in enumerate(["original -> A1", "A1 -> A2", "A2 -> A3"]):
        res[n]["json_top_level_keys_changed"] = sorted(q for q in set(c[i]) | set(c[i + 1]) if c[i].get(q) != c[i + 1].get(q))
    res["fit_keys_identical_across_all_locks"] = {q: all(x.get(q) == c[0].get(q) for x in c) for q in
                                                  ["data", "pipeline", "frames", "encoder_input", "pooling", "models", "training", "seeds", "arms", "bootstrap"]}
    now = {p: sha(p) for p in ent["A3"]}
    res["governing_lock_holds_now"] = all(now[p] == h for p, h in ent["A3"].items())
    res["settings_hash"] = sorted({json.load(open(p))["settings"] for p in glob.glob(f"{ROOT}/checkpoints/*/*.json")})
    res["settings_hash_is_A1_lock"] = res["settings_hash"] == [sha(T["A1"][1])]
    res["p7c_run_first_commit"] = git("log", "--diff-filter=A", "--format=%h %cI", "--", "scripts/p7c_run.py").decode().strip()
    res["p7c_build_first_commit"] = git("log", "--diff-filter=A", "--format=%h %cI", "--", "scripts/p7c_build.py").decode().strip()
    res["resume_log"] = [x for x in open("results/logs/p7c_run_resumes.log").read().splitlines() if "(checksums verified)" not in x and "(fit checksums verified)" not in x]
    lg = open("results/logs/p7c_run_resumes.log").read()
    res["reuse_lines"] = [lg.count("fit reused"), lg.count("job result reused"), lg.count("job result"), len(lg.splitlines())]
    g2, g3 = pd.read_csv(f"{TAB}/gate_a2.csv"), pd.read_csv(f"{TAB}/gate_a3.csv")
    res["gates"] = dict(A2=[int(g2["match"].sum()), len(g2)], A3=[int(g3["match"].sum()), len(g3)])
    return res


# ================================================================== every number of the results document
NUM = re.compile(r"(?<![\w.])[-\u2212]?\d[\d,]*(?:\.\d+)?(?![\w.]*\w)")


def cell_numbers(s):
    return [(float(t.replace("\u2212", "-").replace(",", "")), len(t.split(".")[1]) if "." in t else 0) for t in NUM.findall(s)]


def stage_doc(out):
    """Table cells are matched in order against recomputed values (rounding to the printed decimals); prose numbers are a
    list of (printed text, value recomputed here). A mismatch is reported, never repaired."""
    doc = open("docs/P7C_RESULTS.md").read()
    st = json.load(open(f"{out}/stats.json"))
    C, A = st["contrasts"], st["arms"]
    sec = {m.group(1): m.group(2) for m in re.finditer(r"(?ms)^#{2,3} (\d+(?:\.\d+)?)\.? [^\n]*\n(.*?)(?=^#{2,3} |\Z)", doc)}
    bad, n = [], [0]

    def cmp(where, text, vals, tol=1e-9):
        got = cell_numbers(text)
        if len(got) != len(vals):
            bad.append(f"{where}: {len(got)} numbers printed, {len(vals)} expected | {text}")
            return
        for (g, dec), v in zip(got, vals):
            n[0] += 1
            if abs(g - v) > 0.5 * 10 ** -dec + 4e-6 + tol:
                bad.append(f"{where}: printed {g}, recomputed {v}")

    def rows(s, first):
        r = [[c.strip() for c in ln.strip().strip("|").replace(r"\|", "!").split("|")] for ln in sec[s].splitlines() if ln.startswith("|") and not set(ln) <= set("|- ")]
        r = [c for c in r if re.search(first, c[0])]
        if not r:
            bad.append(f"section {s}: no row matches {first}")
        return r
    tri = lambda q: [q["delta"], *q["ci95"]]                     # noqa: E731
    quint = lambda q: tri(q) + q["ci90"]                         # noqa: E731
    for m, k in [("phase-pooled CNN", "REF"), ("RF stft", "RF:A")]:
        cmp("2 " + m, " ".join(rows("2", m)[0][1:3]).replace("95 %", ""), A[k]["auroc"])
    for m, k in [("^CNN", "CNN"), ("^RF", "RF")]:
        cmp("3 " + k, " ".join(rows("3", m)[0][1:4]), quint(C[f"{k}|deployed SW_full loss"]))
        cmp("5 " + k, " ".join(rows("5", m)[0][1:4]), quint(C[f"{k}|PF - deployed SW_full"]))
    for i, k in [(1, "CNN"), (2, "RF")]:
        arm = A["REF" if k == "CNN" else "RF:A"]["auroc"]
        for t, v in [(r"\(a\)", [arm[1]]), (r"\(b\)", [C[f"{k}|deployed SW_full loss"]["ci95"][0]]),
                     (r"\(c\)", C[f"{k}|retrained SW_full loss"]["ci90"]), (r"\(d\)", [C[f"{k}|D050"]["ci95"][0]])]:
            cmp(f"4 {t} {k}", rows("4", t)[0][i].replace("90 %", ""), v)
        if st[f"verdict|{k}|registered"]["verdict"] not in rows("4", "verdict")[0][i]:
            bad.append(f"verdict {k}")
    strip = lambda s: s.replace("90 %", "").replace("95 %", "")  # noqa: E731
    for i, c in enumerate(["upside", "PF - deployed SW_full", "retrained SW_full loss", "D050"], 1):
        r = [x for x in rows("6.1", f"^{i}$")][0]
        cmp(f"6.1 {c} CNN", strip(r[2]), quint(C["CNN|" + c]))
        cmp(f"6.1 {c} RF", strip(r[4]), quint(C["RF|" + c]))
    for a in ["R1_SW_full", "R1_F050", "R2_F050"]:
        cmp("6.1 " + a, " ".join(rows("6.1", a)[0][1:]), A[a]["auroc"])
    for t, c in [("^primary", "deployed SW_full loss"), ("^1 ", "upside"), ("^2 ", "PF - deployed SW_full"), ("^3 ", "retrained SW_full loss"), ("^4 ", "D050"),
                 ("^retrained SW_sd", "retrained SW_sd loss"), ("^deployed SW_sd", "deployed SW_sd loss"), ("^retrained G005", "retrained G005 loss"),
                 ("^deployed G005", "deployed G005 loss"), ("^D_G005", "D_G005")]:
        cmp("6.2 " + c, " ".join(rows("6.2", t)[0][1:]), quint(C["CNN-RF|" + c]))
        if "SW_sd" in c or "G005" in c:
            cmp("6.3 " + c, " ".join(rows("6.3", t)[0][1:]), quint(C["CNN|" + c]) + tri(C["RF|" + c]))
    for v in ["uniform"] + [f"perm_{p}" for p in PROBES]:
        r = [x for x in rows("6.3", "^" + v)][0]
        cmp("6.3 " + v, " ".join(r[1:]), A["probe_" + v]["auroc"] + tri(C[f"CNN|REF - probe_{v}"]))
    F = pd.read_csv(f"{TAB}/fits.csv")
    for a in CNN:
        s = A[a]["seeds"]
        cmp("6.4 " + a, " ".join(rows("6.4", f"^{a}$")[0][1:]), s + [np.mean(s), np.std(s, ddof=1)])
        cmp("6.6 " + a, " ".join(rows("6.6", f"^{a}$")[0][1:]), [z for t in ["thr_spec80", "thr_wacc"] for z in st["threshold_metrics"][f"{a}|{t}"]])
    rfn = {"R1:A": "A", "R1:PF": "PF", "R1:F100": "R1F", "R2:F100": "R2F", "R1:D100": "R1D", "R2:D100": "R2D", "R1:F050": "R1H", "R2:F050": "R2H", "R1:G05": "R1G", "R2:G05": "R2G"}
    for a in ["R1:F050", "R2:F050", "R1:G05", "R2:G05"]:
        s = A["RF:" + rfn[a]]["seeds"]
        cmp("6.4 RF " + a, " ".join(rows("6.4", f"^{a}$")[0][1:]), [np.mean(s), np.std(s, ddof=1)])
    for a in CNN + ["RF:" + x for x in rfn]:
        q = A["RF:" + rfn[a[3:]] if a.startswith("RF:") else a]
        cmp("6.5 " + a, " ".join(rows("6.5", f"^{a}$")[0][1:]), q["auroc"] + q["auprc"] + q["brier"])
    M = pd.DataFrame([dict(json.load(open(p)), arm=p.split("/")[-2]) for p in glob.glob(f"{ROOT}/checkpoints/*/*.json")])
    for a in TRAINED:                                     # from the checkpoint metadata, not epochs.csv
        g = M[M.arm == a]
        cmp("6.7 " + a, " ".join(rows("6.7", f"^{a}$")[0][1:]), [len(g), g.best_epoch.median(), *np.percentile(g.best_epoch, [25, 75]), g.epochs_run.median(),
                                                              (g.epochs_run == 30).sum(), g.seconds.sum()])
    for t, v in [("P1", tri(C["CNN|upside"])), ("P2", [C["CNN|retrained SW_full loss"]["delta"], *C["CNN|retrained SW_full loss"]["ci90"]]),
                 ("P3", tri(C["CNN|deployed SW_full loss"]) + tri(C["CNN|PF - deployed SW_full"])), ("P4", tri(C["CNN|D050"])),
                 ("P5", quint(C["CNN|retrained SW_sd loss"])), ("P6", tri(C["CNN|retrained G005 loss"]))]:
        cmp("6.8 " + t, strip(rows("6.8", "^" + t)[0][1]).replace("(inside \u00b10.03)", ""), v)
    tables = n[0]
    # ---- prose
    T, G3, B = pd.read_csv(f"{TAB}/task_memory.csv"), pd.read_csv(f"{TAB}/gate_a3_memory.csv"), json.load(open("configs/protocol_phase7c.json"))["compute"]
    D = pd.read_csv(f"{TAB}/mem_diag_fits.csv").footprint / 2 ** 30
    rp = pd.read_csv(f"{TAB}/repro.csv").set_index("device")
    bf, ct = pd.read_csv("results/logs/p7c_build_folds.csv"), pd.read_csv(f"{TAB}/controls.csv").value.to_numpy()
    lg, rl = open("results/logs/p7c_run.log").read(), open("results/logs/p7c_run_resumes.log").read()
    jm = [json.load(open(p)) for p in glob.glob(f"{ROOT}/jobs/REF_*.json")]
    ft, sc = T[T.kind == "fit"], T[T.kind == "score"]
    cv = pd.read_csv(f"{TAB}/cache_verify.csv")
    seg = segments().groupby("segment").size().cumsum().to_dict()
    p7 = pd.read_csv("results/tables/p7/contrasts.csv")
    p7 = p7[(p7.iloc[:, 0] == "RF") & (p7.iloc[:, 1] == "stft") & (p7.iloc[:, 3] == "D_F(0.5)")].iloc[0]
    el = [int(x) for x in re.findall(r"elapsed (\d+) s", lg)]
    facts = [("349,600 rows", st["n_rows"]), ("3,300,952", bf.n_checks.sum()), ("125 REF jobs", len(jm)),
             ("diff\\| 0.253", rp.max_abs_score_diff["cpu"]), ("`thr_spec80` diff 0.006", rp.thr_spec80_diff["cpu"]), ("`thr_wacc` diff 0.022", rp.thr_wacc_diff["cpu"]),
             ("0.060705", C["RF|D050"]["delta"]), ("[0.039479", C["RF|D050"]["ci95"][0]), ("0.082578]", C["RF|D050"]["ci95"][1]), ("0.060705", float(p7.iloc[4])),
             ("0.907 [0.870, 0.938] for REF", A["REF"]["auroc"]), ("0.154 [0.115, 0.197] for R2_SW_full", A["R2_SW_full"]["auroc"]),
             ("CNN PF AUROC: 0.778 [0.730, 0.824]", A["PF"]["auroc"]), ("90 % CI [0.096, 0.160]", [90] + C["CNN|upside"]["ci90"]),
             ("lower 95 % (0.005)", [95, C["CNN|retrained SW_full loss"]["ci95"][0]]), ("276 of 2,250 fits (12.3 %)", [(M.epochs_run == 30).sum(), len(M), 100 * (M.epochs_run == 30).mean()]),
             ("clean 1.000, pf 0.500, collapse 1.000", ct[:3]), ("0.499 / 0.513 / 0.478", ct[4:7]), ("3.42 / 3.66 / 3.75 / 3.50", G3.peak_footprint_max / 1e9),
             ("45,631 epochs", M.epochs_run.sum()), ("160,380 s", M.seconds.sum()), ("44.6 process-hours", M.seconds.sum() / 3600), ("3.51 s", M.seconds.sum() / M.epochs_run.sum()),
             ("2,250 distinct", M.state_sha256.nunique()), ("170,366 s", ft.seconds.sum()), ("17,115 s", sc.seconds.sum()), ("max 4.00 GB, median 3.43", [ft.peak_footprint.max() / 1e9, ft.peak_footprint.median() / 1e9]),
             ("max 2.51 GB, median 2.13", [sc.peak_footprint.max() / 1e9, sc.peak_footprint.median() / 1e9]), ("17.24 GB", T.available_at_end.min() / 1e9),
             ("23,488 s", float(re.search(r"all jobs done in (\d+) s", lg).group(1))), ("(6.5 h)", 23488 / 3600), ("958 + 1,765 + 843 + 908", [el[3], el[16], el[35], int(re.search(r"\[27/750\].*?elapsed (\d+) s", lg).group(1))]),
             ("0.31 \u2192 32.52", [D.iloc[0], D.iloc[-1]]), ("3,007/3,007", [cv.byte_identical.sum(), len(cv)]), ("3.32 GB measured", pd.read_csv(f"{TAB}/peak_a3.csv").peak_footprint.max() / 1e9),
             ("209 \"fit reused\"", rl.count("fit reused")), ("65 \"job result\"", rl.count("job result reused")), ("282 lines", len(rl.splitlines())),
             ("17 fits", seg[1]), ("46 fits", seg[2]), ("61/61 fits", [seg[3]] * 2), ("85/85 fits", [seg[4]] * 2), ("0.93 s per epoch", B["sec_per_epoch_pp_single"]),
             ("0.50 s effective", B["sec_per_epoch_pp_4workers"]), ("[0.03948, 0.08258]", C["RF|D050"]["ci95"])]
    n[0] += 1
    if f"{max(j['perm_max_abs_diff'] for j in jm):.3g}" != "5.07e-07" or "5.07e-07" not in doc:
        bad.append("prose: G-PERM maximum")
    for t, v in facts:
        flat = re.sub(r"\s+", " ", doc)
        if t not in flat:
            bad.append(f"prose: '{t}' not found")
            continue
        cmp(f"prose '{t}'", t, [float(x) for x in np.atleast_1d(np.asarray(v, float))])
    return dict(table_numbers_checked=tables, prose_numbers_checked=n[0] - tables, mismatches=bad)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory outside the repository")
    ap.add_argument("stages", nargs="+")
    a = ap.parse_args()
    if os.path.abspath(a.out).startswith(os.getcwd() + os.sep):
        raise SystemExit("--out must lie outside the repository (the audit is read-only)")
    os.makedirs(a.out, exist_ok=True)
    for s in a.stages:
        t0 = time.time()
        res = globals()[f"stage_{s}"](a.out)
        json.dump(res, open(f"{a.out}/{s}.json", "w"), indent=1)
        print(f"===== {s} ({time.time() - t0:.0f} s)")
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
