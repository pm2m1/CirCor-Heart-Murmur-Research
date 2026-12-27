"""Independent audit of Phase 7D-1 at tag phase7d1-results (docs/P7D1_AUDIT.md). Read-only for the repository.

Nothing here imports scripts/p7d_*.py, ec418.evaluation.* or ec418.features.*: AUROC (a weighted Mann-Whitney statistic, so a
bootstrap resample is a vector of patient weights), the linked-subject bootstrap draws, the coverage rule, common supports,
eligibility, column disagreement, sensitivity / specificity, the heart-rate split and the per-patient decomposition of an AUROC
difference are written here. The bootstrap draws follow the registered procedure (numpy default_rng(seed); one
rng.choice(subjects, n_subjects, replace=True) per resample; subjects in order of first appearance among patients sorted by
patient_id), so with seed 2 and 2,000 resamples they are the registered resamples. Library code is called only to refit what is
under audit: the CinC-seg LR-HSMM (ec418.segmentation.lr_hsmm.train / springer_features) and the CinC 2016 annotation reader.

usage: .venv/bin/python scripts/audit_p7d1.py --out DIR [STAGE ...]     (DIR must be outside the repository; default: all stages)
  repo      audited state: files equal the tag; locks and manifests hold; commit order and file times
  labels    items 2, 3, 6: supports, eligibility, disagreement and A1 counts rebuilt from the saved label arrays
  provenance item 2: CinC-seg reads only CinC 2016 (file list rehashed, code paths, model refitted from the training list)
  pairing   item 2: paired arms differ only in labels (keys, thresholds, encoder inputs, features, zero-disagreement patients)
  stats     items 1, 5: every AUROC, contrast, CI and label of P7D1_RESULTS from the saved scores; 10,000 x 5 seeds
  hr        items 3, 4: heart-rate split, post-hoc group difference, age / campaign / site / recording count, influence;
            origin of the 125 bpm limit and the CirCor segmenter's range
  doc       item 6: every number of docs/P7D1_RESULTS.md against the recomputation          (after stats, hr, labels)
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
TAG = "phase7d1-results"
T7D = "results/tables/p7d"
PRED = "results/predictions"
NB, SEED = 2000, 2
MARGIN, FLOOR = 0.03, 0.65
COVER = {1: 10, 2: 40, 4: 40}                 # registered coverage rule: valid S1, systole, diastole columns
OUT = None
SUMMARY = {}


class AuditError(RuntimeError):
    pass


def need(cond, *msg):
    if not cond:
        raise AuditError(" ".join(str(m) for m in msg))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout


def save(df, name):
    df.to_csv(f"{OUT}/{name}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 400):
        print(f"\n== {name}\n{df.round(5).to_string(index=False)}", flush=True)
    return df


def note(key, value):
    SUMMARY[key] = value
    json.dump(SUMMARY, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
    print(f"{key}: {value}", flush=True)


# ====================================================================== statistics (own code)
def wauc(s, y, Wt, strict=True):
    """Weighted AUROC for every row of Wt (resamples x patients); ties count one half. With integer weights this equals the
    AUROC of the resampled patient list."""
    s, y = np.asarray(s, float), np.asarray(y, int)
    o = np.argsort(s, kind="mergesort")
    ss, yy = s[o], y[o]
    starts = np.r_[0, np.flatnonzero(np.diff(ss) != 0) + 1]
    Wo = Wt[:, o]
    P = np.add.reduceat(Wo * yy, starts, axis=1)
    N = np.add.reduceat(Wo * (1 - yy), starts, axis=1)
    below = np.cumsum(N, axis=1) - N
    den = P.sum(1) * N.sum(1)
    if strict:
        need(np.all(den > 0), "a resample without both classes")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (P * (below + 0.5 * N)).sum(1) / np.where(den > 0, den, 1), np.nan)


def draws(groups_per_patient, n_boot, seed):
    """Patient weights of n_boot linked-subject resamples (rows), drawn as the registered subject_bootstrap draws them."""
    g = np.asarray(groups_per_patient)
    order = pd.unique(g)
    pos = {x: i for i, x in enumerate(order)}
    gi = np.array([pos[x] for x in g])
    srt = np.argsort(order)
    rng = np.random.default_rng(seed)
    C = np.zeros((n_boot, len(order)))
    for b in range(n_boot):
        pick = rng.choice(order, size=order.size, replace=True)
        C[b] = np.bincount(srt[np.searchsorted(order, pick, sorter=srt)], minlength=len(order))
    return C[:, gi]


def pct(v, q):
    return np.percentile(v, q)


def ci_row(pt, bs):
    lo95, hi95, lo975, hi975 = pct(bs, [2.5, 97.5, 1.25, 98.75])
    lo90, hi90 = pct(bs, [5, 95])
    return dict(estimate=pt, lo95=lo95, hi95=hi95, lo975=lo975, hi975=hi975, lo90=lo90, hi90=hi90, share_le0=float((np.asarray(bs) <= 0).mean()))


def label(d, ref_lo95):
    if ref_lo95 < FLOOR:
        return "descriptive only"
    loss, larger, eq = d["lo975"] > 0, d["lo975"] > MARGIN, d["lo95"] > -MARGIN and d["hi95"] < MARGIN
    if larger:
        return "loss larger than the margin"
    if loss and eq:
        return "loss shown; practically equivalent (loss smaller than the margin)"
    return "loss shown" if loss else ("practically equivalent" if eq else "inconclusive")


# ====================================================================== data
def patients():
    F = pd.read_csv("configs/folds_patient_level.csv")
    W = F[["patient_id", "subject_id", "y"]].drop_duplicates().sort_values("patient_id").reset_index(drop=True)
    need(len(W) == 874 and W.patient_id.is_unique, "patients")
    TE = F[F.role == "test"][["repeat", "outer_fold", "patient_id", "subject_id", "y"]]
    need(len(TE) == 4370 and not TE.duplicated(["repeat", "patient_id"]).any(), "test rows")
    return F, W, TE


def blocks(W, TE):
    """(model, arm, seed) -> per-patient score averaged over the 5 repeats; (model, arm, seed, thr) -> per-patient hit rate.
    Every block must hold each patient once per repeat, with the folds file's fold and class."""
    rf = pd.read_csv(f"{PRED}/p7d_rf_predictions.csv.gz")
    li = pd.read_csv(f"{PRED}/p7d_linear_predictions.csv.gz")
    cn = pd.read_csv(f"{PRED}/p7d_cnn_predictions.csv.gz")
    o6 = pd.read_csv(f"{PRED}/p6_r1_predictions.csv")
    o7 = pd.read_csv(f"{PRED}/p7_r1_predictions.csv")
    oc = pd.read_csv(f"{PRED}/p7c_predictions.csv.gz")
    key = TE.rename(columns={"outer_fold": "fold"}).set_index(["repeat", "patient_id"]).sort_index()
    S, H = {}, {}

    def add(m, a, j, d, thr=False):
        d = d.set_index(["repeat", "patient_id"]).sort_index()
        need(len(d) == 4370 and d.index.equals(key.index), m, a, j, "rows")
        need((d.y.astype(int) == key.y).all() and (d.subject_id.astype(int) == key.subject_id).all(), m, a, j, "class or subject")
        need((d.fold.astype(int) == key.fold).all(), m, a, j, "fold")
        need(np.isfinite(d.score).all(), m, a, j, "score")
        S[(m, a, j)] = d.score.groupby(level="patient_id").mean().reindex(W.patient_id).values
        if thr:
            for t in ["thr_spec80", "thr_wacc"]:
                need(np.isfinite(d[t]).all(), m, a, j, t)
                H[(m, a, j, t)] = (d.score >= d[t]).astype(float).groupby(level="patient_id").mean().reindex(W.patient_id).values

    add("RF", "REFfull", 0, o6[(o6.set == "P6A_stft") & (o6.clf == "RF")])
    add("RF", "PFfull", 0, o7[(o7.set == "P7PF_stft") & (o7.clf == "RF")])
    for a, d in rf.groupby("arm"):
        add("RF", a, 0, d, thr=a in ("REFcs", "DEPcs"))
    for (m, a), d in li.groupby(["model", "arm"]):
        add(m, a, 0, d)
    for j in range(1, 6):
        for a, b in [("REFfull", "REF"), ("PFfull", "PF")]:
            add("CNN", a, j, oc[(oc.arm == b) & (oc.seed == j)])
        for a in sorted(set(cn.arm) - {"REFfull", "PFfull"}):
            add("CNN", a, j, cn[(cn.arm == a) & (cn.seed == j)], thr=a in ("REFcs", "DEPcs"))
    # the p7d CNN file also holds REFfull / PFfull: they must equal the committed 7C scores
    m = cn[cn.arm.isin(["REFfull", "PFfull"])].assign(arm7c=lambda d: d.arm.str.replace("full", "")).merge(
        oc, left_on=["arm7c", "seed", "repeat", "patient_id"], right_on=["arm", "seed", "repeat", "patient_id"], suffixes=("", "_7c"))
    need(len(m) == 2 * 21850, "CNN full-support rows")
    note("cnn_full_support_max_abs_diff_vs_7c", float((m.score - m.score_7c).abs().max()))
    note("cnn_full_support_input_sha_equal_7c", bool((m.input_sha256 == m.input_sha256_7c).all()))
    return S, H, dict(rf=rf, li=li, cn=cn)


# ====================================================================== stage: repo
def stage_repo():
    head = git("rev-parse", "HEAD").strip()
    tagc = git("rev-list", "-n1", TAG).strip()
    note("head_is_tag_commit", head == tagc)
    diff = git("diff", "--name-only", TAG, "--", "docs", "scripts", "src", "configs", "results", "tests").split()
    note("tracked_files_differing_from_tag", diff)
    need(not diff, "working tree differs from the tag")
    rows = []
    for lock in ["configs/protocol_phase7d1_lock.sha256", "configs/protocol_phase7d1_lock_a1.sha256", "configs/protocol_phase7d1_inputs.sha256",
                 "configs/protocol_phase7e_lock.sha256", "configs/protocol_phase7e_lock_a1.sha256", "configs/protocol_phase7e_inputs.sha256",
                 "configs/protocol_phase7e_inputs_a1.sha256"]:
        if not os.path.exists(lock):
            rows.append(dict(lock=lock, entries=0, equal=0, note="file absent"))
            continue
        n = ok = 0
        bad = []
        for ln in open(lock):
            if not ln.strip():
                continue
            h, p = ln.split()
            n += 1
            if os.path.exists(p) and sha(p) == h:
                ok += 1
            else:
                bad.append(p)
        rows.append(dict(lock=lock, entries=n, equal=ok, note=";".join(bad[:5])))
    L = save(pd.DataFrame(rows), "repo_locks")
    note("frozen_files_7d_inputs_plus_7e_inputs", int(L[L.lock.str.contains("inputs")].equal.sum()))
    # files locked at the first tag: unchanged up to the results tag?
    locked = [ln.split()[1] for f in ["configs/protocol_phase7d1_lock.sha256", "configs/protocol_phase7d1_inputs.sha256"] for ln in open(f) if ln.strip()]
    ch = git("diff", "--name-only", "protocol-phase7d1-prereg", TAG, "--", *sorted(set(locked))).split()
    note("locked_files_changed_between_prereg_tag_and_results_tag", ch)
    a1 = [ln.split()[1] for ln in open("configs/protocol_phase7d1_lock_a1.sha256") if ln.strip()]
    note("a1_locked_files_changed_between_a1_tag_and_results_tag", git("diff", "--name-only", "protocol-phase7d1-prereg-a1", TAG, "--", *a1).split())
    note("analysis_script_changed_after_8b845e6", git("diff", "--name-only", "8b845e6", TAG, "--", "scripts/p7d_analyze.py").split())
    note("run_scripts_changed_after_0c74aaf", git("diff", "--name-only", "0c74aaf", TAG, "--", "scripts/p7d_run_common.py", "scripts/p7d_rf.py",
                                                   "scripts/p7d_linear.py", "scripts/p7d_cnn.py", "src/ec418/evaluation/p7d_a1.py",
                                                   "src/ec418/evaluation/p7d_estimands.py").split())
    note("files_changed_by_bb92b25", git("show", "--name-only", "--format=", "bb92b25").split())
    note("files_changed_by_6d987af", git("show", "--name-only", "--format=", "6d987af").split())
    note("prereg_outputs_changed_by_bb92b25_6d987af", git("diff", "--name-only", "protocol-phase7d1-prereg", "6d987af", "--", T7D).split())
    log = git("log", "--reverse", "--format=%h|%ad|%s", "--date=format:%Y-%m-%d %H:%M:%S", f"phase7e-closed..{TAG}")
    C = pd.DataFrame([dict(zip(["commit", "time", "subject"], ln.split("|", 2))) for ln in log.strip().split("\n")])
    C["subject"] = C.subject.str.slice(0, 90)
    save(C, "repo_commits")
    # local file times (not committed evidence: birth = creation of the file in this working tree)
    fs = ["results/logs/p7d_rf.log", "results/tables/p7d/run_build_rf.csv", f"{PRED}/p7d_rf_predictions.csv.gz", "results/logs/p7d_linear.log",
          f"{PRED}/p7d_linear_predictions.csv.gz", "results/logs/p7d_cnn_infer.log", "results/tables/p7d/run_gates_cnn.csv", "scripts/p7d_analyze.py",
          f"{PRED}/p7d_cnn_predictions.csv.gz", "results/tables/p7d/res_primary.csv", "scripts/p7d_00_agreement.py", "results/tables/p7d/agreement_rows.csv.gz",
          "results/logs/p7d_agreement.log", "results/logs/p7d_forecast.log", "results/logs/p7d_describe.log", "data/interim/p7d/cincseg_labels.npz"]
    ci_dir = "data/interim/p7d/cnn_infer"
    inf = sorted((os.stat(f"{ci_dir}/{x}").st_birthtime, x) for x in os.listdir(ci_dir)) if os.path.isdir(ci_dir) else []
    t = pd.DataFrame([dict(path=p, birth=pd.Timestamp(os.stat(p).st_birthtime, unit="s", tz="UTC").tz_convert("Asia/Kolkata").strftime("%H:%M:%S"),
                           modified=pd.Timestamp(os.stat(p).st_mtime, unit="s", tz="UTC").tz_convert("Asia/Kolkata").strftime("%H:%M:%S")) for p in fs if os.path.exists(p)])
    save(t, "repo_file_times")
    cutoff = int(git("log", "-1", "--format=%ct", "8b845e6").strip())
    before = [x for b, x in inf if b < cutoff]
    note("cnn_inference_task_files_before_analysis_commit", len(before))
    note("cnn_inference_task_files_before_analysis_commit_examples", before[:4])
    note("cnn_inference_task_files_total", len(inf))
    g = pd.read_csv(f"{T7D}/run_gates_cnn.csv")
    note("cnn_gate_rows", g.gate.tolist())


# ====================================================================== stage: labels
def fold_counts(r, k, L, F):
    z = np.load(f"data/interim/p7c/folds/r{r}_f{k}.npz")
    q = np.load(f"data/interim/p7e/lab0/r{r}_f{k}.npz")
    ids = z["rec_id"]
    need(np.array_equal(ids, L["rec_id"]) and np.array_equal(ids, q["rec_id"]) and np.array_equal(z["n_cols"], L["n_cols"]), "recording order")
    off = np.r_[0, np.cumsum(z["n_cols"])][:-1]
    sel, a, c, e, v = z["sel"], q["lab0"].astype(int), L["lab"].astype(int), L["ref"].astype(int), L["valid"]
    labA = z["lab_A"].astype(int)
    S = lambda m: np.add.reduceat(m.astype(np.int64), off)            # noqa: E731

    def elig(lab, sup):
        return np.all([S(sup & v & (lab == s)) >= n for s, n in COVER.items()], axis=0)
    full = sel & (a != 0)
    cs = full & (c != 0)
    es = full & (e != 0)
    allc = sel & (c != 0)
    te = set(F[(F.repeat == r) & (F.outer_fold == k) & (F.role == "test")].patient_id)
    pid = np.array([int(x.split("_")[0]) for x in ids])
    d = pd.DataFrame(dict(rec_id=ids, patient_id=pid, repeat=r, fold=k, test=np.isin(pid, list(te)),
                          labA_equal=S(labA != np.where(sel, a, 0)) == 0,
                          eligA=elig(a, full), eligA_7c=z["eligible"], elig_cs_orig=elig(a, cs), elig_cs_cinc=elig(c, cs),
                          elig_es_auto=elig(a, es), elig_es_expert=elig(e, es), elig_all=elig(c, allc),
                          n_full=S(full), n_cs=S(cs), n_es=S(es), n_dis=S(cs & (a != c)),
                          n_sd=S(cs & np.isin(a, (2, 4))), n_swap24=S(cs & (((a == 2) & (c == 4)) | ((a == 4) & (c == 2))))))
    return d


def stage_labels():
    F, W, TE = patients()
    L = np.load("data/interim/p7d/cincseg_labels.npz")
    D = pd.concat([fold_counts(r, k, L, F) for r in range(5) for k in range(5)], ignore_index=True)
    need(D.labA_equal.all(), "masked original labels differ from the 7C cache")
    D = D[D.test].drop(columns="test").reset_index(drop=True)
    need(len(D) == 15035, "outer-test rows", len(D))
    D["y"] = D.patient_id.map(W.set_index("patient_id").y)
    D.to_csv(f"{OUT}/labels_rows.csv.gz", index=False)
    AG = pd.read_csv(f"{T7D}/agreement_rows.csv.gz")
    m = AG.merge(D, on=["rec_id", "repeat"], suffixes=("", "_a"), validate="one_to_one")
    need(len(m) == 15035, "agreement rows")
    cmp = {}
    for x, y in [("n_cs", "n_cs_a"), ("n_es", "n_es_a"), ("n_full", "n_full_a"), ("n_disagree", "n_dis"), ("n_swap24", "n_swap24_a"), ("n_sd", "n_sd_a"),
                 ("eligible_A", "eligA"), ("eligible_cs_orig", "elig_cs_orig"), ("eligible_cs_cinc", "elig_cs_cinc"), ("eligible_es_auto", "elig_es_auto"),
                 ("eligible_es_expert", "elig_es_expert")]:
        cmp[x] = int((m[x].astype(float) != m[y].astype(float)).sum())
    cmp["eligA_vs_7c_cache"] = int((D.eligA != D.eligA_7c).sum())
    note("labels_rows_differing_from_agreement_rows", cmp)
    note("columns_full_cs_lost", [int(D.n_full.sum()), int(D.n_cs.sum()), int(D.n_full.sum() - D.n_cs.sum())])
    note("columns_es_share_of_full", float(D.n_es.sum() / D.n_full.sum()))
    D["cs"] = D.elig_cs_orig & D.elig_cs_cinc
    D["es"] = D.elig_es_auto & D.elig_es_expert
    rows = []
    for cls, g in [("Present", D[D.y == 1]), ("Absent", D[D.y == 0])]:
        for n in ["eligA", "cs", "elig_all", "es"]:
            k = g[g[n]]
            rows.append(dict(cls=cls, rule=n, recordings_per_repeat=len(k) / 5, patients_per_repeat=k.groupby("repeat").patient_id.nunique().mean()))
    save(pd.DataFrame(rows), "labels_eligibility")
    n = D[D.es].groupby("patient_id").repeat.nunique()
    es_set = set(n.index[n == 5])
    yes = W[W.patient_id.isin(es_set)]
    note("expert_set_patients_present_absent", [len(yes), int(yes.y.sum()), int((1 - yes.y).sum())])
    D["dis"] = D.n_dis / D.n_cs
    note("disagreement_row_mean_median_p90", [float(D.dis.mean()), float(D.dis.median()), float(D.dis.quantile(0.9))])
    note("share_rows_dis_below_0.10_above_0.50", [float((D.dis < 0.1).mean()), float((D.dis > 0.5).mean())])
    # heart-rate groups (A1) and the original cut
    HR = pd.read_csv("results/tables/p7e/design_hr_patients.csv").set_index("patient_id")
    lo = json.load(open(f"{T7D}/cincseg_model.json"))["params"]["period_range"][0]
    D["hr"] = HR.hr_bpm.reindex(D.patient_id).values
    out = []
    for name, cut, strict in [("A1: hr <= 125", 125.0, False), ("protocol: hr > 60 / period_lo", 60 / lo, True)]:
        above_p = HR.hr_bpm > cut if strict else HR.hr_bpm > 125.0
        for grp, mask in [("above", above_p), ("within", ~above_p)]:
            ids = set(HR.index[mask])
            g = D[D.patient_id.isin(ids)]
            yy = W.set_index("patient_id").y.reindex(sorted(ids))
            out.append(dict(rule=name, cut_bpm=cut, group=grp, patients=len(ids), present=int(yy.sum()), absent=int((1 - yy).sum()),
                            dis_row_mean=g.dis.mean(), dis_row_median=g.dis.median(),
                            dis_patient_mean=g.groupby("patient_id").dis.mean().mean()))
    save(pd.DataFrame(out), "labels_hr_groups")
    note("patients_at_exactly_125_bpm", int((HR.T_med == 60).sum()))
    note("hr_measure_min_max", [float(HR.hr_bpm.min()), float(HR.hr_bpm.max())])
    note("protocol_cut_value", 60 / lo)
    # tertiles of patient disagreement
    pdis = D.groupby("patient_id").dis.mean().reindex(W.patient_id)
    q = np.quantile(pdis.values, [1 / 3, 2 / 3])
    ter = np.where(pdis.values <= q[0], "low", np.where(pdis.values <= q[1], "mid", "high"))
    t = pd.DataFrame(dict(patient_id=W.patient_id, y=W.y, dis=pdis.values, tertile=ter, es=W.patient_id.isin(es_set)))
    t.to_csv(f"{OUT}/labels_patients.csv", index=False)
    save(t.groupby("tertile").agg(patients=("y", "size"), present=("y", "sum"), dis_mean=("dis", "mean")).reset_index(), "labels_tertiles")
    note("tertile_bounds", q.tolist())


# ====================================================================== stage: provenance
def _load_cinc(job):
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import soundfile as sf
    from ec418.data.cinc2016 import read_state_ans, rows_to_segments
    from ec418.segmentation import lr_hsmm as H
    src, rid = job
    X = "data/external/cinc2016/extracted"
    x, fs = sf.read(f"{X}/{src}/{rid}.wav", dtype="float64", always_2d=False)
    seg, _ = rows_to_segments(read_state_ans(f"{X}/annotations/hand_corrected/{src}_StateAns/{rid}_StateAns.mat"), x.size, fs)
    F, _ = H.springer_features(x, fs_in=fs)
    return rid, F, seg


def stage_provenance():
    X = "data/external/cinc2016/extracted/"
    R = pd.read_csv(f"{T7D}/seg_files_read.csv")
    outside = R[~R.path.str.startswith(X)]
    label_files = R[R.path.str.contains("REFERENCE")]
    rehash = [sha(p) == h if os.path.exists(p) else False for p, h in zip(R.path, R.sha256)]
    kinds = R.path.str.extract(r"\.(\w+)$")[0].value_counts().to_dict()
    note("seg_files_read", dict(n=len(R), outside_cinc_folder=len(outside), reference_files=len(label_files), rehash_equal=int(sum(rehash)), kinds=kinds))
    TL = pd.read_csv(f"{T7D}/seg_training_list.csv")
    note("training_list", dict(n=len(TL), ids_match_cinc_pattern=bool(TL.rec_id.str.fullmatch(r"[a-f]\d{4,5}").all()),
                               by_source=TL.source.value_counts().sort_index().to_dict(),
                               list_sha_equals_model=sha(f"{T7D}/seg_training_list.csv") == json.load(open(f"{T7D}/cincseg_model.json"))["training_list_sha256"]))
    # every training wav / annotation in the read list with the hash it had
    rd = dict(zip(R.path, R.sha256))
    ok = all(rd.get(f"{X}{s}/{r}.wav") == w and rd.get(f"{X}annotations/hand_corrected/{s}_StateAns/{r}_StateAns.mat") == a
             for r, s, w, a in zip(TL.rec_id, TL.source, TL.wav_sha256, TL.annotation_sha256))
    note("training_files_in_read_list_with_same_hash", ok)
    # code paths of the training script: no CirCor reader, path or table
    code = {p: open(p).read() for p in ["scripts/p7d_00_seg_train.py", "src/ec418/data/cinc2016.py", "src/ec418/segmentation/lr_hsmm.py"]}
    hits = {p: sorted(set(re.findall(r"circor|data/raw|training_data|load_patients|recording_table|folds_patient", c, flags=re.I))) for p, c in code.items()}
    imports = {p: sorted(set(re.findall(r"^\s*(?:from|import)\s+([\w.]+)", c, flags=re.M))) for p, c in code.items()}
    note("training_code_circor_references", hits)
    note("training_code_imports", imports)
    note("model_json_changed_after_d5ecb8f", git("diff", "--name-only", "d5ecb8f", TAG, "--", f"{T7D}/cincseg_model.json", f"{T7D}/seg_training_list.csv").split())
    first_decode = git("log", "--reverse", "--format=%h", "--", "scripts/p7d_00_agreement.py").split()[0]
    model_commit = git("log", "--reverse", "--format=%h", "--", f"{T7D}/cincseg_model.json").split()[0]
    note("model_first_committed_vs_agreement_script", [model_commit, first_decode,
                                                       int(git("log", "-1", "--format=%ct", model_commit)) < int(git("log", "-1", "--format=%ct", first_decode))])
    # refit CinC-seg from the training list only (library trainer, the registered seed) and compare with the committed model
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from ec418.segmentation import lr_hsmm as H
    jobs = list(zip(TL.source, TL.rec_id))
    with ProcessPoolExecutor(8) as ex:
        data = list(ex.map(_load_cinc, jobs, chunksize=8))
    need([d[0] for d in data] == list(TL.rec_id), "order")
    m = H.train([d[1] for d in data], [d[2] for d in data], seed=zlib.crc32(b"p7d:seg:train"))
    J = json.load(open(f"{T7D}/cincseg_model.json"))
    diffs = dict(coef=float(np.abs(m.coef - np.array(J["coef"])).max()), intercept=float(np.abs(m.intercept - np.array(J["intercept"])).max()),
                 mu=float(np.abs(m.mu - np.array(J["mu"])).max()), cov=float(np.abs(m.cov - np.array(J["cov"])).max()),
                 params=all(np.allclose(np.ravel(m.params[k]), np.ravel(J["params"][k]), rtol=0, atol=0) for k in J["params"]))
    note("cincseg_refit_vs_committed_max_abs_diff", diffs)
    # 125 bpm: per-recording median S1-onset interval of the training annotations (own code)
    per = []
    for rid, _, seg in data:
        s = seg[(seg[:, 2] == 1) & (seg[:, 1] > seg[:, 0])] if len(seg) else seg
        if len(s) >= 2:
            per.append((rid, float(np.median(np.diff(np.sort(s[:, 0]))))))
    P = pd.DataFrame(per, columns=["rec_id", "period_s"])
    P["source"] = P.rec_id.str[0]
    P.to_csv(f"{OUT}/provenance_training_periods.csv", index=False)
    p1, p99 = np.percentile(P.period_s, [1, 99])
    note("training_periods", dict(n=len(P), p1=p1, p99=p99, model_range=J["params"]["period_range"], min=P.period_s.min(), max=P.period_s.max(),
                                  hr_p1_p99_bpm=[60 / p99, 60 / p1], hr_max_bpm=60 / P.period_s.min(), hr_median_bpm=60 / P.period_s.median(),
                                  recordings_above_125_bpm=int((P.period_s < 0.48 - 1e-12).sum()),
                                  recordings_at_or_above_125=int((P.period_s <= 0.48 + 1e-12).sum())))
    save(P.assign(hr=60 / P.period_s).groupby("source").hr.describe().reset_index(), "provenance_training_hr_by_source")
    # the CirCor segmenter: per-fold outer models (learned the same way from CirCor expert annotations)
    rows = []
    for r in range(5):
        for k in range(5):
            d = json.load(open(f"results/logs/e1b_models/r{r}_f{k}.json"))["outer"]
            rows.append(dict(repeat=r, fold=k, period_lo=d["period_range"][0], period_hi=d["period_range"][1],
                             hr_max_bpm=60 / d["period_range"][0], hr_min_bpm=60 / d["period_range"][1]))
    save(pd.DataFrame(rows).describe().loc[["min", "max"]].reset_index(), "provenance_circor_segmenter_range")
    HR = pd.read_csv("results/tables/p7e/design_hr_patients.csv")
    lim = 60 / max(x["period_lo"] for x in rows)
    note("circor_segmenter_hr_upper_limit_min_over_folds", lim)
    note("patients_with_measured_hr_above_circor_limit", int((HR.hr_bpm > lim).sum()))
    low = 60 / min(x["period_hi"] for x in rows)
    note("circor_segmenter_hr_lower_limit_max_over_folds", low)
    note("patients_with_measured_hr_below_circor_lower_limit", int((HR.hr_bpm < low).sum()))
    note("patients_with_measured_hr_below_cincseg_lower_limit", int((HR.hr_bpm < 60 / J["params"]["period_range"][1]).sum()))


# ====================================================================== stage: pairing
def stage_pairing():
    F, W, TE = patients()
    rf = pd.read_csv(f"{PRED}/p7d_rf_predictions.csv.gz")
    cn = pd.read_csv(f"{PRED}/p7d_cnn_predictions.csv.gz")
    li = pd.read_csv(f"{PRED}/p7d_linear_predictions.csv.gz")
    res = {}
    k = ["repeat", "patient_id"]
    for name, d, arms in [("RF", rf, ["REFcs", "DEPcs", "REFes", "DEPes", "DEPall"])]:
        base = d[d.arm == "REFcs"].set_index(k).sort_index()
        for a in arms:
            x = d[d.arm == a].set_index(k).sort_index()
            res[f"{name}_{a}_thresholds_fold_equal_REFcs"] = bool(x.index.equals(base.index) and (x[["thr_spec80", "thr_wacc", "fold"]] == base[["thr_spec80", "thr_wacc", "fold"]]).all().all())
    kc = ["seed", "repeat", "patient_id"]
    base = cn[cn.arm == "REFcs"].set_index(kc).sort_index()
    for a in ["DEPcs", "RETcs", "PFcs", "REFes", "DEPes", "DEPall", "REFfull", "PFfull"]:
        x = cn[cn.arm == a].set_index(kc).sort_index()
        res[f"CNN_{a}_input_sha_equal_REFcs"] = int((x.input_sha256 == base.input_sha256).sum())
        res[f"CNN_{a}_imputed_equal_REFcs"] = int((x.imputed == base.imputed).sum())
        if a in ("DEPcs", "RETcs"):          # RET-cs is refitted, so its thresholds are its own (expected to differ)
            res[f"CNN_{a}_thresholds_equal_REFcs"] = bool((x[["thr_spec80", "thr_wacc"]] == base[["thr_spec80", "thr_wacc"]]).all().all())
            res[f"CNN_{a}_frames_sha_equal_REFcs"] = int((x.frames_sha256 == base.frames_sha256).sum())
    e = cn[cn.arm == "REFes"].set_index(kc).sort_index()
    x = cn[cn.arm == "DEPes"].set_index(kc).sort_index()
    res["CNN_DEPes_input_sha_equal_REFes"] = int((x.input_sha256 == e.input_sha256).sum())
    res["CNN_rows_per_arm"] = int(len(base))
    res["CNN_imputed_rows_REFcs"] = int(base.imputed.sum())
    res["CNN_imputed_rows_REFes"] = int(e.imputed.sum())
    # linear: the contrast has no fit, so RETcs is absent for it; linear C (regularisation) equal across arms per fold
    res["linear_arms"] = sorted(li[li.model == "linear"].arm.unique().tolist())
    res["contrast_arms"] = sorted(li[li.model == "contrast"].arm.unique().tolist())
    note("pairing_keys", res)
    for a in ["PFcs", "REFes", "DEPes", "DEPall", "REFfull", "PFfull"]:
        x = cn[cn.arm == a].set_index(kc).sort_index()
        res[f"CNN_{a}_frames_sha_equal_REFcs"] = int((x.frames_sha256 == base.frames_sha256).sum())
    res["CNN_DEPes_frames_sha_equal_REFes"] = int((cn[cn.arm == "DEPes"].set_index(kc).sort_index().frames_sha256 == e.frames_sha256).sum())
    note("pairing_keys_cnn_frames", {k_: v for k_, v in res.items() if "frames" in k_})
    # No outer-test recording has zero disagreement, so a zero-disagreement check is empty. Instead: where the common support
    # equals the full Arm-A support (same eligible recordings, no lost column), REF-cs must reproduce the frozen full-support
    # score exactly: the cs pipeline differs from the committed one only by the support.
    D = pd.read_csv(f"{OUT}/labels_rows.csv.gz")
    D["cs"] = D.elig_cs_orig & D.elig_cs_cinc
    D["same"] = (D.cs == D.eligA) & ((D.n_cs == D.n_full) | ~D.eligA)
    same = D.groupby(["repeat", "patient_id"]).same.all()
    same = same[same].index
    o6 = pd.read_csv(f"{PRED}/p6_r1_predictions.csv")
    oc = pd.read_csv(f"{PRED}/p7c_predictions.csv.gz")
    rows = []
    for m, cs_, fu, kk in [("RF", rf[rf.arm == "REFcs"], o6[(o6.set == "P6A_stft") & (o6.clf == "RF")], k),
                           ("linear", li[(li.model == "linear") & (li.arm == "REFcs")], li[(li.model == "linear") & (li.arm == "REFfull")], k),
                           ("contrast", li[(li.model == "contrast") & (li.arm == "REFcs")], li[(li.model == "contrast") & (li.arm == "REFfull")], k),
                           ("CNN", cn[cn.arm == "REFcs"], oc[oc.arm == "REF"], kc)]:
        mm = cs_.merge(fu, on=kk, suffixes=("", "_f"), validate="one_to_one")
        z = mm.set_index(["repeat", "patient_id"]).index.isin(same)
        dd = (mm.score - mm.score_f).abs()
        rows.append(dict(model=m, rows_same_support=int(z.sum()), equal_there=int((dd[z] == 0).sum()), max_abs_diff_there=float(dd[z].max()),
                         rows_other=int((~z).sum()), equal_other=int((dd[~z] == 0).sum())))
    save(pd.DataFrame(rows), "pairing_same_support")
    # RF feature files: REFcs vs DEPcs rows of test recordings; identical iff the cs labels are identical
    out = []
    for r in range(5):
        for kf in range(5):
            p = f"data/interim/p7d/features/r{r}_f{kf}/rec_features_P7D{{}}_stft.csv"
            if not os.path.exists(p.format("REFcs")):
                continue
            A_ = pd.read_csv(p.format("REFcs")).set_index("rec_id")
            C_ = pd.read_csv(p.format("DEPcs")).set_index("rec_id")
            need(A_.index.equals(C_.index) and list(A_.columns) == list(C_.columns), r, kf, "RF feature rows / columns")
            fc = [c for c in A_.columns if c not in ("patient_id", "subject_id", "location", "murmur")]
            same = (A_[fc].fillna(-9e99) == C_[fc].fillna(-9e99)).all(axis=1)
            dd = D[(D.repeat == r) & (D.fold == kf)].set_index("rec_id")
            dd = dd[dd.index.isin(A_.index)]
            out.append(dict(repeat=r, fold=kf, test_rows=len(dd), zero_dis=int((dd.n_dis == 0).sum()), zero_dis_same=int(same.reindex(dd.index[dd.n_dis == 0]).sum()),
                            some_dis=int((dd.n_dis > 0).sum()), some_dis_same=int(same.reindex(dd.index[dd.n_dis > 0]).sum()),
                            eligible_rows_equal_both=bool((A_[fc].notna().all(axis=1) == C_[fc].notna().all(axis=1)).all())))
    if out:
        save(pd.DataFrame(out).sum(numeric_only=True).to_frame("total").T, "pairing_rf_features")
    # RF REFfull feature files byte-identical to the frozen P6A files
    eq = [sha(f"data/interim/p7d/features/r{r}_f{kf}/rec_features_P7DREFfull_stft.csv") == sha(f"data/interim/p6/features/r{r}_f{kf}/rec_features_P6A_stft.csv")
          for r in range(5) for kf in range(5) if os.path.exists(f"data/interim/p7d/features/r{r}_f{kf}/rec_features_P7DREFfull_stft.csv")]
    note("rf_REFfull_feature_files_identical_to_P6A", f"{sum(eq)}/{len(eq)}")
    pf = [sha(f"data/interim/p7d/features/r{r}_f{kf}/rec_features_P7DPFcs_stft.csv") == sha(f"data/interim/p7d/features/r{r}_f{kf}/rec_features_P7DPFcsC_stft.csv")
          for r in range(5) for kf in range(5) if os.path.exists(f"data/interim/p7d/features/r{r}_f{kf}/rec_features_P7DPFcsC_stft.csv")]
    note("rf_PFcs_feature_files_identical_from_either_label_set", f"{sum(pf)}/{len(pf)}")


# ====================================================================== stage: stats
class Stats:
    def __init__(self, n_boot=NB, seed=SEED):
        self.F, self.W, self.TE = patients()
        self.S, self.H, _ = blocks(self.W, self.TE)
        self.y = self.W.y.values.astype(int)
        self.Wt = np.vstack([np.ones(len(self.W)), draws(self.W.subject_id.values, n_boot, seed)])

    def auc(self, m, a, mask=None, avg=False, Wt=None, strict=True):
        """Arm AUROC per row of the weight matrix: mean over the CNN's five seed-level AUROCs (A1); avg=True: seed-averaged scores."""
        Wt = self.Wt if Wt is None else Wt
        Wm = Wt if mask is None else Wt * mask
        if m == "CNN":
            if avg:
                return wauc(np.mean([self.S[("CNN", a, j)] for j in range(1, 6)], axis=0), self.y, Wm, strict)
            return np.mean([wauc(self.S[("CNN", a, j)], self.y, Wm, strict) for j in range(1, 6)], axis=0)
        return wauc(self.S[(m, a, 0)], self.y, Wm, strict)

    def rate(self, m, a, t, which, mask=None):
        Wm = self.Wt if mask is None else self.Wt * mask
        sel = self.y == (1 if which == "sens" else 0)
        seeds = range(1, 6) if m == "CNN" else [0]
        v = []
        for j in seeds:
            h = self.H[(m, a, j, t)]
            x = (Wm[:, sel] * h[sel]).sum(1) / Wm[:, sel].sum(1)
            v.append(x if which == "sens" else 1 - x)
        return np.mean(v, axis=0)


def row(v):
    need(np.isfinite(v[0]), "point estimate")
    b = v[1:][np.isfinite(v[1:])]
    d = ci_row(v[0], b)
    d["resamples_used"] = len(b)
    return d


def stage_stats():
    st = Stats()
    W = st.W
    P = pd.read_csv(f"{OUT}/labels_patients.csv").set_index("patient_id").reindex(W.patient_id)
    HR = pd.read_csv("results/tables/p7e/design_hr_patients.csv").set_index("patient_id").reindex(W.patient_id)
    sub = dict(all=None, within=(HR.hr_bpm.values <= 125.0).astype(float), above=(HR.hr_bpm.values > 125.0).astype(float),
               es=P.es.values.astype(float), **{t: (P.tertile.values == t).astype(float) for t in ["low", "mid", "high"]})
    need(int(sub["es"].sum()) == 838, "expert set")
    rows = []
    A = {}
    for m in ["RF", "CNN", "linear", "contrast"]:
        for a in ["REFfull", "REFcs", "DEPcs", "RETcs", "PFfull", "PFcs", "DEPall", "REFes", "DEPes"]:
            if (m, a, 0) in st.S or (m, a, 1) in st.S:
                A[(m, a, "all")] = st.auc(m, a)
                A[(m, a, "es")] = st.auc(m, a, sub["es"])
                rows.append(dict(model=m, arm=a, **row(A[(m, a, "all")])))
    au = save(pd.DataFrame(rows), "stats_auroc")
    # sklearn cross-check of every point AUROC (per block)
    from sklearn.metrics import roc_auc_score
    note("max_abs_diff_point_auroc_vs_sklearn", max(abs(wauc(v, st.y, np.ones((1, len(st.y))))[0] - roc_auc_score(st.y, v)) for v in st.S.values()))
    out = []

    def con(group, model, v, **kw):
        d = dict(group=group, model=model, **row(v), **kw)
        out.append(d)
        return d
    lab = {}
    for m in ["RF", "CNN"]:
        d = con("co-primary REF-cs - DEP-cs", m, A[(m, "REFcs", "all")] - A[(m, "DEPcs", "all")])
        fl = row(A[(m, "REFcs", "all")])["lo95"]
        lab[m] = label(d, fl)
        d["label"], d["ref_lo95"] = lab[m], fl
    for m in ["RF", "CNN"]:
        d = con("below phase-free: PF-cs - DEP-cs", m, A[(m, "PFcs", "all")] - A[(m, "DEPcs", "all")])
        d["below_phase_free"] = d["lo975"] > 0
    for m in ["RF", "CNN", "linear"]:
        con("RET-cs loss", m, A[(m, "REFcs", "all")] - A[(m, "RETcs", "all")])
        con("deployed minus retrained loss", m, A[(m, "RETcs", "all")] - A[(m, "DEPcs", "all")])
    for m in ["linear", "contrast"]:
        con("deployed loss", m, A[(m, "REFcs", "all")] - A[(m, "DEPcs", "all")])
    for m in ["RF", "CNN", "linear", "contrast"]:
        con("expert labels: REF-es", m, A[(m, "REFes", "es")])
        con("expert labels: DEP-es", m, A[(m, "DEPes", "es")])
        d = con("expert labels: loss", m, A[(m, "REFes", "es")] - A[(m, "DEPes", "es")])
        d["width95"], d["width90"] = d["hi95"] - d["lo95"], d["hi90"] - d["lo90"]
        d["inside_margin_95"] = d["lo95"] > -MARGIN and d["hi95"] < MARGIN
        d["inside_margin_90"] = d["lo90"] > -MARGIN and d["hi90"] < MARGIN
    for m in ["RF", "CNN", "linear", "contrast"]:
        con("deployment without exclusions: loss", m, A[(m, "REFfull", "all")] - A[(m, "DEPall", "all")])
    for x, y in [("REFcs", "DEPcs"), ("REFcs", "RETcs"), ("PFcs", "DEPcs"), ("REFfull", "DEPall")]:
        con(f"sensitivity (scores averaged over seeds): {x} - {y}", "CNN", st.auc("CNN", x, avg=True) - st.auc("CNN", y, avg=True))
    for m in ["RF", "CNN", "linear", "contrast"]:
        for a, s in [("DEPcs", "all"), ("DEPall", "all"), ("DEPes", "es")]:
            v = A[(m, a, s)]
            con(f"max(AUROC, 1 - AUROC): {a}", m, np.maximum(v, 1 - v))
    for m in ["RF", "CNN"]:
        for t in ["thr_spec80", "thr_wacc"]:
            for w in ["sens", "spec"]:
                x, y_ = st.rate(m, "REFcs", t, w), st.rate(m, "DEPcs", t, w)
                con(f"{w} change DEP-cs - REF-cs at {t}", m, y_ - x, REFcs=x[0], DEPcs=y_[0])
    for s in ["within", "above", "low", "mid", "high"]:
        for m in ["RF", "CNN"]:
            r_, d_ = st.auc(m, "REFcs", sub[s]), st.auc(m, "DEPcs", sub[s])
            con(f"subgroup {s}: REF-cs - DEP-cs", m, r_ - d_, REFcs=r_[0], DEPcs=d_[0], patients=int(sub[s].sum()), present=int((sub[s] * st.y).sum()))
    # CNN per seed
    for j in range(1, 6):
        v = wauc(st.S[("CNN", "REFcs", j)], st.y, st.Wt[:1]) - wauc(st.S[("CNN", "DEPcs", j)], st.y, st.Wt[:1])
        out.append(dict(group="CNN co-primary loss, single seed", model=f"CNN seed {j}", estimate=float(v[0])))
    R = save(pd.DataFrame(out), "stats_contrasts")
    note("labels", lab)
    # agreement by murmur status (recording means; descriptive)
    D = pd.read_csv(f"{OUT}/labels_rows.csv.gz")
    AG = pd.read_csv(f"{T7D}/agreement_rows.csv.gz").drop(columns=["n_disagree", "n_swap24"]).merge(
        D[["rec_id", "repeat", "n_dis", "n_swap24"]], on=["rec_id", "repeat"], validate="one_to_one")     # own counts (equal, stage labels)
    AG["dis"] = AG.n_dis / AG.n_cs
    AG["un"] = (AG.n_un1 + AG.n_un3) / (AG.n_on1 + AG.n_on3)
    AG["sw"] = AG.n_swap24 / AG.n_cs
    AG["half"] = (AG.dis > 0.5).astype(float)
    Q = AG.groupby(["patient_id", "rec_id"])[["dis", "un", "sw", "half"]].mean().reset_index()
    Q = Q.merge(W[["patient_id", "y"]], on="patient_id")
    pos = {p: i for i, p in enumerate(W.patient_id)}
    Wq = st.Wt[:, [pos[p] for p in Q.patient_id]]
    mm = []
    for c, n in [("dis", "column disagreement"), ("un", "unmatched onsets"), ("sw", "systole/diastole swaps"), ("half", "share with disagreement > 0.5")]:
        x = Q[c].values
        ok = np.isfinite(x)
        pres, absn = ok & (Q.y.values == 1), ok & (Q.y.values == 0)
        xp = (Wq[:, pres] * x[pres]).sum(1) / Wq[:, pres].sum(1)
        xa = (Wq[:, absn] * x[absn]).sum(1) / Wq[:, absn].sum(1)
        mm.append(dict(measure=n, present=xp[0], absent=xa[0], **row(xp - xa)))
    save(pd.DataFrame(mm), "stats_murmur")
    # comparison with the committed tables
    cmp = []

    def c_(f, key, col, val):
        cmp.append(dict(file=f, key=key, column=col, committed=float(val[0]), audit=float(val[1]), abs_diff=abs(float(val[0]) - float(val[1]))))
    ra = pd.read_csv(f"{T7D}/res_auroc.csv")
    for _, x in ra.iterrows():
        y_ = au[(au.model == x.model) & (au.arm == x.arm)].iloc[0]
        for col in ["estimate", "lo95", "hi95", "lo975", "hi975"]:
            c_("res_auroc", f"{x.model} {x.arm}", col, (x[col], y_[col]))
    pr = pd.read_csv(f"{T7D}/res_primary.csv")
    for _, x in pr.iterrows():
        y_ = R[(R.group == "co-primary REF-cs - DEP-cs") & (R.model == x.model)].iloc[0]
        for col in ["estimate", "lo95", "hi95", "lo975", "hi975"]:
            c_("res_primary", x.model, col, (x[col], y_[col]))
        cmp.append(dict(file="res_primary", key=x.model, column="label", committed=np.nan, audit=np.nan, abs_diff=0.0 if x.label == y_.label else 1.0))
    bp = pd.read_csv(f"{T7D}/res_below_pf.csv")
    for _, x in bp.iterrows():
        y_ = R[(R.group == "below phase-free: PF-cs - DEP-cs") & (R.model == x.model)].iloc[0]
        for col in ["estimate", "lo95", "hi95", "lo975", "hi975"]:
            c_("res_below_pf", x.model, col, (x[col], y_[col]))
        cmp.append(dict(file="res_below_pf", key=x.model, column="below", committed=np.nan, audit=np.nan, abs_diff=float(bool(x.below_phase_free) != bool(y_.below_phase_free))))
    sc = pd.read_csv(f"{T7D}/res_secondary.csv")
    for _, x in sc.iterrows():
        y_ = R[(R.group == x.group) & (R.model == x.model)]
        need(len(y_) == 1, "secondary row", x.group, x.model)
        for col in ["estimate", "lo95", "hi95", "lo975", "hi975"]:
            c_("res_secondary", f"{x.group} | {x.model}", col, (x[col], y_.iloc[0][col]))
    mx = pd.read_csv(f"{T7D}/res_maxauc.csv")
    for _, x in mx.iterrows():
        y_ = R[(R.group == f"max(AUROC, 1 - AUROC): {x.arm}") & (R.model == x.model)].iloc[0]
        for col in ["estimate", "lo95", "hi95"]:
            c_("res_maxauc", f"{x.model} {x.arm}", col, (x[col], y_[col]))
    ss = pd.read_csv(f"{T7D}/res_sens_spec.csv")
    for _, x in ss.iterrows():
        y_ = R[(R.group == f"{x.measure} change DEP-cs - REF-cs at {x.threshold}") & (R.model == x.model)].iloc[0]
        for a, b in [("REFcs", "REFcs"), ("DEPcs", "DEPcs"), ("change_estimate", "estimate"), ("change_lo95", "lo95"), ("change_hi95", "hi95")]:
            c_("res_sens_spec", f"{x.model} {x.threshold} {x.measure}", a, (x[a], y_[b]))
    for f in ["hr", "tertiles"]:
        t = pd.read_csv(f"{T7D}/res_{f}.csv")
        for _, x in t.iterrows():
            y_ = R[(R.group == f"subgroup {x.group}: REF-cs - DEP-cs") & (R.model == x.model)].iloc[0]
            for a, b in [("REFcs", "REFcs"), ("DEPcs", "DEPcs"), ("estimate", "estimate"), ("lo95", "lo95"), ("hi95", "hi95"), ("patients", "patients"), ("present", "present")]:
                c_(f"res_{f}", f"{x.group} {x.model}", a, (x[a], y_[b]))
    mu = pd.read_csv(f"{T7D}/res_murmur.csv")
    mine = pd.read_csv(f"{OUT}/stats_murmur.csv")
    for (_, x), (_, y_) in zip(mu.iterrows(), mine.iterrows()):
        for a, b in [("present", "present"), ("absent", "absent"), ("difference", "estimate"), ("lo95", "lo95"), ("hi95", "hi95")]:
            c_("res_murmur", x.measure, a, (x[a], y_[b]))
    C = save(pd.DataFrame(cmp), "stats_vs_committed")
    note("stats_values_compared", len(C))
    note("stats_max_abs_diff", float(C.abs_diff.max()))
    J = json.load(open(f"{T7D}/res_summary.json"))
    note("summary_labels_equal", J["labels"] == lab)
    # robustness of the co-primary: 10,000 resamples x 5 seeds, and 200 seeds of the registered size
    rb = []
    for nb, seeds in [(10000, [1, 2, 3, 4, 5]), (2000, list(range(1000, 1200)))]:
        for sd in seeds:
            Wb = np.vstack([np.ones(len(W)), draws(W.subject_id.values, nb, sd)])
            for m in ["RF", "CNN"]:
                v = st.auc(m, "REFcs", Wt=Wb) - st.auc(m, "DEPcs", Wt=Wb)
                d = row(v)
                rb.append(dict(n_boot=nb, seed=sd, model=m, estimate=d["estimate"], lo975=d["lo975"], lo95=d["lo95"], hi95=d["hi95"],
                               share_resamples_le0=float((v[1:] <= 0).mean()), label=label(d, FLOOR)))
    RB = pd.DataFrame(rb)
    RB.to_csv(f"{OUT}/stats_robustness_all.csv", index=False)
    save(RB[RB.n_boot == 10000], "stats_robustness_10000")
    s2 = RB[RB.n_boot == 2000].groupby("model").agg(seeds=("seed", "size"), lo975_above0=("lo975", lambda x: int((x > 0).sum())), lo975_min=("lo975", "min"),
                                                     lo975_median=("lo975", "median"), lo975_max=("lo975", "max"), share_le0_median=("share_resamples_le0", "median")).reset_index()
    save(s2, "stats_robustness_2000x200")


# ====================================================================== stage: hr
def stage_hr():
    st = Stats()
    W = st.W
    HR = pd.read_csv("results/tables/p7e/design_hr_patients.csv").set_index("patient_id").reindex(W.patient_id)
    AG = pd.read_csv(f"{T7D}/agreement_rows.csv.gz")
    P = pd.read_csv(f"{OUT}/labels_patients.csv").set_index("patient_id").reindex(W.patient_id)
    pt = pd.DataFrame(dict(patient_id=W.patient_id, y=W.y, hr=HR.hr_bpm.values, age=HR.age.values, dis=P.dis.values, tertile=P.tertile.values))
    pt["above"] = pt.hr > 125.0
    pt["n_rec"] = AG.groupby("patient_id").rec_id.nunique().reindex(W.patient_id).values
    pt["campaign"] = AG.groupby("patient_id").campaign.first().reindex(W.patient_id).values
    pt["has_phc"] = AG.groupby("patient_id").site.apply(lambda s: (s == "Phc").any()).reindex(W.patient_id).values
    pt.to_csv(f"{OUT}/hr_patients.csv", index=False)
    ab, wi = pt.above.values.astype(float), (~pt.above).values.astype(float)
    # composition of the two groups
    comp = []
    for col in ["age", "campaign", "n_rec", "tertile"]:
        for v, g in pt.groupby(col):
            comp.append(dict(variable=col, value=str(v), within=int((~g.above).sum()), within_present=int(((~g.above) & (g.y == 1)).sum()),
                             above=int(g.above.sum()), above_present=int((g.above & (g.y == 1)).sum())))
    save(pd.DataFrame(comp), "hr_composition")
    site = AG.drop_duplicates("rec_id").assign(above=lambda d: d.patient_id.map(pt.set_index("patient_id").above))
    save(pd.crosstab(site.site, site.above, normalize="columns").reset_index(), "hr_site_share")
    note("hr_mean_n_rec_within_above", [float(pt.n_rec[~pt.above].mean()), float(pt.n_rec[pt.above].mean())])
    # post-hoc: loss above - loss within (registered draws, and 10,000 with seed 1)
    rows = []
    W10 = np.vstack([np.ones(len(W)), draws(W.subject_id.values, 10000, 1)])
    for m in ["RF", "CNN"]:
        for nm, Wt in [("registered draws (2,000, seed 2)", None), ("10,000, seed 1", W10)]:
            la = st.auc(m, "REFcs", ab, Wt=Wt) - st.auc(m, "DEPcs", ab, Wt=Wt)
            lw = st.auc(m, "REFcs", wi, Wt=Wt) - st.auc(m, "DEPcs", wi, Wt=Wt)
            rows.append(dict(model=m, draws=nm, contrast="loss above - loss within", **row(la - lw)))
    save(pd.DataFrame(rows), "hr_group_difference")
    # strata: is the group difference explained by age, campaign or recording count?
    strata = {"all": np.ones(len(W), bool), "Child": pt.age.values == "Child", "Infant": pt.age.values == "Infant",
              "Child+Adolescent": np.isin(pt.age.values, ["Child", "Adolescent"]), "age missing": pt.age.values == "missing",
              "CC2015": pt.campaign.values == "CC2015", "CC2014": pt.campaign.values == "CC2014", "4 recordings": pt.n_rec.values == 4,
              "not 4 recordings": pt.n_rec.values != 4, "high disagreement tertile": pt.tertile.values == "high",
              "low+mid disagreement tertile": pt.tertile.values != "high"}
    rows = []
    for s, k in strata.items():
        kf = k.astype(float)
        for grp, g in [("within", wi), ("above", ab)]:
            msk = kf * g
            n1, n0 = int((msk * st.y).sum()), int((msk * (1 - st.y)).sum())
            for m in ["RF", "CNN"]:
                d = dict(stratum=s, group=grp, model=m, patients=n1 + n0, present=n1, absent=n0)
                if n1 >= 10 and n0 >= 10:
                    d.update(row(st.auc(m, "REFcs", msk, strict=False) - st.auc(m, "DEPcs", msk, strict=False)))
                rows.append(d)
    save(pd.DataFrame(rows), "hr_strata")
    rows = []
    for s, k in [("age: Child", pt.age.values == "Child"), ("age: Infant+Neonate", np.isin(pt.age.values, ["Infant", "Neonate"])),
                 ("age: Adolescent", pt.age.values == "Adolescent"), ("age: missing", pt.age.values == "missing")]:
        msk = k.astype(float)
        n1 = int((msk * st.y).sum())
        for m in ["RF", "CNN"]:
            rows.append(dict(stratum=s, model=m, patients=int(msk.sum()), present=n1, above_share=float(pt.above[k].mean()),
                             **(row(st.auc(m, "REFcs", msk, strict=False) - st.auc(m, "DEPcs", msk, strict=False)) if n1 >= 10 else {})))
    save(pd.DataFrame(rows), "hr_age_losses")
    # influence in the group above 125 bpm: exact per-patient decomposition of the AUROC loss, leave-one-out and greedy removal
    infl = []
    for m in ["RF", "CNN"]:
        seeds = range(1, 6) if m == "CNN" else [0]
        idx = np.flatnonzero(pt.above.values)
        yy = st.y[idx]
        pos_, neg_ = idx[yy == 1], idx[yy == 0]

        def placement(a):
            V1, V0 = np.zeros(len(pos_)), np.zeros(len(neg_))
            for j in seeds:
                s = st.S[(m, a, j)]
                cmp_ = (s[pos_][:, None] > s[neg_][None, :]) + 0.5 * (s[pos_][:, None] == s[neg_][None, :])
                V1 += cmp_.mean(1) / len(seeds)
                V0 += cmp_.mean(0) / len(seeds)
            return V1, V0
        r1, r0 = placement("REFcs")
        d1, d0 = placement("DEPcs")
        dv1, dv0 = r1 - d1, r0 - d0
        loss = dv1.mean()
        need(abs(loss - dv0.mean()) < 1e-12, "decomposition")
        o = np.argsort(-dv1)
        for rank, i in enumerate(o[:8]):
            infl.append(dict(model=m, kind="Present patient, placement drop", rank=rank + 1, patient_id=int(W.patient_id.iloc[pos_[i]]),
                             hr=float(pt.hr.iloc[pos_[i]]), age=pt.age.iloc[pos_[i]], value=float(dv1[i]), share_of_loss=float(dv1[i] / len(dv1) / loss)))
        infl.append(dict(model=m, kind="loss above 125 bpm", value=float(loss)))
        infl.append(dict(model=m, kind="Present patients with a placement drop > 0", value=int((dv1 > 0).sum()), rank=len(dv1)))
        infl.append(dict(model=m, kind="share of the loss from the top 3 Present patients", value=float(np.sort(dv1)[::-1][:3].sum() / dv1.sum())))
        # leave-one-out over all 138 patients and greedy removal of the most influential patients
        keep = pt.above.values.copy()
        for step in range(1, 6):
            cand = np.flatnonzero(keep)
            M = np.tile(keep.astype(float), (len(cand), 1))
            M[np.arange(len(cand)), cand] = 0
            lo_ = st.auc(m, "REFcs", None, Wt=M, strict=False) - st.auc(m, "DEPcs", None, Wt=M, strict=False)
            j = int(np.argmin(lo_))
            keep[cand[j]] = False
            msk = keep.astype(float)
            d = row(st.auc(m, "REFcs", msk, strict=False) - st.auc(m, "DEPcs", msk, strict=False))
            infl.append(dict(model=m, kind=f"greedy removal, step {step}", patient_id=int(W.patient_id.iloc[cand[j]]), hr=float(pt.hr.iloc[cand[j]]),
                             y=int(st.y[cand[j]]), value=d["estimate"], lo95=d["lo95"], hi95=d["hi95"]))
    save(pd.DataFrame(infl), "hr_influence")
    # patients above the CirCor segmenter's own upper heart-rate limit (lowest over the 25 outer fold models)
    lim = 60 / max(json.load(open(f"results/logs/e1b_models/r{r}_f{k}.json"))["outer"]["period_range"][0] for r in range(5) for k in range(5))
    over = pt.hr.values > lim
    rows = [dict(item="patients above the CirCor segmenter limit", limit_bpm=lim, patients=int(over.sum()), present=int(st.y[over].sum()),
                 patient_ids=" ".join(str(x) for x in W.patient_id[over]))]
    msk = (pt.above.values & ~over).astype(float)
    for m in ["RF", "CNN"]:
        rows.append(dict(item=f"{m}: loss above 125 bpm without them", limit_bpm=lim, patients=int(msk.sum()), present=int((msk * st.y).sum()),
                         **row(st.auc(m, "REFcs", msk, strict=False) - st.auc(m, "DEPcs", msk, strict=False))))
    save(pd.DataFrame(rows), "hr_circor_limit")


# ====================================================================== stage: doc
DOC_CHECKS = None


def stage_doc():
    doc = open("docs/P7D1_RESULTS.md").read()
    R = pd.read_csv(f"{OUT}/stats_contrasts.csv")
    A = pd.read_csv(f"{OUT}/stats_auroc.csv")
    M = pd.read_csv(f"{OUT}/stats_murmur.csv")
    S = json.load(open(f"{OUT}/summary.json"))
    G = pd.read_csv(f"{OUT}/labels_hr_groups.csv")
    TT = pd.read_csv(f"{OUT}/labels_tertiles.csv").set_index("tertile")
    mem = pd.read_csv(f"{T7D}/cnn_task_memory.csv")
    fits = pd.read_csv(f"{T7D}/cnn_fits.csv")
    fc = pd.read_csv(f"{T7D}/forecast.csv").set_index("model")

    def r(g, m, col="estimate"):
        x = R[(R.group == g) & (R.model == m)]
        need(len(x) == 1, g, m)
        return float(x.iloc[0][col])

    def a(m, arm, col="estimate"):
        return float(A[(A.model == m) & (A.arm == arm)].iloc[0][col])
    chk = []

    def c(section, what, shown, value, nd):
        txt = f"{value:.{nd}f}".replace("-", "−")
        if txt in ("−0." + "0" * nd,):
            txt = "0." + "0" * nd
        chk.append(dict(section=section, item=what, shown=shown, recomputed=txt, value=value, match=shown == txt, in_doc=shown in doc))
    cp = "co-primary REF-cs - DEP-cs"
    c("main", "RF loss", "0.045", r(cp, "RF"), 3)
    c("main", "CNN loss", "0.027", r(cp, "CNN"), 3)
    for m, vals in [("RF", ["0.799", "0.755", "0.840", "0.754", "0.0446", "0.0084", "0.0788", "0.0143", "0.0752"]),
                    ("CNN", ["0.907", "0.872", "0.938", "0.880", "0.0269", "0.0015", "0.0515", "0.0042", "0.0487"])]:
        xs = [(a(m, "REFcs"), 3), (a(m, "REFcs", "lo95"), 3), (a(m, "REFcs", "hi95"), 3), (a(m, "DEPcs"), 3), (r(cp, m), 4), (r(cp, m, "lo975"), 4),
              (r(cp, m, "hi975"), 4), (r(cp, m, "lo95"), 4), (r(cp, m, "hi95"), 4)]
        for nm, sh, (v, nd) in zip(["REF-cs", "REF lo95", "REF hi95", "DEP-cs", "loss", "lo975", "hi975", "lo95", "hi95"], vals, xs):
            c("2", f"{m} {nm}", sh, v, nd)
    c("2", "RF predicted low", "0.004", fc.predicted_low["RF"], 3)
    c("2", "RF predicted high", "0.088", fc.predicted_high["RF"], 3)
    c("2", "CNN predicted low", "0.014", fc.predicted_low["CNN"], 3)
    c("2", "CNN predicted high", "0.015", fc.predicted_high["CNN"], 3)
    sl = R[R.group == "CNN co-primary loss, single seed"].estimate
    c("2", "CNN seed loss min", "0.023", sl.min(), 3)
    c("2", "CNN seed loss max", "0.028", sl.max(), 3)
    c("2", "RF full-support AUROC", "0.7995", a("RF", "REFfull"), 4)
    c("2", "CNN full-support AUROC", "0.9067", a("CNN", "REFfull"), 4)
    bp = "below phase-free: PF-cs - DEP-cs"
    for m, vals in [("RF", ["0.731", "0.754", "−0.023", "−0.083", "0.032"]), ("CNN", ["0.775", "0.880", "−0.106", "−0.151", "−0.056"])]:
        for nm, sh, v in zip(["PF-cs", "DEP-cs", "diff", "lo975", "hi975"], vals, [a(m, "PFcs"), a(m, "DEPcs"), r(bp, m), r(bp, m, "lo975"), r(bp, m, "hi975")]):
            c("3", f"{m} {nm}", sh, v, 3)
    for m, vals in [("RF", ["0.771", "0.028", "−0.004", "0.057"]), ("CNN", ["0.915", "−0.008", "−0.030", "0.012"]), ("linear", ["0.887", "0.014", "−0.008", "0.035"])]:
        g = "RET-cs loss"
        for nm, sh, v in zip(["RET-cs", "loss", "lo95", "hi95"], vals, [a(m, "RETcs"), r(g, m), r(g, m, "lo95"), r(g, m, "hi95")]):
            c("4.1", f"{m} {nm}", sh, v, 3)
    for m, vals in [("RF", ["0.017", "−0.003", "0.038"]), ("CNN", ["0.035", "0.016", "0.057"]), ("linear", ["0.007", "−0.008", "0.023"])]:
        g = "deployed minus retrained loss"
        for nm, sh, col in zip(["diff", "lo95", "hi95"], vals, ["estimate", "lo95", "hi95"]):
            c("4.2", f"{m} {nm}", sh, r(g, m, col), 3)
    for m, vals in [("linear", ["0.901", "0.880", "0.021", "−0.001", "0.041"]), ("contrast", ["0.860", "0.794", "0.066", "0.029", "0.103"])]:
        g = "deployed loss"
        for nm, sh, v in zip(["REF-cs", "DEP-cs", "loss", "lo95", "hi95"], vals, [a(m, "REFcs"), a(m, "DEPcs"), r(g, m), r(g, m, "lo95"), r(g, m, "hi95")]):
            c("4.3", f"{m} {nm}", sh, v, 3)
    for m in ["linear", "contrast"]:
        c("4.3", f"{m} predicted low", {"linear": "0.012", "contrast": "0.013"}[m], fc.predicted_low[m], 3)
        c("4.3", f"{m} predicted high", {"linear": "0.015", "contrast": "0.014"}[m], fc.predicted_high[m], 3)
    mx = R[R.group.str.startswith("max(AUROC")]
    chk.append(dict(section="4.4", item="every deployed max-AUROC lower bound above 0.5", shown="above 0.5", recomputed=f"min lo95 {mx.lo95.min():.3f}",
                    value=mx.lo95.min(), match=bool(mx.lo95.min() > 0.5), in_doc=True))
    ss = {("RF", "thr_spec80"): ["0.635", "0.537", "−0.097", "−0.151", "−0.044", "0.807", "0.820", "0.013", "−0.008", "0.034"],
          ("RF", "thr_wacc"): ["0.618", "0.529", "−0.089", "−0.136", "−0.043", "0.802", "0.819", "0.017", "−0.003", "0.037"],
          ("CNN", "thr_spec80"): ["0.852", "0.783", "−0.068", "−0.105", "−0.035", "0.819", "0.814", "−0.005", "−0.023", "0.012"],
          ("CNN", "thr_wacc"): ["0.801", "0.702", "−0.099", "−0.141", "−0.061", "0.890", "0.889", "−0.001", "−0.016", "0.013"]}
    for (m, t), vals in ss.items():
        xs = []
        for w in ["sens", "spec"]:
            g = f"{w} change DEP-cs - REF-cs at {t}"
            xs += [r(g, m, "REFcs"), r(g, m, "DEPcs"), r(g, m), r(g, m, "lo95"), r(g, m, "hi95")]
        for nm, sh, v in zip(["sens REF", "sens DEP", "sens change", "lo95", "hi95", "spec REF", "spec DEP", "spec change", "lo95", "hi95"], vals, xs):
            c("4.5", f"{m} {t} {nm}", sh, v, 3)
    for t, vals in [("low", ["0.051", "0.027", "0.002", "0.057", "0.002", "−0.002", "0.007"]), ("mid", ["0.202", "0.005", "−0.030", "0.036", "0.014", "−0.013", "0.045"]),
                    ("high", ["0.471", "0.141", "0.037", "0.246", "0.102", "0.029", "0.173"])]:
        g = f"subgroup {t}: REF-cs - DEP-cs"
        xs = [TT.dis_mean[t], r(g, "RF"), r(g, "RF", "lo95"), r(g, "RF", "hi95"), r(g, "CNN"), r(g, "CNN", "lo95"), r(g, "CNN", "hi95")]
        for nm, sh, v in zip(["mean dis", "RF", "RF lo", "RF hi", "CNN", "CNN lo", "CNN hi"], vals, xs):
            c("4.7", f"{t} {nm}", sh, v, 3)
        chk.append(dict(section="4.7", item=f"{t} Present / Absent", shown={"low": "58 / 234", "mid": "71 / 220", "high": "50 / 241"}[t],
                        recomputed=f"{int(TT.present[t])} / {int(TT.patients[t] - TT.present[t])}", value=np.nan,
                        match={"low": "58 / 234", "mid": "71 / 220", "high": "50 / 241"}[t] == f"{int(TT.present[t])} / {int(TT.patients[t] - TT.present[t])}", in_doc=True))
    for (_, x), vals in zip(M.iterrows(), [["0.213", "0.225", "−0.012", "−0.037", "0.014"], ["0.138", "0.185", "−0.046", "−0.077", "−0.016"],
                                            ["0.040", "0.046", "−0.007", "−0.017", "0.003"], ["0.175", "0.247", "−0.073", "−0.115", "−0.027"]]):
        for nm, sh, v in zip(["Present", "Absent", "diff", "lo95", "hi95"], vals, [x.present, x.absent, x.estimate, x.lo95, x.hi95]):
            c("4.7 murmur", f"{x.measure} {nm}", sh, v, 3)
    g1 = G[G.rule == "A1: hr <= 125"].set_index("group")
    c("4.8", "within dis row mean", "0.180", g1.dis_row_mean["within"], 3)
    c("4.8", "above dis row mean", "0.492", g1.dis_row_mean["above"], 3)
    c("4.8", "within dis patient mean", "0.190", g1.dis_patient_mean["within"], 3)
    c("4.8", "above dis patient mean", "0.512", g1.dis_patient_mean["above"], 3)
    for s, m, vals in [("within", "RF", ["0.804", "0.780", "0.025", "−0.002", "0.050"]), ("within", "CNN", ["0.904", "0.895", "0.009", "−0.009", "0.028"]),
                       ("above", "RF", ["0.756", "0.581", "0.175", "0.007", "0.348"]), ("above", "CNN", ["0.926", "0.771", "0.155", "0.027", "0.274"])]:
        g = f"subgroup {s}: REF-cs - DEP-cs"
        for nm, sh, v in zip(["REF", "DEP", "loss", "lo95", "hi95"], vals, [r(g, m, "REFcs"), r(g, m, "DEPcs"), r(g, m), r(g, m, "lo95"), r(g, m, "hi95")]):
            c("4.8", f"{s} {m} {nm}", sh, v, 3)
    g = "deployment without exclusions: loss"
    for m, vals in [("RF", ["0.799", "0.755", "0.045", "0.014", "0.076"]), ("CNN", ["0.907", "0.880", "0.027", "0.004", "0.049"]),
                    ("linear", ["0.902", "0.880", "0.022", None, "0.042"]), ("contrast", ["0.861", "0.790", "0.071", "0.034", "0.108"])]:
        for nm, sh, v in zip(["REF", "DEP-all", "loss", "lo95", "hi95"], vals, [a(m, "REFfull"), a(m, "DEPall"), r(g, m), r(g, m, "lo95"), r(g, m, "hi95")]):
            if sh is not None:
                c("4.9", f"{m} {nm}", sh, v, 3)
    c("4.9", "linear lo95", "0.00004", r(g, "linear", "lo95"), 5)
    for x, y_, vals in [("REFcs", "DEPcs", ["0.026", "0.003", "0.048"]), ("REFcs", "RETcs", ["−0.009", "−0.031", "0.011"]), ("PFcs", "DEPcs", ["−0.106", "−0.148", "−0.062"]),
                        ("REFfull", "DEPall", ["0.026", "0.003", "0.048"])]:
        gg = f"sensitivity (scores averaged over seeds): {x} - {y_}"
        for nm, sh, col in zip(["est", "lo95", "hi95"], vals, ["estimate", "lo95", "hi95"]):
            c("4.10", f"{x}-{y_} {nm}", sh, r(gg, "CNN", col), 3)
    for x, y_, vals in [("REFcs", "DEPcs", ["0.027", "0.004", "0.049"]), ("REFcs", "RETcs", ["−0.008", "−0.030", "0.012"]), ("PFcs", "DEPcs", ["−0.106", "−0.147", "−0.061"]),
                        ("REFfull", "DEPall", ["0.027", "0.004", "0.049"])]:
        gg = {"REFcs-DEPcs": cp, "REFcs-RETcs": "RET-cs loss", "PFcs-DEPcs": bp, "REFfull-DEPall": "deployment without exclusions: loss"}[f"{x}-{y_}"]
        for nm, sh, col in zip(["est", "lo95", "hi95"], vals, ["estimate", "lo95", "hi95"]):
            c("4.10", f"primary method {x}-{y_} {nm}", sh, r(gg, "CNN", col), 3)
    for m, vals in [("RF", ["0.828", "0.836", "−0.008", "−0.035", "0.018"]), ("CNN", ["0.895", "0.913", "−0.018", "−0.049", "0.012"]),
                    ("linear", ["0.901", "0.902", "−0.001", "−0.026", "0.024"]), ("contrast", ["0.855", "0.853", "0.002", "−0.032", "0.037"])]:
        xs = [r("expert labels: REF-es", m), r("expert labels: DEP-es", m), r("expert labels: loss", m), r("expert labels: loss", m, "lo95"), r("expert labels: loss", m, "hi95")]
        for nm, sh, v in zip(["REF-es", "DEP-es", "loss", "lo95", "hi95"], vals, xs):
            c("5", f"{m} {nm}", sh, v, 3)
    # counts and gate details
    hrs = G[G.rule == "A1: hr <= 125"].set_index("group")
    for grp, vals in [("within", (736, 155, 581)), ("above", (138, 24, 114))]:
        x = (int(hrs.patients[grp]), int(hrs.present[grp]), int(hrs.absent[grp]))
        chk.append(dict(section="4.8 / A1", item=f"{grp} patients / Present / Absent", shown=str(vals), recomputed=str(x), value=np.nan, match=x == vals, in_doc=True))
    es = S["expert_set_patients_present_absent"]
    chk.append(dict(section="5", item="expert set 838 (171 / 667)", shown="[838, 171, 667]", recomputed=str(es), value=np.nan, match=es == [838, 171, 667], in_doc=True))
    chk.append(dict(section="1", item="CNN tasks", shown="754", recomputed=str(len(mem)), value=len(mem), match=len(mem) == 754, in_doc="754 tasks" in doc))
    chk.append(dict(section="1", item="CNN exit codes all 0", shown="0", recomputed=str(sorted(mem.exit.unique())), value=np.nan, match=bool((mem.exit == 0).all()), in_doc=True))
    c("1", "highest footprint GB (1e9 bytes)", "4.5", mem.peak_footprint.max() / 1e9, 1)
    chk.append(dict(section="1", item="no swap", shown="no swap", recomputed=f"max swap at end {mem.swap_used_at_end.max()}", value=mem.swap_used_at_end.max(),
                    match=bool(mem.swap_used_at_end.max() == 0), in_doc=True))
    chk.append(dict(section="8", item="CNN checkpoints", shown="375", recomputed=str(len(fits)), value=len(fits), match=len(fits) == 375, in_doc="375 CNN checkpoints" in doc))
    sr = S["seg_files_read"]
    chk.append(dict(section="1", item="G-CINC files", shown="3,946", recomputed=str(sr["n"]), value=sr["n"], match=sr["n"] == 3946 and sr["outside_cinc_folder"] == 0, in_doc=True))
    X = save(pd.DataFrame(chk), "doc_checks")
    note("doc_numbers_checked", len(X))
    note("doc_numbers_mismatch", X[~X.match].item.tolist())
    note("doc_numbers_not_found_in_doc", X[~X.in_doc].item.tolist())


STAGES = dict(repo=stage_repo, labels=stage_labels, provenance=stage_provenance, pairing=stage_pairing, stats=stage_stats, hr=stage_hr, doc=stage_doc)


def main():
    global OUT, SUMMARY
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("stages", nargs="*", default=list(STAGES))
    a = ap.parse_args()
    OUT = os.path.abspath(os.path.expanduser(a.out))
    if OUT == ROOT or OUT.startswith(ROOT + os.sep):
        raise AuditError("the output folder must be outside the repository")
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(f"{OUT}/summary.json"):
        SUMMARY = json.load(open(f"{OUT}/summary.json"))
    for s in a.stages or list(STAGES):
        if s not in STAGES:
            raise AuditError(f"unknown stage {s}")
        print(f"\n######## stage {s}", flush=True)
        STAGES[s]()


if __name__ == "__main__":
    main()
