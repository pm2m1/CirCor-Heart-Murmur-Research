"""Phase 7C run: fits and scoring of every registered arm on the real CirCor folds (MPS, resumable).

Governing protocol: docs/PROTOCOL_PHASE7C.md + amendment P7C-A1 (tag protocol-phase7c-prereg-a1); the governing lock
(configs/protocol_phase7c_lock_a1.sha256) and the folds hash are verified first; the build gates must have passed
(results/tables/p7c/build_gates.csv) and both synthetic controls must have passed (results/tables/p7c/controls.csv; G-CTRL).

Jobs = trained arm x training seed j x repeat r x outer fold k (6 x 5 x 5 x 5 = 750); each job = 3 inner fits v (train on
inner_fold != v, early stopping on inner_fold == v; seed key (j, r, k, v)). Outer-test score = mean of the 3 fits'
P(Present); OOF scores of the eligible training patients -> thr_spec80 / thr_wacc. Trained arms and their labels:
  REF 'A', R1_SW_full 'SWfull', R1_SW_sd 'SWsd', R1_F050 'F050k<k_j>', R1_G005 'G005k<k_j>' (phase-pooled), PF (phase-free).
REF jobs also score, with the same fits, normalisation and thresholds: R2 SW_full / SW_sd / F050 (k_j) / G005 (k_j), the
deletion probe (uniform masks; 5 non-identity permutations of the S1/systole/diastole masks) and gate G-PERM (head input
blocks permuted to match the SW_sd masks must reproduce REF's scores within 1e-6).
Patients without an eligible recording: not trained on; as test patients scored with the Present fraction of the
outer-training patients that have an eligible recording.
Binding: every score table from model.score_bound and bind.check_bound (patient ID + input SHA-256); a second fingerprint
of the encoder input alone (frames_sha256) is written for gate G-INPUT.
Resumability: each fit writes its checkpoint (data/interim/p7c/checkpoints, gitignored) and then a meta JSON with the
settings hash (= SHA-256 of the governing lock file) and the checksums. A fit with a meta JSON is never refitted: its
checkpoint is loaded only if its recomputed checksums and the settings hash equal the meta JSON (otherwise the run
stops); every such reuse is logged in results/logs/p7c_run_resumes.log. Job results are recomputed from the verified
checkpoints unless a job result exists whose recorded checksums match.
Amendment P7C-A2 (compute only): the workers read the log-mel frames from ONE read-only memory-mapped cache
(data/interim/p7c/logmel_mmap, built and verified byte-identical by scripts/p7c_build_cache.py; manifest SHA-256 checked
at start) instead of each loading a private copy, and the default worker count is 8. Fits are unchanged: the settings
hash stored with every fit stays the SHA-256 of the A1 lock (configs/protocol_phase7c_lock_a1.sha256), under which all
fit settings were fixed; the governing (A2) lock is verified first as G-LOCK.
Modes: (default) all jobs, then G-REPRO; --gate-a2: gate G-A2 (8 completed fits refitted at once by 8 workers into
data/interim/p7c/gate_a2_scratch; weight checksums and scores must equal the saved ones exactly; match/mismatch only).
Outputs: results/predictions/p7c_predictions.csv.gz (gzip -n -9), results/tables/p7c/{fits.csv, run_gates.csv,
repro.csv}, results/tables/p7c/checkpoint_hashes.sha256; stdout -> results/logs/p7c_run.log.
usage: caffeinate -i -s .venv-deep/bin/python scripts/p7c_run.py          (NPROC defaults to 8, P7C-A2)
       .venv-deep/bin/python scripts/p7c_run.py --gate-a2
"""
import hashlib
import json
import os
import shutil
import sys
import time
from itertools import permutations
from multiprocessing import get_context

CONFIG = "configs/protocol_phase7c.json"
_cfg0 = json.load(open(CONFIG))
LOCK = _cfg0["governing"]["lock_file"]
for _line in open(LOCK):
    _h, _p = _line.split()
    if hashlib.sha256(open(_p, "rb").read()).hexdigest() != _h:
        raise SystemExit(f"protocol lock mismatch: {_p} differs from {LOCK}")
CFG = json.load(open(CONFIG))
FIT_LOCK = "configs/protocol_phase7c_lock_a1.sha256"          # P7C-A2: fit settings fixed under A1, unchanged
SETTINGS = hashlib.sha256(open(FIT_LOCK, "rb").read()).hexdigest()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

D = CFG["data"]


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


check(hashlib.sha256(open(D["folds"], "rb").read()).hexdigest() == D["folds_sha256"], "G-FOLDS: folds file hash differs")

from ec418.data.circor import load_patients, recording_table  # noqa: E402
from ec418.deep import bind as B  # noqa: E402
from ec418.deep import frames as FR  # noqa: E402
from ec418.evaluation.metrics import threshold_for_specificity, threshold_max_weighted_accuracy  # noqa: E402

ROOT = "data/interim/p7c"
CACHE = f"{ROOT}/logmel_mmap"
NPROC_DEFAULT = 8                                                # P7C-A2 (was 4)
SEEDS, KSEEDS = CFG["seeds"]["training"], CFG["seeds"]["paired_assignment_seeds"]
KJ = dict(zip(SEEDS, KSEEDS))
TRAINED = {"REF": ("pp", "A"), "R1_SW_full": ("pp", "SWfull"), "R1_SW_sd": ("pp", "SWsd"), "R1_F050": ("pp", "F050k{k}"),
           "R1_G005": ("pp", "G005k{k}"), "PF": ("pf", "A")}
check(list(TRAINED) == CFG["arms"]["trained_arms"], "trained arms differ from the JSON")
DEPLOYED = {"R2_SW_full": "SWfull", "R2_SW_sd": "SWsd", "R2_F050": "F050k{k}", "R2_G005": "G005k{k}"}
PERMS = [p for p in permutations(range(3)) if p != (0, 1, 2)]
PNAME = {p: "perm_" + "".join("SYD"[i] for i in p) for p in PERMS}       # S1, sYstole, Diastole order of the pools
PERM_TOL = 1e-6
FT = pd.read_csv(D["folds"])
RT = recording_table(load_patients(D["raw"]))
RTB = RT[RT.patient_id.isin(FT.patient_id)]
RECS_OF = {p: list(g.rec_id) for p, g in RTB.groupby("patient_id", sort=False)}
_LM, _FOLD = {}, {}


def log_resume(msg):
    with open("results/logs/p7c_run_resumes.log", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}\n")


# ------------------------------------------------------------------ worker state
def _init(device):
    import torch
    torch.use_deterministic_algorithms(True)
    _FOLD["device"] = device
    lm = np.load(f"{CACHE}/lm.npy", mmap_mode="r")              # P7C-A2: one shared read-only memory map
    valid = np.load(f"{CACHE}/valid.npy", mmap_mode="r")
    idx = pd.read_csv(f"{CACHE}/index.csv")
    check(list(idx.rec_id) == list(RTB.rec_id) and not lm.flags.writeable, "log-mel cache index or read-only map")
    for rec_id, off, n in zip(idx.rec_id, idx.offset, idx.n_cols):
        _LM[rec_id] = (lm[off:off + n], np.array(valid[off:off + n]))


def fold_data(r, k):
    key = (r, k)
    if _FOLD.get("key") != key:
        z = np.load(f"{ROOT}/folds/r{r}_f{k}.npz")
        off = np.r_[0, np.cumsum(z["n_cols"])]
        labs = {n[4:]: z[n] for n in z.files if n.startswith("lab_")}
        recs = {}
        for i, rid in enumerate(z["rec_id"]):
            sl = slice(off[i], off[i + 1])
            lm, valid = _LM[rid]
            check(lm.shape[0] == off[i + 1] - off[i], rid, "frame count differs from the fold file")
            recs[str(rid)] = dict(eligible=bool(z["eligible"][i]), active=FR.encoder_active(z["sel"][sl], valid), valid=valid, lm=lm,
                                  lab={a: v[sl] for a, v in labs.items()})
        _FOLD.update(key=key, recs=recs)
    return _FOLD["recs"]


def variant_masks(rd, variant):
    """Pooling masks of one recording for a variant name: pp:<arm>, pf:A, pp:uniform, pp:perm_XYZ."""
    kind, name = variant.split(":")
    if kind == "pf":
        return FR.pf_mask(rd["lab"]["A"], rd["valid"])
    if name == "uniform":
        u = FR.phase_masks(rd["lab"]["A"], rd["valid"]).any(axis=0)
        return np.stack([u, u, u])
    if name.startswith("perm_"):
        order = ["SYD".index(c) for c in name[5:]]
        return FR.phase_masks(rd["lab"]["A"], rd["valid"])[order]
    return FR.phase_masks(rd["lab"][name], rd["valid"])


def make_patients(recs, rows, variants):
    from ec418.deep.model import Patient, Rec
    out = []
    for pid, y in zip(rows.patient_id, rows.y):
        rr = []
        for rid in RECS_OF[pid]:
            rd = recs[rid]
            if rd["eligible"]:
                rr.append(Rec(rid, rd["lm"], rd["active"], {v: variant_masks(rd, v) for v in variants}))
        out.append(Patient(int(pid), int(y), rr))
    return out


def frames_fp(p):
    h = hashlib.sha256(str(p.patient_id).encode())
    for r in p.recs:
        h.update(r.rec_id.encode())
        h.update(np.ascontiguousarray(r.active, dtype=np.uint8).tobytes())
        h.update(np.ascontiguousarray(r.lm[r.active], dtype=np.float32).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ fits (checkpointed, resumable)
def fit_sha(fit):
    from ec418.deep.model import state_sha256
    h = hashlib.sha256(state_sha256(fit.state).encode())
    h.update(np.ascontiguousarray(fit.mu, np.float32).tobytes())
    h.update(np.ascontiguousarray(fit.sd, np.float32).tobytes())
    return state_sha256(fit.state), h.hexdigest()


def get_fit(kind, tr, va, variant, key, ckdir, resume=True):
    import torch
    from ec418.deep import model as M
    j, r, k, v = key
    path = f"{ckdir}/j{j}_r{r}_k{k}_v{v}.pt"
    meta_p = path[:-3] + ".json"
    if resume and os.path.exists(meta_p):
        meta = json.load(open(meta_p))
        ck = torch.load(path, weights_only=False)
        fit = M.Fit(kind, ck["state"], ck["mu"], ck["sd"], ck["best_epoch"], ck["epochs_run"], ck["history"])
        s1, s2 = fit_sha(fit)
        if not (meta["settings"] == SETTINGS and meta["state_sha256"] == s1 and meta["fit_sha256"] == s2 and meta["variant"] == variant
                and meta["n_train"] == len(tr) and meta["n_val"] == len(va)):
            raise RuntimeError(f"resume check failed for {path}: checksum, settings or data differ; not refitting")
        log_resume(f"fit reused (checksums verified) {path} state_sha256={s1}")
        return fit, meta, True
    os.makedirs(ckdir, exist_ok=True)
    t0 = time.time()
    fit = M.train(kind, tr, va, variant, key, torch.device(_FOLD["device"]))
    s1, s2 = fit_sha(fit)
    torch.save(dict(state=fit.state, mu=fit.mu, sd=fit.sd, best_epoch=fit.best_epoch, epochs_run=fit.epochs_run, history=fit.history), path)
    meta = dict(settings=SETTINGS, state_sha256=s1, fit_sha256=s2, variant=variant, kind=kind, seed=j, repeat=r, fold=k, inner=v,
                n_train=len(tr), n_val=len(va), best_epoch=fit.best_epoch, epochs_run=fit.epochs_run,
                seconds=round(time.time() - t0, 2), device=_FOLD["device"])
    tmp = meta_p + ".tmp"
    json.dump(meta, open(tmp, "w"), indent=1)
    os.replace(tmp, meta_p)
    return fit, meta, False


def bound_scores(fit, pats, variant):
    from ec418.deep import model as M
    import torch
    sb = M.score_bound(fit, pats, variant, torch.device(_FOLD["device"]))
    return B.check_bound(sb, pats, variant)               # G-BIND


# ------------------------------------------------------------------ one job
def job(args, ckroot=f"{ROOT}/checkpoints", jobroot=f"{ROOT}/jobs", resume=True):
    arm, j, r, k = args
    kind, var0 = TRAINED[arm]
    var0 = var0.format(k=KJ[j])
    train_variant = f"{kind}:{var0}"
    os.makedirs(jobroot, exist_ok=True)
    out_p = f"{jobroot}/{arm}_j{j}_r{r}_k{k}.csv.gz"
    meta_p = out_p.replace(".csv.gz", ".json")
    ckdir = f"{ckroot}/{arm}"
    if resume and os.path.exists(meta_p) and os.path.exists(out_p):
        jm = json.load(open(meta_p))
        fm = [json.load(open(f"{ckdir}/j{j}_r{r}_k{k}_v{v}.json")) for v in range(3)]
        if jm["settings"] == SETTINGS and jm["fit_sha256"] == [m["fit_sha256"] for m in fm]:
            for v in range(3):                                  # verify the checkpoints themselves
                get_fit(kind, [None] * fm[v]["n_train"], [None] * fm[v]["n_val"], train_variant, (j, r, k, v), ckdir)
            log_resume(f"job result reused (fit checksums verified) {out_p}")
            return jm
        raise RuntimeError(f"resume check failed for job {out_p}")
    recs = fold_data(r, k)
    g = FT[(FT.repeat == r) & (FT.outer_fold == k)].sort_values("patient_id")
    tr_rows, te_rows = g[g.role == "train"], g[g.role == "test"]
    test_vars = [train_variant] + ([f"pp:{v.format(k=KJ[j])}" for v in DEPLOYED.values()] + ["pp:uniform"] +
                                   [f"pp:{PNAME[p]}" for p in PERMS] if arm == "REF" else [])
    test = make_patients(recs, te_rows, test_vars)
    train_all = make_patients(recs, tr_rows, [train_variant])
    inner_of = dict(zip(tr_rows.patient_id, tr_rows.inner_fold))
    elig_tr = [p for p in train_all if p.recs]
    prev = float(np.mean([p.y for p in elig_tr]))
    test_e = [p for p in test if p.recs]
    test_x = [p for p in test if not p.recs]
    oof, sc, fits, perm_diff = [], {v: [] for v in test_vars}, [], 0.0
    for v in range(3):
        tr = [p for p in elig_tr if inner_of[p.patient_id] != v]
        va = [p for p in elig_tr if inner_of[p.patient_id] == v]
        fit, meta, _ = get_fit(kind, tr, va, train_variant, (j, r, k, v), ckdir, resume)
        fits.append(meta)
        oof.append(bound_scores(fit, va, train_variant))
        for tv in test_vars:
            sc[tv].append(bound_scores(fit, test_e, tv))
        if arm == "REF":                                        # G-PERM: permuted head on SW_sd masks == REF on A
            from ec418.deep import model as M
            idx = np.arange(6 * M.EMB).reshape(2, 3, M.EMB)[:, [0, 2, 1]].ravel()
            st = {a: b.clone() for a, b in fit.state.items()}
            st["head.0.weight"] = fit.state["head.0.weight"][:, idx].clone()
            pf_ = M.Fit("pp", st, fit.mu, fit.sd, fit.best_epoch, fit.epochs_run, fit.history)
            d = bound_scores(pf_, test_e, "pp:SWsd") - sc[train_variant][-1]
            perm_diff = max(perm_diff, float(np.abs(d).max()))
    oof = pd.concat(oof)
    check(oof.index.is_unique and len(oof) == len(elig_tr), arm, j, r, k, "OOF scores do not cover the eligible training patients once")
    y_oof = np.array([dict((p.patient_id, p.y) for p in elig_tr)[i] for i in oof.index])
    t_spec = threshold_for_specificity(y_oof, oof.values, 0.80)
    t_wacc = threshold_max_weighted_accuracy(y_oof, oof.values)
    subj = dict(zip(g.patient_id, g.subject_id))
    rows = []
    for tv, lst in sc.items():
        ids = lst[0].index
        check(all(set(s.index) == set(ids) for s in lst), arm, tv, "inner fits scored different patients")
        m = pd.concat([s.loc[ids] for s in lst], axis=1).mean(axis=1)
        name = arm if tv == train_variant else ({f"pp:{v.format(k=KJ[j])}": a for a, v in DEPLOYED.items()} | {"pp:uniform": "probe_uniform"} |
                                                 {f"pp:{PNAME[p]}": f"probe_{PNAME[p]}" for p in PERMS})[tv]
        for p in test_e:
            rows.append(dict(arm=name, seed=j, repeat=r, fold=k, patient_id=p.patient_id, subject_id=subj[p.patient_id], y=p.y,
                             input_sha256=B.patient_fingerprint(p, tv), frames_sha256=frames_fp(p), score=float(m.loc[p.patient_id]),
                             imputed=False, thr_spec80=t_spec, thr_wacc=t_wacc))
        for p in test_x:
            rows.append(dict(arm=name, seed=j, repeat=r, fold=k, patient_id=p.patient_id, subject_id=subj[p.patient_id], y=p.y,
                             input_sha256=B.patient_fingerprint(p, tv), frames_sha256=frames_fp(p), score=prev,
                             imputed=True, thr_spec80=t_spec, thr_wacc=t_wacc))
    df = pd.DataFrame(rows)
    check(len(df) == len(te_rows) * len(test_vars), arm, j, r, k, "job output size")
    B.write_csv_gz(df, out_p, float_format="%.10g")
    jm = dict(settings=SETTINGS, arm=arm, seed=j, repeat=r, fold=k, fit_sha256=[m["fit_sha256"] for m in fits],
              state_sha256=[m["state_sha256"] for m in fits], best_epoch=[m["best_epoch"] for m in fits],
              epochs_run=[m["epochs_run"] for m in fits], fit_seconds=[m["seconds"] for m in fits],
              n_test=len(te_rows), n_test_imputed=len(test_x), n_train_eligible=len(elig_tr), perm_max_abs_diff=perm_diff,
              thr_spec80=t_spec, thr_wacc=t_wacc)
    json.dump(jm, open(meta_p + ".tmp", "w"), indent=1)
    os.replace(meta_p + ".tmp", meta_p)
    return jm


def _job(args):
    return job(args)


def check_cache_manifest():
    man = json.load(open(f"{CACHE}/manifest.json"))
    for f, h in man.items():
        d = hashlib.sha256()
        with open(f"{CACHE}/{f}", "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                d.update(b)
        check(d.hexdigest() == h, f, "log-mel cache file differs from its manifest")


# ------------------------------------------------------------------ gate G-A2 (P7C-A2)
GATE_A2_FITS = [("REF", 1, 0, 0, 0), ("REF", 5, 0, 0, 2), ("R1_SW_full", 2, 0, 0, 1), ("R1_SW_full", 4, 0, 0, 2),
                ("R1_SW_sd", 3, 0, 0, 0), ("R1_F050", 2, 0, 0, 1), ("R1_F050", 5, 0, 0, 0), ("R1_G005", 1, 0, 0, 1)]


def fit_inputs(arm, j, r, k, v):
    """The same training / validation / eligible test patients job() builds for fit v."""
    kind, var0 = TRAINED[arm]
    tv = f"{kind}:{var0.format(k=KJ[j])}"
    recs = fold_data(r, k)
    g = FT[(FT.repeat == r) & (FT.outer_fold == k)].sort_values("patient_id")
    tr_rows, te_rows = g[g.role == "train"], g[g.role == "test"]
    elig_tr = [p for p in make_patients(recs, tr_rows, [tv]) if p.recs]
    inner_of = dict(zip(tr_rows.patient_id, tr_rows.inner_fold))
    tr = [p for p in elig_tr if inner_of[p.patient_id] != v]
    va = [p for p in elig_tr if inner_of[p.patient_id] == v]
    test_e = [p for p in make_patients(recs, te_rows, [tv]) if p.recs]
    return kind, tv, tr, va, test_e


def gate_a2_one(spec):
    import torch
    from ec418.deep import model as M
    arm, j, r, k, v = spec
    kind, tv, tr, va, test_e = fit_inputs(arm, j, r, k, v)
    saved_meta = json.load(open(f"{ROOT}/checkpoints/{arm}/j{j}_r{r}_k{k}_v{v}.json"))
    ck = torch.load(f"{ROOT}/checkpoints/{arm}/j{j}_r{r}_k{k}_v{v}.pt", weights_only=False)
    saved = M.Fit(kind, ck["state"], ck["mu"], ck["sd"], ck["best_epoch"], ck["epochs_run"], ck["history"])
    new, meta, reused = get_fit(kind, tr, va, tv, (j, r, k, v), f"{ROOT}/gate_a2_scratch/{arm}", resume=False)
    check(not reused, spec, "gate refit must not reuse a checkpoint")
    eq = lambda a, b: bool(a.index.equals(b.index) and np.array_equal(a.values, b.values))   # noqa: E731
    out = dict(arm=arm, seed=j, repeat=r, fold=k, inner=v,
               state_sha256_match=meta["state_sha256"] == saved_meta["state_sha256"],
               fit_sha256_match=meta["fit_sha256"] == saved_meta["fit_sha256"],
               epochs_match=(meta["best_epoch"], meta["epochs_run"]) == (saved_meta["best_epoch"], saved_meta["epochs_run"]),
               test_scores_match=eq(bound_scores(new, test_e, tv), bound_scores(saved, test_e, tv)),
               val_scores_match=eq(bound_scores(new, va, tv), bound_scores(saved, va, tv)))
    out["match"] = all(out[c] for c in ["state_sha256_match", "fit_sha256_match", "epochs_match", "test_scores_match", "val_scores_match"])
    return out


def gate_a2():
    check_cache_manifest()
    shutil.rmtree(f"{ROOT}/gate_a2_scratch", ignore_errors=True)
    t0 = time.time()
    with get_context("spawn").Pool(len(GATE_A2_FITS), initializer=_init, initargs=("mps",)) as pool:   # 8 at once
        res = pool.map(gate_a2_one, GATE_A2_FITS, chunksize=1)
    R = pd.DataFrame(res)
    R.to_csv("results/tables/p7c/gate_a2.csv", index=False)
    print(R.to_string(index=False))
    print(f"G-A2: {int(R.match.sum())}/{len(R)} refits match exactly ({len(GATE_A2_FITS)} workers at once, {time.time() - t0:.0f} s)")
    if not R.match.all():
        print("STOP: G-A2 failed")
        sys.exit(1)


# ------------------------------------------------------------------ reproducibility rerun (G-REPRO)
def repro(device):
    root = f"{ROOT}/repro_{device}"
    shutil.rmtree(root, ignore_errors=True)
    _init(device)
    jm = job(("REF", 1, 0, 0), ckroot=f"{root}/checkpoints", jobroot=f"{root}/jobs", resume=False)
    a = pd.read_csv(f"{ROOT}/jobs/REF_j1_r0_k0.csv.gz")
    b = pd.read_csv(f"{root}/jobs/REF_j1_r0_k0.csv.gz")
    ref = json.load(open(f"{ROOT}/jobs/REF_j1_r0_k0.json"))
    check(a[["arm", "patient_id", "input_sha256"]].equals(b[["arm", "patient_id", "input_sha256"]]), "repro: keys differ")
    return dict(device=device, max_abs_score_diff=float(np.abs(a.score - b.score).max()),
                thr_spec80_diff=abs(jm["thr_spec80"] - ref["thr_spec80"]), thr_wacc_diff=abs(jm["thr_wacc"] - ref["thr_wacc"]),
                state_checksums_equal=jm["state_sha256"] == ref["state_sha256"], fit_checksums_equal=jm["fit_sha256"] == ref["fit_sha256"],
                files_identical=hashlib.sha256(open(f"{ROOT}/jobs/REF_j1_r0_k0.csv.gz", "rb").read()).digest()
                == hashlib.sha256(open(f"{root}/jobs/REF_j1_r0_k0.csv.gz", "rb").read()).digest())


def main():
    bg = pd.read_csv("results/tables/p7c/build_gates.csv")
    check(bool(bg.passed.all()), "build gates did not all pass")
    ctrl = pd.read_csv("results/tables/p7c/controls.csv")
    check(bool(ctrl.passed.dropna().astype(bool).all()) and len(ctrl.passed.dropna()) == 6, "G-CTRL: controls did not all pass")
    if not os.path.exists("results/logs/p7c_run_resumes.log"):
        open("results/logs/p7c_run_resumes.log", "w").close()
    check_cache_manifest()
    jobs = [(a, j, r, k) for r in range(5) for k in range(5) for a in TRAINED for j in SEEDS]
    t0 = time.time()
    res = []
    with get_context("spawn").Pool(int(os.environ.get("NPROC", NPROC_DEFAULT)), initializer=_init, initargs=("mps",)) as pool:
        for i, jm in enumerate(pool.imap(_job, jobs, chunksize=1)):
            res.append(jm)
            print(f"[{i + 1}/{len(jobs)}] {jm['arm']} j{jm['seed']} r{jm['repeat']} k{jm['fold']} epochs {jm['epochs_run']} "
                  f"best {jm['best_epoch']} elapsed {time.time() - t0:.0f} s", flush=True)
    print(f"all jobs done in {time.time() - t0:.0f} s", flush=True)
    perm = max(jm["perm_max_abs_diff"] for jm in res if jm["arm"] == "REF")
    # G-REPRO on MPS in a fresh process (bit-exact), then the descriptive CPU comparison
    with get_context("spawn").Pool(1) as pool:
        rep_mps = pool.apply(repro, ("mps",))
    with get_context("spawn").Pool(1) as pool:
        rep_cpu = pool.apply(repro, ("cpu",))
    pd.DataFrame([rep_mps, rep_cpu]).to_csv("results/tables/p7c/repro.csv", index=False)
    g_repro = (rep_mps["max_abs_score_diff"] == 0 and rep_mps["thr_spec80_diff"] == 0 and rep_mps["thr_wacc_diff"] == 0
               and rep_mps["state_checksums_equal"] and rep_mps["fit_checksums_equal"])
    # collect predictions, fits, checkpoint hashes
    preds = pd.concat([pd.read_csv(f"{ROOT}/jobs/{a}_j{j}_r{r}_k{k}.csv.gz") for a, j, r, k in jobs], ignore_index=True)
    preds = preds.sort_values(["arm", "seed", "repeat", "patient_id"]).reset_index(drop=True)
    g_input = bool(preds.groupby(["repeat", "patient_id"]).frames_sha256.nunique().max() == 1)
    os.makedirs("results/predictions", exist_ok=True)
    B.write_csv_gz(preds, "results/predictions/p7c_predictions.csv.gz", float_format="%.10g")
    fits = pd.DataFrame([json.load(open(f"{ROOT}/checkpoints/{a}/j{j}_r{r}_k{k}_v{v}.json")) for a, j, r, k in jobs for v in range(3)])
    fits.insert(0, "arm", [a for a, j, r, k in jobs for v in range(3)])
    fits.drop(columns=["settings"]).to_csv("results/tables/p7c/fits.csv", index=False)
    with open("results/tables/p7c/checkpoint_hashes.sha256", "w") as f:
        for a, j, r, k in jobs:
            for v in range(3):
                m = json.load(open(f"{ROOT}/checkpoints/{a}/j{j}_r{r}_k{k}_v{v}.json"))
                f.write(f"{m['state_sha256']}  {ROOT}/checkpoints/{a}/j{j}_r{r}_k{k}_v{v}.pt\n")
    n_res = sum(1 for _ in open("results/logs/p7c_run_resumes.log"))
    gates = pd.DataFrame([
        dict(gate="G-CTRL", passed=True, detail="both synthetic controls passed (controls.csv)"),
        dict(gate="G-BIND", passed=True, detail="every score table passed bind.check_bound (ID + input SHA-256)"),
        dict(gate="G-INPUT", passed=g_input, detail="frames_sha256 identical across arms and seeds for every (repeat, patient)"),
        dict(gate="G-PERM", passed=perm <= PERM_TOL, detail=f"max |score diff| {perm:.3g} (tolerance 1e-6), 125 REF jobs x 3 fits"),
        dict(gate="G-REPRO", passed=bool(g_repro), detail=f"MPS rerun of REF j1 r0 k0: max |score diff| {rep_mps['max_abs_score_diff']:.3g}, "
                                                          f"checksums equal {rep_mps['state_checksums_equal']}"),
        dict(gate="resumes", passed=True, detail=f"{n_res} resume lines in results/logs/p7c_run_resumes.log")])
    gates.to_csv("results/tables/p7c/run_gates.csv", index=False)
    print(gates.to_string(index=False))
    print(pd.DataFrame([rep_mps, rep_cpu]).to_string(index=False))
    if not gates.passed.all():
        print("STOP: a run gate failed")
        sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--gate-a2"]:
        gate_a2()
    elif sys.argv[1:] == []:
        main()
    else:
        raise SystemExit(f"unknown arguments {sys.argv[1:]}")
