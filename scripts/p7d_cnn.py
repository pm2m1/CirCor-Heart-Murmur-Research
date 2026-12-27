"""Phase 7D-1 run, CNN part. Every fit and every scoring task runs in a fresh process under the P7C-A3 orchestrator and memory
guard of scripts/p7c_run.py (imported, not modified), 8 slots, MPS.
  infer  250 tasks. REF checkpoints (hashes verified, never refitted): full support (G-ZERO, <= 1e-6 and identical input SHA-256),
         REFcs, DEPcs, REFes, DEPes, DEPall. PF checkpoints: full support (G-ZERO), PFcs from either segmenter's labels (G-PF).
         G-LABELS: encoder-input hashes (frames_sha256) identical within the cs arms and within the es arms, full support == 7C.
  ret    RETcs: 375 fits + 125 scoring tasks with p7c_run.get_fit / job (same folds, seed keys (j, r, k, v), settings), labels csC and
         cs eligibility for training and test rows; then G-REPRO (j1 r0 k0, three fits, separate folder).
Checkpoints are new files under data/interim/p7d/checkpoints; their settings hash is the SHA-256 of the 7D-1 A1 lock.
Outputs: results/predictions/p7d_cnn_predictions.csv.gz, results/tables/p7d/{run_gates_cnn.csv, cnn_task_memory.csv, cnn_fits.csv}.
usage: .venv-deep/bin/python scripts/p7d_cnn.py infer|ret       children: --infer KIND J R K | --fit/--score RETcs ...
"""
import importlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["P7C_RESUME_LOG"] = "/dev/null"                 # never write to the frozen 7C resume log
import numpy as np
import pandas as pd

import p7d_run_common as R
from p7d_run_common import check, sha

P7C = importlib.import_module("p7c_run")
FR = P7C.FR
GF = "run_gates_cnn.csv"
JOBS, CK7 = f"{R.INTERIM}/cnn_infer", "data/interim/p7c/checkpoints"
CKROOT, JOBROOT, REPRO = f"{R.INTERIM}/checkpoints", f"{R.INTERIM}/cnn_jobs", f"{R.INTERIM}/cnn_repro"
SLOTS, TOL = 8, 1e-6
SETTINGS7C = P7C.SETTINGS
CK_HASH = {ln.split()[1]: ln.split()[0] for ln in open("results/tables/p7c/checkpoint_hashes.sha256") if ln.strip()}
_fold7c = P7C.fold_data


def patients(recs, F, rows, variant, kind, label, elig):
    """p7c_run.make_patients for one arm: recordings eligible under ``elig``, masks from ``label``; same audio input."""
    from ec418.deep.model import Patient, Rec
    out = []
    for pid, y in zip(rows.patient_id, rows.y):
        rr = []
        for rid in P7C.RECS_OF[pid]:
            d, rd = F[rid], recs[rid]
            if d["el"][elig]:
                m = FR.phase_masks(d["lab"][label], rd["valid"]) if kind == "pp" else FR.pf_mask(d["lab"][label], rd["valid"])
                rr.append(Rec(rid, rd["lm"], rd["active"], {variant: m}))
        out.append(Patient(int(pid), int(y), rr))
    return out


def infer(kindarm, j, r, k):
    P7C.QUIET_FIT_REUSE = True
    P7C._init("mps")
    recs, F = P7C.fold_data(r, k), R.fold_labels(r, k)
    g = R.FT[(R.FT.repeat == r) & (R.FT.outer_fold == k)].sort_values("patient_id")
    te, subj = g[g.role == "test"], dict(zip(g.patient_id, g.subject_id))
    kind = "pp" if kindarm == "REF" else "pf"
    arms = R.ARMS if kindarm == "REF" else R.PF_ARMS
    # variant names enter the input SHA-256: full support keeps the 7C name; PFcs and PFcsC share one name (G-PF)
    vn = {a: f"{kind}:A" if a.endswith("full") else (f"{kind}:cs" if kind == "pf" else f"pp:{a}") for a in arms}
    pts = {a: patients(recs, F, te, vn[a], kind, *arms[a]) for a in arms}
    sc, elig = {a: [] for a in arms}, None
    for v in range(3):
        fk, tv, tr, va, _ = P7C.fit_inputs(kindarm, j, r, k, v)
        check(fk == kind, "kind")
        elig = tr + va if elig is None else elig
        path = f"{CK7}/{kindarm}/j{j}_r{r}_k{k}_v{v}.pt"
        fit, meta, reused = P7C.get_fit(fk, tr, va, tv, (j, r, k, v), f"{CK7}/{kindarm}", resume=True)
        check(reused and meta["state_sha256"] == CK_HASH[path], path, "checkpoint not reused or hash differs")
        for a in arms:
            sc[a].append(P7C.bound_scores(fit, [p for p in pts[a] if p.recs], vn[a]))
    prev = float(np.mean([p.y for p in elig]))
    rows = []
    for a in arms:
        ids = sc[a][0].index
        check(all(set(s.index) == set(ids) for s in sc[a]), a, "fits scored different patients")
        m = pd.concat([s.loc[ids] for s in sc[a]], axis=1).mean(axis=1)
        for p in pts[a]:
            rows.append(dict(arm=a, seed=j, repeat=r, fold=k, patient_id=p.patient_id, subject_id=subj[p.patient_id], y=p.y, n_rec=len(p.recs),
                             input_sha256=P7C.B.patient_fingerprint(p, vn[a]), frames_sha256=P7C.frames_fp(p), score=float(m.loc[p.patient_id]) if p.recs else prev, imputed=not p.recs))
    os.makedirs(JOBS, exist_ok=True)
    P7C.B.write_csv_gz(pd.DataFrame(rows), f"{JOBS}/{kindarm}_j{j}_r{r}_k{k}.csv.gz", float_format="%.10g")
    P7C.release_memory()


# ------------------------------------------------------------------ RETcs: patch the imported 7C code, then use it unchanged
def patch():
    P7C.TRAINED["RETcs"] = ("pp", "CSC")
    P7C.SETTINGS = sha(R.LOCK)

    def fold_data(r, k):
        recs = _fold7c(r, k)
        if P7C._FOLD.get("p7d") != (r, k):
            for rid, d in R.fold_labels(r, k).items():
                recs[rid]["eligible"] = d["el"]["cs"]
                recs[rid]["lab"] = {"CSC": d["lab"]["csC"]}
            P7C._FOLD["p7d"] = (r, k)
        return recs
    P7C.fold_data = fold_data


def child_args(task, ckroot, jobroot, device, compare_to=None):
    kind, *key = task
    return [sys.executable, os.path.abspath(__file__), "--" + kind, *map(str, key), "--ckroot", ckroot, "--jobroot", jobroot, "--device", device]


def save_mem(records):
    p = f"{R.OUT}/cnn_task_memory.csv"
    pd.DataFrame(records).to_csv(p, mode="a", header=not os.path.exists(p), index=False)


def run_infer():
    R.gate("G-FROZEN (CNN)", True, f"{R.verify_inputs()} frozen files equal the manifests", GF)
    P7C.check_cache_manifest()
    tasks = [("infer", a, j, r, k) for a in ["REF", "PF"] for r in range(5) for k in range(5) for j in P7C.SEEDS]
    f = lambda t: f"{JOBS}/{t[1]}_j{t[2]}_r{t[3]}_k{t[4]}.csv.gz"                       # noqa: E731
    O = P7C.Orchestrator(SLOTS, True, f"{R.INTERIM}/task_logs")
    q, failed, t0, n = [t for t in tasks if not os.path.exists(f(t))], [], time.time(), 0
    while q or O.running:
        d, bad = O.reap()
        failed, n = failed + bad, n + len(d)
        if d:
            O.say(f"{n} inference tasks done, {time.time() - t0:.0f} s")
        while q and not failed and len(O.running) < SLOTS:
            if not O.wait_for_memory():
                failed.append(("memory-guard",))
                break
            t = q.pop(0)
            O.launch(t, [sys.executable, os.path.abspath(__file__), "--infer", *map(str, t[1:])])
        if failed and not O.running:
            break
        time.sleep(P7C.POLL)
    save_mem(O.records)
    if failed:
        raise SystemExit(f"STOP: {failed}")
    P = pd.concat([pd.read_csv(f(t)) for t in tasks], ignore_index=True)
    ref = pd.read_csv("results/predictions/p7c_predictions.csv.gz")
    K = ["seed", "repeat", "patient_id"]
    for a, b in [("REFfull", "REF"), ("PFfull", "PF")]:
        m = P[P.arm == a].merge(ref[ref.arm == b], on=K, suffixes=("", "_7c"), validate="one_to_one")
        mx = float((m.score - m.score_7c).abs().max())
        R.gate(f"G-ZERO (CNN {b})", len(m) == 21850 and mx <= TOL and (m.input_sha256 == m.input_sha256_7c).all(), f"{len(m)} scores, max |diff| {mx:.3g} (tolerance 1e-6), input SHA-256 identical", GF)
        R.gate(f"G-LABELS (CNN {b}, full support)", (m.frames_sha256 == m.frames_sha256_7c).all(), "encoder-input hashes equal the committed ones", GF)
    s = {a: P[P.arm == a].set_index(K).sort_index() for a in P.arm.unique()}
    for name, x in [("cs", ["REFcs", "DEPcs", "PFcs"]), ("es", ["REFes", "DEPes"])]:
        ok = all((s[x[0]][["frames_sha256", "n_rec"]].values == s[b][["frames_sha256", "n_rec"]].values).all() and s[b].index.equals(s[x[0]].index) for b in x[1:])
        R.gate(f"G-LABELS, G-KEYS (CNN {name} arms)", ok, f"same patients, recordings and encoder input in {', '.join(x)}", GF)
    R.gate("G-PF (CNN)", (s["PFcs"].input_sha256 == s["PFcsC"].input_sha256).all() and (s["PFcs"].score == s["PFcsC"].score).all(),
           "PF inputs and scores on cs identical from either segmenter's labels", GF)
    print("inference saved", len(P), flush=True)


def run_ret():
    g = pd.read_csv(f"{R.OUT}/{GF}")
    check(g.passed.all() and g.gate.str.contains("G-ZERO").sum() == 2, "inference gates must have passed")
    patch()
    P7C.child_args = child_args
    jobs = [("RETcs", j, r, k) for r in range(5) for k in range(5) for j in P7C.SEEDS]
    ok, rec, failed = P7C.run_tasks(jobs, SLOTS, CKROOT, JOBROOT, "mps", tasklog_dir=f"{R.INTERIM}/task_logs")
    save_mem(rec)
    if not ok:
        raise SystemExit(f"STOP: {failed}")
    ok, rec, failed = P7C.run_tasks([("RETcs", 1, 0, 0)], 3, f"{REPRO}/checkpoints", f"{REPRO}/jobs", "mps", log_progress=False, tasklog_dir=f"{REPRO}/task_logs")
    save_mem(rec)
    check(ok, "G-REPRO tasks failed", failed)
    a, b = (json.load(open(f"{x}/RETcs_j1_r0_k0.json")) for x in (JOBROOT, f"{REPRO}/jobs"))
    x, y = (pd.read_csv(f"{x}/RETcs_j1_r0_k0.csv.gz") for x in (JOBROOT, f"{REPRO}/jobs"))
    R.gate("G-REPRO (CNN)", a["fit_sha256"] == b["fit_sha256"] and x.equals(y), "RET-cs seed 1, repeat 0, fold 0: three fit checksums, scores and thresholds identical in fresh processes", GF)
    D = pd.concat([pd.read_csv(f"{JOBROOT}/RETcs_j{j}_r{r}_k{k}.csv.gz") for _, j, r, k in jobs], ignore_index=True)
    ref = pd.read_csv("results/predictions/p7c_predictions.csv.gz")
    K = ["seed", "repeat", "patient_id"]
    P = pd.concat([pd.read_csv(f"{JOBS}/{a}_j{j}_r{r}_k{k}.csv.gz") for a in ["REF", "PF"] for r in range(5) for k in range(5) for j in P7C.SEEDS], ignore_index=True)
    m = D.merge(P[P.arm == "DEPcs"], on=K, suffixes=("", "_d"), validate="one_to_one")
    R.gate("G-LABELS, G-KEYS (CNN RET-cs)", len(m) == 21850 and (m.frames_sha256 == m.frames_sha256_d).all(), "same patients, recordings and encoder input as DEP-cs", GF)
    t = pd.concat([ref[ref.arm == a][K + ["thr_spec80", "thr_wacc"]].assign(src=a) for a in ["REF", "PF"]])
    P["src"] = np.where(P.arm.str.startswith("PF"), "PF", "REF")
    P = P.merge(t, on=K + ["src"], validate="many_to_one").drop(columns="src")
    A = pd.concat([P[P.arm != "PFcsC"], D], ignore_index=True)
    c = ["arm", "seed", "repeat", "fold", "patient_id", "subject_id", "y", "score", "imputed", "thr_spec80", "thr_wacc", "input_sha256", "frames_sha256"]
    check(A.groupby("arm").size().eq(21850).all() and not A[c].isna().any().any(), "output size")
    P7C.B.write_csv_gz(A[c].sort_values(["arm", "seed", "repeat", "patient_id"]), "results/predictions/p7d_cnn_predictions.csv.gz", float_format="%.10g")
    pd.DataFrame([json.load(open(f"{CKROOT}/RETcs/j{j}_r{r}_k{k}_v{v}.json")) for _, j, r, k in jobs for v in range(3)]).to_csv(f"{R.OUT}/cnn_fits.csv", index=False)
    print("saved", A.groupby("arm").size().to_dict(), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--infer":
        infer(a[1], *map(int, a[2:5]))
    elif a[0] in ("--fit", "--score"):
        patch()
        P7C.child(a)
    elif a == ["infer"]:
        run_infer()
    elif a == ["ret"]:
        run_ret()
    else:
        raise SystemExit("usage: p7d_cnn.py infer|ret")
