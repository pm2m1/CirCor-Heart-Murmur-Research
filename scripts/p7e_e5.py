"""Phase 7E E5 (docs/PROTOCOL_PHASE7E.md section 5): the saved Phase-7C REF checkpoints score the outer-test patients
under deployed shifts, inference only.

One task per (CNN seed j, repeat r, outer fold k) = 125 tasks, each in a fresh process launched by the P7C-A3
orchestrator of scripts/p7c_run.py (imported, not modified; memory guard: pause if swap grows by > 4 GB or available
memory < 6 GB, exit code 3 after 10 min), 8 slots, MPS. Per task: the three REF fits (j, r, k, v = 0..2) are loaded with
p7c_run.get_fit (settings, state and fit SHA-256 verified against their metadata; never refitted; no resume log line)
and each state SHA-256 is also checked against results/tables/p7c/checkpoint_hashes.sha256. Test-patient scores are
the mean over the three fits (patients without an eligible recording: training prevalence), as p7c_run.job.
Labels: lab0 and T_r from the Phase-7E build; masked labels by p7e_common.variant_label with the 7C cache selection.
Variants (shift seed k_j = 101 j): pp:A and pp:G005k{k_j} (7C variant names, rebuilt labels substituted; gate G-E5
against the frozen REF and R2_G005 scores and input SHA-256, |diff| <= 1e-6), and pp:E5G{02,10,20,30,40,50}k{k_j},
pp:E5ms28k{k_j}, pp:E5ms56k{k_j}.
Outputs: data/interim/p7e/e5_jobs/j{j}_r{r}_k{k}.csv.gz; results/predictions/p7e_e5_predictions.csv.gz;
results/tables/p7e/{e5_task_memory.csv, gate_e5.csv}; stdout -> results/logs/p7e_e5.log.
usage: .venv-deep/bin/python scripts/p7e_e5.py            (orchestrator)
       .venv-deep/bin/python scripts/p7e_e5.py --score J R K   (child)
"""
import importlib
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("P7C_RESUME_LOG", "/dev/null")      # a reused fit must never write to the frozen 7C resume log

import numpy as np
import pandas as pd

import p7e_common as C
from p7e_common import check

P7C = importlib.import_module("p7c_run")
JOBROOT = "data/interim/p7e/e5_jobs"
CKDIR = "data/interim/p7c/checkpoints/REF"
SLOTS = 8
TOL = 1e-6
NEW = ["G02", "G10", "G20", "G30", "G40", "G50", "ms28", "ms56"]
FT = pd.read_csv(C.CFG["data"]["folds"])
CK_HASH = {ln.split()[1]: ln.split()[0] for ln in open("results/tables/p7c/checkpoint_hashes.sha256") if ln.strip()}


def child(j, r, k):
    P7C.QUIET_FIT_REUSE = True
    P7C._init("mps")
    kj = C.KJ[j]
    recs = P7C.fold_data(r, k)
    zc = np.load(f"data/interim/p7c/folds/r{r}_f{k}.npz")
    off = np.r_[0, np.cumsum(zc["n_cols"])]
    labs = C.load_lab0(r, k)
    g = FT[(FT.repeat == r) & (FT.outer_fold == k)].sort_values("patient_id")
    tr_rows, te_rows = g[g.role == "train"], g[g.role == "test"]
    names = {"pp:A": "A", f"pp:G005k{kj}": f"G05k{kj}"} | {f"pp:E5{n}k{kj}": f"{n}k{kj}" for n in NEW}
    test_rec = {rid for p in te_rows.patient_id for rid in P7C.RECS_OF[p]}
    for i, rid in enumerate(zc["rec_id"]):
        rid = str(rid)
        if rid not in test_rec:
            continue
        lab0, T = labs[rid]
        sel = np.asarray(zc["sel"][off[i]:off[i + 1]])
        for tv, name in names.items():
            recs[rid]["lab"][tv.split(":")[1]] = C.variant_label(name, lab0, sel, rid, T)
    tvs = list(names)
    test = P7C.make_patients(recs, te_rows, tvs)
    test_e = [p for p in test if p.recs]
    test_x = [p for p in test if not p.recs]
    elig_tr = None
    sc = {tv: [] for tv in tvs}
    for v in range(3):
        kind, tv0, tr, va, _ = P7C.fit_inputs("REF", j, r, k, v)
        if elig_tr is None:
            elig_tr = tr + va
        path = f"{CKDIR}/j{j}_r{r}_k{k}_v{v}.pt"
        fit, meta, reused = P7C.get_fit(kind, tr, va, tv0, (j, r, k, v), CKDIR, resume=True)
        check(reused and meta["state_sha256"] == CK_HASH[path], path, "checkpoint not reused or state SHA-256 differs from checkpoint_hashes")
        for tv in tvs:
            sc[tv].append(P7C.bound_scores(fit, test_e, tv))
    prev = float(np.mean([p.y for p in elig_tr]))
    subj = dict(zip(g.patient_id, g.subject_id))
    rows = []
    for tv, lst in sc.items():
        ids = lst[0].index
        check(all(set(s.index) == set(ids) for s in lst), tv, "inner fits scored different patients")
        m = pd.concat([s.loc[ids] for s in lst], axis=1).mean(axis=1)
        for p in test_e:
            rows.append(dict(variant=tv, seed=j, repeat=r, fold=k, patient_id=p.patient_id, subject_id=subj[p.patient_id], y=p.y,
                             input_sha256=P7C.B.patient_fingerprint(p, tv), score=float(m.loc[p.patient_id]), imputed=False))
        for p in test_x:
            rows.append(dict(variant=tv, seed=j, repeat=r, fold=k, patient_id=p.patient_id, subject_id=subj[p.patient_id], y=p.y,
                             input_sha256=P7C.B.patient_fingerprint(p, tv), score=prev, imputed=True))
    df = pd.DataFrame(rows)
    check(len(df) == len(te_rows) * len(tvs), j, r, k, "E5 task output size")
    os.makedirs(JOBROOT, exist_ok=True)
    P7C.B.write_csv_gz(df, f"{JOBROOT}/j{j}_r{r}_k{k}.csv.gz", float_format="%.10g")
    P7C.release_memory()


def orchestrate():
    C.verify_frozen(["data/interim/p7c/", "results/predictions/p7c", "results/tables/p7c/"])
    tasks = [("score", j, r, k) for r in range(5) for k in range(5) for j in C.CNN_SEEDS]
    O = P7C.Orchestrator(SLOTS, True, "data/interim/p7e/e5_task_logs")
    queue = [t for t in tasks if not os.path.exists(f"{JOBROOT}/j{t[1]}_r{t[2]}_k{t[3]}.csv.gz")]
    O.say(f"E5: {len(tasks)} tasks ({len(tasks) - len(queue)} already complete), {SLOTS} slots, fresh process per task, P7C-A3 memory guard")
    done_n, failed, stop, t0 = len(tasks) - len(queue), [], False, time.time()
    while queue or O.running:
        d, f = O.reap()
        failed += f
        done_n += len(d)
        for t in d:
            O.say(f"[{done_n}/{len(tasks)}] j{t[1]} r{t[2]} k{t[3]} done, elapsed {time.time() - t0:.0f} s")
        if failed and not stop:
            stop = True
            O.say(f"STOP: {len(failed)} task(s) failed; launching nothing more")
        while not stop and queue and len(O.running) < SLOTS:
            if not O.wait_for_memory():
                stop = True
                failed.append(("memory-guard",))
                break
            t = queue.pop(0)
            O.launch(t, [sys.executable, os.path.abspath(__file__), "--score", str(t[1]), str(t[2]), str(t[3])])
        if stop and not O.running:
            break
        time.sleep(P7C.POLL)
    mem_p = f"{C.OUT}/e5_task_memory.csv"
    pd.DataFrame(O.records).to_csv(mem_p, mode="a", header=not os.path.exists(mem_p), index=False)
    if failed:
        raise SystemExit(3 if ("memory-guard",) in failed else 1)
    P = pd.concat([pd.read_csv(f"{JOBROOT}/j{j}_r{r}_k{k}.csv.gz") for _, j, r, k in tasks], ignore_index=True)
    ref = pd.read_csv("results/predictions/p7c_predictions.csv.gz")
    gates = []
    for tv, arm in [("pp:A", "REF"), ("pp:G005k", "R2_G005")]:
        a = P[P.variant.str.startswith(tv)] if tv.endswith("k") else P[P.variant == tv]
        b = ref[ref.arm == arm]
        mm = a.merge(b, on=["seed", "repeat", "patient_id"], suffixes=("", "_7c"), validate="one_to_one")
        n_ok = int(((mm.score - mm.score_7c).abs() <= TOL).sum())
        hash_ok = bool((mm.input_sha256 == mm.input_sha256_7c).all())
        ok = len(mm) == len(b) == len(a) and n_ok == len(mm) and hash_ok and bool((mm.imputed == mm.imputed_7c).all())
        gates.append(dict(gate=f"G-E5 {tv} vs 7C {arm}", passed=ok, rows=len(mm), within_tol=n_ok,
                          max_abs_diff=float((mm.score - mm.score_7c).abs().max()), input_sha256_identical=hash_ok))
    G = pd.DataFrame(gates)
    G.to_csv(f"{C.OUT}/gate_e5.csv", index=False)
    print(G.to_string(index=False), flush=True)
    check(bool(G.passed.all()), "G-E5 failed")
    P7C.B.write_csv_gz(P.sort_values(["variant", "seed", "repeat", "patient_id"]), "results/predictions/p7e_e5_predictions.csv.gz",
                       float_format="%.10g")
    print("G-E5 passed; saved", P.shape, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--score":
        child(*map(int, sys.argv[2:5]))
    else:
        orchestrate()
