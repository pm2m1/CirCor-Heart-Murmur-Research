"""Phase 7C synthetic controls (docs/PROTOCOL_PHASE7C.md section 5, amendment P7C-A1). SYNTHETIC DATA ONLY.

Governing lock (configs/protocol_phase7c_lock_a1.sha256) verified before any parameter is read. For each control
(positive: 200 twin pairs, seed 7; negative: 400 random-label patients, seed 8; 2 recordings x 12 s):
  folds = synthetic.control_folds (G-TWIN checked for the positive control), every recording eligible (Arm-A minimum);
  per outer fold k, training seed j and model (phase-pooled 'pp', phase-free 'pf'): 3 inner fits v (train inner != v,
  early stopping on inner == v; seed key (j, 0, k, v)); outer-test score = mean of the 3 fits' P(Present); pp is scored
  on 'pp:A' (clean) and on 'pp:F100' (deployed full swap, same models), pf on 'pf:A'; every score table bound by patient
  ID and input SHA-256 (bind.check_bound). AUROC per seed on the out-of-fold scores; criteria on the seed mean.
Criteria: positive pp clean >= 0.95, pf <= 0.60, pp clean - pp deployed >= 0.30; negative every model in [0.40, 0.60].
Outputs: results/tables/p7c/{controls.csv, controls_per_seed.csv, controls_fits.csv, controls_scores.csv.gz},
results/logs/p7c_controls.json; stdout -> results/logs/p7c_controls.log. Exit code 1 if any criterion fails.
usage: NPROC=4 .venv-deep/bin/python scripts/p7c_controls.py
"""
import hashlib
import json
import os
import pickle
import sys
import time
from multiprocessing import get_context

CONFIG = "configs/protocol_phase7c.json"
_cfg0 = json.load(open(CONFIG))
LOCK = _cfg0["governing"]["lock_file"]
for _line in open(LOCK):
    _h, _p = _line.split()
    if hashlib.sha256(open(_p, "rb").read()).hexdigest() != _h:
        raise SystemExit(f"protocol lock mismatch: {_p} differs from {LOCK}")
CFG = json.load(open(CONFIG))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ec418.deep import bind as B  # noqa: E402
from ec418.deep import frames as FR  # noqa: E402
from ec418.deep import synthetic as S  # noqa: E402
from ec418.evaluation import p7c_estimands as E  # noqa: E402

CACHE = "data/interim/p7c/controls"
OUT = "results/tables/p7c"
SEEDS = CFG["seeds"]["training"]
PC, NC = CFG["controls"]["positive"], CFG["controls"]["negative"]
N_OUTER = 5
_DATA = {}


def check(cond, *ctx):
    if not cond:
        raise RuntimeError(ctx)


def build():
    os.makedirs(CACHE, exist_ok=True)
    pos, gpos = S.positive_control(PC["n_pairs"], PC["recordings_per_patient"], PC["seed"])
    neg, gneg = S.negative_control(NC["n_patients"], NC["recordings_per_patient"], NC["seed"])
    data = {}
    for name, pats, groups, tag in [("positive", pos, gpos, "p7c-pos"), ("negative", neg, gneg, "p7c-neg")]:
        outer, inner = S.control_folds(groups, tag)            # positive: G-TWIN raises on any split pair
        n_groups = S.check_twin_folds(groups, outer, inner)
        for p in pats:
            for r in p.recs:
                check(FR.eligible(r.masks["pp:A"]) and FR.eligible(r.masks["pp:F100"]), name, r.rec_id, "recording not eligible")
                check(r.masks["pf:A"].any(), name, r.rec_id, "empty phase-free mask")
        y = np.array([p.y for p in pats])
        check(y.sum() == len(pats) // 2, name, "classes not balanced as registered")
        data[name] = dict(pats=pats, groups=groups, outer=outer, inner=inner, n_groups=n_groups)
        print(f"{name}: {len(pats)} patients, {sum(len(p.recs) for p in pats)} recordings, {n_groups} fold groups, "
              f"G-TWIN pass; outer fold sizes {np.bincount(outer).tolist()}", flush=True)
    if any(np.array_equal(a.recs[0].lm, b.recs[0].lm) is False for a, b in zip(pos[0::2], pos[1::2])):
        raise RuntimeError("positive-control twins differ in audio")
    pickle.dump(data, open(f"{CACHE}/controls.pkl", "wb"), protocol=5)
    return data


def _init():
    import torch
    torch.use_deterministic_algorithms(True)
    _DATA.update(pickle.load(open(f"{CACHE}/controls.pkl", "rb")))


def job(args):
    import torch
    from ec418.deep import model as M
    name, k, j, kind = args
    d = _DATA[name]
    pats, outer, inner = d["pats"], d["outer"], d["inner"][k]
    dev = torch.device(CFG["training"]["device"])
    test = [p for p, o in zip(pats, outer) if o == k]
    variants = ["pp:A", "pp:F100"] if kind == "pp" else ["pf:A"]
    scores = {v: [] for v in variants}
    fits = []
    for v in range(3):
        tr = [p for p, o, i in zip(pats, outer, inner) if o != k and i != v]
        va = [p for p, o, i in zip(pats, outer, inner) if o != k and i == v]
        t0 = time.time()
        f = M.train(kind, tr, va, variants[0], (j, 0, k, v), dev)
        for var in variants:
            sb = M.score_bound(f, test, var, dev)
            s = B.check_bound(sb, test, var)                    # G-BIND: by patient ID and input hash
            scores[var].append(s)
        fits.append(dict(control=name, kind=kind, seed=j, fold=k, inner=v, n_train=len(tr), n_val=len(va),
                         best_epoch=f.best_epoch, epochs_run=f.epochs_run, state_sha256=M.state_sha256(f.state),
                         seconds=round(time.time() - t0, 2)))
    rows = []
    fp = {p.patient_id: p for p in test}
    for var, ss in scores.items():
        ids = ss[0].index
        check(all(set(s.index) == set(ids) for s in ss), name, k, j, var, "inner fits scored different patients")
        m = pd.concat([s.loc[ids] for s in ss], axis=1).mean(axis=1)
        for pid, sc in m.items():
            rows.append(dict(control=name, model=f"{kind}:{var.split(':')[1]}", seed=j, fold=k, patient_id=pid, y=fp[pid].y,
                             input_sha256=B.patient_fingerprint(fp[pid], var), score=float(sc)))
    return rows, fits


def main():
    t0 = time.time()
    build()
    jobs = [(name, k, j, kind) for name in ["positive", "negative"] for k in range(N_OUTER) for j in SEEDS for kind in ["pp", "pf"]]
    with get_context("spawn").Pool(int(os.environ.get("NPROC", "4")), initializer=_init) as pool:
        res = pool.map(job, jobs, chunksize=1)
    sc = pd.DataFrame([r for rows, _ in res for r in rows]).sort_values(["control", "model", "seed", "patient_id"]).reset_index(drop=True)
    fits = pd.DataFrame([f for _, ff in res for f in ff]).sort_values(["control", "kind", "seed", "fold", "inner"]).reset_index(drop=True)
    # G-KEYS for the controls: every patient scored exactly once per (control, model, seed)
    for (c, m, j), g in sc.groupby(["control", "model", "seed"]):
        n = PC["n_patients"] if c == "positive" else NC["n_patients"]
        check(len(g) == n and g.patient_id.is_unique, c, m, j, "not one out-of-fold score per patient")
    per_seed = (sc.groupby(["control", "model", "seed"])
                  .apply(lambda g: E.auroc(g.y.values, g.score.values), include_groups=False).rename("auroc").reset_index())
    mean = per_seed.groupby(["control", "model"]).auroc.agg(["mean", "std", "min", "max"]).reset_index()
    A = {(r.control, r.model): r["mean"] for _, r in mean.iterrows()}
    pos = E.positive_control_pass(A[("positive", "pp:A")], A[("positive", "pf:A")], A[("positive", "pp:F100")])
    neg = E.negative_control_pass({"pp:A": A[("negative", "pp:A")], "pf:A": A[("negative", "pf:A")], "pp:F100": A[("negative", "pp:F100")]})
    summary = [
        dict(control="positive", quantity="phase-pooled clean AUROC (pp:A)", value=A[("positive", "pp:A")], criterion=">= 0.95", passed=pos["clean"]),
        dict(control="positive", quantity="phase-free AUROC (pf:A)", value=A[("positive", "pf:A")], criterion="<= 0.60", passed=pos["phase_free"]),
        dict(control="positive", quantity="collapse: pp clean - pp deployed full swap (pp:F100)",
             value=A[("positive", "pp:A")] - A[("positive", "pp:F100")], criterion=">= 0.30", passed=pos["collapse"]),
        dict(control="positive", quantity="phase-pooled deployed full swap AUROC (pp:F100), descriptive", value=A[("positive", "pp:F100")], criterion="", passed=None),
        dict(control="negative", quantity="phase-pooled clean AUROC (pp:A)", value=A[("negative", "pp:A")], criterion="in [0.40, 0.60]", passed=neg["pp:A"]),
        dict(control="negative", quantity="phase-free AUROC (pf:A)", value=A[("negative", "pf:A")], criterion="in [0.40, 0.60]", passed=neg["pf:A"]),
        dict(control="negative", quantity="phase-pooled deployed full swap AUROC (pp:F100)", value=A[("negative", "pp:F100")], criterion="in [0.40, 0.60]", passed=neg["pp:F100"]),
    ]
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(summary).to_csv(f"{OUT}/controls.csv", index=False, float_format="%.6f")
    per_seed.merge(mean, on=["control", "model"]).to_csv(f"{OUT}/controls_per_seed.csv", index=False, float_format="%.6f")
    fits.to_csv(f"{OUT}/controls_fits.csv", index=False)
    B.write_csv_gz(sc, f"{OUT}/controls_scores.csv.gz", float_format="%.10g")
    ep = fits.groupby(["control", "kind"]).agg(best_epoch_median=("best_epoch", "median"), epochs_run_median=("epochs_run", "median"),
                                               at_cap=("epochs_run", lambda e: int((e == CFG["training"]["max_epochs"]).sum())),
                                               fits=("epochs_run", "size")).reset_index()
    out = dict(positive=pos, negative=neg, seed_mean_auroc={f"{c}|{m}": v for (c, m), v in A.items()},
               per_seed_sd={f"{r.control}|{r.model}": r["std"] for _, r in mean.iterrows()},
               epochs=ep.to_dict(orient="records"), n_fits=len(fits), seconds_total=round(time.time() - t0, 1))
    json.dump(out, open("results/logs/p7c_controls.json", "w"), indent=1, sort_keys=True, default=bool)
    print(pd.DataFrame(summary).to_string(index=False))
    print(mean.to_string(index=False))
    print(ep.to_string(index=False))
    print(f"fits {len(fits)}; wall {time.time() - t0:.0f} s")
    print(f"POSITIVE CONTROL: {'PASS' if pos['passed'] else 'FAIL'}; NEGATIVE CONTROL: {'PASS' if neg['passed'] else 'FAIL'}")
    if not (pos["passed"] and neg["passed"]):
        print("STOP: a control criterion failed; diagnose the pipeline (no real-data fit).")
        sys.exit(1)


if __name__ == "__main__":
    main()
