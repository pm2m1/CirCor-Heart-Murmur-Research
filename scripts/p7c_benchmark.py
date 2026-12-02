"""Phase 7C Part 1: compute benchmark on SYNTHETIC data only (random frames; no audio, labels or outcomes of CirCor).

Sizes come from outcome-blind metadata: recordings per patient (the frozen folds' patients and the CirCor recording table)
and E4q-selected 1-s windows per eligible recording (results/tables/p6/support_audit.csv.gz, repeat 0 fold 0, stft,
n_selected / 125, rows with A features). One realistic inner fit = 2/3 of 699 training patients trained, 1/3 validated,
175 outer-test patients scored. Measures: versions, time per epoch (MPS, CPU), scoring time, peak memory,
reproducibility (same fit twice on MPS; with torch.use_deterministic_algorithms; MPS vs CPU), throughput with 1-4
concurrent MPS worker processes, and the compute estimate.
No AUROC or other performance number is computed. Outputs: results/tables/p7c/benchmark.csv,
results/logs/p7c_benchmark.json, results/logs/p7c_benchmark.log (stdout).
usage: .venv-deep/bin/python scripts/p7c_benchmark.py
"""
import json
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from ec418.data.circor import load_patients, recording_table
from ec418.deep import model as M
from ec418.deep import synthetic as S

OUT_T, OUT_J = "results/tables/p7c/benchmark.csv", "results/logs/p7c_benchmark.json"
N_TRAIN_OUTER, N_TEST = 699, 175
EPOCHS_TIMED = 4
CONCURRENCY = [1, 2, 3, 4]
WORKER = len(sys.argv) > 1 and sys.argv[1] == "--worker"

sa = pd.read_csv("results/tables/p6/support_audit.csv.gz", usecols=["rec_id", "repeat", "fold", "rep", "A_has_features", "n_selected"])
sa = sa[(sa.repeat == 0) & (sa.fold == 0) & (sa.rep == "stft") & sa.A_has_features]
if (sa.n_selected % 125).any():
    raise RuntimeError("n_selected is not a whole number of 1-s windows")
windows = (sa.n_selected // 125).to_numpy()
rt = recording_table(load_patients("data/raw/circor_training_data"))
ft = pd.read_csv("configs/folds_patient_level.csv")
rpp = rt[rt.patient_id.isin(ft.patient_id)].groupby("patient_id").size().to_numpy()

pats = S.benchmark_patients(N_TRAIN_OUTER + N_TEST, rpp, windows, seed=9)
outer_train, test = pats[:N_TRAIN_OUTER], pats[N_TRAIN_OUTER:]
n_val = N_TRAIN_OUTER // 3
tr, va = outer_train[n_val:], outer_train[:n_val]
frames_tr = int(sum(r.active.sum() for p in tr for r in p.recs))
mps, cpu = torch.device("mps"), torch.device("cpu")


def mem():
    return dict(mps_driver_bytes=int(torch.mps.driver_allocated_memory()), rss_peak_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def timed_fit(kind, dev, epochs, key=(1, 0, 0, 0)):
    if dev.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    f = M.train(kind, tr, va, f"{kind}:A", key, dev, max_epochs=epochs, patience=10 ** 6)
    t1 = time.perf_counter()
    s = M.score(f, test, f"{kind}:A", dev)
    t2 = time.perf_counter()
    return f, s, (t1 - t0) / epochs, t2 - t1


if WORKER:                                               # one timed pp fit in a separate process (concurrency test)
    M.train("pp", tr[:32], va[:16], "pp:A", (0, 0, 0, 0), mps, max_epochs=1)
    _, _, te_w, _ = timed_fit("pp", mps, EPOCHS_TIMED)
    print(json.dumps(dict(sec_per_epoch=te_w)))
    sys.exit(0)

rows = []
log = dict(versions=dict(python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
                         platform=platform.platform(), machine=platform.machine(),
                         chip=subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
                         mps_available=torch.backends.mps.is_available()),
           sizes=dict(train_patients=len(tr), val_patients=len(va), test_patients=len(test), train_recordings=sum(len(p.recs) for p in tr),
                      train_active_frames=frames_tr, mean_recs_per_patient=float(rpp.mean()), median_selected_windows=float(np.median(windows))),
           param_counts=dict(pp=M.param_counts("pp"), pf=M.param_counts("pf")))
print(json.dumps(log, indent=1))

# warm-up (kernel compilation), not timed
M.train("pp", tr[:32], va[:16], "pp:A", (0, 0, 0, 0), mps, max_epochs=1)

res = {}
for kind in ["pp", "pf"]:
    f, s, te, ts = timed_fit(kind, mps, EPOCHS_TIMED)
    res[kind] = (f, s)
    rows.append(dict(device="mps", kind=kind, epochs=EPOCHS_TIMED, sec_per_epoch=te, sec_score_test=ts, **mem()))
    print(rows[-1], flush=True)

# reproducibility on MPS: identical fit twice (default settings), then with deterministic algorithms requested
f2, s2, te2, _ = timed_fit("pp", mps, EPOCHS_TIMED)
d_scores = float(np.max(np.abs(res["pp"][1] - s2)))
d_params = max(float((res["pp"][0].state[k] - f2.state[k]).abs().max()) for k in f2.state)
det_ok, det_err, d_det = True, "", float("nan")
try:
    torch.use_deterministic_algorithms(True)
    f3, s3, _, _ = timed_fit("pp", mps, EPOCHS_TIMED)
    d_det = float(np.max(np.abs(res["pp"][1] - s3)))
except Exception as e:                                  # recorded, not hidden
    det_ok, det_err = False, f"{type(e).__name__}: {e}"
finally:
    torch.use_deterministic_algorithms(False)
rows.append(dict(device="mps", kind="pp", epochs=EPOCHS_TIMED, sec_per_epoch=te2, sec_score_test=float("nan"), **mem()))

# concurrency: k worker processes, each one timed pp fit, started together
conc = []
for k in CONCURRENCY:
    t0 = time.perf_counter()
    procs = [subprocess.Popen([sys.executable, __file__, "--worker"], stdout=subprocess.PIPE, text=True) for _ in range(k)]
    outs = [json.loads(p.communicate()[0].strip().splitlines()[-1])["sec_per_epoch"] for p in procs]
    if any(p.returncode for p in procs):
        raise RuntimeError("benchmark worker failed")
    conc.append(dict(workers=k, mean_sec_per_epoch=float(np.mean(outs)), max_sec_per_epoch=float(np.max(outs)),
                     epochs_per_sec_total=float(k / np.mean(outs)), wall_sec=time.perf_counter() - t0))
    print(conc[-1], flush=True)

# CPU: one timed epoch and the MPS-vs-CPU difference of the same 1-epoch fit
torch.set_num_threads(os.cpu_count())
fc, sc, tec, tsc = timed_fit("pp", cpu, 1)
fm, sm, _, _ = timed_fit("pp", mps, 1)
d_cpu = float(np.max(np.abs(sc - sm)))
fc2, sc2, _, _ = timed_fit("pp", cpu, 1)
d_cpu_rerun = float(np.max(np.abs(sc - sc2)))
rows.append(dict(device="cpu", kind="pp", epochs=1, sec_per_epoch=tec, sec_score_test=tsc, **mem()))
print(rows[-1], flush=True)

repro = dict(mps_rerun_max_abs_score_diff=d_scores, mps_rerun_max_abs_param_diff=d_params,
             mps_deterministic_algorithms_ok=det_ok, mps_deterministic_algorithms_error=det_err,
             mps_deterministic_vs_default_max_abs_score_diff=d_det,
             mps_vs_cpu_max_abs_score_diff_1epoch=d_cpu, cpu_rerun_max_abs_score_diff_1epoch=d_cpu_rerun)
print(json.dumps(repro, indent=1))

# compute estimate: 3 inner fits per (repeat, outer fold, seed, trained arm); upper bound at MAX_EPOCHS every fit;
# effective seconds per epoch = 1 / (total epochs per second of the best concurrency level, measured in worker processes)
t_pp1 = np.mean([r["sec_per_epoch"] for r in rows if r["device"] == "mps" and r["kind"] == "pp"])
t_pf1 = [r["sec_per_epoch"] for r in rows if r["device"] == "mps" and r["kind"] == "pf"][0]
best = max(conc, key=lambda c: c["epochs_per_sec_total"])
gain = best["epochs_per_sec_total"] / conc[0]["epochs_per_sec_total"]
t_pp = 1.0 / best["epochs_per_sec_total"]               # conservative: the measured k-worker throughput itself
t_pf = t_pp * t_pf1 / t_pp1
t_sc = np.mean([r["sec_score_test"] for r in rows if r["device"] == "mps" and np.isfinite(r["sec_score_test"])]) * t_pp / t_pp1
fit_ub = {"pp": M.MAX_EPOCHS * t_pp, "pf": M.MAX_EPOCHS * t_pf}
arms = dict(REF="pp", SW_full_R1="pp", F050_R1="pp", PF="pf", SW_sd_R1="pp", G005_R1="pp")
per_arm_h = {a: 5 * 25 * 3 * (fit_ub[k] + 2 * t_sc) / 3600 for a, k in arms.items()}
deployed_scoring_h = 5 * 25 * 3 * t_sc * 12 / 3600          # REF scored under <= 12 deployed / probe variants
est = dict(workers=best["workers"], concurrency_gain=gain, sec_per_epoch_pp_single=t_pp1, sec_per_epoch_pf_single=t_pf1,
           sec_per_epoch_pp=t_pp, sec_per_epoch_pf=t_pf, sec_score_175=t_sc, max_epochs=M.MAX_EPOCHS,
           fit_upper_bound_sec=fit_ub, fits_per_arm=5 * 25 * 3, hours_per_arm_upper_bound=per_arm_h,
           hours_deployed_scoring=deployed_scoring_h,
           hours_core_4_arms=sum(per_arm_h[a] for a in ["REF", "SW_full_R1", "F050_R1", "PF"]) + deployed_scoring_h,
           hours_all_6_arms=sum(per_arm_h.values()) + deployed_scoring_h)
print(json.dumps(est, indent=1))
log.update(timing=rows, concurrency=conc, reproducibility=repro, estimate=est)
os.makedirs(os.path.dirname(OUT_T), exist_ok=True)
pd.DataFrame(rows).to_csv(OUT_T, index=False)
pd.DataFrame(conc).to_csv(OUT_T.replace(".csv", "_concurrency.csv"), index=False)
json.dump(log, open(OUT_J, "w"), indent=1, sort_keys=True)
