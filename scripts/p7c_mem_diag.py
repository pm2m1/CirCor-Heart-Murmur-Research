"""Phase 7C memory diagnosis (before amendment P7C-A3; compute only; no outcome).

One process (= one run worker under P7C-A2: memory-mapped cache, MPS, deterministic algorithms) refits 5 consecutive
already completed fits into data/interim/p7c/mem_diag_scratch, each followed by exactly the scoring a REF job does after
a fit (11 test variants, the out-of-fold scores and the G-PERM permuted head). A sampler thread records every 5 s the
macOS physical footprint (`footprint -f bytes <pid>`), torch.mps.current_allocated_memory,
torch.mps.driver_allocated_memory and swap used; the same four are recorded after each fit. The run aborts (exit 2) if
swap grows by more than 4 GB over its starting value. Checksums of each refit are compared with the saved fit (sanity).
Outputs: results/tables/p7c/mem_diag_fits.csv, results/tables/p7c/mem_diag_samples.csv; stdout ->
results/logs/p7c_mem_diag.log. No AUROC or other performance number is computed.
usage: .venv-deep/bin/python scripts/p7c_mem_diag.py
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd

sys.argv = sys.argv[:1]
_spec = importlib.util.spec_from_file_location("p7c_run", "scripts/p7c_run.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)                               # G-LOCK (governing lock) verified on import

import torch  # noqa: E402

FITS = [("REF", 1, 0, 0, 0), ("REF", 1, 0, 0, 1), ("REF", 1, 0, 0, 2), ("REF", 2, 0, 0, 0), ("REF", 2, 0, 0, 1)]
SCR = f"{R.ROOT}/mem_diag_scratch"
SWAP_ABORT = 4 * 1024 ** 3
PID = os.getpid()
T0 = time.time()
STATE = dict(fit="start", phase="init")
SAMPLES = []


def footprint_bytes(pid=PID):
    out = subprocess.run(["footprint", "-f", "bytes", str(pid)], capture_output=True, text=True).stdout
    m = re.search(r"Footprint:\s*([\d,]+)\s*B", out)
    if not m:
        raise RuntimeError(f"cannot parse footprint output: {out[:200]!r}")
    return int(m.group(1).replace(",", ""))


def swap_used():
    s = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", s)
    return int(float(m.group(1)) * 1024 ** 2)


def snapshot():
    return dict(t=round(time.time() - T0, 1), fit=STATE["fit"], phase=STATE["phase"], footprint=footprint_bytes(),
                mps_current=int(torch.mps.current_allocated_memory()), mps_driver=int(torch.mps.driver_allocated_memory()),
                swap_used=swap_used())


SWAP0 = swap_used()


def sampler():
    while True:
        s = snapshot()
        SAMPLES.append(s)
        if s["swap_used"] - SWAP0 > SWAP_ABORT:
            pd.DataFrame(SAMPLES).to_csv("results/tables/p7c/mem_diag_samples.csv", index=False)
            print(f"ABORT: swap grew by {(s['swap_used'] - SWAP0) / 1e9:.2f} GB (> 4 GB)", flush=True)
            os._exit(2)
        time.sleep(5)


def main():
    shutil.rmtree(SCR, ignore_errors=True)
    R._init("mps")
    from ec418.deep import model as M
    rows = [dict(after="init (cache mapped)", **snapshot())]
    threading.Thread(target=sampler, daemon=True).start()
    for n, (arm, j, r, k, v) in enumerate(FITS, 1):
        STATE.update(fit=n, phase="fit")
        kind, tv, tr, va, _ = R.fit_inputs(arm, j, r, k, v)
        recs = R.fold_data(r, k)
        g = R.FT[(R.FT.repeat == r) & (R.FT.outer_fold == k)].sort_values("patient_id")
        tvars = [tv] + [f"pp:{x.format(k=R.KJ[j])}" for x in R.DEPLOYED.values()] + ["pp:uniform"] + [f"pp:{R.PNAME[p]}" for p in R.PERMS]
        test_e = [p for p in R.make_patients(recs, g[g.role == "test"], tvars) if p.recs]
        fit, meta, reused = R.get_fit(kind, tr, va, tv, (j, r, k, v), f"{SCR}/{arm}", resume=False)
        saved = json.load(open(f"{R.ROOT}/checkpoints/{arm}/j{j}_r{r}_k{k}_v{v}.json"))
        STATE["phase"] = "score"
        R.bound_scores(fit, va, tv)
        for x in tvars:
            R.bound_scores(fit, test_e, x)
        idx = np.arange(6 * M.EMB).reshape(2, 3, M.EMB)[:, [0, 2, 1]].ravel()
        st = {a: b.clone() for a, b in fit.state.items()}
        st["head.0.weight"] = fit.state["head.0.weight"][:, idx].clone()
        R.bound_scores(M.Fit("pp", st, fit.mu, fit.sd, fit.best_epoch, fit.epochs_run, fit.history), test_e, "pp:SWsd")
        torch.mps.synchronize()
        STATE["phase"] = "between"
        rows.append(dict(after=f"fit {n} {arm} j{j} r{r} k{k} v{v}", epochs=meta["epochs_run"],
                         checksum_match=meta["fit_sha256"] == saved["fit_sha256"], **snapshot()))
        print(rows[-1], flush=True)
        del fit, st, test_e, tr, va
    F = pd.DataFrame(rows)
    F.to_csv("results/tables/p7c/mem_diag_fits.csv", index=False)
    S = pd.DataFrame(SAMPLES)
    S.to_csv("results/tables/p7c/mem_diag_samples.csv", index=False)
    gb = lambda x: x / 1024 ** 3                              # noqa: E731
    print("\nafter each fit (GiB):")
    print(F.assign(**{c: F[c].map(gb).round(3) for c in ["footprint", "mps_current", "mps_driver", "swap_used"]})
          [["after", "epochs", "checksum_match", "footprint", "mps_current", "mps_driver", "swap_used"]].to_string(index=False))
    print("\nwithin each fit (sampled every 5 s; GiB): start, max, end of footprint and mps_driver")
    for n, g in S[S.fit != "start"].groupby("fit"):
        print(f"  fit {n}: footprint {gb(g.footprint.iloc[0]):.3f} -> max {gb(g.footprint.max()):.3f} -> end {gb(g.footprint.iloc[-1]):.3f};"
              f" mps_driver {gb(g.mps_driver.iloc[0]):.3f} -> max {gb(g.mps_driver.max()):.3f} -> end {gb(g.mps_driver.iloc[-1]):.3f}")


if __name__ == "__main__":
    main()
