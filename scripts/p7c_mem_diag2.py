"""Phase 7C memory diagnosis, part 2 (before P7C-A3; diagnostic only: nothing is saved as a fit, no outcome).

Part 1 (scripts/p7c_mem_diag.py) showed the physical footprint of one worker growing by 4-8 GiB during every fit and
never returning, while torch.mps driver/current allocations stayed at ~2.1-2.4 / ~1 GiB. This script localises the
growth in one process on the inputs of fit REF j1 r0 k0 v0 (training patients), with the registered model and
optimiser, by phases of 60 optimiser steps each:
  A  the SAME batch (fixed tensor shapes) 60 times
  B  60 DIFFERENT batches (new sequence lengths each step)
  C  torch.mps.empty_cache() + gc.collect()
  D  60 different batches, input and pooling matrix zero-padded to a multiple of 16,384 frames (few distinct shapes)
  E  the SAME 60 batches as B again (shapes already seen)
After each phase: physical footprint and its largest categories (`footprint -f bytes`), torch.mps current/driver
allocations, swap. Output: results/tables/p7c/mem_diag2.csv; stdout -> results/logs/p7c_mem_diag2.log.
usage: .venv-deep/bin/python scripts/p7c_mem_diag2.py
"""
import gc
import importlib.util
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

sys.argv = sys.argv[:1]
_spec = importlib.util.spec_from_file_location("p7c_run", "scripts/p7c_run.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

import torch  # noqa: E402

PID = os.getpid()
ROWS = []


def fp():
    out = subprocess.run(["footprint", "-f", "bytes", str(PID)], capture_output=True, text=True).stdout
    tot = int(re.search(r"Footprint:\s*([\d,]+)\s*B", out).group(1).replace(",", ""))
    cats = {}
    for line in out.splitlines():
        m = re.match(r"\s*([\d,]+)\s*B\s+([\d,]+)\s*B\s+([\d,]+)\s*B\s+(\d+)\s+(.+)$", line)
        if m:
            cats[m.group(5).strip()] = int(m.group(1).replace(",", ""))     # dirty bytes
    return tot, cats


def swap():
    s = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    return float(re.search(r"used = ([\d.]+)M", s).group(1)) / 1024


def record(phase):
    torch.mps.synchronize()
    tot, cats = fp()
    top = sorted(cats.items(), key=lambda x: -x[1])[:6]
    row = dict(phase=phase, footprint_gib=tot / 2 ** 30, mps_current_gib=torch.mps.current_allocated_memory() / 2 ** 30,
               mps_driver_gib=torch.mps.driver_allocated_memory() / 2 ** 30, swap_gib=swap(),
               top_categories="; ".join(f"{k} {v / 2 ** 30:.2f}" for k, v in top))
    ROWS.append(row)
    print(f"{phase:42s} footprint {row['footprint_gib']:6.2f}  mps cur {row['mps_current_gib']:5.2f} drv {row['mps_driver_gib']:5.2f}  "
          f"swap {row['swap_gib']:5.2f} | {row['top_categories']}", flush=True)


def main():
    from ec418.deep import model as M
    R._init("mps")
    dev = torch.device("mps")
    kind, tv, tr, va, _ = R.fit_inputs("REF", 1, 0, 0, 0)
    mu, sd = M.norm_stats(tr)
    torch.manual_seed(0)
    model = M.PhaseNet(kind).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=M.WEIGHT_DECAY, betas=M.BETAS)
    pw = torch.tensor(4.0, device=dev)
    rng = np.random.default_rng(0)
    batches = [[tr[i] for i in rng.permutation(len(tr))[:M.BATCH_PATIENTS]] for _ in range(60)]

    def step(x, P, bounds, y):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x, P, bounds), y, pos_weight=pw)
        loss.backward()
        opt.step()

    def padded(b, mult=16384):
        x, P, bounds, y = M.build_batch(b, tv, model.n_masks, mu, sd, torch.device("cpu"))
        n = x.shape[2]
        m = ((n + mult - 1) // mult) * mult
        x2 = torch.zeros((1, x.shape[1], m))
        x2[:, :, :n] = x
        P2 = torch.zeros((P.shape[0], m - 2 * M.CTX))
        P2[:, :P.shape[1]] = P
        return x2.to(dev), P2.to(dev), bounds, y.to(dev)

    record("0 start (cache mapped, fold inputs built)")
    fixed = M.build_batch(batches[0], tv, model.n_masks, mu, sd, dev)
    for _ in range(60):
        step(*fixed)
    record("A same batch x60 (fixed shapes)")
    for b in batches:
        step(*M.build_batch(b, tv, model.n_masks, mu, sd, dev))
    record("B 60 different batches (new shapes)")
    gc.collect()
    torch.mps.empty_cache()
    record("C after empty_cache + gc")
    for b in batches[::-1]:
        b2 = b[::-1]
        step(*padded(b2))
    record("D 60 different batches padded (few shapes)")
    for b in batches:
        step(*M.build_batch(b, tv, model.n_masks, mu, sd, dev))
    record("E B's 60 batches again (shapes seen)")
    pd.DataFrame(ROWS).to_csv("results/tables/p7c/mem_diag2.csv", index=False)


if __name__ == "__main__":
    main()
