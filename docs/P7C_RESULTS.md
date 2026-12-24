# P7C_RESULTS — Phase 7C: deep model forced to use cardiac phase (architectural replication of Phases 5–7A)

> **Read with [P7C_ADDENDUM.md](P7C_ADDENDUM.md)**, which corrects and interprets this document after the independent audit
> ([P7C_AUDIT.md](P7C_AUDIT.md)). The text below is unchanged.

**Governing protocol:** `docs/PROTOCOL_PHASE7C.md` with amendments P7C-A1, P7C-A2 and P7C-A3; tag
**`protocol-phase7c-prereg-a3`** (commit `475fea1`), lock `configs/protocol_phase7c_lock_a3.sha256`. The lock is verified by
`scripts/p7c_run.py` and `scripts/p7c_analyze.py` before they read any parameter. Earlier tags and locks are unchanged:
`protocol-phase7c-prereg` (`668d07e`), `protocol-phase7c-prereg-a1` (`aae2bb8`), `protocol-phase7c-prereg-a2` (`5cd42b3`).
Synthetic controls: commit `e24437d`.

**Status.** An *architectural* replication: a small CNN trained from scratch on the same CirCor patients, folds, E4q audio
and automatic phase labels as Phases 5–7A. It is not independent data, and nothing here is clinically validated. The
Phase 5–7A conclusions stand as written.

**Sources.** Every number below comes from a committed script and a saved output:
- `scripts/p7c_analyze.py` → `results/tables/p7c/{gate,auroc,contrasts,verdicts,per_seed,threshold_metrics,probe,epochs}.csv`,
  `results/logs/p7c_analysis.json`, `results/figures/p7c_main.png`; stdout `results/logs/p7c_analysis.log`;
- `scripts/p7c_run.py` → `results/predictions/p7c_predictions.csv.gz` (349,600 rows = 16 arms × 5 seeds × 5 repeats ×
  874 patients; `gzip -n -9`), `results/tables/p7c/{fits,run_gates,repro,task_memory}.csv`,
  `results/tables/p7c/checkpoint_hashes.sha256`, `results/logs/p7c_run.log`, `results/logs/p7c_run_resumes.log`;
- `scripts/p7c_build.py` → `results/tables/p7c/build_gates.csv`; `scripts/p7c_controls.py` → `results/tables/p7c/controls.csv`;
- `scripts/p7c_compute_summary.py` (descriptive, added after the run) → `results/tables/p7c/compute_summary.csv`,
  `results/logs/p7c_compute_summary.log`.

Checkpoints stay out of the repository (`data/interim/p7c/checkpoints`); only their checksums are committed.

Values are rounded to 3 decimals unless more are needed. "[a, b]" is a 95 % CI and "90 % [a, b]" a 90 % CI, both from the
one joint subject bootstrap (874 patients; 2,000 resamples, seed 2). Losses are AUROC(REF) − AUROC(arm).

## 1. Gates and the bit-exact rerun

**All gates passed.** Nothing failed, so nothing was stopped or rerun.

| gate | result | source |
|---|---|---|
| G-LOCK | `configs/protocol_phase7c_lock_a3.sha256` verified | `gate.csv` |
| G-FOLDS | folds SHA-256 equals the JSON | `build_gates.csv` |
| G1 | detectors vs `results/logs/e4_models`: max abs diff 0, 25 folds | `build_gates.csv` |
| G-A7 | 25/25 rebuilt `P7A_stft` feature files byte-identical to Phase 7A | `build_gates.csv` |
| G-ELIG, G-SET, G-PF, G-NONEMPTY | 3,300,952 explicit checks, no failure | `build_gates.csv` |
| G-TWIN (A1), G-CTRL | both synthetic controls passed (positive: pp clean 1.000, pf 0.500, collapse 1.000; negative: 0.499 / 0.513 / 0.478, each in [0.40, 0.60]) | `controls.csv` |
| G-A2 (A2) | 8/8 completed fits refitted at once by 8 workers: weight checksums, epochs, test and validation scores equal | `gate_a2.csv` |
| G-A3 (A3) | 32/32 refits (8 slots × 4 rounds, fresh process each) equal; memory flat from round 2 (peak max 3.42 / 3.66 / 3.75 / 3.50 GB; swap 0) | `gate_a3.csv`, `gate_a3_memory.csv` |
| G-INPUT | encoder-input fingerprints identical across arms and seeds for every (repeat, patient) | `run_gates.csv` |
| G-BIND | every score table passed `bind.check_bound` (patient ID + input SHA-256) | `run_gates.csv` |
| G-PERM | max \|score diff\| 5.07e-07 (tolerance 1e-6); 125 REF jobs × 3 fits | `run_gates.csv` |
| G-REPRO | MPS rerun of REF seed 1, repeat 0, fold 0 (3 inner fits, fresh processes): max \|score diff\| 0, thresholds diff 0, state and fit checksums equal, files identical | `run_gates.csv`, `repro.csv` |
| G-KEYS | 16 arms × 5 seeds: 874 patients × 5 repeats; keys, subject and y equal the folds file (0 bad blocks) | `gate.csv` |
| G-WIDE | 874 patients, sorted by patient_id | `gate.csv` |
| **G-RF** | 26 RF stft columns: AUROC and 95 % CI equal `results/tables/p7/auroc.csv` and `results/tables/p6/auroc.csv`, **max \|diff\| 0** | `gate.csv` |

**MPS vs CPU (descriptive, registered as not a gate).** The same fold rerun on CPU gives max \|score diff\| 0.253,
`thr_spec80` diff 0.006 and `thr_wacc` diff 0.022, with different state checksums (`repro.csv`).

**Output reproducibility.** `scripts/p7c_analyze.py` was run twice. All 11 outputs (8 tables, JSON, figure, log) were
byte-identical (SHA-256). `scripts/p7c_compute_summary.py` was also run twice, with identical output.

**RF reproduces Phase 7A exactly.** G-RF compares AUROCs and their CIs. The RF contrasts below also equal the committed
Phase-7A contrasts; for example, D050 is 0.060705 [0.039479, 0.082578] here and in `results/tables/p7/contrasts.csv`
(`D_F(0.5)`, RF stft). Section 1 of the Phase-7C protocol quotes this CI as [0.040, 0.083]; the committed value rounds to
[0.039, 0.083], as in `docs/P7A_RESULTS.md`.

## 2. Discrimination floor (section 4.1)

| model | correct-phase AUROC | 95 % CI | floor (lower 95 % ≥ 0.65) |
|---|---|---|---|
| phase-pooled CNN, REF | 0.907 | [0.870, 0.938] | **met** |
| RF stft, R1:A | 0.799 | [0.757, 0.841] | **met** |

So the swap contrasts carry their registered labels.

## 3. Primary endpoint (section 4.2)

**L_dep = AUROC(REF) − AUROC(R2_SW_full)**, the deployed loss of the phase-pooled CNN:

| model | Δ | 95 % CI | 90 % CI | superiority label | equivalence label | overall |
|---|---|---|---|---|---|---|
| CNN | **0.752** | [0.685, 0.815] | [0.697, 0.806] | loss larger than the margin | equivalence not shown | **loss larger than the margin** |
| RF stft (A − R2:F100) | 0.194 | [0.134, 0.247] | [0.145, 0.238] | loss larger than the margin | equivalence not shown | loss larger than the margin |

The CNN's AUROC is 0.907 [0.870, 0.938] for REF and 0.154 [0.115, 0.197] for R2_SW_full.

## 4. Composite verdict (section 4.5, P7C-A1 rule)

| condition | CNN | RF stft |
|---|---|---|
| (a) floor: correct-phase lower 95 % ≥ 0.65 | 0.870 → holds | 0.757 → holds |
| (b) deployed SW_full loss, lower 95 % > 0 | 0.685 → holds | 0.134 → holds |
| (c) retrained SW_full loss, 90 % CI inside ±0.03 | 90 % [0.006, 0.020] → holds | 90 % [−0.012, 0.026] → holds |
| (d) D050, lower 95 % > 0 | 0.248 → holds | 0.039 → holds |
| **verdict** | **REPLICATED** | **REPLICATED** |

Registered meaning of REPLICATED (section 4.5): "the Phase 5–7A pattern replicates architecturally in a phase-forced CNN".
None of the other rows of the section-4.5 outcome table applies:
- the upside's 90 % CI [0.096, 0.160] is not inside ±0.03, so REF ≈ PF does not hold;
- the retrained SW_full loss's lower 95 % (0.005) is not above the margin.

## 5. Below phase-free (section 4.5)

| model | AUROC(PF) − AUROC(R2_SW_full) | 95 % CI | 90 % CI | `below_pf_claim` |
|---|---|---|---|---|
| CNN | 0.624 | [0.552, 0.695] | [0.564, 0.683] | **True**: the deployed model falls below phase-free |
| RF stft (R1:PF − R2:F100) | 0.129 | [0.075, 0.181] | [0.082, 0.173] | True |

Registered caveat: the PF pool includes S2 audio, which the phase-pooled pools do not, so this comparison is conservative.
CNN PF AUROC: 0.778 [0.730, 0.824].

## 6. Secondaries (in the registered order)

### 6.1 Key secondaries (section 4.3, items 1–4; labels for information)

| # | contrast | CNN Δ [95 %], 90 % | CNN label | RF stft Δ [95 %], 90 % | RF label |
|---|---|---|---|---|---|
| 1 | upside: REF − PF | 0.128 [0.090, 0.166], 90 % [0.096, 0.160] | loss larger than the margin | 0.065 [0.015, 0.113], 90 % [0.022, 0.105] | positive loss; a loss ≥ 0.03 is not established |
| 2 | below phase-free: PF − R2_SW_full | 0.624 [0.552, 0.695], 90 % [0.564, 0.683] | loss larger than the margin | 0.129 [0.075, 0.181], 90 % [0.082, 0.173] | loss larger than the margin |
| 3 | retrained SW_full loss: REF − R1_SW_full | 0.013 [0.005, 0.022], 90 % [0.006, 0.020] | positive loss; a loss ≥ 0.03 is not established; **practically equivalent within ±0.03** | 0.008 [−0.016, 0.030], 90 % [−0.012, 0.026] | no significant difference; practically equivalent within ±0.03 |
| 4 | D050 = R1_F050 − R2_F050 | 0.289 [0.248, 0.330], 90 % [0.255, 0.323] | deployed loss exceeds retrained loss by more than the margin | 0.061 [0.039, 0.083], 90 % [0.043, 0.079] | deployed loss exceeds retrained loss by more than the margin |

The CNN's arm AUROCs for these contrasts:

| arm | AUROC | 95 % CI |
|---|---|---|
| R1_SW_full | 0.894 | [0.854, 0.928] |
| R1_F050 | 0.840 | [0.800, 0.880] |
| R2_F050 | 0.551 | [0.522, 0.580] |

### 6.2 Item 5: RF on identical held-out units, and CNN − RF (descriptive)

Same 874 patients, folds and bootstrap resamples. The RF values are in 6.1 and 6.3.

| contrast | CNN − RF | 95 % CI | 90 % CI |
|---|---|---|---|
| primary: deployed SW_full loss | 0.559 | [0.500, 0.619] | [0.510, 0.608] |
| 1 upside | 0.064 | [0.009, 0.116] | [0.016, 0.108] |
| 2 below phase-free | 0.495 | [0.430, 0.563] | [0.441, 0.554] |
| 3 retrained SW_full loss | 0.005 | [−0.017, 0.030] | [−0.014, 0.025] |
| 4 D050 | 0.228 | [0.190, 0.266] | [0.196, 0.261] |
| retrained SW_sd loss | −0.009 | [−0.030, 0.011] | [−0.027, 0.007] |
| deployed SW_sd loss | 0.540 | [0.480, 0.601] | [0.489, 0.590] |
| retrained G005 loss | −0.064 | [−0.093, −0.033] | [−0.089, −0.038] |
| deployed G005 loss | −0.070 | [−0.101, −0.036] | [−0.096, −0.042] |
| D_G005 | −0.006 | [−0.028, 0.016] | [−0.024, 0.012] |

### 6.3 Other secondaries (descriptive)

**SW_sd and G005 losses.** RF uses D100 for SW_sd and Phase-6 `P6G05k*` for G005.

| contrast | CNN Δ | CNN 95 % CI | CNN 90 % CI | RF stft Δ | RF 95 % CI |
|---|---|---|---|---|---|
| retrained SW_sd loss (REF − R1_SW_sd) | −0.0001 | [−0.0026, 0.0022] | [−0.0022, 0.0018] | 0.009 | [−0.011, 0.030] |
| deployed SW_sd loss (REF − R2_SW_sd) | 0.743 | [0.676, 0.806] | [0.686, 0.797] | 0.203 | [0.145, 0.257] |
| retrained G005 loss (REF − R1_G005) | 0.010 | [0.001, 0.018] | [0.003, 0.017] | 0.073 | [0.042, 0.104] |
| deployed G005 loss (REF − R2_G005) | 0.011 | [0.004, 0.018] | [0.005, 0.017] | 0.081 | [0.047, 0.113] |
| D_G005 = R1_G005 − R2_G005 | 0.001 | [−0.005, 0.008] | [−0.004, 0.007] | 0.007 | [−0.015, 0.029] |

**Exact permutation checks.**
- **Deployed (gate G-PERM):** REF with its head's input blocks permuted to match the SW_sd masks, scored on the SW_sd
  masks, reproduces REF's scores within 5.07e-07 over 125 REF jobs × 3 fits (tolerance 1e-6).
- **Retrained (R1_SW_sd, the pure feature-block permutation sanity check):** AUROC 0.907 [0.870, 0.938] against REF's
  0.907 [0.870, 0.938]. Loss −0.0001 [−0.0026, 0.0022], 90 % [−0.0022, 0.0018]. Seed-level AUROCs are not identical to
  REF's (6.4).

**Deletion probe** (REF models; a mechanism check only, section 4.5).
- `perm_XYZ` gives the masks assigned to the (S1, systole, diastole) pools: S = S1, Y = systole, D = diastole.
- `perm_SDY` (systole and diastole masks exchanged) is the same mask assignment as R2_SW_sd, and its scores are
  identical to R2_SW_sd's.

| variant | AUROC | 95 % CI | loss (REF − variant) | 95 % CI |
|---|---|---|---|---|
| uniform (all pools = {1, 2, 4}) | 0.451 | [0.400, 0.498] | 0.456 | [0.399, 0.516] |
| perm_SDY | 0.163 | [0.125, 0.206] | 0.743 | [0.676, 0.806] |
| perm_YSD | 0.780 | [0.733, 0.822] | 0.127 | [0.087, 0.168] |
| perm_YDS | 0.223 | [0.182, 0.269] | 0.684 | [0.616, 0.747] |
| perm_DSY | 0.281 | [0.233, 0.327] | 0.626 | [0.562, 0.691] |
| perm_DYS | 0.838 | [0.798, 0.873] | 0.069 | [0.043, 0.097] |

### 6.4 Per-seed AUROCs (`per_seed.csv`)

The bootstrap does not cover retraining randomness (section 10); this is its spread.

| arm | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 | mean | SD |
|---|---|---|---|---|---|---|---|
| REF | 0.9067 | 0.9058 | 0.9093 | 0.9065 | 0.9052 | 0.9067 | 0.0016 |
| R1_SW_full | 0.8926 | 0.8928 | 0.8949 | 0.8960 | 0.8942 | 0.8941 | 0.0014 |
| R1_SW_sd | 0.9089 | 0.9070 | 0.9081 | 0.9036 | 0.9065 | 0.9068 | 0.0020 |
| R1_F050 | 0.8430 | 0.8487 | 0.8384 | 0.8388 | 0.8303 | 0.8398 | 0.0068 |
| R1_G005 | 0.8911 | 0.8971 | 0.8962 | 0.9028 | 0.8985 | 0.8972 | 0.0042 |
| PF | 0.7771 | 0.7782 | 0.7801 | 0.7770 | 0.7795 | 0.7784 | 0.0014 |
| R2_SW_full | 0.1469 | 0.1607 | 0.1509 | 0.1591 | 0.1545 | 0.1544 | 0.0057 |
| R2_SW_sd | 0.1567 | 0.1681 | 0.1575 | 0.1710 | 0.1635 | 0.1634 | 0.0063 |
| R2_F050 | 0.6226 | 0.5365 | 0.5107 | 0.5626 | 0.5214 | 0.5507 | 0.0447 |
| R2_G005 | 0.8944 | 0.8963 | 0.9008 | 0.8964 | 0.8910 | 0.8958 | 0.0035 |
| probe_uniform | 0.4417 | 0.4636 | 0.4400 | 0.4564 | 0.4514 | 0.4506 | 0.0099 |
| probe_perm_SDY | 0.1567 | 0.1681 | 0.1575 | 0.1710 | 0.1635 | 0.1634 | 0.0063 |
| probe_perm_YSD | 0.7824 | 0.7862 | 0.7819 | 0.7682 | 0.7812 | 0.7800 | 0.0069 |
| probe_perm_YDS | 0.2117 | 0.2236 | 0.2257 | 0.2271 | 0.2275 | 0.2231 | 0.0066 |
| probe_perm_DSY | 0.2817 | 0.2852 | 0.2870 | 0.2844 | 0.2653 | 0.2807 | 0.0088 |
| probe_perm_DYS | 0.8399 | 0.8191 | 0.8285 | 0.8401 | 0.8623 | 0.8380 | 0.0162 |

RF stft seed-level AUROCs, by assignment seed k = 101–505:

| arm | mean | SD |
|---|---|---|
| R1:F050 | 0.7168 | 0.0105 |
| R2:F050 | 0.6561 | 0.0164 |
| R1:G05 | 0.7262 | 0.0098 |
| R2:G05 | 0.7188 | 0.0090 |

### 6.5 AUPRC and Brier (bootstrap 95 % CIs; `auroc.csv`)

| arm | AUROC [95 %] | AUPRC [95 %] | Brier [95 %] |
|---|---|---|---|
| REF | 0.907 [0.870, 0.938] | 0.839 [0.783, 0.885] | 0.095 [0.084, 0.107] |
| R1_SW_full | 0.894 [0.854, 0.928] | 0.827 [0.768, 0.875] | 0.102 [0.091, 0.113] |
| R1_SW_sd | 0.907 [0.870, 0.938] | 0.839 [0.782, 0.885] | 0.096 [0.085, 0.108] |
| R1_F050 | 0.840 [0.800, 0.880] | 0.743 [0.678, 0.802] | 0.131 [0.121, 0.140] |
| R1_G005 | 0.897 [0.862, 0.929] | 0.818 [0.761, 0.865] | 0.103 [0.093, 0.115] |
| PF | 0.778 [0.730, 0.824] | 0.633 [0.553, 0.711] | 0.165 [0.155, 0.175] |
| R2_SW_full | 0.154 [0.115, 0.197] | 0.126 [0.107, 0.154] | 0.202 [0.174, 0.229] |
| R2_SW_sd | 0.163 [0.125, 0.206] | 0.130 [0.109, 0.161] | 0.200 [0.173, 0.227] |
| R2_F050 | 0.551 [0.522, 0.580] | 0.437 [0.391, 0.486] | 0.151 [0.134, 0.169] |
| R2_G005 | 0.896 [0.860, 0.927] | 0.819 [0.762, 0.866] | 0.113 [0.103, 0.124] |
| probe_uniform | 0.451 [0.400, 0.498] | 0.228 [0.179, 0.292] | 0.169 [0.153, 0.185] |
| probe_perm_SDY | 0.163 [0.125, 0.206] | 0.130 [0.109, 0.161] | 0.200 [0.173, 0.227] |
| probe_perm_YSD | 0.780 [0.733, 0.822] | 0.637 [0.564, 0.703] | 0.583 [0.559, 0.607] |
| probe_perm_YDS | 0.223 [0.182, 0.269] | 0.130 [0.110, 0.156] | 0.200 [0.172, 0.229] |
| probe_perm_DSY | 0.281 [0.233, 0.327] | 0.143 [0.120, 0.172] | 0.547 [0.529, 0.565] |
| probe_perm_DYS | 0.838 [0.798, 0.873] | 0.706 [0.634, 0.766] | 0.119 [0.102, 0.136] |
| RF:R1:A | 0.799 [0.757, 0.841] | 0.664 [0.592, 0.726] | 0.111 [0.096, 0.126] |
| RF:R1:PF | 0.735 [0.686, 0.782] | 0.564 [0.487, 0.642] | 0.132 [0.117, 0.148] |
| RF:R1:F100 | 0.792 [0.747, 0.833] | 0.650 [0.578, 0.716] | 0.113 [0.099, 0.128] |
| RF:R2:F100 | 0.606 [0.564, 0.651] | 0.251 [0.211, 0.303] | 0.170 [0.151, 0.190] |
| RF:R1:D100 | 0.790 [0.743, 0.831] | 0.650 [0.578, 0.716] | 0.113 [0.099, 0.128] |
| RF:R2:D100 | 0.596 [0.551, 0.641] | 0.243 [0.205, 0.293] | 0.172 [0.153, 0.193] |
| RF:R1:F050 | 0.717 [0.677, 0.757] | 0.505 [0.435, 0.574] | 0.137 [0.121, 0.153] |
| RF:R2:F050 | 0.656 [0.621, 0.693] | 0.381 [0.328, 0.437] | 0.154 [0.136, 0.172] |
| RF:R1:G05 | 0.726 [0.682, 0.771] | 0.528 [0.456, 0.600] | 0.133 [0.118, 0.148] |
| RF:R2:G05 | 0.719 [0.673, 0.763] | 0.509 [0.434, 0.582] | 0.151 [0.138, 0.165] |

### 6.6 Sensitivity and specificity at the train-selected thresholds (`threshold_metrics.csv`)

These are the mean ± SD over the 25 repeat × seed blocks. Each patient uses their own outer fold's threshold (REF's in R2). No intervals.

| arm | `thr_spec80` sens | `thr_spec80` spec | `thr_wacc` sens | `thr_wacc` spec |
|---|---|---|---|---|
| REF | 0.855 ± 0.011 | 0.819 ± 0.010 | 0.804 ± 0.025 | 0.892 ± 0.017 |
| R1_SW_full | 0.852 ± 0.014 | 0.814 ± 0.007 | 0.801 ± 0.016 | 0.887 ± 0.013 |
| R1_SW_sd | 0.863 ± 0.013 | 0.818 ± 0.007 | 0.808 ± 0.026 | 0.888 ± 0.017 |
| R1_F050 | 0.738 ± 0.022 | 0.814 ± 0.013 | 0.668 ± 0.031 | 0.893 ± 0.021 |
| R1_G005 | 0.828 ± 0.017 | 0.815 ± 0.012 | 0.777 ± 0.028 | 0.881 ± 0.025 |
| PF | 0.656 ± 0.011 | 0.794 ± 0.010 | 0.632 ± 0.022 | 0.827 ± 0.025 |
| R2_SW_full | 0.010 ± 0.006 | 0.988 ± 0.005 | 0.004 ± 0.004 | 0.994 ± 0.004 |
| R2_SW_sd | 0.010 ± 0.007 | 0.993 ± 0.003 | 0.004 ± 0.004 | 0.997 ± 0.002 |
| R2_F050 | 0.322 ± 0.047 | 0.933 ± 0.009 | 0.268 ± 0.050 | 0.966 ± 0.008 |
| R2_G005 | 0.857 ± 0.013 | 0.747 ± 0.022 | 0.802 ± 0.030 | 0.849 ± 0.026 |
| probe_uniform | 0.137 ± 0.092 | 0.882 ± 0.100 | 0.036 ± 0.033 | 0.978 ± 0.034 |
| probe_perm_SDY | 0.010 ± 0.007 | 0.993 ± 0.003 | 0.004 ± 0.004 | 0.997 ± 0.002 |
| probe_perm_YSD | 0.995 ± 0.007 | 0.016 ± 0.015 | 0.987 ± 0.012 | 0.044 ± 0.032 |
| probe_perm_YDS | 0.004 ± 0.009 | 0.990 ± 0.013 | 0.001 ± 0.002 | 0.996 ± 0.006 |
| probe_perm_DSY | 0.764 ± 0.070 | 0.035 ± 0.028 | 0.657 ± 0.076 | 0.088 ± 0.053 |
| probe_perm_DYS | 0.374 ± 0.066 | 0.975 ± 0.016 | 0.265 ± 0.060 | 0.990 ± 0.007 |

### 6.7 Training epochs (`epochs.csv`; cap 30, patience 6)

| arm | fits | best epoch, median [Q1, Q3] | epochs run, median | fits at the 30-epoch cap | fit seconds, total |
|---|---|---|---|---|---|
| REF | 375 | 13 [8, 17] | 20 | 42 | 26,949 |
| R1_SW_full | 375 | 10 [6, 15] | 17 | 11 | 23,503 |
| R1_SW_sd | 375 | 11 [8, 17] | 18 | 26 | 27,403 |
| R1_F050 | 375 | 16 [11, 21] | 23 | 77 | 29,314 |
| R1_G005 | 375 | 12 [8, 15] | 19 | 22 | 24,825 |
| PF | 375 | 16 [12, 23] | 23 | 98 | 28,386 |

In all, 276 of 2,250 fits (12.3 %) reached the cap.

### 6.8 Pre-registered directional predictions (section 4.4)

The protocol registers no decision rule for P1–P6 beyond the labels above. The relevant CNN estimates are listed next to
each prediction.

| prediction | CNN estimate |
|---|---|
| P1: REF > PF | upside 0.128 [0.090, 0.166] |
| P2: retrained SW_full loss ≈ 0, 90 % CI inside ±0.03 | 0.013, 90 % [0.006, 0.020] (inside ±0.03) |
| P3: deployed SW_full loss > 0.03, and deployed below PF | 0.752 [0.685, 0.815]; PF − R2_SW_full 0.624 [0.552, 0.695], `below_pf_claim` True |
| P4: D050 > 0 | 0.289 [0.248, 0.330] |
| P5: R1_SW_sd ≈ REF | loss −0.0001 [−0.0026, 0.0022], 90 % [−0.0022, 0.0018] |
| P6: G005 retrained loss > 0 (Phase-6 RF 0.073) | 0.010 [0.001, 0.018] |

### 6.9 Figure

`results/figures/p7c_main.png` shows the seed-mean AUROC with 95 % CIs per arm, for the CNN and for RF stft. The 0.65
floor and chance level are marked.

## 7. Compute, interruptions and amendments

### 7.1 Interruptions and resumes

These are recorded in `results/logs/p7c_run_resumes.log`, with markers in `results/logs/p7c_run.log`. After every
interruption:
- completed fits and job files were reused only after checksum verification (209 "fit reused" lines and 65 "job result"
  lines; 282 lines in total);
- no partial file was found, and nothing was moved aside.

| # | when | what happened | state afterwards |
|---|---|---|---|
| 1 | 2026-12-02, after job 4/750 (958 s into the segment) | the run process ended with the Claude Code session that started it; no exit line | 17 fits (REF 13, R1_SW_full 4), no partial checkpoint; resumed 2026-12-02T22:14:51 with the same script |
| 2 | 2026-12-02T22:44, after 13 logged jobs (1,765 s into the segment) | ended with the Claude Code session (tmux server gone; no reboot) | 46 fits (REF 15, R1_SW_full 15, R1_SW_sd 13, R1_F050 3); resumed 2026-12-24T04:00:35. A launchd launch failed under macOS privacy protection before reading any file, then the same script was relaunched from Terminal |
| 3 | about 2026-12-24T04:15, after 19 jobs (843 s into the segment) | the researcher closed all Terminal windows (KeyboardInterrupt in the parent and all 4 workers) | 61/61 fits and 19/19 job files verified (`state_verify_20261224T042149.csv`); P7C-A2; resumed 04:28:08 under A2 |
| 4 | 2026-12-24 about 04:48, after 27 jobs (908 s into the segment) | out of memory under A2 (8 long-lived workers); the researcher rebooted the Mac | 85/85 fits and 27/27 job files verified (`state_verify_20261224T050137.csv`); the A2 start command was withdrawn; memory diagnosed; P7C-A3; resumed 05:33:11 under A3 |
| – | 2026-12-24T05:33:11 → done | final segment under P7C-A3 (8 slots, one fresh process per fit and per scoring task, memory guard) | all 750 jobs done in 23,488 s; exit 0; 0 memory-guard events |

Every run segment used the same fit settings: the settings hash stored with every fit is the SHA-256 of the A1 lock.
Under A2 and A3, G-A2 and G-A3 showed that completed fits reproduce exactly.

### 7.2 Amendments

None of the three amendments came after any outcome.

- **P7C-A1** (2026-12-02, before any control fit or real-data input; `aae2bb8`, tag `protocol-phase7c-prereg-a1`):
  - gate G-TWIN for the positive control;
  - the composite replication rule (a)–(d) with REPLICATED / PARTIALLY REPLICATED / NOT REPLICATED / DESCRIPTIVE ONLY,
    applied identically to RF;
  - the `below_pf_claim` rule;
  - clarification that the controls use r = 0.
- **P7C-A2** (2026-12-24, compute only; during the run, before any outcome; `5cd42b3`, tag `protocol-phase7c-prereg-a2`):
  - one shared read-only memory-mapped log-mel cache (3,007/3,007 recordings byte-identical, `cache_verify.csv`);
  - workers 4 → 8;
  - gate G-A2 (8/8 exact).
- **P7C-A3** (2026-12-24, compute only; during the run, before any outcome; `475fea1`, tag `protocol-phase7c-prereg-a3`).
  - Measured cause:
    - one long-lived process's footprint grew 0.31 → 32.52 GiB over 5 fits, in the CPU heap, scaling with distinct
      batch shapes;
    - MPS allocations stayed at about 1 / 2.1–2.4 GiB (`mem_diag*.csv`).
  - Changes:
    - one fresh process per fit and per scoring task;
    - `gc` + `torch.mps.empty_cache` after every epoch, through the optional `after_epoch` hook (a test shows identical
      weights with and without it);
    - a memory guard (swap growth > 4 GB or available memory < 6 GB → pause; exit with code 3 after 10 min);
    - slots = min(8, floor(30 GB / 3.32 GB measured peak)) = 8 (`peak_a3.csv`);
    - gate G-A3 (32/32 exact; flat memory).

### 7.3 Compute used (`compute_summary.csv`)

- **Machine:** Apple M5 Pro, MPS, torch 2.15.0 (`configs/environment_deep.txt`).
- **Fits:** all 2,250 ran on MPS, with 2,250 distinct state checksums and 45,631 epochs in total.
  - Recorded per-fit training time sums to 160,380 s, about 44.6 process-hours spread over 4–8 concurrent processes.
  - That is 3.51 s per epoch per process, as recorded under concurrency.
- **Final A3 segment:**
  - 2,250 fit tasks (the 85 earlier fits were checksum-verified and reused) and 750 scoring tasks, all with exit code 0;
  - task time totals: 170,366 s for fits and 17,115 s for scoring;
  - peak physical footprint per task: fits max 4.00 GB, median 3.43 GB; scoring max 2.51 GB, median 2.13 GB;
  - swap at task end was always 0, and available memory at task end never fell below 17.24 GB;
  - wall time 23,488 s (6.5 h).
- **Earlier segments:** 958 + 1,765 + 843 + 908 s up to their last logged jobs. Time after the last logged job of each
  interrupted segment is not recorded.
- **Compute overrun against the registered estimate** (section 6: a 9.4 h upper bound for fits, < 12 h in total):
  - the fits alone took 6.5 h of wall time in the final segment, plus the earlier segments;
  - the run segments span 2026-12-02 to 2026-12-24; nothing ran between 2026-12-02T22:44 and 2026-12-24T04:00;
  - the benchmark predicted 0.93 s per epoch for a single process and 0.50 s effective with 4 workers, on synthetic
    data.
- **Outputs:** the prediction file has 349,600 rows (SHA-256 `a946af80…49bfa67`); 2,250 checkpoint checksums are
  committed.

### 7.4 Run notes (deviations and events)

1. **Worker count.** Section 9 of the protocol says NPROC = 4. A2 changed it to 8, and A3 to 8 fresh-process slots. These
   are compute-only amendments.
2. **`scripts/p7c_compute_summary.py`** was written after the run, to source the compute numbers in 7.3. It reads only
   saved run outputs, computes no outcome, and is not part of the lock.
3. **The RF D050 CI in protocol section 1** is quoted as [0.040, 0.083]. The committed Phase-7A value is
   [0.03948, 0.08258], reproduced here exactly (section 1 above).
4. **`probe_perm_SDY` and R2_SW_sd** are the same mask assignment for REF models, so their outputs are identical
   (6.3).
5. **Interpretation limits** (protocol section 10) apply unchanged:
   - the data are the same as in Phases 5–7A, so this is architectural, not independent, replication;
   - the swaps are global, known relabellings;
   - the model is forced to pool by phase;
   - the intervals are conditional on the fitted models, folds, eligibility and five seeds, and do not cover retraining
     randomness;
   - calibration and threshold metrics have no intervals;
   - the scope is CirCor only, murmur detection and not diagnosis.
