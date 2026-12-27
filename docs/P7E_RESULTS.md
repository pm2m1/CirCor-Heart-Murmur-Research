# P7E_RESULTS: open CirCor questions E1–E6

> **Read with [P7E_ADDENDUM.md](P7E_ADDENDUM.md)**, which corrects wording and four prose numbers of this document after the
> independent audit ([P7E_AUDIT.md](P7E_AUDIT.md)) and discloses that the E1, E2, E3, E5 and E6 outputs were on disk when
> the analysis script was last edited. The text below is unchanged.

**Governing protocol:** `docs/PROTOCOL_PHASE7E.md` with amendment P7E-A1 (`docs/PROTOCOL_PHASE7E_A1.md`); tag
**`protocol-phase7e-prereg-a1`** (commit `30fad23`), lock `configs/protocol_phase7e_lock_a1.sha256`. The original tag
`protocol-phase7e-prereg` (`57c1e04`) and lock `configs/protocol_phase7e_lock.sha256` are unchanged; the A1 lock covers them.
Every Phase-7E script verifies both locks before it reads any parameter (`scripts/p7e_common.py`). Run authorised by
`APPROVE PHASE 7E RUN` on 2026-12-24; everything below was produced on 2026-12-24.

**Scope.** The same CirCor data as Phases 5–7C (874 patients, 816 linked subjects, 3,007 recordings, frozen folds, 5
repeats). Nothing here is independent replication or clinical validation. E1–E4 use RF on stft features; E5 uses the saved
Phase-7C REF CNN checkpoints (inference only); E6 is exploratory and post hoc. Each result is reported with its registered
label only; nulls and inconclusive results are reported in the same way as positive ones.

## Summary of registered verdicts

| question | registered quantity | estimate [95 % CI]; 90 % CI | registered verdict |
|---|---|---|---|
| E1 primary | Present − Absent mean column disagreement | −0.010 [−0.036, 0.018]; [−0.032, 0.014] | **inconclusive**; the 95 % CI does not exclude 0 |
| E1 leakage 1 | quality-only RF AUROC | 0.678 [0.629, 0.728]; [0.637, 0.721] | lower 95 % bound > 0.60: **segmentation behaviour itself carries label information** (see the caveat in section 2) |
| E1 leakage 2 | AUROC(A) − AUROC(A on high-agreement recordings), evaluation set | 0.019 [−0.045, 0.081]; [−0.034, 0.070] | **not inflated** (lower 95 % bound not > 0.03); difference label "no significant difference" |
| E2 | deployed-loss slope, high − low heart-rate tertile, 4 arms | all four 90 % CIs cross 0 and exceed ±0.03 | every arm **inconclusive**; verdict **inconclusive** (anticipated in the protocol) |
| E3 | retrained L(0.5) − L(0.2) | −0.080 [−0.118, −0.038]; [−0.112, −0.046] | **supported** (90 % upper bound < 0) |
| E4 | calibration and operating point | descriptive | no label (deployed swaps lose mostly sensitivity) |
| E5 primary | RF − CNN deployed loss at f = 0.1 | 0.099 [0.058, 0.141]; [0.063, 0.134] | **RF loss exceeds CNN loss by more than the margin**; equivalence not shown |
| E6 | simple baselines | exploratory | no label |

## 1. Gates and reproducibility

All gates passed; no gate failed at any point. The run stopped once before starting, because the registered G-CODEPATH
gate could not be checked as written (section 8), which led to amendment P7E-A1.

| gate | result |
|---|---|
| G-LOCK | pass: A1 lock (9 files) and original lock (5 files) verified by every script |
| G-FROZEN | pass: 973 frozen inputs (823 original manifest + 150 A1 manifest) equal their SHA-256 before use |
| G-FOLDS | pass: folds SHA-256 equals the JSON |
| G1 | pass: rebuilt detectors equal `results/logs/e4_models`, max \|diff\| 0 over 25 folds |
| G-LABELS | pass: 9,684,283 explicit checks in `scripts/p7e_build.py`: selection masks equal the 7C cache; masked A, SW_sd, SW_full and G f = 0.05 labels equal the 7C cache exactly; T_r (0 fallback rows), Phase-6 offsets and residual agreement equal the Phase-6 shift log; shift invariants for the new arms; identical missingness in every set |
| G-CODEPATH part 1 (A1) | pass: 150/150 rebuilt files (`P6G05k{101..505}_stft`, `P6G40k303_stft`, 25 folds) byte-identical to the Phase-6 files on disk, whose hashes were recorded in `configs/protocol_phase7e_inputs_a1.sha256` first |
| G-CODEPATH parts 2–3 (A1) | pass: 12/12 retrained units (G05 k101 r0 f0, k202 r1 f1, k303 r2 f2, k404 r3 f3, k505 r4 f4; G40 k303 r4 f0; RF and SMO) reproduce the committed `p6_r1_predictions.csv` scores, `thr_spec80` and `thr_wacc` exactly (max \|diff\| 0) |
| G-CODEPATH part 4 (A1) | pass: 50/50 rebuilt `P6A_stft` and `P6SWsd_stft` files equal `results/tables/p7/p6_feature_reference.sha256` |
| G-R2ZERO | pass: R2 with test arm A reproduces committed R1 Arm A scores and thresholds exactly in 25/25 folds |
| G-REPRO | pass: `P7Ems28k101_stft`, repeat 0, fold 0, rerun in a separate directory reproduces scores and thresholds exactly |
| G-E5 | pass: at zero shift (`pp:A`) and at f = 0.05 (`pp:G005k`), 21,850/21,850 rows each equal the frozen 7C REF and R2_G005 scores (max \|diff\| 0.0 ≤ 1e-6) with identical input SHA-256; every REF state SHA-256 equals `checkpoint_hashes.sha256` |
| G-KEYS | pass: 362 model × regime × arm × seed blocks, each 874 patients × 5 repeats with keys, subject and y equal to the folds file |
| G-FLOOR (recorded) | pass: Arm A AUROC 0.7995 [0.7567, 0.8413], equal to `results/tables/p6/auroc.csv` |

Analysis-script gate table (`results/tables/p7e/gates.csv`):

| gate | passed | detail |
|---|---|---|
| G-LOCK | pass | configs/protocol_phase7e_lock_a1.sha256 and the original lock verified |
| G-FROZEN | pass | 973 frozen inputs equal the manifests |
| run gates (gate_weka.csv) | pass | 3 rows, all passed |
| run gates (gate_e5.csv) | pass | 2 rows, all passed |
| run gates (gate_codepath_bytes.csv) | pass | 200 rows, all passed |
| run gates (gate_codepath_retrain.csv) | pass | 12 rows, all passed |
| G1 (build) | pass | max \|diff\| 0 over 25 folds |
| G-LABELS (build) | pass | 9684283 explicit checks passed in scripts/p7e_build.py |
| G-KEYS | pass | 362 model x regime x arm x seed blocks: 874 patients x 5 repeats, keys / subject / y equal the folds file (0 bad: []) |
| G-BOOT | pass | 2000 resamples, all finite |
| G-FLOOR | pass | Arm A AUROC 0.7995 [0.7567, 0.8413] (recorded; >= 0.65) |
| G-RF-REPRO | pass | Arm A AUROC equals results/tables/p6/auroc.csv (0.7994855512) |

**Run record.** No interruption.
- Build: `NPROC=10 .venv/bin/python scripts/p7e_build.py`, 299 s.
- WEKA: `scripts/p7e_weka.py`. Gates: 48 + 25 jobs. R1: 2,300 jobs in 166 s. G-REPRO: 4 jobs. R2: 500 jobs in 33 s.
- E5: `.venv-deep/bin/python scripts/p7e_e5.py`, 125 tasks in 537 s. Each task ran in a fresh process with the P7C-A3
  memory guard, 8 slots, MPS. Every task exited with code 0. The guard never paused (largest task footprint 2.6 GB;
  available memory never below 22.0 GB; `results/tables/p7e/e5_task_memory.csv`).
- E6: `scripts/p7e_e6.py`, 25 folds in parallel, about 53 s per fold. The log repeats one scikit-learn FutureWarning
  3,200 times: the `penalty` argument is deprecated in 1.8, and L2 is the default either way. There is no convergence
  warning.
- Analysis: `scripts/p7e_analyze.py`. Its first run stopped with a `KeyError` in the E4 section, after every gate had
  passed: my code read the calibration result as `slope`/`intercept`, but `p7_estimands.calibration` returns
  `cal_slope`/`cal_intercept`. I corrected the key names and reran the whole analysis. No gate, input or estimand changed.
- Compute estimate at registration: about 0.4 h excluding E6 and the analysis. Measured: about 0.3 h including E6.

## 2. E1: class-dependent segmentation error

**Registered rule:** margin 0.01, symmetric. "Worse" if the lower 95 % bound > 0.01; "better" if the upper bound < −0.01;
"no class difference" if the 95 % CI lies inside (−0.01, 0.01); otherwise "inconclusive". Whether the CI excludes 0 is
always stated.

**Primary result.** Present − Absent mean column disagreement = −0.0096 [−0.0364, 0.0178] (90 % [−0.0318, 0.0141]).
- Verdict: **inconclusive**. The 95 % CI does not exclude 0.
- Recordings: 616 Present and 2,390 Absent. One recording without a reference label (`50782_MV_1`) is excluded.
- Mean disagreement: 0.258 (Present) and 0.267 (Absent).

**Known beforehand** (Phase 7A audit, onset-based, one decode per recording):
- matched onset disagreement +0.0014 [0.0005, 0.0034] of a cycle;
- fewer Present recordings with ≥ 1 unmatched onset: −6.4 pp [−11.7, −1.0];
- unmatched onsets −1.6 pp [−3.3, +0.3].

Here (5 decodes per recording), the point estimates for Present recordings are lower on every secondary measure, all
descriptive; the first interval includes 0:
- unmatched-onset share −0.022 [−0.045, 0.003];
- S1↔S2 swap rate −0.014 [−0.020, −0.008];
- systole↔diastole swap rate −0.015 [−0.025, −0.004].

| quantity | estimate [95 % CI] | 90 % CI | resamples without the group |
|---|---|---|---|
| column disagreement Present | 0.258 [0.235, 0.283] | [0.238, 0.278] | 0 |
| column disagreement Absent | 0.267 [0.255, 0.280] | [0.257, 0.278] | 0 |
| column disagreement Present - Absent | -0.010 [-0.036, 0.018] | [-0.032, 0.014] | 0 |
| unmatched onsets Present | 0.090 [0.069, 0.112] | [0.073, 0.109] | 0 |
| unmatched onsets Absent | 0.112 [0.102, 0.122] | [0.103, 0.121] | 0 |
| unmatched onsets Present - Absent | -0.022 [-0.045, 0.003] | [-0.042, -0.002] | 0 |
| S1-S2 swap rate Present | 0.019 [0.014, 0.024] | [0.015, 0.023] | 0 |
| S1-S2 swap rate Absent | 0.033 [0.030, 0.036] | [0.030, 0.035] | 0 |
| S1-S2 swap rate Present - Absent | -0.014 [-0.020, -0.008] | [-0.019, -0.009] | 0 |
| sys-dia swap rate Present | 0.038 [0.029, 0.047] | [0.031, 0.046] | 0 |
| sys-dia swap rate Absent | 0.053 [0.048, 0.057] | [0.049, 0.056] | 0 |
| sys-dia swap rate Present - Absent | -0.015 [-0.024, -0.004] | [-0.023, -0.006] | 0 |
| disagreement grade I/VI (no diastolic murmur) - Absent | 0.012 [-0.026, 0.051] | [-0.020, 0.044] | 0 |
| disagreement grade II/VI (no diastolic murmur) - Absent | -0.062 [-0.103, -0.016] | [-0.099, -0.025] | 0 |
| disagreement grade III/VI (no diastolic murmur) - Absent | -0.020 [-0.056, 0.019] | [-0.052, 0.012] | 0 |
| disagreement timing holosystolic - Absent | -0.000 [-0.034, 0.036] | [-0.028, 0.028] | 0 |
| disagreement timing early/mid/late - Absent | -0.019 [-0.056, 0.023] | [-0.049, 0.017] | 0 |
| disagreement Present - Absent within age=Neonate | -0.049 [-0.239, 0.204] | [-0.199, 0.088] | 742 |
| disagreement Present - Absent within age=Infant | -0.087 [-0.171, 0.006] | [-0.159, -0.011] | 0 |
| disagreement Present - Absent within age=Child | -0.003 [-0.031, 0.026] | [-0.026, 0.022] | 0 |
| disagreement Present - Absent within age=Adolescent | -0.046 [-0.102, 0.014] | [-0.094, 0.005] | 0 |
| disagreement Present - Absent within tertile=low | 0.013 [-0.032, 0.056] | [-0.023, 0.049] | 0 |
| disagreement Present - Absent within tertile=mid | -0.018 [-0.050, 0.018] | [-0.045, 0.010] | 0 |
| disagreement Present - Absent within tertile=high | -0.005 [-0.063, 0.054] | [-0.055, 0.047] | 0 |
| disagreement Present - Absent within campaign=CC2014 | -0.004 [-0.046, 0.040] | [-0.040, 0.032] | 0 |
| disagreement Present - Absent within campaign=CC2015 | -0.014 [-0.046, 0.020] | [-0.041, 0.016] | 0 |

Group sizes (recordings, patients):

| group | recordings | patients |
|---|---|---|
| Present (all) | 616 | 179 |
| Absent (all) | 2390 | 695 |
| grade I/VI (no diastolic murmur) | 312 | 102 |
| grade II/VI (no diastolic murmur) | 107 | 27 |
| grade III/VI (no diastolic murmur) | 181 | 45 |
| timing holosystolic | 340 | 101 |
| timing early/mid/late | 272 | 77 |
| age=Neonate Present/Absent | 2/6 | 1/4 |
| age=Infant Present/Absent | 54/168 | 25/76 |
| age=Child Present/Absent | 480/1810 | 132/495 |
| age=Adolescent Present/Absent | 60/190 | 16/53 |
| tertile=low Present/Absent | 227/790 | 64/232 |
| tertile=mid Present/Absent | 232/830 | 63/226 |
| tertile=high Present/Absent | 157/770 | 52/237 |
| campaign=CC2014 Present/Absent | 214/987 | 63/302 |
| campaign=CC2015 Present/Absent | 402/1403 | 116/393 |

**Leakage test 1 (quality-only model).** RF on the 11 registered reference-free quality signals (`P7EQ_stft`): AUROC 0.678
[0.629, 0.728] (90 % [0.637, 0.721]).
- The lower 95 % bound is above 0.60. Registered meaning: **segmentation behaviour itself carries label information.**
- Caveat stated at registration: heart rate (q3, q4) is associated with age, and age with murmur prevalence, so this result
  alone does not show a segmentation artefact.
- **Added after lock, before any 7E outcome (descriptive):** without the two heart-rate signals (`P7EQnoHR_stft`, 9
  signals), AUROC 0.671 [0.622, 0.721] (90 % [0.629, 0.714]). This does not change the registered verdict.

**Leakage test 2 (high-agreement recordings).**
- High-agreement subset: 697 of 3,007 recordings (mean column disagreement ≤ 0.10).
- **Added after lock, before any 7E outcome:** the evaluation set (patients with ≥ 1 subset recording) holds **380 patients:
  62 Present and 318 Absent** (of 179 and 695 overall).
- On this set: Arm A 0.753 [0.669, 0.831]; `P7EAhq` 0.734 [0.656, 0.805].
- Loss = 0.019 [−0.045, 0.081] (90 % [−0.034, 0.070]). The lower 95 % bound is not above 0.03, so **segmentation error is
  not shown to inflate the result**.
- Difference label: "no significant difference". The 90 % CI exceeds ±0.03, so equivalence is not shown either.
- The set is small: 62 Present patients, and Arm A's AUROC is lower on it than on all patients.

## 3. E2: is the tolerance fixed in milliseconds or in fraction of the cycle?

**Registered rule:** slope = deployed loss (high-HR tertile) − deployed loss (low-HR tertile). "Rising" if the lower 90 %
bound > 0; "falling" if the upper bound < 0; "flat" if the 90 % CI lies inside ±0.03; otherwise "inconclusive". Verdicts:
"tolerance scales with the cycle" if both G arms are flat and both ms arms rising; "tolerance fixed in ms" if both ms arms
are flat and both G arms falling.

**Result.** All four deployed slopes are **inconclusive**, so the verdict is **inconclusive**:
- G005: −0.007, 90 % [−0.074, 0.061];
- G010: +0.022, [−0.064, 0.108];
- 32 ms: +0.044, [−0.024, 0.109];
- 56 ms: +0.045, [−0.040, 0.132].

The protocol stated in advance that this was likely: each tertile has 289–296 patients, with 64, 63 and 52 Present (low,
mid, high). The 28 ms arm is realised as 32 ms (4 columns). Retrained slopes are descriptive and also inconclusive.

| arm | regime | loss low | loss mid | loss high | slope high - low [95 % CI] | 90 % CI | label |
|---|---|---|---|---|---|---|---|
| G005 | R2 | 0.091 [0.020, 0.157] | 0.064 [0.011, 0.117] | 0.084 [0.043, 0.126] | -0.007 [-0.086, 0.075] | [-0.074, 0.061] | inconclusive |
| G005 | R1 | 0.092 [0.025, 0.156] | 0.047 [-0.001, 0.097] | 0.076 [0.036, 0.117] | -0.016 [-0.094, 0.064] | [-0.082, 0.050] | inconclusive (descriptive) |
| G010 | R2 | 0.140 [0.060, 0.223] | 0.134 [0.069, 0.200] | 0.162 [0.093, 0.229] | 0.022 [-0.083, 0.129] | [-0.064, 0.108] | inconclusive |
| G010 | R1 | 0.130 [0.056, 0.200] | 0.064 [0.010, 0.119] | 0.111 [0.061, 0.162] | -0.019 [-0.109, 0.071] | [-0.093, 0.057] | inconclusive (descriptive) |
| ms28 | R2 | 0.084 [0.023, 0.142] | 0.064 [0.005, 0.122] | 0.128 [0.078, 0.178] | 0.044 [-0.033, 0.122] | [-0.024, 0.109] | inconclusive |
| ms28 | R1 | 0.091 [0.032, 0.150] | 0.039 [-0.011, 0.089] | 0.075 [0.038, 0.114] | -0.016 [-0.087, 0.052] | [-0.076, 0.042] | inconclusive (descriptive) |
| ms56 | R2 | 0.164 [0.090, 0.238] | 0.151 [0.077, 0.226] | 0.209 [0.138, 0.283] | 0.045 [-0.056, 0.151] | [-0.040, 0.132] | inconclusive |
| ms56 | R1 | 0.113 [0.041, 0.179] | 0.074 [0.019, 0.130] | 0.134 [0.063, 0.202] | 0.022 [-0.079, 0.122] | [-0.061, 0.106] | inconclusive (descriptive) |

Tertile class counts: low 296 patients (64 Present, 232 Absent), 50.7–96.8 bpm; mid 289 (63, 226), 97.1–113.6 bpm; high 289
(52, 237), 115.4–159.6 bpm. The high tertile has more infants (52 vs 34 and 15). Nothing was known beforehand: no E2
quantity had been computed before registration.

## 4. E3: the dip at f = 0.4

**Registered rule:** "supported" if the retrained L(0.5) − L(0.2) has a 90 % upper bound < 0. The deployed curve is
descriptive.

**Result.** Retrained L(0.5) − L(0.2) = −0.080 [−0.118, −0.038] (90 % [−0.112, −0.046]): **supported**. The retrained
loss falls as the systole/diastole swap overlap rises from 0.056 (f = 0.2) to 0.640 (f = 0.5).
- **Known beforehand:** f = 0.2 and 0.4 were known for both regimes (Phase 6). Only f = 0.3 and 0.5 are new.
- The prompt's prediction for the deployed curve was removed at registration because it conflicted with those known values.
- The deployed loss also falls, descriptively: 0.278 at f = 0.2, 0.257 at 0.3, 0.156 at 0.4, 0.152 at 0.5.
- An overlap of 0.64 is a partial resemblance to a swap, not equivalence.

| f | sd24 overlap | known before 7E | retrained loss [95 % CI] | deployed loss [95 % CI] |
|---|---|---|---|---|
| 0.02 | 0.000 | yes | 0.016 [0.005, 0.027] | 0.010 [0.001, 0.020] |
| 0.05 | 0.000 | yes | 0.073 [0.042, 0.104] | 0.081 [0.047, 0.113] |
| 0.1 | 0.000 | yes | 0.106 [0.072, 0.144] | 0.145 [0.103, 0.186] |
| 0.2 | 0.056 | yes | 0.180 [0.133, 0.225] | 0.278 [0.231, 0.328] |
| 0.3 | 0.306 | **new** | 0.168 [0.124, 0.211] | 0.257 [0.204, 0.312] |
| 0.4 | 0.546 | yes | 0.118 [0.076, 0.162] | 0.156 [0.113, 0.201] |
| 0.5 | 0.640 | **new** | 0.100 [0.058, 0.142] | 0.152 [0.101, 0.201] |
| SW_sd | 1 (definition) | yes | 0.009 [-0.011, 0.030] | 0.203 [0.145, 0.257] |

**Descriptive: closer to the matching SW_sd loss at f = 0.5 than at f = 0.2?**
- Retrained: |L(0.5) − L_SWsd| − |L(0.2) − L_SWsd| = −0.080 (90 % [−0.112, −0.046]). Yes, closer.
  - The retrained SW_sd loss (0.009) lies below both curve points in every resample, so this equals the primary
    difference.
- Deployed: −0.023 (90 % [−0.102, 0.060]). The point estimate is closer, but the interval includes 0.

## 5. E4: calibration and clinical operating point (committed predictions only; descriptive)

Phase 7A's F at p = 0.5 is by design identical to Phase-6 SW_half: both use the same seed strings, and Phase 7A gate G-HALF
confirmed it. Their rows therefore coincide. F at p = 1 is SW_full.

| arm | brier | calibration slope | calibration intercept | ECE (10 bins) |
|---|---|---|---|---|
| A | 0.111 | 1.16 | -0.052 | 0.031 |
| PF | 0.132 | 1.283 | -0.041 | 0.055 |
| SWsd R1 | 0.113 | 1.166 | -0.05 | 0.033 |
| SWsd R2 | 0.172 | 0.309 | 0.269 | 0.086 |
| SWfull R1 (= F p=1) | 0.113 | 1.162 | -0.043 | 0.028 |
| SWfull R2 (= F p=1) | 0.17 | 0.369 | 0.273 | 0.077 |
| SWhalf R1 | 0.137 | 1.123 | -0.05 | 0.033 |
| SWhalf R2 | 0.154 | 0.626 | 0.209 | 0.062 |
| F p=0.1 R1 | 0.119 | 1.119 | -0.057 | 0.032 |
| F p=0.1 R2 | 0.118 | 1.068 | 0.001 | 0.028 |
| F p=0.25 R1 | 0.13 | 1.09 | -0.054 | 0.03 |
| F p=0.25 R2 | 0.131 | 0.923 | 0.087 | 0.037 |
| F p=0.5 R1 | 0.137 | 1.123 | -0.05 | 0.033 |
| F p=0.5 R2 | 0.154 | 0.626 | 0.209 | 0.062 |
| F p=0.75 R1 | 0.13 | 1.125 | -0.046 | 0.031 |
| F p=0.75 R2 | 0.17 | 0.385 | 0.278 | 0.083 |
| F p=0.9 R1 | 0.121 | 1.154 | -0.05 | 0.029 |
| F p=0.9 R2 | 0.171 | 0.344 | 0.282 | 0.083 |

| arm | threshold | sensitivity | specificity | Δ sensitivity vs A [95 %] | Δ specificity vs A [95 %] |
|---|---|---|---|---|---|
| A | thr_spec80 | 0.637 | 0.81 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| A | thr_wacc | 0.622 | 0.804 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| PF | thr_spec80 | 0.555 | 0.809 | -0.082 [-0.158, 0.001] | -0.001 [-0.033, 0.030] |
| PF | thr_wacc | 0.575 | 0.755 | -0.047 [-0.115, 0.026] | -0.049 [-0.080, -0.019] |
| SWsd R1 | thr_spec80 | 0.639 | 0.806 | 0.002 [-0.029, 0.033] | -0.004 [-0.019, 0.011] |
| SWsd R1 | thr_wacc | 0.632 | 0.784 | 0.010 [-0.026, 0.045] | -0.020 [-0.037, -0.004] |
| SWsd R2 | thr_spec80 | 0.323 | 0.766 | -0.314 [-0.396, -0.228] | -0.045 [-0.080, -0.009] |
| SWsd R2 | thr_wacc | 0.312 | 0.773 | -0.311 [-0.390, -0.228] | -0.031 [-0.066, 0.001] |
| SWfull R1 (= F p=1) | thr_spec80 | 0.647 | 0.808 | 0.010 [-0.021, 0.043] | -0.003 [-0.019, 0.014] |
| SWfull R1 (= F p=1) | thr_wacc | 0.628 | 0.811 | 0.006 [-0.027, 0.038] | 0.007 [-0.010, 0.023] |
| SWfull R2 (= F p=1) | thr_spec80 | 0.321 | 0.774 | -0.316 [-0.400, -0.227] | -0.037 [-0.073, -0.002] |
| SWfull R2 (= F p=1) | thr_wacc | 0.32 | 0.776 | -0.303 [-0.384, -0.219] | -0.029 [-0.063, 0.004] |
| SWhalf R1 | thr_spec80 | 0.472 | 0.806 | -0.165 [-0.216, -0.115] | -0.004 [-0.027, 0.019] |
| SWhalf R1 | thr_wacc | 0.733 | 0.519 | 0.111 [0.066, 0.158] | -0.286 [-0.311, -0.261] |
| SWhalf R2 | thr_spec80 | 0.39 | 0.788 | -0.247 [-0.302, -0.189] | -0.022 [-0.043, -0.002] |
| SWhalf R2 | thr_wacc | 0.381 | 0.788 | -0.241 [-0.291, -0.186] | -0.016 [-0.036, 0.003] |
| F p=0.1 R1 | thr_spec80 | 0.578 | 0.809 | -0.059 [-0.081, -0.038] | -0.002 [-0.012, 0.009] |
| F p=0.1 R1 | thr_wacc | 0.632 | 0.739 | 0.009 [-0.013, 0.033] | -0.065 [-0.077, -0.054] |
| F p=0.1 R2 | thr_spec80 | 0.597 | 0.807 | -0.040 [-0.057, -0.024] | -0.004 [-0.011, 0.004] |
| F p=0.1 R2 | thr_wacc | 0.584 | 0.803 | -0.038 [-0.053, -0.024] | -0.001 [-0.009, 0.005] |
| F p=0.25 R1 | thr_spec80 | 0.522 | 0.807 | -0.115 [-0.152, -0.079] | -0.003 [-0.021, 0.015] |
| F p=0.25 R1 | thr_wacc | 0.69 | 0.608 | 0.067 [0.034, 0.102] | -0.196 [-0.216, -0.177] |
| F p=0.25 R2 | thr_spec80 | 0.528 | 0.8 | -0.108 [-0.144, -0.072] | -0.011 [-0.024, 0.003] |
| F p=0.25 R2 | thr_wacc | 0.516 | 0.8 | -0.106 [-0.137, -0.074] | -0.004 [-0.017, 0.008] |
| F p=0.5 R1 | thr_spec80 | 0.472 | 0.806 | -0.165 [-0.216, -0.115] | -0.004 [-0.027, 0.019] |
| F p=0.5 R1 | thr_wacc | 0.733 | 0.519 | 0.111 [0.066, 0.158] | -0.286 [-0.311, -0.261] |
| F p=0.5 R2 | thr_spec80 | 0.39 | 0.788 | -0.247 [-0.302, -0.189] | -0.022 [-0.043, -0.002] |
| F p=0.5 R2 | thr_wacc | 0.381 | 0.788 | -0.241 [-0.291, -0.186] | -0.016 [-0.036, 0.003] |
| F p=0.75 R1 | thr_spec80 | 0.51 | 0.812 | -0.127 [-0.167, -0.088] | 0.002 [-0.018, 0.022] |
| F p=0.75 R1 | thr_wacc | 0.675 | 0.611 | 0.053 [0.012, 0.094] | -0.193 [-0.216, -0.171] |
| F p=0.75 R2 | thr_spec80 | 0.302 | 0.781 | -0.335 [-0.407, -0.256] | -0.029 [-0.057, -0.001] |
| F p=0.75 R2 | thr_wacc | 0.311 | 0.781 | -0.311 [-0.378, -0.238] | -0.023 [-0.050, 0.003] |
| F p=0.9 R1 | thr_spec80 | 0.583 | 0.81 | -0.054 [-0.087, -0.022] | -0.000 [-0.017, 0.016] |
| F p=0.9 R1 | thr_wacc | 0.635 | 0.743 | 0.013 [-0.018, 0.042] | -0.062 [-0.078, -0.045] |
| F p=0.9 R2 | thr_spec80 | 0.298 | 0.776 | -0.339 [-0.419, -0.254] | -0.034 [-0.067, -0.003] |
| F p=0.9 R2 | thr_wacc | 0.307 | 0.777 | -0.315 [-0.389, -0.235] | -0.027 [-0.059, 0.002] |

**Key descriptive question: missed murmurs or false alarms?** Deployed convention mismatches fail mainly by **missing
murmurs**.
- At the specificity-80 threshold, sensitivity falls by:
  - 0.314 [0.228, 0.396] for deployed SW_sd;
  - 0.316 [0.227, 0.400] for deployed SW_full;
  - 0.247 [0.189, 0.302] for deployed SW_half;
  - 0.30–0.34 for deployed F at p ≥ 0.75.
- Specificity falls by only 0.02–0.05.
- Deployed swaps are also less well calibrated: slope 0.31–0.63 vs 1.16 for A; ECE 0.06–0.09 vs 0.03.
- Retrained arms keep A's calibration (slopes 1.09–1.17).
- At `thr_wacc`, the retrained SW_half / F p ≤ 0.75 models trade sensitivity for specificity (e.g. SW_half R1:
  +0.111 sensitivity, −0.286 specificity). That threshold is selected on inner folds whose labels are mixed.

## 6. E5: does the timing tolerance hold for the CNN? (RF and CNN side by side)

**Registered rule:** primary = paired RF − CNN difference in deployed loss at f = 0.1, with the Phase-7A difference labels
(margin 0.03) and the equivalence label. **Known beforehand:** f = 0.05 (7C; addendum section 3): CNN 0.011
[0.004, 0.018], RF 0.081 [0.047, 0.113].

**Result.** RF − CNN at f = 0.1 = 0.099 [0.058, 0.141] (90 % [0.063, 0.134]): **RF loss exceeds CNN loss by more than
the margin**; equivalence not shown.

Realised shift: the median over outer-test recording × repeat rows of |d_r| × 8 ms, with d_r = max(1, round(f T_r)) for the
graded arms. The fixed arms are 32 ms (registered as 28 ms; 4 columns) and 56 ms (7 columns).

| arm | realised shift, median (ms) | RF loss [95 %] | CNN loss [95 %] | RF - CNN [95 %] | RF - CNN 90 % | RF AUROC - RF PF [95 %] | CNN AUROC - CNN PF [95 %] |
|---|---|---|---|---|---|---|---|
| G f = 0.02 | 8 | 0.010 [0.001, 0.020] | 0.001 [-0.002, 0.004] | 0.010 [-0.000, 0.019] | [0.001, 0.018] | 0.054 [0.005, 0.101] | 0.127 [0.089, 0.165] |
| G f = 0.05 | 32 | 0.081 [0.047, 0.113] | 0.011 [0.004, 0.018] | 0.070 [0.036, 0.101] | [0.042, 0.096] | -0.016 [-0.068, 0.036] | 0.117 [0.080, 0.154] |
| G f = 0.1 | 56 | 0.145 [0.103, 0.186] | 0.046 [0.022, 0.069] | 0.099 [0.058, 0.141] | [0.063, 0.134] | -0.080 [-0.133, -0.028] | 0.082 [0.045, 0.120] |
| G f = 0.2 | 112 | 0.278 [0.231, 0.328] | 0.225 [0.183, 0.266] | 0.052 [0.001, 0.105] | [0.010, 0.098] | -0.213 [-0.269, -0.156] | -0.097 [-0.147, -0.047] |
| G f = 0.3 | 168 | 0.257 [0.204, 0.312] | 0.589 [0.530, 0.643] | -0.332 [-0.382, -0.279] | [-0.374, -0.290] | -0.192 [-0.252, -0.134] | -0.461 [-0.532, -0.393] |
| G f = 0.4 | 224 | 0.156 [0.113, 0.201] | 0.685 [0.618, 0.748] | -0.530 [-0.600, -0.454] | [-0.591, -0.466] | -0.091 [-0.141, -0.039] | -0.557 [-0.627, -0.484] |
| G f = 0.5 | 280 | 0.152 [0.101, 0.201] | 0.713 [0.646, 0.775] | -0.561 [-0.631, -0.488] | [-0.623, -0.497] | -0.087 [-0.144, -0.026] | -0.584 [-0.656, -0.511] |
| 32 ms (registered as 28 ms) | 32 | 0.091 [0.056, 0.126] | 0.013 [0.004, 0.024] | 0.077 [0.043, 0.108] | [0.049, 0.104] | -0.026 [-0.079, 0.026] | 0.115 [0.077, 0.152] |
| 56 ms | 56 | 0.173 [0.131, 0.215] | 0.053 [0.030, 0.078] | 0.120 [0.079, 0.160] | [0.085, 0.154] | -0.108 [-0.163, -0.053] | 0.075 [0.037, 0.111] |

90 % CIs of each loss:

| arm | model | loss 90 % CI |
|---|---|---|
| G02 | RF | [0.002, 0.018] |
| G02 | CNN | [-0.002, 0.003] |
| G05 | RF | [0.052, 0.108] |
| G05 | CNN | [0.005, 0.017] |
| G10 | RF | [0.110, 0.181] |
| G10 | CNN | [0.026, 0.066] |
| G20 | RF | [0.238, 0.321] |
| G20 | CNN | [0.189, 0.260] |
| G30 | RF | [0.213, 0.303] |
| G30 | CNN | [0.540, 0.637] |
| G40 | RF | [0.120, 0.194] |
| G40 | CNN | [0.630, 0.737] |
| G50 | RF | [0.109, 0.194] |
| G50 | CNN | [0.657, 0.767] |
| ms28 | RF | [0.063, 0.119] |
| ms28 | CNN | [0.005, 0.022] |
| ms56 | RF | [0.137, 0.208] |
| ms56 | CNN | [0.033, 0.075] |

**Per model.**
- Largest tested graded shift with an equivalent deployed loss (90 % CI inside ±0.03): **RF f = 0.02; CNN f = 0.05**.
- Smallest tested graded shift where AUROC − phase-free has a 95 % upper bound < 0: **RF f = 0.1; CNN f = 0.2**.
- Fixed shifts:
  - CNN: 32 ms is equivalent; 56 ms is not equivalent (0.053) and not below its phase-free model.
  - RF: 32 ms is neither equivalent nor below PF; 56 ms is below PF.

**Pattern.** The direction reverses at larger shifts.
- Up to f = 0.2 (median 112 ms) and at both fixed shifts, the CNN's deployed loss is smaller than the RF's.
- From f = 0.3 (168 ms), the CNN's loss is much larger: RF − CNN −0.332 at 0.3, −0.530 at 0.4, −0.561 at 0.5.
- At those levels the CNN's AUROC falls below 0.5 (0.317, 0.221, 0.194). max(AUROC, 1 − AUROC) is 0.683, 0.779 and
  0.806 (section 7).
- This is a reversed ranking, as for the deployed swaps in 7C. It is not lost information.

## 7. Every deployed arm and model: AUROC, max(AUROC, 1 − AUROC), AUROC − matching phase-free model

Phase-free models: RF PF = `P7PF_stft` (R1); CNN PF = 7C `PF` (5 seeds). The E6 baselines have no phase-free model of their
own; their differences against both phase-free models are in section 8.

| model | deployed arm | AUROC [95 %] | max(AUROC, 1 - AUROC) [95 %] | AUROC - matching PF [95 %] |
|---|---|---|---|---|
| RF | R2 SWsd | 0.596 [0.551, 0.641] | 0.596 [0.551, 0.641] | -0.138 [-0.192, -0.082] |
| RF | R2 SWfull | 0.606 [0.564, 0.651] | 0.606 [0.564, 0.651] | -0.129 [-0.181, -0.075] |
| RF | R2 SWhalf (= F p=0.5, Phase 6) | 0.656 [0.621, 0.693] | 0.656 [0.621, 0.693] | -0.079 [-0.123, -0.033] |
| RF | R2 F p=0.1 (Phase 7A) | 0.777 [0.736, 0.817] | 0.777 [0.736, 0.817] | 0.042 [-0.005, 0.089] |
| RF | R2 F p=0.25 (Phase 7A) | 0.738 [0.703, 0.774] | 0.738 [0.703, 0.774] | 0.004 [-0.040, 0.048] |
| RF | R2 F p=0.5 (Phase 7A) | 0.656 [0.621, 0.693] | 0.656 [0.621, 0.693] | -0.079 [-0.123, -0.033] |
| RF | R2 F p=0.75 (Phase 7A) | 0.609 [0.573, 0.648] | 0.609 [0.573, 0.648] | -0.125 [-0.173, -0.075] |
| RF | R2 F p=0.9 (Phase 7A) | 0.602 [0.562, 0.644] | 0.602 [0.562, 0.644] | -0.133 [-0.182, -0.081] |
| RF | R2 G f=0.02 | 0.789 [0.746, 0.830] | 0.789 [0.746, 0.830] | 0.054 [0.005, 0.101] |
| RF | R2 G f=0.05 | 0.719 [0.673, 0.763] | 0.719 [0.673, 0.763] | -0.016 [-0.068, 0.036] |
| RF | R2 G f=0.1 | 0.655 [0.615, 0.694] | 0.655 [0.615, 0.694] | -0.080 [-0.133, -0.028] |
| RF | R2 G f=0.2 | 0.522 [0.488, 0.554] | 0.522 [0.501, 0.554] | -0.213 [-0.269, -0.156] |
| RF | R2 G f=0.3 | 0.542 [0.505, 0.579] | 0.542 [0.507, 0.579] | -0.192 [-0.252, -0.134] |
| RF | R2 G f=0.4 | 0.644 [0.602, 0.686] | 0.644 [0.602, 0.686] | -0.091 [-0.141, -0.039] |
| RF | R2 G f=0.5 | 0.648 [0.598, 0.696] | 0.648 [0.598, 0.696] | -0.087 [-0.144, -0.026] |
| RF | R2 32 ms | 0.709 [0.664, 0.751] | 0.709 [0.664, 0.751] | -0.026 [-0.079, 0.026] |
| RF | R2 56 ms | 0.626 [0.584, 0.668] | 0.626 [0.584, 0.668] | -0.108 [-0.163, -0.053] |
| CNN | R2 SWsd | 0.163 [0.125, 0.206] | 0.837 [0.794, 0.875] | -0.615 [-0.686, -0.541] |
| CNN | R2 SWfull | 0.154 [0.115, 0.197] | 0.846 [0.803, 0.885] | -0.624 [-0.695, -0.552] |
| CNN | R2 F p=0.5 | 0.551 [0.522, 0.580] | 0.551 [0.522, 0.580] | -0.228 [-0.274, -0.180] |
| CNN | R2 G f=0.05 (7C) | 0.896 [0.860, 0.927] | 0.896 [0.860, 0.927] | 0.117 [0.080, 0.154] |
| CNN | R2 G f=0.02 (E5) | 0.906 [0.869, 0.937] | 0.906 [0.869, 0.937] | 0.127 [0.089, 0.165] |
| CNN | R2 G f=0.1 (E5) | 0.860 [0.825, 0.891] | 0.860 [0.825, 0.891] | 0.082 [0.045, 0.120] |
| CNN | R2 G f=0.2 (E5) | 0.681 [0.643, 0.720] | 0.681 [0.643, 0.720] | -0.097 [-0.147, -0.047] |
| CNN | R2 G f=0.3 (E5) | 0.317 [0.279, 0.354] | 0.683 [0.646, 0.721] | -0.461 [-0.532, -0.393] |
| CNN | R2 G f=0.4 (E5) | 0.221 [0.179, 0.266] | 0.779 [0.734, 0.821] | -0.557 [-0.627, -0.484] |
| CNN | R2 G f=0.5 (E5) | 0.194 [0.153, 0.239] | 0.806 [0.761, 0.847] | -0.584 [-0.656, -0.511] |
| CNN | R2 32 ms (E5) | 0.893 [0.858, 0.923] | 0.893 [0.858, 0.923] | 0.115 [0.077, 0.152] |
| CNN | R2 56 ms (E5) | 0.853 [0.817, 0.888] | 0.853 [0.817, 0.888] | 0.075 [0.037, 0.111] |
| E6 linear (exploratory) | R2 SWsd | 0.162 [0.122, 0.205] | 0.838 [0.795, 0.878] | no phase-free model of its own |
| E6 contrast (exploratory) | SWsd (unfitted) | 0.139 [0.103, 0.178] | 0.861 [0.822, 0.897] | no phase-free model of its own |
| E6 linear (exploratory) | R2 SWfull | 0.149 [0.112, 0.191] | 0.851 [0.809, 0.888] | no phase-free model of its own |
| E6 contrast (exploratory) | SWfull (unfitted) | 0.139 [0.103, 0.178] | 0.861 [0.822, 0.897] | no phase-free model of its own |
| E6 linear (exploratory) | R2 F p=0.5 | 0.583 [0.549, 0.614] | 0.583 [0.549, 0.614] | no phase-free model of its own |
| E6 contrast (exploratory) | F p=0.5 (unfitted) | 0.490 [0.464, 0.515] | 0.510 [0.501, 0.536] | no phase-free model of its own |
| E6 linear (exploratory) | R2 G f=0.02 | 0.901 [0.864, 0.933] | 0.901 [0.864, 0.933] | no phase-free model of its own |
| E6 contrast (exploratory) | G f=0.02 (unfitted) | 0.861 [0.821, 0.897] | 0.861 [0.821, 0.897] | no phase-free model of its own |
| E6 linear (exploratory) | R2 G f=0.05 | 0.890 [0.854, 0.923] | 0.890 [0.854, 0.923] | no phase-free model of its own |
| E6 contrast (exploratory) | G f=0.05 (unfitted) | 0.851 [0.813, 0.886] | 0.851 [0.813, 0.886] | no phase-free model of its own |
| E6 linear (exploratory) | R2 G f=0.1 | 0.863 [0.826, 0.896] | 0.863 [0.826, 0.896] | no phase-free model of its own |
| E6 contrast (exploratory) | G f=0.1 (unfitted) | 0.826 [0.786, 0.863] | 0.826 [0.786, 0.863] | no phase-free model of its own |
| E6 linear (exploratory) | R2 G f=0.2 | 0.710 [0.670, 0.751] | 0.710 [0.670, 0.751] | no phase-free model of its own |
| E6 contrast (exploratory) | G f=0.2 (unfitted) | 0.665 [0.632, 0.700] | 0.665 [0.632, 0.700] | no phase-free model of its own |
| E6 linear (exploratory) | R2 G f=0.3 | 0.374 [0.340, 0.410] | 0.626 [0.590, 0.660] | no phase-free model of its own |
| E6 contrast (exploratory) | G f=0.3 (unfitted) | 0.316 [0.279, 0.354] | 0.684 [0.646, 0.721] | no phase-free model of its own |
| E6 linear (exploratory) | R2 G f=0.4 | 0.222 [0.181, 0.264] | 0.778 [0.736, 0.819] | no phase-free model of its own |
| E6 contrast (exploratory) | G f=0.4 (unfitted) | 0.213 [0.171, 0.256] | 0.787 [0.744, 0.829] | no phase-free model of its own |
| E6 linear (exploratory) | R2 G f=0.5 | 0.184 [0.142, 0.228] | 0.816 [0.772, 0.858] | no phase-free model of its own |
| E6 contrast (exploratory) | G f=0.5 (unfitted) | 0.186 [0.145, 0.231] | 0.814 [0.769, 0.855] | no phase-free model of its own |
| E6 linear (exploratory) | R2 32 ms | 0.887 [0.851, 0.919] | 0.887 [0.851, 0.919] | no phase-free model of its own |
| E6 contrast (exploratory) | 32 ms (unfitted) | 0.845 [0.806, 0.882] | 0.845 [0.806, 0.882] | no phase-free model of its own |
| E6 linear (exploratory) | R2 56 ms | 0.846 [0.806, 0.883] | 0.846 [0.806, 0.883] | no phase-free model of its own |
| E6 contrast (exploratory) | 56 ms (unfitted) | 0.804 [0.763, 0.846] | 0.804 [0.763, 0.846] | no phase-free model of its own |

## 8. E6: how much is explained by one simple contrast? (EXPLORATORY, POST HOC)

**Status.** The 7C audit values (contrast ≈ 0.859, linear ≈ 0.894) were seen before registration, so E6 is exploratory and
carries no confirmatory label. I (Claude Code) set the contrast definition and the C grid in Part 1; the researcher kept
them as locked.

| kind | model | vs / arm | estimate [95 %] | 90 % |
|---|---|---|---|---|
| auroc | contrast |  | 0.861 [0.822, 0.897] | [0.829, 0.892] |
| difference | contrast | RF A | 0.062 [0.027, 0.097] | [0.032, 0.091] |
| difference | contrast | CNN REF | -0.045 [-0.075, -0.014] | [-0.069, -0.021] |
| difference | contrast | RF PF | 0.127 [0.079, 0.176] | [0.085, 0.169] |
| difference | contrast | CNN PF | 0.083 [0.036, 0.127] | [0.046, 0.120] |
| auroc | linear |  | 0.902 [0.865, 0.934] | [0.872, 0.930] |
| difference | linear | RF A | 0.103 [0.069, 0.138] | [0.074, 0.132] |
| difference | linear | CNN REF | -0.004 [-0.020, 0.012] | [-0.017, 0.009] |
| difference | linear | RF PF | 0.168 [0.122, 0.216] | [0.129, 0.206] |
| difference | linear | CNN PF | 0.124 [0.087, 0.161] | [0.093, 0.155] |
| auroc_R1 | linear | SWsd | 0.902 [0.865, 0.934] | [0.872, 0.930] |
| auroc_R1 | linear | SWfull | 0.897 [0.858, 0.930] | [0.866, 0.925] |
| auroc_R1 | linear | F p=0.5 | 0.806 [0.762, 0.847] | [0.770, 0.840] |

- With correct phases, the unfitted systole − diastole log-mel contrast reaches AUROC 0.861 [0.822, 0.897] (audit: 0.859).
  The linear model reaches 0.902 [0.865, 0.934] (audit: 0.894).
- Compared with the RF (0.799): +0.062 [0.027, 0.097] for the contrast and +0.103 [0.069, 0.138] for the linear model.
  Compared with the CNN: −0.045 [−0.075, −0.014] and −0.004 [−0.020, 0.012].
- C selected for the correct-phase model: 0.1 in most folds, 1.0 in the rest.
- Under deployed swaps both baselines reverse, as the CNN does (section 7): SW_sd 0.139 (contrast) and 0.162 (linear), with
  max(AUROC, 1 − AUROC) 0.861 and 0.838.
- Retrained on swapped labels, the linear model recovers fully (SW_sd 0.902, SW_full 0.897). The features are the same
  per-phase means in another order.
- **Descriptive (why the RF scores below a single contrast).** On the same patients, eligibility and E4q selection, the RF
  sees 16 stft bands summarised by 34 statistics per phase, aggregated by patient [median, max]. The baselines see 32
  log-mel bands, phase means and a patient mean. The RF was not changed or retuned. These differences are listed, not
  tested.

## 9. Deviations, amendment and additions

1. **Amendment P7E-A1** (before any 7E outcome). The registered G-CODEPATH reference file never contained the G sets. The
   gate was replaced by byte identity with the Phase-6 files on disk (hashes recorded first), exact reproduction of
   committed Phase-6 R1 scores and thresholds (one G05 set per seed, one f = 0.4 set), and the committed P6A/P6SWsd
   reference. No analysis, arm, seed or decision rule changed.
2. **Two descriptive additions requested with the run approval** (labelled "added after lock, before any 7E outcome"):
   - the quality-only AUROC without the heart-rate signals (section 2);
   - the Present and Absent patient counts of the high-agreement evaluation set (section 2).
3. **Registration deviations from the prompt** (protocol section 10, unchanged):
   - E3 overlap restricted to systole/diastole columns;
   - E3 deployed prediction removed;
   - 28 ms realised as 32 ms;
   - patient-level heart-rate tertiles;
   - researcher-set decision rules;
   - retrained E1 leakage test 2.
4. **Implementation readings not spelled out in the protocol**, fixed in code before any outcome:
   - E1 leakage test 2 uses Arm A's R1 runner unchanged. Patients without a high-agreement recording enter training as
     all-missing rows, as Arm A's one ineligible patient does. The evaluation set is the patients with ≥ 1 high-agreement
     recording (380), whatever their eligibility in a given repeat.
   - E1 timing split: "early, mid or late" is pooled into one group (1 patient had late-systolic timing).
   - E5 "largest / smallest tested shift" is computed over the graded levels; the fixed-ms arms are reported separately.
   - E6 patients without an eligible recording get the training-patient mean contrast (contrast) or the training
     prevalence (linear).
5. **Analysis-script fix** (section 1): wrong calibration key names. Corrected and the analysis rerun; no gate involved.

## 10. Interpretation limits (as registered)

- Same data as Phases 5–7C; this is not clinical validation.
- The reference segmentation is not independent ground truth: it is automatic output reviewed by physiologists, and the
  LR-HSMM was trained on such labels.
- Heart rate comes from the automatic labels (partly circular) and is confounded with age.
- Shifts and swaps are global, known relabellings.
- Intervals are conditional on the fitted models, folds and seeds.
- E4 and E6 are descriptive or exploratory. Scope: murmur detection on CirCor.

## Files

- Scripts:
  - `scripts/p7e_common.py`, `p7e_build.py`, `p7e_weka.py`, `p7e_e5.py`, `p7e_e6.py`, `p7e_analyze.py`,
    `p7e_report_tables.py` (renders this document from `scripts/p7e_results_template.md`, filling its tables from the
    saved outputs).
- Predictions:
  - `results/predictions/p7e_r1_predictions.csv.gz`, `p7e_r2_predictions.csv.gz`, `p7e_e5_predictions.csv.gz`,
    `p7e_e6_predictions.csv.gz`.
- Tables (`results/tables/p7e/`):
  - gate tables: `gates.csv`, `gate_codepath_bytes.csv`, `gate_codepath_retrain.csv`, `gate_weka.csv`, `gate_e5.csv`;
  - `build_folds.csv`, `e1_rows.csv.gz`, `hq_recordings.csv`, `e1_primary.csv`, `e1_counts.csv`, `e2_slopes.csv`,
    `e3_curve.csv`, `e4_calibration_threshold.csv`, `e5_curves.csv`, `e6_baselines.csv`, `deployed_arms.csv`,
    `contrasts.csv`, `auroc.csv`, `summary.json`, `e5_task_memory.csv`, `report_tables.md`.
- Logs (`results/logs/`):
  - `p7e_build.log`, `p7e_weka.log`, `p7e_e5.log`, `p7e_e6.log`, `p7e_analysis.log`.
- Kept out of the repository (`data/interim/p7e/`):
  - feature files, lab0, E5 job files, task logs.
