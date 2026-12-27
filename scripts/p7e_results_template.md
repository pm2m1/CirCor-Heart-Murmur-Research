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

{{gates_analysis}}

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

{{e1}}

Group sizes (recordings, patients):

{{e1_counts}}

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

{{e2}}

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

{{e3}}

**Descriptive: closer to the matching SW_sd loss at f = 0.5 than at f = 0.2?**
- Retrained: |L(0.5) − L_SWsd| − |L(0.2) − L_SWsd| = −0.080 (90 % [−0.112, −0.046]). Yes, closer.
  - The retrained SW_sd loss (0.009) lies below both curve points in every resample, so this equals the primary
    difference.
- Deployed: −0.023 (90 % [−0.102, 0.060]). The point estimate is closer, but the interval includes 0.

## 5. E4: calibration and clinical operating point (committed predictions only; descriptive)

Phase 7A's F at p = 0.5 is by design identical to Phase-6 SW_half: both use the same seed strings, and Phase 7A gate G-HALF
confirmed it. Their rows therefore coincide. F at p = 1 is SW_full.

{{e4_cal}}

{{e4_thr}}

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

{{e5}}

90 % CIs of each loss:

{{e5_loss90}}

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

{{deployed}}

## 8. E6: how much is explained by one simple contrast? (EXPLORATORY, POST HOC)

**Status.** The 7C audit values (contrast ≈ 0.859, linear ≈ 0.894) were seen before registration, so E6 is exploratory and
carries no confirmatory label. I (Claude Code) set the contrast definition and the C grid in Part 1; the researcher kept
them as locked.

{{e6}}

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
