# P7A_RESULTS — Phase 7A: mixing cardiac-phase conventions, retrained vs deployed

**Governing protocol:** `docs/PROTOCOL_PHASE7A.md` with amendment P7A-A1, tag **`protocol-phase7a-prereg-a1`** (commit
`380a3ce`), lock `configs/protocol_phase7a_lock_a1.sha256` (verified by `scripts/p7_run.py`, `scripts/p7_weka_cross.py`
and `scripts/p7_analyze.py` before they read any parameter). The original tag `protocol-phase7a-prereg` and its lock are
unchanged. Audit: `docs/P7_AUDIT.md`; literature ledger: `docs/P7_LITERATURE_LEDGER.md`.

**Status.** Prospectively specified follow-up on CirCor data already analysed in Phases 1–6 (same patients, folds and
pipeline). It is not independent replication, nothing here is clinically validated, and the Phase-5 and Phase-6
conclusions stand as written.

Every number below comes from `scripts/p7_analyze.py` → `results/tables/p7/{gate,auroc,contrasts,curves,per_seed,
pf_contrasts,threshold_metrics,calibration,coverage,pair_types}.csv`, `results/logs/p7_analysis.json` (log
`results/logs/p7_analysis.log`). Build: `scripts/p7_run.py` (`results/logs/p7_build.log`, `results/logs/p7_build_folds.csv`,
`results/tables/p7/{mix_log,support_audit,gate_bytes}.csv`, `results/tables/p7/p7_feature_hashes.sha256`). WEKA R1:
`scripts/06_run_patient_level_weka.py p7_r1 …` (`results/logs/run_p7_r1.log`; `results/predictions/p7_r1_predictions.csv`,
891,480 rows = 102 sets × 2 classifiers × 5 repeats × 874 patients; 20,400 jobs in 923 s). R2: `scripts/p7_weka_cross.py`
(`results/logs/run_p7_r2.log`; `results/predictions/p7_r2_predictions.csv`, 891,480 rows; 5,100 jobs in 452 s).

## Gates (all pass)

| gate | result |
|---|---|
| G-LOCK | governing lock verified by every Phase-7A script |
| G1 detectors vs `results/logs/e4_models` | pass, 25/25 folds, max abs diff 0.0 |
| G-F0 / G-F50 / G-F100 / G-D100: rebuilt feature files vs Phase 6 | pass, byte-identical: 50/50 (A), 250/250 (dose 0.5 = SW_half_k, every seed), 50/50 (F at 1 = SW_full), 50/50 (D at 1 = SW_sd) |
| Invariants and G-PF (`p7_run.py`) | pass, 12,553,799 explicit checks: one selection mask; nested subsets for every seed; dose-0.5 subset = Phase-6 SW_half flags in every recording-fold row; family labels = swap of `lab0` iff selected; swaps involutive with permuted counts; D support = A support; non-empty phases; finite features; identical missingness; PF support and PF features byte-identical under A, F-swapped and D-swapped labels (every set's labels equal one of these three) |
| **G-HALF** (P7A-A1): dose 0.5 reproduces Phase-6 SW_half | pass: R1 and R2 predictions of `P7F050k<seed>_<rep>` equal `P6SWhalfk<seed>_<rep>` for all 5 seeds, stft and wpd, RF and SMO: max score / `thr_spec80` / `thr_wacc` difference 0.0 (also the deterministic training-reproducibility check) |
| G-R2: R2 test arm A vs `P6A` R1 | pass, stft and wpd, differences exactly 0 |
| G-KEYS | pass, 408 set × classifier × regime blocks: 874 patients × 5 repeats, identical keys, subject and y, no missing or duplicate key |
| G-P6: Phase-6 arms reproduce `results/tables/p6/auroc.csv` | pass, max |Δ| (AUROC and 95 % CI bounds) ≤ 1e-12 |

Coverage: 14,938 of 15,035 outer-test recording rows have features (99.4 %; 16–25 recordings without features per fold,
identical in every set); 2,993 of 3,007 recordings are eligible in at least one repeat; 874 patients in every set.

## Primary and replication (RF, stft; 874 patients, 816 subjects; 2,000 joint subject resamples, seed 2)

D(p) = deployed loss − retrained loss = mean_k AUROC_R1(arm_{p,k}) − mean_k AUROC_R2(arm_{p,k}); losses relative to Arm A.

| endpoint | Δ | 95 % CI | 90 % CI | label |
|---|---|---|---|---|
| **Primary MD_F** = mean of D_F over the new doses 0.1, 0.25, 0.75, 0.9 (P7A-A1; dose 0.5 excluded because it was already observed) | **+0.0712** | **[+0.0499, +0.0912]** | [+0.0540, +0.0884] | **deployed loss exceeds retrained loss by more than the margin** (equivalence not shown) |
| Replication D_F(0.5) — **replication of existing Phase-6 evidence** (SW_half; Phase-6 point estimates 0.1434 − 0.0827) | +0.0607 | [+0.0395, +0.0826] | [+0.0434, +0.0794] | deployed loss exceeds retrained loss by more than the margin |
| Secondary ID_F (registered trapezoid over 0.1–0.9, weights 3/32, 1/4, 5/16, 1/4, 3/32; labels for information) | +0.0651 | [+0.0460, +0.0836] | [+0.0494, +0.0807] | deployed loss exceeds retrained loss by more than the margin |

The primary average is carried by the high doses: per dose, D_F is −0.006 [−0.012, 0.000] at 0.1 and +0.002 [−0.010,
+0.013] at 0.25 (deployed ≈ retrained), then +0.123 [0.085, 0.158] at 0.75 and +0.166 [0.119, 0.211] at 0.9. No
per-dose significance claim is made.

## Dose curves (RF, stft; loss = AUROC(A) − mean over 5 seeds; 95 % CI, and 95 % simultaneous band over the six doses)

**Family F — full swap (S1↔S2, systole↔diastole; 0.5 and 1 already observed in Phase 6)**

| dose | 0.1 | 0.25 | 0.5 (observed) | 0.75 | 0.9 | 1 (observed) |
|---|---|---|---|---|---|---|
| R1 retrained loss | 0.028 [0.016, 0.040] | 0.059 [0.035, 0.083] | 0.083 [0.051, 0.115] | 0.067 [0.039, 0.095] | 0.031 [0.008, 0.054] | 0.008 [−0.016, 0.030] |
| R1 simultaneous band | [0.013, 0.043] | [0.029, 0.090] | [0.041, 0.124] | [0.032, 0.103] | [0.002, 0.060] | [−0.021, 0.036] |
| R2 deployed loss | 0.022 [0.013, 0.032] | 0.061 [0.039, 0.083] | 0.143 [0.106, 0.177] | 0.190 [0.140, 0.236] | 0.198 [0.143, 0.247] | 0.194 [0.134, 0.247] |
| R2 simultaneous band | [0.011, 0.034] | [0.035, 0.088] | [0.101, 0.186] | [0.132, 0.248] | [0.134, 0.261] | [0.127, 0.261] |
| D_F = R2 − R1 | −0.006 [−0.012, 0.000] | +0.002 [−0.010, 0.013] | +0.061 [0.039, 0.083] | +0.123 [0.085, 0.158] | +0.166 [0.119, 0.211] | +0.186 [0.130, 0.239] |

**Family D — systole↔diastole only (support unchanged; same recordings swapped; 1 already observed)**

| dose | 0.1 | 0.25 | 0.5 | 0.75 | 0.9 | 1 (observed) |
|---|---|---|---|---|---|---|
| R1 retrained loss | 0.029 [0.018, 0.042] | 0.061 [0.037, 0.085] | 0.086 [0.055, 0.119] | 0.070 [0.044, 0.097] | 0.034 [0.013, 0.055] | 0.009 [−0.011, 0.030] |
| R2 deployed loss | 0.023 [0.014, 0.033] | 0.064 [0.042, 0.086] | 0.149 [0.113, 0.185] | 0.197 [0.148, 0.243] | 0.204 [0.150, 0.256] | 0.203 [0.145, 0.257] |
| D_D = R2 − R1 | −0.006 [−0.013, 0.000] | +0.003 [−0.009, 0.015] | +0.063 [0.041, 0.086] | +0.127 [0.090, 0.163] | +0.170 [0.122, 0.217] | +0.194 [0.137, 0.246] |

Simultaneous bands for every curve, classifier and representation: `curves.csv`. SD of the per-seed losses: 0.005–0.016
(`per_seed.csv`).

![Phase-7A dose response](../results/figures/p7_dose_response.png)

`results/figures/p7_dose_response.png`: loss vs dose, R1 (blue) and R2 (orange), RF stft, families F (left) and D (right);
bars 95 % CI, shading 95 % simultaneous band; filled markers new doses, hollow markers already observed in Phase 6; grey
band ±0.03.

**Locked shape summaries (secondary, 95 % CI).**
* Retrained loss peaks at intermediate inconsistency: H_R1,F = trapezoid mean over 0.1–0.9 minus the endpoint average =
  +0.059 [0.038, 0.081] (H_R1,D +0.061 [0.039, 0.083]); largest point estimate at p = 0.5 (descriptive), falling back to
  ≈ 0 at p = 1 (a consistent convention is learnable, as in Phase 6).
* Deployed loss grows with the dose and then levels off: G_R2,F = L_R2(0.9) − L_R2(0.1) = +0.175 [0.125, 0.221]
  (G_R2,D +0.181 [0.132, 0.228]); point estimates 0.190–0.198 from p = 0.75 to 1.
* Below p ≈ 0.25 the two regimes are indistinguishable (D_F within ±0.013 at 0.1 and 0.25).

**Support mechanism (F vs D, same recordings swapped).** MD_F − MD_D = −0.002 [−0.009, +0.004]; IL_R1,F − IL_R1,D = −0.002
[−0.009, +0.004]; IL_R2,F − IL_R2,D = −0.005 [−0.012, +0.002]. Exchanging S1 and S2 support on top of the
systole↔diastole relabelling adds no measurable loss in either regime; the effect is carried by the systole/diastole
relabelling.

## Phase-free baseline PF (34 whole-signal statistics on the selected, labelled audio; identical in every set)

PF AUROC (RF stft) 0.735 [0.686, 0.782] (W_stft, whole recording, descriptive: 0.751; Phase-5 C: 0.649). A − PF = +0.065
[+0.015, +0.113]: correctly labelled phases add discrimination beyond the same audio pooled without phases.

| AUROC(set) − AUROC(PF), RF stft | 0.1 | 0.25 | 0.5 | 0.75 | 0.9 | 1 |
|---|---|---|---|---|---|---|
| F, R1 retrained | +0.037 [−0.011, 0.084] | +0.005 [−0.039, 0.051] | −0.018 [−0.063, 0.028] | −0.003 [−0.046, 0.044] | +0.034 [−0.009, 0.077] | +0.057 [0.011, 0.104] |
| F, R2 deployed | +0.042 [−0.005, 0.089] | +0.004 [−0.040, 0.048] | −0.079 [−0.123, −0.033] | −0.125 [−0.174, −0.075] | −0.133 [−0.182, −0.081] | −0.129 [−0.181, −0.075] |
| D, R1 retrained | +0.035 [−0.012, 0.081] | +0.004 [−0.041, 0.050] | −0.021 [−0.066, 0.027] | −0.005 [−0.050, 0.040] | +0.031 [−0.013, 0.076] | +0.055 [0.007, 0.102] |
| D, R2 deployed | +0.042 [−0.005, 0.088] | +0.001 [−0.043, 0.045] | −0.085 [−0.129, −0.038] | −0.132 [−0.181, −0.080] | −0.139 [−0.190, −0.086] | −0.138 [−0.192, −0.082] |

Retrained on mixed conventions (0.25–0.75), the phase-aware model is no better than PF (intervals include 0); deployed on
half or more swapped recordings it falls 0.08–0.14 below PF.

## Other metrics (RF stft; descriptive)

* AUPRC (prevalence 0.205): A 0.664, PF 0.564; F at 0.5 R1 0.505 / R2 0.381; F at 0.9 R1 0.608 / R2 0.247. Brier: A 0.111,
  PF 0.132; F at 0.9 R2 0.172 (`auroc.csv`, with CIs).
* Sensitivity / specificity at the frozen inner-fold `thr_spec80` (mean over repeats and seeds): A 0.637 / 0.810; PF
  0.555 / 0.809; F 0.5 R1 0.472 / 0.806, R2 0.390 / 0.788; F 0.9 R1 0.583 / 0.810, R2 0.298 / 0.776
  (`threshold_metrics.csv`; also `thr_wacc`).
* Calibration (repeat-averaged scores; all fits estimable): A intercept −0.05, slope 1.16; F 0.9 R1 −0.05 / 1.15; F 0.9
  R2 +0.28 / 0.34; F 0.5 R2 +0.21 / 0.63 (`calibration.csv`). The deployed model becomes strongly overdispersed as the dose grows.
* Pair types (patient level, F at 0.5, mean over seeds; `pair_types.csv`): 56 % of positive–negative pairs are
  mixed–mixed. In R2, concordance is 0.79 when an unswapped positive meets a mixed negative but 0.53–0.55 when the positive
  is swapped or mixed and the negative unswapped or swapped; in R1 the pair types differ less (0.64–0.75). Descriptive;
  not a recording-level decomposition.

## Secondary (descriptive): RF wpd, SMO stft, SMO wpd

| | RF stft | RF wpd | SMO stft | SMO wpd |
|---|---|---|---|---|
| MD_F (primary quantity) | 0.071 [0.050, 0.091] | 0.080 [0.059, 0.101] | 0.222 [0.186, 0.257] | 0.211 [0.176, 0.246] |
| D_F(0.5) | 0.061 | 0.057 | 0.156 | 0.150 |
| MD_F − MD_D | −0.002 | +0.001 | −0.001 | −0.005 |
| R1 loss, F, p = 0.1 … 1 | .028 .059 .083 .067 .031 .008 | .029 .073 .104 .064 .033 −.004 | .031 .078 .106 .061 .020 −.009 | .030 .078 .106 .064 .021 −.007 |
| R2 loss, F, p = 0.1 … 1 | .022 .061 .143 .190 .198 .194 | .021 .071 .161 .211 .217 .211 | .030 .101 .261 .432 .515 .560 | .027 .096 .256 .417 .498 .538 |

The shape is the same everywhere: a retrained hump peaking at 0.5 and returning to ≈ 0 at 1, a deployed loss that grows
with the dose (for SMO to below-chance AUROC at high doses, as in Phase 6), no F − D difference.

## Agreement with the reference annotations (Part-1 audit, recorded under P7A-A1; descriptive)

Agreement failures (no reference onset matched within 150 ms) are **not concentrated in murmur-present recordings**:
7/616 Present vs 39/2,391 Absent, difference −0.5 percentage points, 95 % CI −1.5 to +0.7 (subject-clustered bootstrap).
They are associated with infants, shorter recordings and a low reference-annotated fraction (descriptive associations,
not evidence of label leakage; `docs/P7_AUDIT.md` A0.3).

## Interpretation and limits (as pre-registered)

* Mixing conventions costs a retrained model information in proportion to the inconsistency (largest near half/half,
  ≈ 0 when consistent), and costs a deployed model (trained on the correct convention) roughly in proportion to the share
  of recordings it meets in the wrong convention. Averaged over the new doses, the deployed loss exceeds the retrained loss
  by 0.071 [0.050, 0.091], more than the 0.03 margin; at low doses (≤ 0.25) the two are indistinguishable.
* The effect is carried by the systole/diastole relabelling; the S1↔S2 support exchange adds nothing measurable here.
* A swap is a global, known relabelling; real segmentation disagreement is beat-to-beat and partial. These are
  sensitivities of this phase-aware classical pipeline to convention inconsistency, not costs of real segmentation errors,
  and not a clinical threshold.
* Intervals are conditional on the fitted models, folds, Arm-A eligibility and the five fixed seeds; the bootstrap does not
  cover retraining or assignment randomness (per-seed SD 0.005–0.016). Calibration and threshold metrics have no
  intervals. CirCor only; murmur detection, not diagnosis; RF and SMO on these features only.
* The dose-0.5 contrast is replication of Phase-6 evidence; the primary endpoint uses only new doses.

## Deviations and notes

1. **First analysis run stopped at gate G-KEYS (implementation error in the check, no outcome computed).** The check
   compared each single-classifier block (4,370 rows) with a reference that held both classifiers (8,740 rows), so all
   408 blocks failed although the keys were identical (the stricter G-HALF and G-R2 comparisons had passed). The script
   exited before any AUROC was computed (log `results/logs/p7_analysis_failed_gkeys_run1.log`, table
   `results/tables/p7/gate_failed_gkeys_run1.csv`). The reference was restricted to the block's classifier (one line,
   marked "deviation 1" in `scripts/p7_analyze.py`), a direct check confirmed 0 of 408 blocks differ (regenerated post-audit by `scripts/p7_check_keys.py` →
   `results/tables/p7/check_keys.csv`; with the original two-classifier reference all 408 differ), and the analysis was
   rerun from the start; every gate passes.
2. G-PF is implemented by computing PF from the three distinct labelings of each recording (A, F-swapped, D-swapped)
   and checking that every set's labels equal one of them; this is equivalent to computing PF for every set.
3. R1 and R2 WEKA runs were executed concurrently (results are deterministic; G-HALF and G-R2 confirm exact equality).
4. `scripts/p7_run.py`, `p7_weka_cross.py` and `p7_analyze.py` were written after the lock and implement the locked
   specification; `scripts/06_run_patient_level_weka.py` received only the `P7*` feature-file entries.
5. Prediction files are committed as plain CSV (`p7_r1_predictions.csv` 73 MB, `p7_r2_predictions.csv` 83 MB; below
   GitHub's 100 MB limit), as Phase 6 did; the analysis reads them by their plain path. Large log tables (> 50 MB) would be
   gzipped; none reached that size.
6. Pair-type status uses each patient's recordings that are eligible in at least one outer-test row; every one of the
   874 patients has at least one such recording (4 patient-repeat combinations have no eligible outer-test recording in
   that repeat — patient 68269 in repeats 0–3; their features are all missing in every set, as in Phases 5–6). Regenerated
   post-audit by `scripts/p7_check_patients.py` → `results/tables/p7/check_patients.csv` (stft and wpd).
7. The analysis was run twice; the second run reproduced every table, the JSON and the figure byte-for-byte.

**Independent audit (2026-12-01):** clean; byte-for-byte reproduction and independent recomputation of the dose
assignments, the mixture feature files and the primary, replication and trapezoid endpoints; no finding changes a number
or label. Results tagged `phase7a-results` (`1b3345d`). Findings, erratum, post-results provenance fixes and their
verification, and the post-audit per-seed PF table (`results/tables/p7/pf_contrasts_per_seed.csv`):
[`P7A_AUDIT.md`](P7A_AUDIT.md).
