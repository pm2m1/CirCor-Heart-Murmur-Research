# PROTOCOL_PHASE7E: open CirCor questions E1–E6 (Part 1: audit and pre-registration)

Pre-registered 2026-12-24. Branch `phase7e-open`, created from tag `phase7c-closed` (`f12827e`). At this point no Phase-7E
fit, prediction, score or AUROC exists. Only the outcome-blind Part-1 measurements below have been computed.

- Machine-readable copy: `configs/protocol_phase7e.json`.
- Lock: `configs/protocol_phase7e_lock.sha256`, tag `protocol-phase7e-prereg`. It covers this file, the JSON, the
  frozen-input manifest `configs/protocol_phase7e_inputs.sha256`, `src/ec418/evaluation/p7e_estimands.py` and
  `tests/test_p7e_protocol.py`.
- Part-1 evidence (outcome-blind): `scripts/p7e_00_design.py` → `results/tables/p7e/design_*`,
  `results/logs/p7e_design.log`; `scripts/p7e_00_compute_estimate.py` → `results/tables/p7e/compute_estimate.csv`;
  `scripts/p7e_00_manifest.py` → `configs/protocol_phase7e_inputs.sha256`.

**Authorization.** Real-data fits, scoring and outcomes need the reply `APPROVE PHASE 7E RUN`. Any change after the lock
is a timestamped amendment with a new lock file and a new tag, committed before the affected run.

**Read first** (and treated as correct where they differ from earlier text): `docs/P6_RESULTS.md`, `docs/P6_AUDIT.md`,
`docs/P7_AUDIT.md`, `docs/P7A_RESULTS.md`, `docs/P7C_RESULTS.md`, `docs/P7C_AUDIT.md`, `docs/P7C_ADDENDUM.md`. In
particular: the CNN's deployed swap loss is a reversed ranking, not lost information; it does not show that deep models
are more fragile; and the 7C REPLICATED verdict does not cover small timing shifts.

## 0. Common design

- **Data.** CirCor, the same 874 patients (816 linked subjects, 3,007 recordings), frozen folds (SHA-256 `c4aa74c7…2339`),
  E4q windows, within-fold LR-HSMM labels, Arm-A eligibility and patient aggregation [median, max] as Phase 7A
  (`configs/protocol_v5.json` pipeline, unchanged).
- **Models.** E1–E4 use RF on stft features (WEKA, Arm-A settings). E5 uses the saved Phase-7C REF checkpoints (inference
  only). E6 uses simple baselines.
- **Regimes.** R1 = retrained on the arm's labels; R2 = deployed (Arm-A models and Arm-A inner-fold thresholds, test
  features from the arm's labels).
- **AUROC.** Per seed, patient scores are averaged over the 5 repeats (never across seeds). The arm AUROC is the mean of
  the seed-level AUROCs. Loss = AUROC(correct phases) − AUROC(arm).
- **Bootstrap.** One joint linked-subject bootstrap per analysis table (`subject_bootstrap`, 2,000 resamples, seed 2),
  shared by every arm in it. Percentile CIs: 95 % (2.5, 97.5), 90 % (5, 95).
- **Margin.** ±0.03, unchanged since Phase 1.
- **Discrimination floor.** Arm A lower 95 % ≥ 0.65. Already known to hold: 0.7995 [0.757, 0.841]
  (`results/tables/p6/auroc.csv`). It is recorded, not tested again.
- **Frozen inputs.** Every Phase 5–7C output or checkpoint is read-only and must match
  `configs/protocol_phase7e_inputs.sha256` (823 files, including the 7C fold label cache, the memory-mapped log-mel cache
  and the 375 REF checkpoints with their metadata) before it is read. Nothing frozen is modified.
- **Binding.** Scores are bound to patient IDs with `ec418.weka.rowbind` (RF) or by patient ID and input SHA-256
  (`ec418.deep.bind`, CNN), never by position.

## 1. E1 — class-dependent segmentation error

**Question.** Does the LR-HSMM segment murmur-present recordings worse than murmur-absent ones? If so, does that inflate
the AUROC?

**Reference.** The CirCor expert-reviewed `.tsv` segmentations, mapped to the 8 ms column grid (`column_labels`). Only
columns labelled by both the reference and the automatic labels are compared, as in the Phase-6 agreement analysis
(full-denominator version).

**Automatic labels.** Each recording is decoded by the outer LR-HSMM of each of the 5 repeats (the labels Arm A sees at
test). Per-recording measures are the mean over the 5 decodes, on the whole recording (before the E4q mask).

**Measures per recording.**
- column disagreement = share of jointly labelled columns where reference ≠ automatic;
- unmatched S1 and S2 onsets: share of reference onsets with no automatic onset of the same state within 150 ms
  (`phase_shift_p6.onsets`, `match_onsets`);
- S1↔S2 swap rate (jointly labelled columns with {reference, automatic} = {1, 3}) and systole↔diastole swap rate
  ({2, 4}).

**Reference coverage per class (outcome-blind, measured now; `design_coverage.csv`).**

| class | recordings | with reference labels | with jointly labelled columns | reference share of columns (pooled) | per-recording median [Q1, Q3] |
|---|---|---|---|---|---|
| Present | 616 | 616 | 616 | 0.571 | 0.596 [0.319, 0.889] |
| Absent | 2,391 | 2,390 | 2,390 | 0.530 | 0.520 [0.293, 0.833] |

The one Absent recording without reference labels is `50782_MV_1` (degenerate 6-byte `.tsv`, `docs/DATASET_AUDIT.md`).
The automatic labels cover almost every column, so the jointly labelled share equals the reference share to 3 decimals.
No decode failed. No disagreement value has been computed.

**Primary.** Present − Absent difference in mean column disagreement (recordings weighted equally), with a 95 % CI from the
subject bootstrap. Rule (margin 0.01, set by the researcher; `p7e_estimands.e1_primary_label`):

| condition | label |
|---|---|
| lower 95 % > 0.01 | "Present segmented worse by more than the margin" |
| upper 95 % < −0.01 | "Present segmented better by more than the margin" |
| 95 % CI inside (−0.01, 0.01) | "no class difference beyond the margin" |
| otherwise | "inconclusive" |

Whether the 95 % CI excludes 0 is always stated as well.

**Known before registration** (Phase 7A audit, `docs/P7_AUDIT.md` A0.3; onset-based, one decode per recording):
- median matched onset disagreement 0.0204 (Present) vs 0.0190 (Absent) of a cycle, +0.0014 [0.0005, 0.0034];
- no matched onset: 7/616 vs 39/2,391 recordings, −0.5 pp [−1.5, +0.7];
- ≥ 1 unmatched reference onset: 26.9 % vs 33.4 %, −6.4 pp [−11.7, −1.0];
- reference onsets unmatched within 150 ms: 5.6 % vs 7.1 %, −1.6 pp [−3.3, +0.3].

**Also reported:** the primary contrast by systolic grade (Present grade I, II, III without a diastolic murmur, each vs all
Absent) and by systolic timing (holosystolic vs early, mid or late, each vs all Absent). Descriptively, the same split by
age group, heart-rate tertile (E2) and site (campaign CC2014 / CC2015). Unmatched onsets and swap rates by class are
descriptive.

**Leakage test 1: quality-only model.** RF (WEKA, Arm-A settings, R1 with inner-fold thresholds; set `P7EQ_stft`) on
reference-free segmentation-quality signals only, aggregated per patient by [median, max], with Arm-A eligibility. Each
row uses its own decode (outer-test rows: outer HSMM; training rows: the cross-fitted inner HSMM), exactly as Arm A. The
list is fixed now:

| # | signal |
|---|---|
| q1 | mean over 50 Hz frames of the maximum LR-HSMM state posterior (`lr_hsmm.state_probabilities`) |
| q2 | 10th percentile over frames of the maximum state posterior |
| q3 | heart rate from the LR-HSMM autocorrelation period (decode `period_s`), bpm |
| q4 | heart rate from T_r (median complete-cycle length of the automatic labels), bpm |
| q5 | number of complete decoded cycles |
| q6 | coefficient of variation of the complete-cycle lengths |
| q7 | share of the recording's columns with a non-zero automatic label |
| q8–q10 | valid S1, systole and diastole columns inside the E4q selection (`phase_counts`) |
| q11 | number of E4q-selected columns |

**Leakage test 2: high-agreement recordings.** The subset is the recordings whose E1 column disagreement is ≤ 0.10 (fixed
by the prompt). It is the same set of recordings in every fold, for training and test rows. Arm A's features restricted to
the subset are retrained as Arm A (set `P7EAhq_stft`). The evaluation set is the patients with ≥ 1 subset recording. The
loss is AUROC(Arm A, all eligible recordings) − AUROC(`P7EAhq`), both on the evaluation set (paired). The size of the
subset per class cannot be known at registration without revealing the primary; it is reported first.

**Registered meaning.**
- A quality-only AUROC whose lower 95 % bound is above 0.60 means segmentation behaviour itself carries label information
  (`e1_quality_carries_label`).
- An Arm A AUROC that drops by more than 0.03 on the high-agreement subset (loss lower 95 % > 0.03, the project's
  convention for "by more than the margin") means segmentation error inflates the result (`e1_inflation`).
- Caveat stated now: heart rate (q3, q4) is associated with age, and age with murmur prevalence, so a positive leakage
  test 1 does not by itself show a segmentation artefact.

## 2. E2 — is the tolerance fixed in milliseconds or in fraction of the cycle?

**New fixed-ms shift arms.** Shift by a constant d ∈ {28 ms, 56 ms} regardless of cycle length:
- d_r = s_r · max(1, round(d / 8)) labelled positions (Python round). **28 ms is 3.5 columns, so it is realised as
  4 columns = 32 ms** (researcher decision); 56 ms is 7 columns exactly. The arm keeps the name `ms28`.
- s_r = −1 if u < 0.5 else +1, u = `default_rng(crc32("p7e:ms{d}:{k}:{rec_id}")).random()` (one draw), k ∈ {101, 202,
  303, 404, 505}; then the Phase-6 zero-preserving circular shift (`phase_shift.shift_labels`) on lab0, the E4q mask and
  `aligned_stats`, with eligibility from A.
- Sets `P7Ems28k{k}_stft`, `P7Ems56k{k}_stft`; retrained (R1) and deployed (R2).

**Existing fraction arms.** Phase-6 G at f = 0.05 and 0.1, R1 and R2, read from the frozen predictions.

**Strata (outcome-blind, fixed now; `design_hr_tertiles.csv`, `design_hr_patients.csv`).**
- Patient heart rate = 60 / (median over the patient's outer-test rows, all 5 repeats, of T_r × 8 ms). AUROC is a
  patient-level quantity, so the strata are patient-level (the prompt says "each recording's T_r"; recordings are pooled per
  patient).
- Tertiles over the 874 patients (numpy quantile 1/3, 2/3, linear): **96.77 and 113.64 bpm**.

| tertile | HR range (bpm) | median cycle (ms) | patients | Present | Absent | Present share | 28 ms / 56 ms as a fraction of the median cycle | age: neonate / infant / child / adolescent / missing |
|---|---|---|---|---|---|---|---|---|
| low | 50.7–96.8 | 692 | 296 | 64 | 232 | 0.216 | 0.040 / 0.081 | 2 / 34 / 180 / 42 / 38 |
| mid | 97.1–113.6 | 568 | 289 | 63 | 226 | 0.218 | 0.049 / 0.099 | 1 / 15 / 239 / 14 / 20 |
| high | 115.4–159.6 | 480 | 289 | 52 | 237 | 0.180 | 0.058 / 0.117 | 2 / 52 / 208 / 13 / 14 |

T_r comes from the automatic labels, so the strata are partly circular for poorly segmented recordings, and the high-HR
tertile holds more infants.

**Primary.** For each arm (G005, G010, ms28, ms56): slope = deployed loss in the high-HR tertile − deployed loss in the
low-HR tertile, with a 90 % CI. Per-tertile loss = AUROC(A) − AUROC(arm) on that tertile's patients.

**Decision rule** (`e2_slope_label`, `e2_verdict`; the prompt's example, with precedence and verdict confirmed by the
researcher):

| slope 90 % CI | label |
|---|---|
| lower > 0 | rising |
| upper < 0 | falling |
| inside (−0.03, 0.03), and not rising or falling | flat |
| otherwise | inconclusive |

| verdict | when |
|---|---|
| "tolerance scales with the cycle" | both G arms flat **and** both ms arms rising |
| "tolerance fixed in ms" | both ms arms flat **and** both G arms falling |
| "inconclusive" | otherwise |

**Stated in advance.** Each tertile holds 289–296 patients with only 52–64 Present, so the slope intervals will be wide and
"inconclusive" is a likely outcome. Class counts per tertile are reported with every result. R1 slopes are descriptive.

## 3. E3 — the dip at f = 0.4

**Outcome-blind mechanistic measure (measured now; `design_overlap.csv`).** For each graded level, the shifted labels
(Phase-6 offsets, seeds 101–505, on lab0, then the E4q mask) are compared with the consistent systole↔diastole swap
(SW_sd on lab0, then the mask). **Registered measure (`overlap_sd24`, researcher decision):** among the columns where A is
systole or diastole (the only columns where SW_sd differs from A), the share where the shifted label equals the SW_sd
label. Mean over the 15,035 outer-test recording × repeat rows and the 5 seeds (seed spread ≤ 0.0003):

| f | 0.02 | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|---|
| sd24 overlap (registered) | 0.000 | 0.000 | 0.000 | 0.056 | 0.306 | 0.546 | 0.640 |
| prompt's definition (all labelled columns) | 0.368 | 0.305 | 0.207 | 0.082 | 0.194 | 0.333 | 0.386 |
| overlap with SW_full | 0.000 | 0.001 | 0.007 | 0.070 | 0.292 | 0.513 | 0.599 |
| residual agreement with A | 0.923 | 0.799 | 0.608 | 0.272 | 0.105 | 0.036 | 0.015 |

- **Deviation from the prompt.** The prompt's definition counts all labelled columns. SW_sd leaves S1 and S2 unchanged, so
  at small shifts that share is high only because S1 and S2 columns have not moved (0.368 at f = 0.02). The restricted
  share isolates the swap-like part. All three overlap measures are largest at f = 0.5. The prompt's definition and the
  SW_full overlap are reported descriptively.
- The residual agreement at 0.02–0.4 reproduces Phase 6 (0.923, 0.799, 0.608, 0.272, 0.036); the design script checks it
  against the shift log for every row.
- **Wording fixed now:** an overlap of 0.64 is a *partial resemblance* to a systole/diastole swap, not equivalence.

**New arms.** G at f = 0.3 and 0.5 with the Phase-6 seed scheme: seed strings `p6g:0.3:{k}:{rec_id}`,
`p6g:0.5:{k}:{rec_id}`, offset s_r · max(1, round(f T_r)). Sets `P7EG30k{k}_stft`, `P7EG50k{k}_stft`, R1 and R2.

**Known before registration.** f = 0.2 and f = 0.4 are known for both regimes (Phase 6, RF stft): retrained 0.180 and
0.118; deployed 0.278 and 0.156. Only f = 0.3 and f = 0.5 are new.

**Prediction (registered).** The retrained loss falls as the swap overlap rises: a near-consistent convention can be learnt
when the model is retrained. The prompt also predicted that the deployed loss does not fall with overlap; **that
prediction is removed** because it conflicts with the known Phase-6 values (0.278 at f = 0.2, 0.156 at f = 0.4).

**Rule** (`e3_supported`, researcher decision): **supported** if the retrained L(0.5) − L(0.2) (f = 0.5 is the overlap
maximum) has a 90 % upper bound < 0; otherwise **not supported**. The deployed curve is descriptive.

**Descriptive.**
- The full R1 and R2 curves against the overlap, at f = 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5.
- Whether the retrained and the deployed losses at f = 0.5 are each closer to the matching SW_sd loss (Phase 6: R1 0.009,
  R2 0.203) than at f = 0.2: |L(0.5) − L_SWsd| − |L(0.2) − L_SWsd| with a 90 % CI, per regime.
- If supported, this explains the dip by the consistency mechanism instead of leaving it as an anomaly; it does not show
  that the shifted labels are a swap.

## 4. E4 — calibration and clinical operating point (no new fits)

From the committed Phase-6 and Phase-7A RF stft predictions only, for: Arm A and PF; retrained and deployed SW_sd, SW_full
and SW_half (5 seeds); family F at p = 0.1, 0.25, 0.5, 0.75, 0.9 and 1, R1 and R2.

| metric | definition |
|---|---|
| Brier score | mean squared error of the repeat-averaged patient score |
| calibration slope and intercept | logistic recalibration on logit(score clipped to [10⁻³, 1 − 10⁻³]) (`p7_estimands.calibration`) |
| ECE | **10 equal-width bins** on [0, 1], last bin closed (`p7e_estimands.ece`; researcher decision) |
| sensitivity, specificity | at the frozen train-selected `thr_spec80` and `thr_wacc` (R2: Arm A's thresholds), per repeat and seed, then averaged |

**Key descriptive question.** Does a deployed convention mismatch fail by missing murmurs (falling sensitivity) or by false
alarms (falling specificity)? Reported as Δsensitivity and Δspecificity (deployed arm − A), each with paired subject-
bootstrap 95 % CIs. Descriptive; no label.

## 5. E5 — does the timing tolerance hold for the CNN? (inference only)

**Why.** In Phase 7C the deployed G f = 0.05 loss was 0.011 [0.004, 0.018] for the CNN and 0.081 [0.047, 0.113] for the RF;
CNN − RF = −0.070 [−0.101, −0.036] (`docs/P7C_ADDENDUM.md` section 3; verified against `results/tables/p7c/contrasts.csv`:
0.010921 [0.003592, 0.018255] and 0.080728 [0.047008, 0.112990]). The Phase-6 tolerance curve may be specific to the RF
and its features.

**Arms.** The saved Phase-7C REF checkpoints (375; each state SHA-256 checked against `checkpoint_hashes.sha256`) score the
outer-test patients under deployed graded shifts f ∈ {0.02, 0.1, 0.2, 0.3, 0.4, 0.5} and the fixed 28 ms (4 columns) and
56 ms shifts of E2. They use the same shifted labels as the RF arms (same lab0, offsets and seed strings; CNN training seed
j paired with shift seed k_j = 101 j, as 7C G005). f = 0.05 comes from the frozen 7C output (R2_G005). RF counterparts: the
R2 arms (Phase-6 G, E3 G30/G50, E2 ms) on the same 874 patients.

**Report.** Loss per level for the CNN and the RF; the paired RF − CNN difference in loss; AUROC − matching phase-free
model (CNN PF from 7C, RF PF from 7A); all with 95 % and 90 % CIs. Per model: the largest tested shift whose deployed loss
is equivalent (90 % CI inside ±0.03), and the smallest tested shift at which AUROC − PF has a 95 % upper bound < 0.

**Primary.** The paired RF − CNN difference in deployed loss at f = 0.1. **The f = 0.05 result was already known when this
was registered.** Labels (Phase-7A difference labels, 0.03 margin; `e5_label`; researcher decision):

| condition | label |
|---|---|
| lower 95 % > 0.03 | "RF loss exceeds CNN loss by more than the margin" |
| 0 < lower 95 % ≤ 0.03 | "RF loss exceeds CNN loss; a difference ≥ 0.03 is not established" |
| upper 95 % < 0 | "CNN loss exceeds RF loss" |
| otherwise | "no significant difference" |

Plus "practically equivalent within ±0.03" if the 90 % CI lies inside (−0.03, 0.03).

**Memory.** Each scoring task runs in a fresh process with the P7C-A3 memory guard (pause if swap grows by more than 4 GB or
available memory falls below 6 GB; exit with code 3 after 10 minutes), 8 slots.

## 6. E6 — how much is explained by one simple contrast? (exploratory, post hoc)

**Status.** The 7C audit found that the systole − diastole contrast alone gives AUROC ≈ 0.859, and a linear model on the
CNN's inputs ≈ 0.894, against 0.799 for the RF. These were seen before registration, so E6 is exploratory and carries no
confirmatory label.

**Baselines** (frozen 7C log-mel cache: 32 Slaney mel bands, 25–900 Hz, 8 ms grid; each arm's masked labels; Arm-A
eligibility):
1. **Contrast:** recording value = mean log-mel over the valid selected systole columns minus over the diastole columns
   (all 32 bands, raw log-mel, no normalisation); patient = mean over eligible recordings; sign fixed positive a priori;
   nothing is fitted.
2. **Linear:** per recording the per-phase (S1, systole, diastole) mean log-mel (96 values); patient = [mean, max] over
   eligible recordings (192 values); standardised on the training patients; L2 logistic regression (lbfgs) with
   C ∈ {0.001, 0.01, 0.1, 1, 10} chosen by mean AUROC over the registered inner folds, then refitted on the outer
   training set.

The contrast definition and the C grid are hyperparameters set in Part 1, not decision thresholds; they are flagged for the
researcher.

**Report.**
- AUROC under correct phases, and paired differences vs the RF, the CNN and both phase-free models (RF PF, CNN PF).
- Deployed and retrained SW_sd and SW_full, family F at p = 0.5 (k seeds), and the E5 deployed shift curve.
- For every deployed swap arm and every model, both AUROC and max(AUROC, 1 − AUROC), so that a reversed ranking is
  separated from lost information.
- Descriptively, why the RF scores below a single contrast on the same patients: input representation (16 stft bands,
  34 summary statistics vs 32 log-mel bands), patient aggregation ([median, max] of statistics vs mean of a contrast) and
  window support (the same E4q selection and Arm-A eligibility). The RF is not changed or retuned.

## 7. Gates (explicit errors, never `assert`; any failure stops the run and is reported)

| gate | requirement |
|---|---|
| G-LOCK | the governing lock is verified by every Phase-7E script before any parameter is read |
| G-FROZEN | every frozen input matches `configs/protocol_phase7e_inputs.sha256` and is opened read-only |
| G-FOLDS | the folds SHA-256 equals the JSON |
| G1 | detectors equal `results/logs/e4_models` (max \|Δ\| < 1e-8) |
| G-LABELS | rebuilt masked Arm-A labels equal the 7C fold cache exactly; T_r, Phase-6 offsets and residual agreement equal the Phase-6 shift log (passed in Part 1: 796,855 checks) |
| G-CODEPATH | the new shift-arm code, given the Phase-6 f = 0.05 seed strings, rebuilds `P6G05k*_stft` feature files byte-identical to `results/tables/p7/p6_feature_reference.sha256` |
| G-KEYS | every arm and seed: 874 patients × 5 repeats with identical keys, subject and y |
| G-R2ZERO | deployed equals retrained at zero shift: R2 with test arm A reproduces R1 Arm A scores and thresholds exactly |
| G-REPRO | deterministic retraining: `P7Ems28k101_stft`, repeat 0, fold 0, rerun reproduces scores and thresholds exactly |
| G-E5 | E5 at zero shift reproduces the 7C REF scores, and at f = 0.05 the frozen R2_G005 scores, within 1e-6 (bound by patient ID and input hash) |
| G-FLOOR | Arm A lower 95 % ≥ 0.65 (known: 0.757; recorded) |

## 8. Compute (from committed Phase 6/7A/7C logs; `results/tables/p7e/compute_estimate.csv`)

| item | estimate |
|---|---|
| E2 + E3 fold-level units (prompt) | 2 × 2 × 5 × 25 = 500 each |
| new R1 WEKA jobs (20 shift sets + 2 E1 sets, 100 jobs per set as Phase 6) | 2,200, about 100 s at 22.1 jobs/s |
| new R2 WEKA jobs (20 sets, 25 per set) | 500, about 44 s at 11.3 jobs/s |
| build (one pass over 25 folds, NPROC = 10; upper bound from the Phase-6/7A builds) | about 360 s |
| E5 scoring (125 REF tasks; 7C REF scoring task max 52.9 s; 8 slots) | about 830 s |
| total, excluding E6 (linear models only) and the analysis | about 0.4 h |

## 9. Interpretation limits (fixed now)

- **Same data as Phases 5–7C.** Nothing here is independent replication or clinical validation.
- **The reference is not independent ground truth.** It comes from automatic algorithms reviewed by physiologists on
  high-quality sections, and the LR-HSMM was trained on such labels, so agreement is likely optimistic.
- **Heart rate** is derived from the automatic labels (partly circular) and is confounded with age.
- **Shifts and swaps are global, known relabellings**; real segmentation disagreement is beat-to-beat and partial.
- **Intervals** are conditional on the fitted models, folds, eligibility and fixed seeds; the bootstrap does not cover
  retraining or shift-generator randomness. Calibration and threshold metrics are descriptive.
- **E6 is exploratory.** Scope: CirCor only; murmur detection, not diagnosis.

## 10. Deviations from the Phase-7E prompt (recorded at registration)

1. **E3 overlap measure** restricted to systole/diastole columns (section 3); the prompt's definition is reported.
2. **E3 deployed prediction removed** (it conflicts with known Phase-6 values); E3 is decided on the retrained curve only.
3. **E2 28 ms realised as 32 ms** (4 columns; the 8 ms grid has no 3.5-column shift).
4. **E2 strata are patient-level** (patient median T_r), because AUROC is patient-level.
5. **E1 primary rule, E2 precedence and verdict, E3 rule, E4 ECE bins and E5 labels** were set by the researcher on
   2026-12-24 (the prompt gave examples or no number).
6. **E1 leakage test 2 is retrained** (training and test restricted to the subset), with a fixed recording subset defined
   from the outer-test decodes.

## Amendments

(none at lock time)
