# P7C_AUDIT: independent audit of Phase 7C

**Date:** 2026-12-24. **Branch:** `phase7c-deep`. **Audited state:** `f5c70c6`, tag `phase7c-results`.
**Governing protocol:** `docs/PROTOCOL_PHASE7C.md` with P7C-A1, A2 and A3 (tag `protocol-phase7c-prereg-a3`).

The audit was read-only. It changed no existing file, result, lock or tag, and fixed nothing. It adds this file and
`scripts/audit_p7c.py`, which has its own AUROC, bootstrap, thresholds, CNN forward pass and mask construction. It uses the
repository's code only where the question is whether that code reproduces a saved artefact (training, HSMM and detector
fitting, preprocessing). All scratch output went outside the repository.

## Outcome

**No critical finding.** Every headline number, interval and verdict is reproduced. No leakage was found. The
below-chance deployed AUROC is a real effect of the swap, not a sign, label or join error.

**Two major findings concern interpretation and wording**, not numbers:

- the size of the CNN's deployed loss should not be read as lost information (M1);
- "A1, A2 and A3 changed compute only" is true of A2 and A3 but not of A1 (M2).

## Findings

### Critical

None.

### Major

**M1. The 0.752 deployed loss measures a ranking reversal, not lost information.** The deployed AUROC is 0.154, so the
model still separates the classes, in the wrong direction (1 − 0.154 = 0.846). Mean pooling makes the CNN mostly a
"systole louder than diastole" detector, and the swap reverses that contrast. A linear model on the same inputs behaves
the same way (0.894 → 0.170). Two consequences:

- The comparison with RF (CNN − RF = 0.559) reflects how each model encodes the contrast. It does not show that deep
  models are intrinsically more fragile. RF falls to 0.606, towards chance, instead of reversing.
- `docs/P7C_RESULTS.md` reports the below-chance values but never states or explains the reversal.

**M2. P7C-A1 was not a compute-only amendment.** It replaced the replication rule, changed `p7c_estimands.py` and
`synthetic.py`, and added a gate. The results document describes A1 correctly, but any statement that all three
amendments were compute-only is wrong. The effect on the conclusion is nil:

- A1 was committed on 2026-12-02 at 14:59, before the controls, the build and the first real-data fit (15:31).
- Applied to the final numbers, the original rule also gives "pattern replicated", for both the CNN and RF.

### Minor

**m1. One wrong count.** Section 7.1 of the results says 65 "job result" lines. There are 64. The count in
`scripts/p7c_compute_summary.py` also matches the sentence "14 job results on disk" in the note for interruption 2, so
`compute_summary.csv` carries the same error.

**m2. Interruption 3 is timed too early.** The document says "about 04:15". The last checkpoint of that segment was
written at 04:16:59, so the process was still running then.

**m3. The run and build scripts were not under version control when fitting started.** `scripts/p7c_run.py` and
`scripts/p7c_build.py` were first committed with A2 (2026-12-24 04:27), after 61 fits. The exact script behind segments
1–3 cannot be recovered from git. Refits show that it did not matter (item 4).

**m4. The settings hash cannot detect a code change.** Every fit stores the SHA-256 of the A1 lock file, as a constant.
A3 changed `model.py`, so the A1 lock no longer describes the code that made 2,165 of the fits. The document cites this
hash as evidence that all segments used the same settings; the evidence is really G-A2, G-A3 and the refits below.

**m5. "Before any outcome" rests on a statement, not on proof.** When A2 and A3 were made, 19 and 27 job files with
test scores and labels were on disk, so AUROCs could have been computed. No log shows that they were. Neither amendment
changes a fit, so there was nothing to gain from it.

**m6. The temporal-offset result differs from RF, and the document does not say so.** At G f = 0.05 the CNN's retrained
loss is 0.010 (90 % CI inside ±0.03), against 0.073 for RF. Prediction P6 (loss > 0) holds only just. The composite
verdict does not cover this arm, so REPLICATED does not extend to Phase 6's sensitivity to small shifts.

**m7. The inner folds are not fully independent.** This affects training data only, never the outer test.
- The labels of fit v's training patients come from HSMM and span-detector models whose own training included the
  segmentation annotations of patients in inner fold v.
- Inner fold v is used both for early stopping and for the out-of-fold scores that set the thresholds.
- Thresholds may therefore be slightly optimistic. AUROC does not use them.

**m8. The "0.253" CPU difference is not labelled.** The results document gives it for "the same fold". It is the maximum over 11
scored variants and comes from a deletion probe; REF's own maximum is 0.184 (item 5).

## 1. Headline numbers

Recomputed from `results/predictions/p7c_predictions.csv.gz` (349,600 rows; every key, subject and label matches the
folds file) and the committed Phase 6/7A predictions. AUROC is my own tie-corrected rank statistic. The registered
subject bootstrap (2,000 resamples, seed 2) was re-implemented, and a second one was run with 10,000 resamples and a new
seed.

- Largest difference from `auroc.csv`: 1.6e-06. From all 36 rows of `contrasts.csv`: 3.3e-06. These are single near-tied
  score pairs. Threshold metrics differ by at most 2e-17.

| arm | CNN AUROC | 95 % CI | 95 % CI, new bootstrap | RF AUROC | 95 % CI |
|---|---|---|---|---|---|
| REF | 0.907 | [0.870, 0.938] | [0.873, 0.937] | 0.799 | [0.757, 0.841] |
| PF | 0.778 | [0.730, 0.824] | [0.728, 0.824] | 0.735 | [0.686, 0.782] |
| R1_SW_full | 0.894 | [0.854, 0.928] | [0.856, 0.927] | 0.792 | [0.747, 0.833] |
| R2_SW_full | 0.154 | [0.115, 0.197] | [0.117, 0.194] | 0.606 | [0.564, 0.651] |
| R1_SW_sd | 0.907 | [0.870, 0.938] | [0.872, 0.937] | 0.790 | [0.743, 0.831] |
| R2_SW_sd | 0.163 | [0.125, 0.206] | [0.125, 0.204] | 0.596 | [0.551, 0.641] |
| R1_F050 | 0.840 | [0.800, 0.880] | [0.797, 0.878] | 0.717 | [0.677, 0.757] |
| R2_F050 | 0.551 | [0.522, 0.580] | [0.522, 0.580] | 0.656 | [0.621, 0.693] |
| R1_G005 | 0.897 | [0.862, 0.929] | [0.863, 0.927] | 0.726 | [0.682, 0.771] |
| R2_G005 | 0.896 | [0.860, 0.927] | [0.862, 0.926] | 0.719 | [0.673, 0.763] |

| condition | CNN | RF |
|---|---|---|
| (a) correct-phase lower 95 % ≥ 0.65 | 0.870 | 0.757 |
| (b) deployed SW_full loss, lower 95 % > 0 | 0.685 | 0.134 |
| (c) retrained SW_full loss, 90 % CI inside ±0.03 | [0.006, 0.020] | [−0.012, 0.026] |
| (d) D050, lower 95 % > 0 | 0.248 | 0.039 |
| **verdict** | **REPLICATED** | **REPLICATED** |

- D050 is 0.289 [0.248, 0.330] for the CNN and 0.061 [0.039, 0.083] for RF.
- Both verdicts also hold under the new bootstrap. RF's condition (c) is the closest call: its upper 90 % bound is
  0.026 (0.027 in the new bootstrap) against a limit of 0.03.
- The request quotes the deployed AUROC as about 0.155. The value is 0.1544 over all 874 patients.

## 2. Leakage

No path from outer-test data, labels or IDs into the model was found.

| question | test | result |
|---|---|---|
| Linked subjects | subjects rebuilt from the raw patient headers | 874 patients, 816 subjects, 58 linked groups; 0 cross an outer fold, 0 cross an inner fold, 0 label or subject mismatches |
| Undeclared duplicates | SHA-256 of all 3,007 WAV files | no recording shared between subjects |
| LR-HSMM and E4q | all 25 folds rebuilt with a reader that raises an error if a model's code asks for the annotations of an outer-test patient, or of a patient that a cross-fitted model will label | the guard fires when tested; every selection mask and label equals the saved one |
| Cached features | recomputed from the WAV files, one recording at a time | HSMM and window features differ by 0; log-mel by at most 4.8e-07 |
| Normalisation | mean and SD recomputed for all 2,250 fits from that fit's inner-training patients | mean within 2.4e-07, SD within 1.2e-07. Including the test patients would move the mean by at least 0.013 |
| Early stopping | best epoch and validation loss re-derived for all 2,250 fits | best epoch is the lowest inner-validation loss in 2,250/2,250; loss recomputed within 1.9e-07; no fit's test loss equals it |
| Thresholds | recomputed from inner out-of-fold scores | both thresholds within 1.4e-06 in every job |
| Labels or IDs in the input | all 2,250 checkpoints rescored by a separate forward pass that receives only log-mel frames, the selection mask and phase masks | all 349,280 scores reproduced within 7.8e-07 |

The remaining 320 scores belong to one patient (68269) with no eligible recording in four of the five repeats. They get
the training prevalence, as registered.

**Is 0.907 plausible?** Yes. It comes from the inputs, not from the network finding a shortcut:

| score, repeat-averaged | AUROC |
|---|---|
| mean systole level − mean diastole level (nothing fitted to labels) | 0.859 |
| linear classifier on the phase-pooled log-mel means | 0.894 |
| CNN REF | 0.907 |
| linear classifier, phase-free pooling | 0.753 |
| CNN PF | 0.778 |
| number of eligible recordings | 0.500 |
| number of selected frames | 0.464 |

- The CNN gains only 0.013 over the linear model. RF stft (0.799) is the weaker outlier.
- REF's mean AUROC is 0.907 on inner-validation patients and 0.902 on outer-test patients (single repeats), so test
  performance is not inflated relative to validation.
- **Permuted labels:** REF was refitted with shuffled training labels (four permutations of repeat 0, 60 fits). Mean AUROC over the 20
  test folds is 0.506 (standard error 0.037). Single folds scatter widely (0.16 to 0.81), because a network trained on noise still
  ranks patients along the dominant loudness axis in a random direction.

## 3. Why the deployed SW_full AUROC is 0.154

**It is not an error.**

- **Same weights:** REF and all deployed scores were regenerated from the same checkpoint files, whose hashes match
  `checkpoint_hashes.sha256` (2,250/2,250).
- **Same patients and labels:** 0 key or label mismatches against the folds file, which matches the raw headers.
- **Same audio:** each patient has one encoder-input fingerprint per repeat across all arms and seeds.
- **Only the masks differ:** the SW_full labels are exactly 1↔3, 2↔4 in all 25 folds, and the full fingerprint (audio
  plus masks) differs for all 21,830 scored patient–repeat–seed cases.
- **Sign:** the same scoring code gives 0.907 and 0.154, so the direction of the score is not reversed.

**What happens.** Murmurs in this dataset are mostly systolic. Mean normalised log-mel level by phase:

| phase | Absent | Present |
|---|---|---|
| S1 | 0.24 | 0.59 |
| systole | −0.10 | 0.37 |
| S2 | 0.23 | 0.45 |
| diastole | −0.18 | −0.16 |
| **systole − diastole** | **0.08** | **0.52** |

Patients with a murmur have a loud systole and a quiet diastole. After the swap the model receives the quiet phase as
"systole" and the loud phase as "diastole", which looks less like a murmur than a healthy recording does.

- Median score, REF: 0.18 (Absent) and 0.90 (Present). Deployed SW_full: 0.071 (Absent) and 0.018 (Present).
- Among Present patients, REF and deployed scores have a rank correlation of −0.87: the clearest murmurs fall furthest.
- The systole − diastole level alone gives 0.859, and 0.141 once reversed.

Changing one pool at a time in the REF models shows that the reversal needs both halves of the exchange:

| pools given to (S1, systole, diastole) | AUROC |
|---|---|
| S1, systole, diastole (REF) | 0.907 |
| **S2**, systole, diastole | 0.902 |
| S1, systole, **systole** | 0.854 |
| S1, **diastole**, diastole | 0.606 |
| S1, **diastole**, **systole** (SW_sd) | 0.164 |
| **S2**, **diastole**, **systole** (SW_full) | 0.155 |

These use the patients with an eligible recording. The S1↔S2 half of the swap contributes almost nothing.

## 4. Locks, amendments and interruptions

All four lock files are unchanged since their tags, every listed hash matches the files at its tag, and the governing A3
lock still holds.

| change | locked files changed | compute only? |
|---|---|---|
| original → A1 | protocol, JSON, `synthetic.py`, `p7c_estimands.py`, two test files | **No** (M2): new replication rule, new control gate |
| A1 → A2 | protocol, JSON, one test file; adds `p7c_run.py` and `p7c_build_cache.py` to the lock | Yes: shared memory-mapped cache, 8 workers, gate G-A2 |
| A2 → A3 | protocol, JSON, `model.py`, `p7c_run.py`, one test file | Yes: one process per task, memory guard, gate G-A3 |

- The JSON sections that define a fit or a score (data, pipeline, frames, encoder input, pooling, models, training,
  seeds, arms, bootstrap) are identical in all four versions.
- The A3 change to `model.py` adds an optional callback after each epoch and moves the stopping check below it. It does
  not touch the model, optimiser or data.
- The memory-mapped cache equals the per-recording cache for 3,007/3,007 recordings.

**Fits before and after each amendment are interchangeable.** 29 fits, covering every arm present in each of the five run
segments, were each refitted twice: with the A1 code and original cache, and with the A3 code and memory map. All 58 refits
give exactly the saved weights. The committed gates agree (G-A2 8/8, G-A3 32/32).

| run segment | code | fits | first to last checkpoint | refits equal (A1 code, A3 code) |
|---|---|---|---|---|
| 1 | A1 | 17 | 2026-12-02 15:31:26 to 15:56:02 | 4/4, 4/4 |
| 2 | A1 | 29 | 2026-12-02 22:16:17 to 22:44:37 | 8/8, 8/8 |
| 3 | A1 | 15 | 2026-12-24 04:02:55 to 04:16:59 | 6/6, 6/6 |
| 4 | A2 | 24 | 2026-12-24 04:29:39 to 04:43:29 | 5/5, 5/5 |
| 5 | A3 | 2,165 | 2026-12-24 05:36:11 to 12:04:24 | 6/6, 6/6 |

**All interruptions:**

| # | when | cause | fits on disk | restart |
|---|---|---|---|---|
| 1 | 2026-12-02, after 15:56:02 | process ended with its Claude Code session | 17 | 22:14:51 |
| 2 | 2026-12-02, about 22:44 | process ended with its Claude Code session | 46 | 2026-12-24 04:00:35 |
| – | 2026-12-24 04:01:46 | the launchd restart was refused by macOS privacy protection; nothing ran | 46 | relaunched from Terminal |
| 3 | 2026-12-24, after 04:16:59 (documented as about 04:15, m2) | Terminal windows closed | 61 | 04:28:08, under A2 |
| 4 | 2026-12-24, between 04:43:29 and about 04:48 | out of memory under A2; Mac rebooted | 85 | 05:33:11, under A3 |

The final segment ran to the end with exit code 0.

## 5. MPS vs CPU

The comparison covers repeat 0, fold 0, seed 1 (175 patients, 36 Present). The project reran only the REF fits on CPU.
This audit added CPU fits for the five other trained arms. Its own CPU refit of REF has exactly the same weights as the
project's, so CPU fits are deterministic too.

**The 0.253 is not a REF difference.** It is the maximum over all 11 variants scored with the REF models. It belongs to a
deletion-probe variant (`probe_perm_YDS`, patient 85180). REF's own maximum is 0.184 and its median is 0.023.

**The cause is training, not scoring:**

- The same weights scored on both devices agree within 7.7e-07.
- Separately trained REF weights differ from the first epoch: inner-validation loss is off by 1e-4 to 1e-2 after one epoch and by up
  to 0.17 later. (The protocol's 8.3e-06 after one epoch was measured on synthetic data.) One of the three REF fits then selects a different best epoch (18 on CPU, 21 on MPS).
- That fit explains REF's largest gap (patient 36327: 0.83 on CPU, 0.27 on MPS). The other two fits differ by about 0.02
  or less for that patient.
- **Control:** changing the initial weights by a relative 1e-7 and training on MPS again gives a maximum REF difference of 0.183,
  the same size as the change of device. Rounding error amplified by training is enough to explain the gap.

| arm | AUROC, MPS | AUROC, CPU | CPU − MPS | max score diff | median | AUROC range, 5 MPS seeds |
|---|---|---|---|---|---|---|
| REF | 0.886 | 0.905 | 0.019 | 0.184 | 0.023 | 0.870 to 0.889 |
| PF | 0.756 | 0.753 | −0.003 | 0.078 | 0.010 | 0.742 to 0.761 |
| R1_SW_full | 0.874 | 0.879 | 0.005 | 0.210 | 0.016 | 0.874 to 0.885 |
| R2_SW_full | 0.107 | 0.097 | −0.011 | 0.118 | 0.012 | 0.107 to 0.209 |
| R1_SW_sd | 0.892 | 0.903 | 0.011 | 0.121 | 0.042 | 0.871 to 0.892 |
| R2_SW_sd | 0.166 | 0.171 | 0.005 | 0.102 | 0.011 | 0.147 to 0.258 |
| R1_F050 | 0.819 | 0.813 | −0.007 | 0.127 | 0.014 | 0.777 to 0.834 |
| R2_F050 | 0.527 | 0.554 | 0.027 | 0.198 | 0.016 | 0.462 to 0.598 |
| R1_G005 | 0.854 | 0.854 | −0.000 | 0.158 | 0.013 | 0.854 to 0.867 |
| R2_G005 | 0.869 | 0.898 | 0.030 | 0.227 | 0.031 | 0.860 to 0.874 |
| probe_uniform | 0.258 | 0.258 | 0.000 | 0.084 | 0.035 | 0.258 to 0.577 |
| probe_perm_SDY | 0.166 | 0.171 | 0.005 | 0.102 | 0.011 | 0.147 to 0.258 |
| probe_perm_YSD | 0.734 | 0.716 | −0.018 | 0.171 | 0.012 | 0.693 to 0.737 |
| probe_perm_YDS | 0.225 | 0.249 | 0.024 | 0.253 | 0.011 | 0.225 to 0.421 |
| probe_perm_DSY | 0.192 | 0.199 | 0.007 | 0.190 | 0.022 | 0.192 to 0.268 |
| probe_perm_DYS | 0.821 | 0.812 | −0.009 | 0.215 | 0.019 | 0.781 to 0.821 |

- The swap pattern is the same on both devices.
- Single-fold AUROCs move by up to 0.030. For REF, R1_SW_sd and R2_G005 the CPU value lies above all five MPS seeds, and
  for R2_SW_full it lies below them.
  One fold with 36 Present patients cannot show whether that is chance.
- Changing the training seed moves individual REF scores more than changing the device does (up to 0.47 across the five seeds).

## 6. Deployed and retrained losses

Loss = AUROC(correct phases) − AUROC(arm). Intervals are from the registered bootstrap. PF is 0.778 for the CNN and 0.735
for RF. The losses at F p=0.5 and the PF contrasts other than SW_full are not in the results document.

| model | mismatch | regime | AUROC | loss vs correct phases | 95 % CI | 90 % CI | AUROC − PF | 95 % CI | 90 % CI |
|---|---|---|---|---|---|---|---|---|---|
| CNN | G f=0.05 | retrained | 0.897 | 0.010 | [0.001, 0.018] | [0.003, 0.017] | 0.119 | [0.081, 0.153] | [0.088, 0.148] |
| CNN | G f=0.05 | deployed | 0.896 | 0.011 | [0.004, 0.018] | [0.005, 0.017] | 0.117 | [0.080, 0.154] | [0.086, 0.148] |
| CNN | F p=0.5 | retrained | 0.840 | 0.067 | [0.039, 0.095] | [0.042, 0.091] | 0.061 | [0.041, 0.082] | [0.045, 0.079] |
| CNN | F p=0.5 | deployed | 0.551 | 0.356 | [0.316, 0.393] | [0.322, 0.387] | −0.228 | [−0.274, −0.180] | [−0.266, −0.188] |
| CNN | SW_sd | retrained | 0.907 | −0.000 | [−0.003, 0.002] | [−0.002, 0.002] | 0.128 | [0.091, 0.166] | [0.096, 0.160] |
| CNN | SW_sd | deployed | 0.163 | 0.743 | [0.676, 0.806] | [0.686, 0.797] | −0.615 | [−0.686, −0.541] | [−0.675, −0.554] |
| CNN | SW_full | retrained | 0.894 | 0.013 | [0.005, 0.022] | [0.006, 0.020] | 0.116 | [0.075, 0.153] | [0.083, 0.148] |
| CNN | SW_full | deployed | 0.154 | 0.752 | [0.685, 0.815] | [0.697, 0.806] | −0.624 | [−0.695, −0.552] | [−0.683, −0.564] |
| RF | G f=0.05 | retrained | 0.726 | 0.073 | [0.042, 0.104] | [0.047, 0.100] | −0.009 | [−0.054, 0.038] | [−0.048, 0.031] |
| RF | G f=0.05 | deployed | 0.719 | 0.081 | [0.047, 0.113] | [0.052, 0.108] | −0.016 | [−0.068, 0.036] | [−0.059, 0.028] |
| RF | F p=0.5 | retrained | 0.717 | 0.083 | [0.051, 0.115] | [0.056, 0.110] | −0.018 | [−0.063, 0.028] | [−0.055, 0.022] |
| RF | F p=0.5 | deployed | 0.656 | 0.143 | [0.106, 0.177] | [0.114, 0.173] | −0.079 | [−0.123, −0.033] | [−0.116, −0.040] |
| RF | SW_sd | retrained | 0.790 | 0.009 | [−0.011, 0.030] | [−0.007, 0.027] | 0.055 | [0.007, 0.102] | [0.015, 0.094] |
| RF | SW_sd | deployed | 0.596 | 0.203 | [0.145, 0.257] | [0.155, 0.249] | −0.138 | [−0.192, −0.082] | [−0.183, −0.091] |
| RF | SW_full | retrained | 0.792 | 0.008 | [−0.016, 0.030] | [−0.012, 0.026] | 0.057 | [0.010, 0.104] | [0.018, 0.096] |
| RF | SW_full | deployed | 0.606 | 0.194 | [0.134, 0.247] | [0.145, 0.238] | −0.129 | [−0.181, −0.075] | [−0.173, −0.082] |

- **Deployed:** at SW_full, SW_sd and F p=0.5, both models fall below their phase-free control. At G f=0.05 the CNN stays
  above PF, and RF cannot be distinguished from it.
- **Retrained:** the CNN stays above PF in every arm. RF does so only for the two full swaps.

## 7. Numbers in docs/P7C_RESULTS.md

- 758 table numbers and 74 prose numbers were checked against the recomputation or the saved outputs, at the printed
  precision. **One is wrong:** 65 "job result" lines should be 64 (m1).
- The time given for interruption 3 is also inaccurate (m2). Times, hashes and dates were read by eye rather than by the
  script.
- `scripts/p7c_analyze.py` and `scripts/p7c_compute_summary.py` were each run twice in an exported copy of the tag. All 13
  output files were byte-identical to the committed ones both times.

## Limits of this audit

- It works from the saved artefacts and shares the project's raw data copy, folds and automatic labels.
- The guarded rebuild calls the project's HSMM and detector fitting code. It shows which data that code used, not that
  the segmentation method is optimal.
- The RF columns were recomputed from the committed Phase 6/7A predictions. The WEKA models were not refitted.
- It cannot show whether anyone looked at an outcome before A2 or A3 (m5).

## Reproduce

```
.venv-deep/bin/python scripts/audit_p7c.py --out /some/dir/outside/the/repo stats folds locks rebuild rescore why refit null device perturb doc
```

`why` and `doc` read the outputs of `rescore` and `stats`. The run needs the checkpoints and caches in
`data/interim/p7c`, which are not in the repository.
