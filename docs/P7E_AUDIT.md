# P7E_AUDIT: independent audit of Phase 7E

**Date:** 2026-12-25. **Branch:** `phase7e-open`. **Audited state:** `9a84da6`, tag `phase7e-results`.
**Governing protocol:** `docs/PROTOCOL_PHASE7E.md` with P7E-A1 (tag `protocol-phase7e-prereg-a1`).

The audit was read-only: no existing file, result, lock or tag was changed, and nothing was fixed. It adds this file and
`scripts/audit_p7e.py`. That script has its own label operations, features, AUROC, bootstrap, calibration and CNN forward
pass (partly from the 7C audit script). It calls project code only for HSMM training and decoding, preprocessing and the
WEKA runner. "New" analyses below are post hoc.

## Outcome

- **No critical finding.** Every registered verdict (E1–E5) and every E6 number is reproduced. The verdicts are the same with
  10,000 new bootstrap resamples.
- **Amendment A1 changed only G-CODEPATH.** The E4 crash is reproduced, and the fix changed no estimand in the reconstruction.
- **No reasonable alternative to the section 9 choices changes a verdict.**
- **Five major findings concern interpretation**, not numbers.

## Findings

### Critical

None.

### Major

**M1. The timing tolerance in E5 is not specific to the CNN.** The linear model on the same log-mel inputs tolerates shifts as
well as the CNN does. At f = 0.1 their losses differ by 0.007 [−0.010, 0.024] (CNN − linear, 90 % CI inside ±0.03), while RF loses
0.105 [0.066, 0.146] more than the linear model. The registered label (RF loss exceeds CNN loss) is correct, but the gap is
consistent with a difference in inputs and phase pooling and is not evidence for an advantage of deep learning. The results document lists the numbers in separate sections and does not
make this comparison.

**M2. "It is not lost information" (section 6) is wrong for the large shifts.** The ranking does reverse from f = 0.3, but
information is lost too. Even when the reversed score is turned round, the CNN stays below its correct-phase AUROC (0.907):

| deployed arm | 1 − AUROC | REF − (1 − AUROC) [95 % CI] | (1 − AUROC) − CNN PF [95 % CI] |
|---|---|---|---|
| f = 0.3 | 0.683 | 0.224 [0.182, 0.265] | −0.096 [−0.145, −0.046] |
| f = 0.4 | 0.779 | 0.128 [0.087, 0.170] | 0.000 [−0.054, 0.052] |
| f = 0.5 | 0.806 | 0.101 [0.063, 0.141] | 0.028 [−0.030, 0.079] |
| SW_sd | 0.837 | 0.070 [0.038, 0.104] | 0.058 [0.003, 0.108] |
| SW_full | 0.846 | 0.061 [0.029, 0.094] | 0.067 [0.013, 0.116] |

At f = 0.3 the turned-round score is even below the phase-free model. The same caution applies, more weakly, to the
swap wording in `docs/P7C_ADDENDUM.md` section 2: the reversal dominates there, but about 0.06 to 0.07 of AUROC is lost.

**M3. E1 leakage test 2 cannot isolate segmentation error, and the summary overstates it.** The high-agreement model is
trained and tested on 697 instead of 3,007 recordings. A new control, using equally many random recordings of the same patients
(5 draws), loses 0.070 [0.009, 0.123] against Arm A simply from using fewer recordings. High-agreement recordings do no worse than this
control (control − high-agreement −0.051 [−0.104, 0.003]). The summary table says "not inflated". The data support only "not shown to be
inflated", as section 2 of the results says: the loss interval reaches 0.081.

**M4. The quality-only AUROC of 0.678 looks like murmur loudness, not a segmentation artefact.** It is 0.955 for grade III
murmurs and 0.556 for grade I, and falls to 0.548 [0.480, 0.617] among patients with similar CNN scores. The registered sentence
"segmentation behaviour itself carries label information" is literally true, but it should not be read as leakage. The
caveat in the document names only heart rate, which contributes almost nothing (item 6).

**M5. E3 supports the prediction but does not identify the mechanism.** The rule compares only f = 0.5 with f = 0.2.
- From f = 0.2 to 0.3 the swap overlap rises from 0.056 to 0.306, but the retrained loss hardly changes (−0.012 [−0.053, 0.029]).
- Shift direction is random per recording. At f = 0.2, left and right shifts give the same label in 6 % of the selected
  systole and diastole columns; at f = 0.5, in 80 %. Labels therefore become consistent across recordings near half a
  cycle, whether or not they resemble a swap.
- Both explanations predict a lower loss at f = 0.5. "The retrained loss falls as the swap overlap rises" is a correlation.

### Minor

**m1. Outcomes were on disk when the analysis script was last edited, and the document does not say so.** File creation times
show that the first run had written all E1, E2, E3, E5 and E6 tables by 21:31:55; the script was saved at 21:32:06. The
pre-fix version was never committed and cannot be recovered. See item 3 for why this did not matter.

**m2. "Fixed in code before any outcome" (section 9, item 4) cannot be verified for two of the four choices.** The timing split and
the E5 limits are in `p7e_analyze.py`, whose only surviving version is later than the first outcomes. All 7E run scripts were
first committed together with the results. The build, WEKA, E5 and E6 scripts do predate the build output or their own outputs.

**m3. E2 could hardly have given anything but "inconclusive".** "Flat" needs a 90 % CI narrower than 0.06, and both positive verdicts
need two flat arms. The actual widths are 0.133 to 0.172. The protocol did warn that this was likely. E2 is no evidence for or against
either hypothesis.

**m4. Wrong or loose statements in the text:**
- section 2: systole↔diastole swap rate "[−0.025, −0.004]"; the table and the recomputation give −0.024;
- section 5: "0.30–0.34 for deployed F at p ≥ 0.75" at the specificity-80 threshold; the range is 0.32–0.34;
- section 5: specificity falls by "0.02–0.05"; the largest fall is 0.0446;
- section 5: retrained SW_half "trades sensitivity for specificity"; it is the reverse (sensitivity +0.111, specificity −0.286);
- section 6: "up to f = 0.2 … the CNN's deployed loss is smaller"; at f = 0.02 the 95 % CI includes 0 ([−0.000, 0.019]);
- section 8: "34 statistics per phase"; it is 34 per recording, of which 32 already compare two phases;
- section 8: "the same per-phase means in another order"; true for SW_sd, but SW_full replaces S1 by S2;
- section 1: E6 took "about 53 s per fold"; the log shows 53 to 66 s, median 61 s.

**m5. "Deployed mismatches fail mainly by missing murmurs" was shown for RF only.** E4 contains no CNN arm. The explanation given for
the `thr_wacc` shift ("labels are mixed") was not tested.

## 1. Registered verdicts and E6

| question | estimate [95 % CI]; 90 % CI | verdict | with 10,000 new resamples |
|---|---|---|---|
| E1 primary | −0.010 [−0.036, 0.018]; [−0.032, 0.014] | inconclusive; CI includes 0 | [−0.036, 0.019], same |
| E1 leakage 1 | 0.678 [0.629, 0.728]; [0.637, 0.721] | carries label information (lower bound > 0.60) | [0.628, 0.729], same |
| E1 leakage 2 | 0.019 [−0.045, 0.081]; [−0.034, 0.070] | not inflated (lower bound not > 0.03) | [−0.042, 0.081], same |
| E2 | four slopes, below | inconclusive | same |
| E3 | −0.080 [−0.118, −0.038]; [−0.112, −0.046] | supported | 90 % [−0.113, −0.046], same |
| E4 | 18 arms, 432 values | descriptive | not repeated |
| E5 primary | 0.099 [0.058, 0.141]; [0.063, 0.134] | RF loss exceeds CNN loss by more than the margin; not equivalent | [0.056, 0.140], same |
| E6 | contrast 0.861 [0.822, 0.897]; linear 0.902 [0.865, 0.934] | exploratory | [0.822, 0.896]; [0.867, 0.933] |

- E2 deployed slopes (90 % CI): G005 −0.007 [−0.074, 0.061], G010 0.022 [−0.064, 0.108], 32 ms 0.044 [−0.024, 0.109], 56 ms 0.045 [−0.040, 0.132]. All are inconclusive.
- E5 limits are reproduced: largest equivalent shift RF f = 0.02, CNN 0.05; smallest shift below phase-free RF 0.1, CNN 0.2.
- **Agreement with the saved tables:** `auroc.csv` within 5e-06, `contrasts.csv` within 2.1e-05 (interval bounds, from nearly
  tied scores), `e1_primary.csv` and the E4 table within 1e-15.
- **Inputs behind the verdicts:**
  - all 15,035 outer-test label rows, E1 counts, heart-rate tertiles and overlaps were rebuilt with outer-test annotations
    excluded from HSMM training: 0 differences;
  - all 20 shift feature sets were recomputed from the WAV files: largest difference 3e-14;
  - all 43 new RF set × regime combinations were refitted: scores identical;
  - all 375 CNN checkpoints were rescored under every shift: 218,500 scores within 8e-07.
- The RF refits cover scores, not the thresholds of the new sets, which no verdict uses.
- E1 primary with patients instead of recordings weighted equally (new): −0.007 [−0.036, 0.026], still inconclusive.

## 2. Amendment A1

**Confirmed: A1 changed only G-CODEPATH.**

- It adds four files and changes none. The protocol, JSON, estimands module and tests are byte-identical before and after, and
  both locks hold at every tag and now.
- The reason is genuine: the registered reference file has 400 lines and no G set, and no other committed hash list covers them.
- The two descriptive additions are recorded in the A1 document but came with the run approval. They change no verdict.
- **The new gate is sound.** Its 150 reference files date from 2026-11-30. The A1 gate retrained 6 of the 150 set × fold
  units. This audit refitted all 150 (RF): every score equals the committed Phase 6 prediction.
- A1 was committed at 21:04:56, and the build log starts at 21:07:27.

## 3. The E4 crash and fix

**No direct diff is possible**, because the pre-fix script was not kept (m1). The claim was tested by reconstruction, in exported
copies of the tag:

| run | result |
|---|---|
| committed script | finishes; all 12 output files byte-identical to the committed ones |
| the two key names changed back (`cal_slope` → `slope`, `cal_intercept` → `intercept`) | stops with `KeyError: 'slope'` in E4, after writing 9 files, all byte-identical to the committed ones |

- The three files it did not write (E4 table, `gates.csv`, `summary.json`) are the same three whose creation time falls in the
  second run. That matches the account in the document.
- The script was saved 11 seconds after the first run's last output.
- **No estimand changed, as far as can be shown.** The final script gives the registered estimands, because this audit's separate
  implementation of the protocol reproduces all its outputs. E4 has no verdict.

## 4. The four implementation choices of section 9

| choice | alternatives tested | effect |
|---|---|---|
| Leakage test 2: patients without a high-agreement recording enter training as missing rows; evaluation on all 380 | drop them from training: loss 0.014 [−0.052, 0.077]; restrict only the test recordings, with the Arm A model: −0.004 [−0.072, 0.062]; require eligibility in every repeat: same 380 patients | "not inflated" in all |
| E1 timing: early, mid and late pooled | separate: early −0.034 [−0.073, 0.011], mid 0.030 [−0.043, 0.116]; late has 1 patient | descriptive; no verdict |
| E5 limits over the graded shifts only | all nine shifts, ordered in ms: equivalent up to RF 8 ms, CNN 32 ms; below phase-free from RF 56 ms, CNN 112 ms | same limits |
| E6: fill value for patients without an eligible recording | lowest score, highest score, or patient dropped (1 patient, 4 of 4,370 rows) | AUROC moves by at most 0.001 |

**No verdict changes.**

## 5. E6: training folds only, paired contrasts and curves

**Confirmed: the linear model uses training folds only.** In this audit's version, the test patients' rows and labels are never
passed to the fit. Standardisation, the choice of C and the final fit use the outer-training patients. All 493,810 saved scores are
reproduced exactly, with the same C everywhere (0.1 in 22 folds, 1.0 in 3). The contrast is not fitted; only its fill value uses
data, and that comes from training patients.

E6 is still exploratory: the 7C audit had seen both baselines on the same patients.

| paired difference, correct phases | estimate [95 % CI] | 90 % CI |
|---|---|---|
| CNN − linear | 0.004 [−0.012, 0.020] | [−0.009, 0.017] |
| linear − RF | 0.103 [0.069, 0.138] | [0.074, 0.132] |
| CNN − contrast | 0.045 [0.014, 0.075] | [0.021, 0.069] |
| linear − contrast | 0.041 [0.013, 0.069] | [0.018, 0.064] |
| CNN − RF | 0.107 [0.072, 0.144] | [0.078, 0.137] |

CNN and linear model are equivalent within ±0.03. The linear model beats RF by more than 0.03.

**Deployed swaps and shift curve:**

| deployed arm | linear AUROC [95 % CI] | linear loss [95 % CI] | contrast AUROC [95 % CI] | contrast loss [95 % CI] | CNN − linear loss [95 % CI] |
|---|---|---|---|---|---|
| SW_sd | 0.162 [0.122, 0.205] | 0.741 [0.669, 0.803] | 0.139 [0.103, 0.178] | 0.723 [0.643, 0.795] | 0.003 [−0.026, 0.029] |
| SW_full | 0.149 [0.112, 0.191] | 0.753 [0.684, 0.813] | 0.139 [0.103, 0.178] | 0.723 [0.643, 0.795] | −0.001 [−0.029, 0.028] |
| f = 0.02 | 0.901 [0.864, 0.933] | 0.001 [−0.002, 0.004] | 0.861 [0.821, 0.897] | 0.000 [−0.003, 0.003] | −0.000 [−0.003, 0.002] |
| f = 0.05 | 0.890 [0.854, 0.923] | 0.012 [0.000, 0.024] | 0.851 [0.813, 0.886] | 0.011 [−0.002, 0.023] | −0.001 [−0.011, 0.009] |
| f = 0.1 | 0.863 [0.826, 0.896] | 0.039 [0.013, 0.066] | 0.826 [0.786, 0.863] | 0.035 [0.011, 0.058] | 0.007 [−0.010, 0.024] |
| f = 0.2 | 0.710 [0.670, 0.751] | 0.192 [0.151, 0.233] | 0.665 [0.632, 0.700] | 0.196 [0.156, 0.235] | 0.033 [0.008, 0.057] |
| f = 0.3 | 0.374 [0.340, 0.410] | 0.528 [0.475, 0.577] | 0.316 [0.279, 0.354] | 0.546 [0.478, 0.610] | 0.061 [0.032, 0.090] |
| f = 0.4 | 0.222 [0.181, 0.264] | 0.681 [0.618, 0.741] | 0.213 [0.171, 0.256] | 0.648 [0.572, 0.720] | 0.005 [−0.026, 0.034] |
| f = 0.5 | 0.184 [0.142, 0.228] | 0.718 [0.653, 0.779] | 0.186 [0.145, 0.231] | 0.676 [0.594, 0.748] | −0.006 [−0.038, 0.024] |
| 32 ms | 0.887 [0.851, 0.919] | 0.015 [0.003, 0.027] | 0.845 [0.806, 0.882] | 0.016 [0.004, 0.029] | −0.002 [−0.011, 0.008] |
| 56 ms | 0.846 [0.806, 0.883] | 0.057 [0.032, 0.083] | 0.804 [0.763, 0.846] | 0.057 [0.034, 0.081] | −0.003 [−0.023, 0.016] |

- The CNN's loss is larger than the linear model's at f = 0.2 and 0.3. At every other shift and both swaps the interval includes 0.
- **Why RF is lower (new):** the unfitted mean of RF's own 16 systole/diastole log ratios reaches only 0.729 [0.679, 0.775], against 0.861 for
  the log-mel contrast. RF already receives the contrast, but in a weaker form. This does not say which difference (bands, log
  before or after averaging, patient aggregation) is responsible.

## 6. What drives the quality-only AUROC

**Mainly the confidence signal (q1, q2), with some contribution from the column counts.** Heart rate and recording duration carry
almost nothing.

| signals given to the RF | AUROC [95 % CI] | without them |
|---|---|---|
| all 11 | 0.678 [0.629, 0.728] |  |
| confidence (q1, q2) | 0.636 [0.584, 0.691] | 0.653 [0.606, 0.704] |
| counts of cycles and selected columns (q5, q8–q11) | 0.611 [0.561, 0.664] | 0.662 [0.611, 0.714] |
| heart rate (q3, q4) | 0.531 [0.486, 0.578] | 0.671 [0.622, 0.721] |
| cycle variability (q6) | 0.506 [0.461, 0.552] | 0.677 [0.629, 0.727] |
| label coverage (q7) | 0.484 [0.437, 0.531] | 0.675 [0.626, 0.725] |
| recording duration (new, not among the 11) | 0.514 [0.466, 0.560] |  |

- Best single signal: q1, mean maximum state probability, 0.667 [0.616, 0.716]. Murmur patients have *higher* confidence. Next is q9, the
  number of selected systole columns, which is lower in murmur patients (AUROC 0.407; 0.593 reversed).
- No group is indispensable; the groups overlap.
- **It follows murmur grade:** 0.556 (I), 0.680 (II), 0.955 (III). Among Present patients the quality score correlates with
  the systole − diastole contrast (Spearman 0.64); among Absent patients it hardly does (0.12). The HSMM works on the same sound,
  so a loud murmur changes its output.

**Could RF or the CNN be using these signals?** Not directly, and there is no sign that they depend on them.

- **Inputs:** RF receives energy ratios and entropies. The CNN receives log-mel frames averaged per phase. Neither receives
  confidence, counts, heart rate or duration. RF's features predict the signals weakly (out-of-fold R² at most 0.28).
- **Adding the signals does not help:** RF retrained with them gains 0.004 [−0.007, 0.014]; adding the quality score to the CNN score gains 0.001 [−0.001, 0.003].
- **Performance holds among patients with similar quality scores (quintiles):** RF 0.781 [0.736, 0.825] (0.799 overall), CNN 0.895 [0.854, 0.930] (0.907 overall).
- **The reverse does not hold:** the quality score drops to 0.548 [0.480, 0.617] among patients with similar CNN scores.

This cannot exclude an indirect effect of segmentation on the pooled features themselves.

## 7. Numbers in docs/P7E_RESULTS.md

- 1,426 table numbers checked: **no mismatch**. The gate tables were read by eye against their files.
- 204 prose numbers checked: **four do not match** (the 0.025, 0.30, 0.05 and 53 s entries in m4). None affects a verdict.
- Overclaims: M2, M3 (summary table), M5 and the wording items in m4 and m5. M1 and M4 are missing context rather than false statements.

## Limits of this audit

- It uses the same data, folds and saved checkpoints, and the project's HSMM and preprocessing code.
- File creation times come from this computer's file system. They support the timeline but are not proof.
- Signals q1–q3 were recomputed for outer-test rows only; q4–q11 and all shift features for every row.
- The controls in M3, M5 and item 6 are post hoc and were not registered.

## Reproduce

```
.venv-deep/bin/python scripts/audit_p7e.py --out /some/dir/outside/the/repo stats labels features weka e5 e6 a1 crash choices drivers doc
```

The run takes about 7 minutes and needs the caches in `data/interim`, which are not in the repository.
