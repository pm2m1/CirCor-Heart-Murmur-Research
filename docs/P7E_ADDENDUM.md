# P7E_ADDENDUM: corrections to P7E_RESULTS after the independent audit

**Date:** 2026-12-25. **Applies to:** `docs/P7E_RESULTS.md` (commit `9a84da6`, tag `phase7e-results`). **Audit:**
`docs/P7E_AUDIT.md` (commit `bc7aa34`).

The audit is accepted in full. **No result, table, lock or tag is changed.** `docs/P7E_RESULTS.md` keeps its text; the only
change to it is a link to this addendum at the top. Where this addendum differs from `docs/P7E_RESULTS.md`, this addendum
applies. The audit found no critical issue, and every registered verdict (E1–E5) and every E6 number was reproduced. The
corrections below concern interpretation, wording and four prose numbers. The numbers quoted here come from
`docs/P7E_AUDIT.md`, which is post hoc. Its controls were not registered.

## 1. Disclosure: outcomes were on disk when the analysis script was last edited

When `scripts/p7e_analyze.py` was last edited (saved 21:32:06 on 2026-12-24), the outputs of **E1, E2, E3, E5 and E6** were
already on disk. Its first run wrote every E1, E2, E3, E5 and E6 table by 21:31:55 and then stopped with the E4 `KeyError`.

The edit renamed two keys (`slope` → `cal_slope`, `intercept` → `cal_intercept`). The pre-fix version was never committed
and cannot be recovered. The audit reconstructed it: with the two keys changed back, the committed script stops at the
same point, after writing 9 files that are byte-identical to the committed ones. No estimand changed, as far as this can be
shown.

`docs/P7E_RESULTS.md` section 1 described the fix but did not say that these outcomes already existed (audit m1).

## 2. Major findings and corrected wording

**M1. The E5 timing tolerance is not specific to the CNN.**
- The linear model on the same log-mel inputs tolerates shifts as well as the CNN. At f = 0.1, CNN − linear loss is 0.007
  [−0.010, 0.024] (90 % CI inside ±0.03). RF loses 0.105 [0.066, 0.146] more than the linear model.
- Corrected wording: *"The registered label holds: the RF's deployed loss at f = 0.1 exceeds the CNN's by more than the
  margin. A linear model on the CNN's log-mel inputs loses no more than the CNN. The gap therefore follows the input
  representation and phase pooling, and it is not evidence that deep learning tolerates timing errors better."*

**M2. "It is not lost information" (section 6) is wrong for the large shifts.**
- The ranking reverses from f = 0.3, and information is also lost. Turned round, the CNN's score (1 − AUROC) stays below
  its correct-phase AUROC (0.907):
  - f = 0.3: 0.224 [0.182, 0.265] below; also 0.096 [0.046, 0.145] below the CNN phase-free model;
  - f = 0.4: 0.128 [0.087, 0.170] below;
  - f = 0.5: 0.101 [0.063, 0.141] below;
  - deployed SW_sd: 0.070 [0.038, 0.104] below;
  - deployed SW_full: 0.061 [0.029, 0.094] below.
- Corrected wording for section 6: *"From f = 0.3 the CNN's ranking reverses (AUROC 0.317, 0.221, 0.194). Turned round, the
  score still loses 0.10–0.22 of AUROC against correct phases; at f = 0.3 it is below the phase-free model. The large-shift
  failure is a reversal plus a loss of information."*
- The same caution applies, more weakly, to `docs/P7C_ADDENDUM.md` section 2. The reversal dominates for the deployed
  swaps, but about 0.06–0.07 of AUROC is lost.

**M3. E1 leakage test 2 cannot isolate segmentation error; the summary overstates it.**
- The high-agreement model uses 697 of 3,007 recordings. A post-hoc control with equally many random recordings of the
  same patients (5 draws) loses 0.070 [0.009, 0.123] against Arm A, just from using fewer recordings.
- High-agreement recordings do no worse than this control: control − high-agreement −0.051 [−0.104, 0.003].
- Corrected wording for the summary table: verdict *"not shown to be inflated (lower 95 % bound not > 0.03); the test
  cannot separate segmentation quality from the smaller number of recordings, and the loss interval reaches 0.081."*

**M4. The quality-only AUROC (0.678) looks like murmur loudness, not a segmentation artefact.**
- By systolic grade it is 0.556 (I), 0.680 (II) and 0.955 (III).
- It is driven mainly by HSMM confidence (q1, q2). Murmur patients have higher confidence.
- Among patients with similar CNN scores it falls to 0.548 [0.480, 0.617].
- Heart rate contributes almost nothing: q3, q4 alone give 0.531; without them, 0.671.
- Adding the signals does not help RF (+0.004 [−0.007, 0.014]) or the CNN (+0.001 [−0.001, 0.003]).
- Corrected wording for section 2: *"The registered sentence holds literally: segmentation behaviour carries label
  information. It should not be read as leakage. The signal follows murmur grade, which is consistent with a loud murmur
  changing the HSMM's output on the same sound. Neither RF nor the CNN receives these signals, and adding them does not
  help."* The earlier caveat named only heart rate, which is not the main driver.

**M5. E3 supports the prediction but does not identify the mechanism.**
- From f = 0.2 to 0.3 the swap overlap rises from 0.056 to 0.306, but the retrained loss hardly changes: −0.012
  [−0.053, 0.029].
- Shift direction is random per recording. Left and right shifts give the same label in 6 % of the selected
  systole/diastole columns at f = 0.2 and in 80 % at f = 0.5. Labels therefore become consistent across recordings near
  half a cycle, whether or not they resemble a swap.
- Corrected wording for section 4: *"Supported: the retrained loss is lower at f = 0.5 than at f = 0.2. Both the swap
  overlap and the agreement between left and right shifts rise towards half a cycle, so the result does not decide between
  'resemblance to a swap' and 'labels consistent across recordings'. 'The retrained loss falls as the swap overlap rises'
  is a correlation."*

## 3. Minor findings and corrected wording

**m1. Outcomes were on disk when the analysis script was last edited.** Disclosed in section 1 above.

**m2. "Fixed in code before any outcome" (section 9, item 4) cannot be verified for two of the four choices.**
- The E1 timing split and the E5 shift limits live in `scripts/p7e_analyze.py`. Its only surviving version is later than
  the first outcomes.
- All Phase-7E run scripts were first committed together with the results. The build, WEKA, E5 and E6 scripts predate
  their own outputs.
- Corrected wording: *"Fixed in code before the corresponding outputs existed: verifiable for the E1 leakage-2 training
  rule and the E6 fill values; not verifiable for the timing split and the E5 limits."* The audit found that no
  alternative to any of the four choices changes a verdict.

**m3. E2 could hardly have given anything but "inconclusive".**
- "Flat" needs a 90 % CI narrower than 0.06, and both positive verdicts need two flat arms. The actual widths are
  0.133–0.172.
- Corrected wording: *"E2 is inconclusive and is no evidence for or against either hypothesis; with these tertile sizes no
  verdict other than 'inconclusive' was realistically attainable."*

**m4. Wrong or loose statements in the text.** Corrected versions:
- Section 5, retrained models at `thr_wacc`: they *trade specificity for sensitivity* (SW_half R1: sensitivity +0.111,
  specificity −0.286), not the reverse.
- Section 6, "up to f = 0.2 … the CNN's deployed loss is smaller": at f = 0.02 the 95 % CI of RF − CNN includes 0
  ([−0.000, 0.019]). Correct: *"from f = 0.05 to 0.2 and at both fixed shifts the CNN's deployed loss is smaller; at
  f = 0.02 the difference is not significant."*
- Section 8, "34 statistics per phase": correct is *34 statistics per recording, of which 32 already compare two phases.*
- Section 8, "the same per-phase means in another order": true for SW_sd only. Under SW_full, S1 is also replaced by S2.
- The four wrong prose numbers are listed in section 4.

**m5. "Deployed mismatches fail mainly by missing murmurs" was shown for RF only.**
- E4 contains no CNN arm.
- The explanation of the `thr_wacc` behaviour ("labels are mixed") was not tested.
- Corrected wording: *"For the RF, deployed convention mismatches fail mainly by missing murmurs. This was not examined for
  the CNN or the baselines, and the reason for the `thr_wacc` behaviour was not tested."*

## 4. The four wrong prose numbers

| section of P7E_RESULTS | stated | correct | source |
|---|---|---|---|
| 2 (E1 secondary) | systole↔diastole swap rate −0.015 [−0.025, −0.004] | −0.015 [−0.024, −0.004] | `results/tables/p7e/e1_primary.csv` (lo95 = −0.02449, hi95 = −0.00394; the table in P7E_RESULTS already shows −0.024) |
| 5 (E4) | sensitivity falls by "0.30–0.34 for deployed F at p ≥ 0.75" (specificity-80 threshold) | 0.32–0.34 | `results/tables/p7e/e4_calibration_threshold.csv` (F p=0.75 −0.335, F p=0.9 −0.339, SW_full = F p=1 −0.316) |
| 5 (E4) | specificity falls by "only 0.02–0.05" | 0.02–0.045 (largest fall 0.0446, deployed SW_sd) | same table |
| 1 (run record) | E6 "about 53 s per fold" | 53–66 s per fold, median 61 s | `results/logs/p7e_e6.log` |

None of the four affects a verdict.
