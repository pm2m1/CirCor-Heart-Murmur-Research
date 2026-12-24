# P7C_ADDENDUM: corrections and interpretation after the Phase 7C audit

**Date:** 2026-12-24. **Applies to:** `docs/P7C_RESULTS.md` at tag `phase7c-results` (`f5c70c6`).
**Source:** the independent audit, `docs/P7C_AUDIT.md` and `scripts/audit_p7c.py` (`d7870a2`), which is accepted.

The audit had no critical finding. No result, table, lock or existing tag is changed. Where this addendum and
`docs/P7C_RESULTS.md` differ, this addendum applies. Intervals are 95 % CIs from the registered bootstrap unless marked.

## 1. Corrections

| topic | `docs/P7C_RESULTS.md` | correct |
|---|---|---|
| Reused job results (section 7.1) | 65 "job result" lines | **64**. The count also matched the sentence "14 job results on disk". `results/tables/p7c/compute_summary.csv` and its log carry the same error and are left as they are. |
| Interruption 3 (section 7.1) | about 2026-12-24 04:15 | **after 04:16:59**, when the segment's last checkpoint was written, and before 04:21:19, when the interruption was logged |
| Version control of the scripts | not stated | `scripts/p7c_run.py` and `scripts/p7c_build.py` were first committed with P7C-A2 (`5cd42b3`, 2026-12-24 04:27), **after 61 fits** had been made |
| Nature of P7C-A1 (section 7.2) | described correctly, but not marked as more than a compute change | A1 was **not compute-only**: it **replaced the replication rule**. Only A2 and A3 were compute-only. |

- **Scripts:** the exact version used for the first 61 fits cannot be recovered from git. The audit refitted 18 of those
  fits with both the A1 and the A3 model code, and every refit gave exactly the saved weights.
- **A1:** it was committed on 2026-12-02 at 14:59, before any real-data fit (the first checkpoint is from 15:31).
  Applied to the final numbers, the original rule gives the same verdict, "pattern replicated", for both the CNN and RF.

## 2. Interpretation of the deployed swap loss

**The loss is a reversed ranking, not lost information.** The deployed SW_full AUROC of the CNN is 0.154 [0.115, 0.197].
The model still separates the classes, but in the wrong direction.

| score | correct phases | phases swapped |
|---|---|---|
| systole − diastole level alone (not fitted to labels) | 0.859 | 0.141 |
| linear model on the phase-pooled log-mel means | 0.894 | 0.170 |
| phase-pooled CNN (REF, R2_SW_full) | 0.907 | 0.154 |

- Patients with a murmur have a loud systole and a quiet diastole. The swap reverses that contrast, so the clearest
  murmurs get the lowest scores.
- A linear model without any CNN shows the same reversal. It follows from phase-pooled inputs, not from network depth.
- **The CNN − RF gap in deployed loss (0.559 [0.500, 0.619]) does not show that deep models are more fragile.** It
  reflects how each model encodes the systole–diastole contrast. RF falls towards chance (0.606) instead of reversing.

The 0.752 loss and the REPLICATED verdict stand as reported. The linear-model and contrast values are post-hoc audit
results, not registered endpoints.

## 3. Timing: small temporal offsets

Loss of the deployed model at G f = 0.05 (labels shifted by 5 % of the cardiac cycle):

| model | deployed loss | 95 % CI | 90 % CI |
|---|---|---|---|
| CNN | 0.011 | [0.004, 0.018] | [0.005, 0.017] |
| RF stft | 0.081 | [0.047, 0.113] | [0.052, 0.108] |
| CNN − RF | −0.070 | [−0.101, −0.036] | [−0.096, −0.042] |

The CNN loses little under this offset, and its 90 % CI lies inside ±0.03. RF loses more than the margin. The composite
verdict does not cover this arm, so REPLICATED does not extend to Phase 6's sensitivity to small timing shifts.

## 4. Limits

- **Blinding cannot be proven.** Job files with test scores and labels were on disk before A2 (19 files) and A3 (27
  files). No log shows that an outcome was computed or viewed, but the audit cannot prove that nobody did. Neither
  amendment changes a fit.
- **Exact reproduction of the saved results holds on MPS only.** Training on CPU gives different weights and scores: on
  the one fold tested (repeat 0, fold 0, seed 1), REF's AUROC is 0.886 on MPS and 0.905 on CPU. CPU reruns agree exactly
  with each other, but not with the saved MPS fits. The cause is rounding error amplified by training; the same weights
  scored on both devices agree within 7.7e-07. Exactness was tested on one machine and one torch version.

## 5. Status of the minor findings

Numbering follows `docs/P7C_AUDIT.md`.

| # | finding | status |
|---|---|---|
| m1 | 65 "job result" lines should be 64 | **Corrected** in section 1; original files unchanged |
| m2 | interruption 3 timed too early | **Corrected** in section 1 |
| m3 | run and build scripts first committed after 61 fits | **Disclosed** in section 1; cannot be undone; refits match exactly |
| m4 | the settings hash stored with each fit is a constant (the A1 lock), so it cannot detect a code change | **Accepted, not fixed.** The evidence that fits are interchangeable is G-A2, G-A3 and the audit's 58/58 refits, not this hash |
| m5 | "before any outcome" (A2, A3) rests on a statement, not on proof | **Accepted as a limit** in section 4 |
| m6 | the CNN's small timing-offset loss differs from RF and was not pointed out | **Addressed** in section 3 |
| m7 | inner folds are not fully independent: the label models for training patients also used inner-validation annotations, and one inner fold serves both early stopping and thresholds | **Accepted as a limit, not fixed.** Outer-test data are not involved; thresholds may be slightly optimistic; AUROC does not use them |
| m8 | the MPS–CPU difference of 0.253 is not labelled | **Clarified here:** it is the maximum over 11 scored variants and comes from a deletion probe (`probe_perm_YDS`); REF's own maximum is 0.184 |

The two major findings are addressed in section 2 (M1) and section 1 (M2). Phase 7C is closed with this addendum.
