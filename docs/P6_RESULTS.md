# P6_RESULTS — Phase 6: how much misalignment matters, and why consistent errors look harmless

**Governing protocol:** `docs/PROTOCOL_V5_PREREG.md` with amendment P6-A1, tag **`protocol-v5-prereg-a1`** (commit
`f9af829`), lock `configs/protocol_v5_lock_a1.sha256` (verified by `scripts/p6_run.py`, `scripts/p6_weka_cross.py` and
`scripts/p6_analyze.py` before they read any parameter). The original tag `protocol-v5-prereg` and its lock are unchanged.

**Status.** Follow-up analysis on CirCor data already analysed in Phases 1–5. Pre-registration controls analytic
flexibility; it is not independent confirmation. No external data.

Every number below comes from `scripts/p6_analyze.py` → `results/tables/p6/{gate,auroc,contrasts,q1_curve,tolerance,
q4_grade,q5_wacc,agreement_by_level,support_summary}.csv` and `results/logs/p6_analysis.json` (log
`results/logs/p6_analysis.log`). Build: `scripts/p6_run.py` (`results/logs/p6_build.log`, `results/logs/p6_build_folds.csv`,
`results/tables/p6/shift_log.csv`, `results/tables/p6/support_audit.csv.gz`). WEKA R1: `scripts/06_run_patient_level_weka.py
p6_r1 …` (`results/logs/run_p6_r1.log`; `results/predictions/p6_r1_predictions.csv`, 576,840 rows = 66 sets × 2
classifiers × 5 repeats × 874 patients; 13,200 jobs). R2: `scripts/p6_weka_cross.py` (`results/logs/run_p6_r2.log`;
`results/predictions/p6_r2_predictions.csv`, 576,840 rows; 3,300 jobs). Part-1 measurements: `results/tables/p6/
{seg_error,label_structure,design_numbers}*.csv`.

## Gates and invariants

| check | result |
|---|---|
| G1 detector parameters vs `results/logs/e4_models` | **pass**, 25/25 folds, max abs diff 0.0 |
| G-A: `P6A_<rep>` (R1) vs `P5A_<rep>` (RF and SMO) | **pass**, stft and wpd: 8,740/8,740 rows, y identical, no missing value, no duplicate key, max score / `thr_spec80` / `thr_wacc` difference 0.0 |
| G-R2: R2 with test arm A vs `P6A_<rep>` R1 | **pass**, stft and wpd: 8,740/8,740 rows, score and threshold differences exactly 0 |
| Invariants (1.6), every recording, fold, representation, level and seed | **pass**: 18,127,312 explicit checks, no failure; one mask for all arms; zero positions and label multisets preserved by every shift; swaps invertible with permuted counts; SW_sd support identical to A in every row; every eligible recording has ≥ 30 valid columns in each of S1, systole and diastole in every arm; identical missingness |
| Consistency with Phase 5 | A and the five Phase-5 B_k reproduce `results/tables/p5/auroc.csv` exactly (same rows and resamples); A − B̄_P5 = 0.1578 [0.1170, 0.1994], Phase 5's primary result |

T_r fallback: 0. Recordings without A features per fold: 16–25 (identical for stft and wpd and across all 33 arms).

## Main table (RF, stft; 874 patients; 2,000 joint subject resamples, seed 2)

| contrast | regime | Δ AUROC | 95 % CI | 90 % CI | label |
|---|---|---|---|---|---|
| Δ_0.02 = A − Ḡ_0.02 | R1 | +0.0157 | [+0.0045, +0.0270] | [+0.0064, +0.0253] | positive timing effect; an effect ≥ 0.03 is not established; practically equivalent within ±0.03 |
| Δ_0.05 | R1 | +0.0733 | [+0.0420, +0.1039] | [+0.0471, +0.0997] | timing effect larger than the margin |
| Δ_0.1 | R1 | +0.1059 | [+0.0717, +0.1441] | [+0.0758, +0.1384] | timing effect larger than the margin |
| Δ_0.2 | R1 | +0.1797 | [+0.1329, +0.2251] | [+0.1382, +0.2186] | timing effect larger than the margin |
| Δ_0.4 | R1 | +0.1181 | [+0.0762, +0.1616] | [+0.0816, +0.1550] | timing effect larger than the margin |
| **A − SW_sd** | R1 | +0.0094 | [−0.0108, +0.0296] | [−0.0075, +0.0270] | **practically equivalent within ±0.03** (superiority: no significant difference) |
| **A − SW_full** | R1 | +0.0079 | [−0.0157, +0.0297] | [−0.0116, +0.0264] | **practically equivalent within ±0.03** (superiority: no significant difference) |
| A − SW_half (mean of 5 seeds) | R1 | +0.0827 | [+0.0512, +0.1147] | [+0.0562, +0.1100] | timing effect larger than the margin |
| SW_half − SW_full | R1 | −0.0748 | [−0.1083, −0.0403] | [−0.1033, −0.0460] | "misaligned phases score higher — no timing benefit; investigate" (verbatim label, read as first − second: SW_half scores below SW_full) |
| SW_half − B̄_P5 | R1 | +0.0751 | [+0.0450, +0.1079] | [+0.0495, +0.1021] | timing effect larger than the margin (verbatim; read as SW_half above B̄_P5) |
| SW_sd − B̄_P5 | R1 | +0.1484 | [+0.1059, +0.1898] | [+0.1127, +0.1834] | (secondary, no label) |
| SW_full − B̄_P5 | R1 | +0.1499 | [+0.1085, +0.1910] | [+0.1151, +0.1848] | (secondary, no label) |
| Δ_0.02 | R2 | +0.0104 | [+0.0010, +0.0202] | [+0.0024, +0.0184] | descriptive |
| Δ_0.05 | R2 | +0.0807 | [+0.0470, +0.1130] | [+0.0523, +0.1079] | descriptive |
| Δ_0.1 | R2 | +0.1449 | [+0.1025, +0.1864] | [+0.1099, +0.1805] | descriptive |
| Δ_0.2 | R2 | +0.2777 | [+0.2305, +0.3276] | [+0.2381, +0.3207] | descriptive |
| Δ_0.4 | R2 | +0.1559 | [+0.1135, +0.2014] | [+0.1198, +0.1941] | descriptive |
| A − SW_sd | R2 | +0.2032 | [+0.1445, +0.2567] | [+0.1548, +0.2486] | descriptive |
| A − SW_full | R2 | +0.1936 | [+0.1336, +0.2465] | [+0.1446, +0.2379] | descriptive |
| A − SW_half | R2 | +0.1434 | [+0.1063, +0.1772] | [+0.1137, +0.1727] | descriptive |

Arm AUROCs (RF, stft, 95 % CI): A 0.7995 [0.757, 0.841]; Ḡ_0.02 0.784, Ḡ_0.05 0.726, Ḡ_0.1 0.694, Ḡ_0.2 0.620, Ḡ_0.4 0.681
(R1); SW_sd 0.790 [0.743, 0.831], SW_full 0.792 [0.747, 0.833], SW_half 0.717 [0.677, 0.757] (R1); SW_sd 0.596 [0.551, 0.641],
SW_full 0.606 [0.564, 0.651], SW_half 0.656 [0.621, 0.693] (R2); B̄_P5 0.642 [0.606, 0.675]. All values, per seed and with
CIs: `results/tables/p6/auroc.csv`.

## Q1 — Tolerance

**Tolerance threshold (pre-registered wording): "meaningful loss established at f = 0.05 (28 ms)."** At f = 0.02 (a shift of
one column, 8 ms, in most recordings; 11.2 ms at the median cycle) the loss is positive but below the margin and the 90 % CI
lies inside ±0.03 ("practically equivalent within ±0.03"). From f = 0.05 on, every level's 95 % lower bound exceeds 0.03.

* **The curve is not monotone in size:** Δ rises to +0.180 at f = 0.2 and falls to +0.118 at f = 0.4 (R1; R2 +0.278 → +0.156).
  All levels from 0.05 meet the rule, so the threshold is unaffected. At f = 0.4 almost no label stays in place (residual
  agreement 0.036 vs 0.272 at 0.2); one possible reading, not tested here, is that a shift of 0.4 or 0.6 of a cycle maps
  systole and diastole roughly onto each other, and Q2 shows such exchanges are partly learnable.
* **Seed spread** (SD of the five per-seed Δ, R1): 0.004, 0.010, 0.020, 0.023, 0.021 for f = 0.02 … 0.4 (Phase 5: 0.030).
* **Residual label agreement** (outer-test recordings): 0.923, 0.799, 0.608, 0.272, 0.036.
* **Agreement with reference annotations on the curve** (1.5.1, P6-A1; corrected after the audit, `docs/P6_AUDIT.md`
  finding 1). The pre-registered summary covers only the **2,961 of 3,007** recordings with at least one reference onset
  matched within 150 ms: pooled per-recording median disagreement 0.019 of a cycle (10.25 ms; IQR 0.016–0.046,
  10.25–28.8 ms; 90th percentile 0.144, 69.75 ms). **46 of 3,007 recordings (1.5 %) have no matched onset** (45 whose
  reference onsets are all unmatched, 1 without reference onsets); they are excluded from that summary.
  **Post-audit, full denominator** (descriptive; `scripts/p6_agreement_full.py` → `results/tables/p6/
  agreement_full_denominator.csv`, the 46 counted as failures above every level): median 0.019 of a cycle (10.25 ms), IQR
  0.016–0.048 (10.25–29.75 ms), 90th percentile 0.166 (70.25 ms); share of all 3,007 recordings below f = 0.02 / 0.05 /
  0.1 / 0.2 / 0.4: 54.7 % / 75.8 % / 84.8 % / 92.3 % / 98.5 % (matched-only: 55.6 / 76.9 / 86.2 / 93.8 / 100 %, the last
  by construction because matched disagreements cannot exceed 150 ms). Reading either way: the median sits at the f = 0.02
  level, where the loss is below the margin; the upper quartile reaches f ≈ 0.05, where a loss larger than the margin is
  established; the worst decile lies between f = 0.1 and 0.2 (full-denominator 90th percentile 0.166 of a cycle,
  70.25 ms). Failures: 46/3,007 recordings (1.5 %) with no matched onset; 32.1 % of recordings with at least one unmatched
  reference onset (of the 3,006 with reference onsets); 6.8 % of reference onsets unmatched within 150 ms. Caveats: this
  agreement is likely optimistic (the reference labels come from automatic algorithms reviewed by physiologists on
  high-quality sections, and the HSMM was trained on such labels), half of the 10.25 ms median is a half-frame grid
  offset, and real disagreements vary from beat to beat, whereas G_f moves every boundary of a recording by the same
  amount. The full-denominator version of the figure is `results/figures/p6_tolerance_fulldenom.png`
  (the pre-registered figure below is unchanged).
* R2 (deployed) follows R1 up to f = 0.05 (+0.010, +0.081) and is larger from f = 0.1 on (+0.145, +0.278, +0.156).

![Phase-6 tolerance curve](../results/figures/p6_tolerance.png)

`results/figures/p6_tolerance.png`: Δ_f with 95 % CI, R1 (blue) and R2 (orange), RF stft, against f (left) and ms (right,
log scales); grey band ±0.03; grey shading = IQR, solid line = median and dashed line = 90th percentile of the agreement
with reference annotations.

## Q2 — Consistent vs random misalignment; SW_half (P6-A1)

* **Consistent swaps are learnable when the model is retrained (R1):** A − SW_sd = +0.009 [−0.011, +0.030] and A − SW_full
  = +0.008 [−0.016, +0.030], both "practically equivalent within ±0.03". As pre-registered, this shows that a consistent
  relabelling is learnable; it does not show that segmentation errors are harmless. Both swaps score far above the
  Phase-5 random shifts (SW − B̄_P5 ≈ +0.15).
* **SW_half** (the Oliveira et al. 2022 "reversed sequence" manipulation: S1↔S2 and systole↔diastole in a random half of
  the recordings, present in training) loses 0.083 [0.051, 0.115] (R1), more than the margin; it is worse than the
  consistent full swap (−0.075 [−0.108, −0.040]) and better than random shifts (+0.075 [+0.045, +0.108]). Per seed:
  0.070–0.094. So in this phase-aware pipeline, *inconsistency* (not the swap itself) is what costs: the same swap applied
  to every recording costs nothing measurable, applied to half of them it costs about half of the random-shift loss.
* **Oliveira et al. 2022, qualitative only:** their RF "overall performance" fell from 0.810 (with segmentation) to 0.764
  (reversed half), about the level without segmentation (0.76). Their features are not phase-specific and their dataset,
  task and metric differ, so the effect sizes are not compared. Both studies find a loss for the half-reversed setting
  in a retrained (R1-type) model.

## Q3 — Retrained vs deployed (R2, descriptive)

A model trained on correct labels is not robust to misaligned labels at test time: A − SW_sd = +0.203 and A − SW_full =
+0.194 in R2 (vs ≈ +0.01 in R1), A − SW_half = +0.143 (vs +0.083), and Δ_f ≥ R1's from f = 0.1 on (up to +0.278 at f = 0.2,
where the deployed model's AUROC is 0.522). With SMO (descriptive) the deployed swaps fall below chance (A − SW ≈ +0.54 to
+0.56, i.e. AUROC 0.24–0.25: the systole/diastole ratio features flip sign). R2 measures robustness and R1 information: the
consistent swaps keep the information (R1) but break a deployed model (R2).

![Phase-6 swaps](../results/figures/p6_swaps.png)

`results/figures/p6_swaps.png`: AUROC (95 % CI) of A, SW_sd, SW_full, SW_half (mean of 5 seeds) and B̄_P5 (R1 only), RF stft;
left R1, right R2.

## Secondary (descriptive): SMO and wpd

Δ (point estimates; CIs in `contrasts.csv`):

| contrast | regime | RF stft | RF wpd | SMO stft | SMO wpd |
|---|---|---|---|---|---|
| Δ_0.02 / 0.05 / 0.1 / 0.2 / 0.4 | R1 | .016 / .073 / .106 / .180 / .118 | .011 / .059 / .102 / .174 / .102 | .008 / .059 / .116 / .229 / .127 | .007 / .037 / .113 / .239 / .105 |
| A − SW_sd / A − SW_full | R1 | .009 / .008 | .006 / −.004 | −.009 / −.009 | −.012 / −.007 |
| A − SW_half | R1 | .083 | .104 | .106 | .106 |
| Δ_0.02 / 0.05 / 0.1 / 0.2 / 0.4 | R2 | .010 / .081 / .145 / .278 / .156 | .011 / .068 / .135 / .277 / .162 | .009 / .067 / .138 / .271 / .460 | .009 / .049 / .115 / .256 / .439 |
| A − SW_sd / A − SW_full / A − SW_half | R2 | .203 / .194 / .143 | .223 / .211 / .161 | .564 / .560 / .261 | .548 / .538 / .256 |

The pattern is the same for both representations and classifiers: a small loss at f = 0.02, a loss above the margin from
f = 0.05 (SMO wpd: 0.037), consistent swaps ≈ 0 in R1 and large in R2, the half swap in between.

## Q4 — Murmur grade (descriptive; committed Phase-5 predictions; RF stft)

Present patients with a systolic murmur of the grade (no diastolic murmur) vs all 695 absent patients; subject bootstrap
within each restricted set (2000, seed 2).

| systolic grade | n present | AUROC A [95 % CI] | AUROC B̄_P5 [95 % CI] | A − B̄_P5 [95 % CI] |
|---|---|---|---|---|
| I/VI | 102 | 0.717 [0.659, 0.776] | 0.577 [0.537, 0.616] | +0.141 [0.085, 0.198] |
| II/VI | 27 | 0.826 [0.727, 0.911] | 0.583 [0.507, 0.655] | +0.243 [0.134, 0.353] |
| III/VI | 45 | 0.981 [0.951, 0.999] | 0.827 [0.782, 0.868] | +0.154 [0.115, 0.197] |

The timing effect is positive in every grade; its size does not differ clearly between grades (overlapping intervals; grade
II has 27 patients). Louder murmurs are easier for both arms (grade III: A 0.98, B̄ 0.83). No test between grades.

## Q5 — Weighted accuracy (descriptive)

Official binary weighted accuracy at the inner-fold `thr_wacc`, mean ± SD over 5 repeats (definition of
`scripts/p4_operating_points.py`): RF — A 0.702 ± 0.013, B̄_P5 0.582 (seeds 0.553–0.604), W_stft 0.674 ± 0.010; SMO — A
0.734 ± 0.005, B̄_P5 0.573 (0.563–0.578), W_stft 0.685 ± 0.006. **Not comparable with the Challenge leaderboard**: the
Challenge scored a hidden test set on a three-class task; here Unknown patients are excluded, the task is binary and the
values are cross-validated on the public training set. The ranking matches AUROC (A > W_stft > B̄_P5).

## Interpretation and limits (as pre-registered)

* Correctly timed automatic phase labels matter, and the tolerance is narrow: added misalignment of 0.05 of a cycle (about
  28 ms) already costs more than the 0.03 margin; one column (8 ms) costs less.
* Consistent relabelling is learnable when the model is retrained (SW_sd, SW_full ≈ A), but not by a deployed model (R2);
  inconsistent relabelling (SW_half, random shifts) costs information even with retraining. This reconciles the small
  drop reported for swapped phases with Phase 5's large drop for random shifts only qualitatively.
* A small A − SW_sd shows learnability of consistent relabelling, not that segmentation errors are harmless; real errors
  are neither consistent nor constant.
* The curves are conditional on these folds, fitted models, Arm-A eligibility and the five shift seeds; the bootstrap does
  not cover model retraining or shift-generator randomness. Δ_f is the cost of *added* misalignment on top of the automatic
  labels; placing the agreement with reference annotations on the f axis is approximate and the agreement is likely
  optimistic. G_0.4 is not a replication of Phase-5 B. No multiplicity correction (the five levels are one curve). Q4 and
  Q5 are descriptive.

## Deviations and notes

1. **P6-A1** (diastolic sentence, exact seed strings, agreement-with-reference framing, Oliveira 2022 facts, SW_half) was
   committed and tagged before any Phase-6 feature, prediction or AUROC existed; `scripts/p6_00_seg_error.py` was rerun
   under it (columns renamed, summary extended; earlier numbers unchanged).
2. The Part-1 label-structure check (`p6_00_label_structure.py`) covers the original arms only; SW_half's support is
   audited in the build (`support_audit.csv.gz`, rows with A features: Jaccard with A median 1.0 for seeds 101, 404 and
   505 and 0.78 for seeds 202 and 303 — seed-dependent because about half of the recordings are swapped — means
   0.795–0.802; every eligible recording keeps ≥ 38 valid columns per phase; corrected after the audit, finding 2).
3. The first run of `scripts/p6_analyze.py` passed both gates (written to `gate.csv`) and then stopped with a pandas error
   in the consistency check (summary rows for single-column arms were listed twice in the AUROC table). No other table or
   number had been written. The duplicate listing was removed and the script rerun from the start; gates identical.
4. `results/predictions/p6_r2_predictions.csv` is 53 MB and committed as plain CSV: the pre-registered gzip rule covers log
   tables, and the analysis reads the predictions by their plain path. `shift_log.csv` (27 MB) is plain;
   `support_audit.csv` (> 50 MB) is committed as `support_audit.csv.gz` (`gzip -n -9`).
5. `scripts/06_run_patient_level_weka.py`: only the `P6*` feature-file entries were added.
6. The superiority labels are attached verbatim to `SW_half − SW_full` and `SW_half − B̄_P5` as pre-registered (P6-A1); for
   these contrasts they are read as "first − second", not as statements about correct timing.

**Independent audit (2026-11-30):** clean; every analysis output reproduces byte-for-byte and none of the 14 findings changes
a number, label or the tolerance threshold. Findings, resolutions, the post-audit full-denominator agreement summary and the
verification of the post-results code hardening: [`P6_AUDIT.md`](P6_AUDIT.md).
