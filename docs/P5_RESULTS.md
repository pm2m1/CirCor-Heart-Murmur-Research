# P5_RESULTS — Phase 5: does correct cardiac-phase timing matter?

**Governing protocol:** `docs/PROTOCOL_V4_PREREG.md` with amendments P5-A1 and P5-A2, tag **`protocol-v4-prereg-a2`**
(commit `1023ac6`), lock `configs/protocol_v4_lock_a2.sha256` (verified by `scripts/p5_run.py` and
`scripts/p5_analyze.py` before they read any parameter). Earlier tags `protocol-v4-prereg` and `protocol-v4-prereg-a1`
are unchanged.

**Status.** Follow-up analysis on CirCor data already analysed in Phases 1–3. Pre-registration controls analytic
flexibility; it does not make the result an independent confirmation. No external validation in this phase.

Every number below comes from `scripts/p5_analyze.py` → `results/tables/p5/{gate,auroc,primary,secondary,agreement,
phase_counts_summary,support_audit_summary}.csv` and `results/logs/p5_analysis.json` (log: `results/logs/p5_analysis.log`).
Build: `scripts/p5_run.py` (`results/logs/p5_build.log`, `results/logs/p5_build_folds.csv`); WEKA:
`scripts/06_run_patient_level_weka.py p5 …` (`results/logs/run_p5.log`, `results/predictions/p5_predictions.csv`,
209,760 rows = 24 sets × 2 classifiers × 5 repeats × 874 patients).

## Gates
| gate | result |
|---|---|
| G1 detector parameters vs `results/logs/e4_models/r*_f*.json` | **pass**, 25/25 folds, max abs diff 0.0 |
| G-A Arm A vs G2 `E4q_<rep>` (RF and SMO; 8,740 rows each) | **pass**: stft and wpd, 8,740/8,740 rows matched, max abs score, `thr_spec80` and `thr_wacc` differences 0.0 |
| Section 1.3 and P5-A2 invariants (every recording, fold, representation, seed) | **pass** (no assertion failed; no zero-column phase; all features finite; S_k effective support identical to A in every row) |

T_r and T'_r fallbacks: 0 in every fold. Recordings without A features per fold: 16–25 (identical for stft and wpd and
identical across all arms by construction and assertion).

## Primary result (RF, stft; 874 patients; 2,000 joint subject resamples, seed 2)

| arm / contrast | AUROC or Δ | 95 % CI | 90 % CI | label |
|---|---|---|---|---|
| A correct phases | 0.7995 | [0.7567, 0.8413] | | |
| B_101 | 0.6775 | [0.6332, 0.7207] | | |
| B_202 | 0.5980 | [0.5460, 0.6489] | | |
| B_303 | 0.6578 | [0.6109, 0.7038] | | |
| B_404 | 0.6284 | [0.5805, 0.6742] | | |
| B_505 | 0.6470 | [0.5985, 0.6926] | | |
| C phase identities removed | 0.6491 | [0.6051, 0.6923] | | |
| **Δ̄ = mean_k [A − B_k] (primary)** | **+0.1578** | **[0.1170, 0.1994]** | **[0.1235, 0.1930]** | superiority: **"timing effect larger than the margin"**; equivalence: "equivalence not shown"; overall: **"timing effect larger than the margin"** |

The 95 % CI lower bound (0.117) is above +0.03, so by the pre-registered rule correct alignment of the automatic phase
labels improves patient-level RF AUROC by more than the 0.03 margin, on the same E4q-selected audio. As expected from
1.5, equivalence is not shown (here because the effect is large, not because the interval is wide).

**Seed sensitivity.** Δ_k: B_101 +0.1220 [0.0757, 0.1711]; B_202 +0.2015 [0.1496, 0.2583]; B_303 +0.1417
[0.0872, 0.1960]; B_404 +0.1710 [0.1201, 0.2231]; B_505 +0.1525 [0.1011, 0.2032]. SD across seeds 0.030, range
0.122–0.202. Folds with A > B_k: 25/25 for every seed. Leave-one-seed-out Δ̄: 0.147–0.167, every 95 % lower bound
≥ 0.104, labels unchanged in all five → **the result is not sensitive to the shift realization** (in the pre-registered
sense; the spread of Δ_k is itself as large as the margin, which is why Δ̄ averages five realizations).

**P5-A1 subset sensitivity.** Excluding the 9 patients with any outer-test recording that has A features but falls
below 40/40/10 under some B_k: Δ̄ = +0.1569 [0.1155, 0.1976], 90 % [0.1224, 0.1917], 865 patients, same labels.
Strict subset (descriptive; 846 patients, every recording passes in A and all B_k): +0.1525 [0.1139, 0.1931].
The primary result is the full-sample one above.

## Secondary contrasts (descriptive; same joint resamples; 95 % CIs)

| clf | rep | Δ̄ (A − B_k) | A − C | B̄ − C | A − S̄ (grouping) | S̄ − B̄ (S2 location) |
|---|---|---|---|---|---|---|
| RF | stft | +0.158 [0.117, 0.199] | +0.150 [0.099, 0.201] | −0.007 [−0.052, 0.037] | +0.152 [0.115, 0.189] | +0.005 [−0.020, 0.033] |
| RF | wpd | +0.148 [0.107, 0.188] | +0.146 [0.093, 0.195] | −0.002 [−0.048, 0.044] | +0.148 [0.110, 0.185] | −0.000 [−0.027, 0.027] |
| SMO | stft | +0.172 [0.125, 0.216] | +0.232 [0.169, 0.294] | +0.060 [0.006, 0.115] | +0.161 [0.118, 0.202] | +0.010 [−0.019, 0.039] |
| SMO | wpd | +0.179 [0.130, 0.225] | +0.235 [0.175, 0.291] | +0.055 [0.008, 0.106] | +0.139 [0.095, 0.182] | +0.040 [0.010, 0.070] |

Per-seed A − S_k and S_k − B_k, all AUROCs (mean of repeats ± SD and repeat-averaged) and folds are in
`secondary.csv` and `auroc.csv`. RF mean AUROCs: B̄ 0.642 (stft) / 0.644 (wpd); S̄ 0.647 / 0.644; C 0.649 / 0.646.

* **A − C** is confounded with feature count (C has 17 features per recording, A 34). With RF, the B arms are no better
  than C (B̄ − C ≈ 0): with wrong phases, the four-way split adds nothing over pooling the same audio. With SMO, B̄ − C
  is positive (+0.06 stft, +0.055 wpd), but SMO is descriptive only.
* **A − S̄ ≈ A − B̄** and **S̄ − B̄ ≈ 0** (RF, both representations): nearly the whole A − B difference is the
  phase-grouping component. S_k feeds exactly A's columns (identical audio) into the statistics and only regroups them,
  and it loses as much as the temporal shift B_k; where S2 lies adds little on top (SMO wpd: +0.040 [0.010, 0.070],
  descriptive).
* wpd behaves like stft throughout.

## Phase agreement (outer-test recordings, 15,035 per seed)
| seed | residual agreement (support `lab != 0`) | chance Σp² | residual on {1,2,4} B / S |
|---|---|---|---|
| 101 | 0.093 | 0.295 | 0.110 / 0.196 |
| 202 | 0.094 | 0.295 | 0.111 / 0.191 |
| 303 | 0.093 | 0.295 | 0.110 / 0.189 |
| 404 | 0.092 | 0.295 | 0.108 / 0.190 |
| 505 | 0.092 | 0.295 | 0.108 / 0.186 |

By murmur class (all seeds similar): residual 0.089–0.091 (Absent) vs 0.103–0.108 (Present); chance 0.293 vs 0.304.
Median offset d_r 35–37 columns for a median T_r of 70–72 columns. Residual agreement is far **below** chance: a shift
of 0.2–0.8 of a cycle puts labels systematically on the wrong phase, so B_k is a structured misalignment rather than
random labelling. The {1,2,4} columns are only partly regrouped by S_k (≈ 19 % unchanged). The "residual on {1,2,4}"
columns were added to the shift log for this description; they are not pre-registered.

## Coverage (P5-A1) and effective-support audit (P5-A2)
* Recordings with A features that fall below 40/40/10 under some B_k (counted with `phase_counts`): 133 of 74,654
  recording-fold rows (0.18 %); 31 of 14,938 outer-test rows (0.21 %); per seed 62–86 (all rows), 15–22 (test). Among
  recordings with A features these below-minimum counts are identical for stft and wpd: the pass/fail flags differ
  between the representations in only 14 rows, all without A features. (The per-phase column counts themselves differ
  in 20,037 of 75,175 rows, 19,818 of them with A features, because the STFT map has NaN edge columns and the WPD map
  none; no such difference changes a pass/fail flag in a row with A features.)
* Effective support (valid selected columns with label 1, 2 or 4; rows with A features): median 1,500 selected columns,
  A 1,192 (stft) / 1,193 (wpd), B_k 1,189–1,190. B_k's support differs from A's in 96 % of rows; Jaccard(A, B_k) mean
  0.629, median 0.633, 5th percentile 0.483, minimum 0.422 (all seeds and both representations alike). S_k's support
  equals A's in every row. So about a third of the audio entering B_k's statistics differs from A's (mainly true S2
  audio entering and relabelled-S2 columns leaving; P5-A1 item 3), whereas S_k isolates the grouping.

## Interpretation and limits (as pre-registered)
* Correct cardiac-phase alignment of the automatic labels matters for these cycle-aligned features: on the same
  selected audio, misaligned labels lose about 0.16 AUROC (RF stft), more than the gain of the cycle-aligned pipeline
  over the re-implemented baseline (H9b 0.083). With misaligned phases the aligned statistics are no better than
  pooling the same audio without phase identities (RF).
* A − B measures phase grouping plus knowledge of where S2 is (P5-A1 item 3); the S_k decomposition attributes almost
  all of it to grouping (descriptive).
* This does not show that the Phase-2 gain over whole-signal features was caused by timing alone, nor that window
  selection caused it; those questions rest on the G2 shortcut controls (H12a not established) and on Arm C.
* Random circular shifts are a misalignment control, not a perfect null; here they are systematically wrong-phase
  (residual agreement below chance). The estimate is the cost of this kind of misalignment.
* Inference is conditional on the frozen folds, the fitted models, Arm-A eligibility and the five prespecified shift
  realizations (B and S); the subject bootstrap does not cover model retraining or shift-generator randomness.
* The 25/25 fold counts are descriptive only (folds are not independent).

![Phase-5 primary result](../results/figures/p5_primary.png)

`results/figures/p5_primary.png`: left, repeat-averaged AUROC with 95 % CI of A, each B_k, each S_k and C (RF, stft);
right, Δ̄ with 95 % (thin) and 90 % (thick) CI against the ±0.03 band, per-seed A − B_k, A − S̄ and S̄ − B̄.

## Deviations, amendments and notes
1. **P5-A1** (coverage rule, phase-count log, subset sensitivity, Arm C on {1,2,4}, S2 and feasibility notes) and
   **P5-A2** (S_k control, support audit, inference scope) were written and tagged before any prediction or AUROC
   existed. The first Part-2 build (under P5-A1) was interrupted by the author; its 140 partial feature files were
   deleted unread and the build was rerun from scratch under P5-A2.
2. `results/tables/p5/support_audit.csv` (70 MB) is committed as `support_audit.csv.gz` under the pre-registered
   > 50 MB rule; the decompressed content's sha256 (`35eac2a7…e418f`) equals that of the uncompressed file written by
   the build. `shift_log.csv` (37 MB) and `phase_counts.csv` (20 MB) are plain CSV.
3. Label text: `configs/protocol_v4.json` writes "an effect >= 0.03 is not established" where the pre-registration
   writes "≥"; the label was not triggered. `tests/test_p5_protocol.py` compares the labels with ≥/>= and line-wraps
   normalised.
4. `auroc.csv` CIs come from the joint resamples (seed 2, as pre-registered); G2's single-arm AUROC CIs used seed 1, so
   A's CI differs slightly from G2's E4q_stft CI although A's point estimate and predictions are identical.
5. The figure also shows the S_k arms (not required by the prompt). After the first render, the y-axis headroom was
   increased so the arm labels do not overlap A's interval; the tables were byte-identical on the re-run.
6. `scripts/06_run_patient_level_weka.py`: only the `P5*` feature-file entries were added.

**Independent audit (2026-11-29):** clean; every result reproduces byte-for-byte and none of the 19 findings changes a
number or label. Findings, resolutions and the verification of the post-results code hardening are in
[`P5_AUDIT.md`](P5_AUDIT.md).
