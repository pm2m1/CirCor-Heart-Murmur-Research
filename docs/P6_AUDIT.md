# P6_AUDIT — independent audit of the Phase-6 results

**Date:** 2026-11-30. **Audited:** branch `phase6-tolerance` at commit `7358d75` (tag **`phase6-results`**), governing
protocol `docs/PROTOCOL_V5_PREREG.md` with amendment P6-A1 (tag `protocol-v5-prereg-a1`, commit `f9af829`, lock
`configs/protocol_v5_lock_a1.sha256`); original pre-registration tag `protocol-v5-prereg` (commit `507e680`, lock
`configs/protocol_v5_lock.sha256`).

**Scope.** `docs/PROTOCOL_V5_PREREG.md` (with P6-A1) and `configs/protocol_v5.json` against `scripts/p6_run.py`, the R2
runner (`src/ec418/weka/cross.py`, `scripts/p6_weka_cross.py`), `scripts/p6_analyze.py`,
`src/ec418/features/phase_shift_p6.py` and `tests/test_p6.py`, line by line: graded-shift generator, seed strings and
sign draw; SW_sd / SW_full / SW_half mappings and the SW_half seed string; mask order; eligibility; R2 using Arm-A-trained
models and Arm-A inner-fold thresholds; joint bootstrap without score averaging; CI levels; decision labels; the
tolerance-threshold rule; the reference-agreement computation. Reproduction of every analysis output; lock files at both
tags.

**Outcome: clean.** No finding changes any reported number, label or the tolerance threshold.

## Verification

* **Locks.** Both lock files verify at their tags (5 files each, 0 mismatches); neither lock file and none of the five
  locked files changed between `protocol-v5-prereg-a1` and `7358d75`; remote tags point to `507e680` and `f9af829`.
* **Timing of outputs.** All 1,650 feature files (`data/interim/p6/features`), `p6_r1_predictions.csv` and
  `p6_r2_predictions.csv` were created after the P6-A1 commit (2026-11-30 21:13:18 +05:30): first feature file 21:16:30,
  R1 predictions 21:33, R2 predictions 21:38.
* **Byte-for-byte rerun.** `scripts/p6_analyze.py`, re-run in a clean `git archive` copy of `7358d75`, reproduced all nine
  tables (`results/tables/p6/{gate,auroc,contrasts,q1_curve,tolerance,q4_grade,q5_wacc,agreement_by_level,
  support_summary}.csv`), `results/logs/p6_analysis.json`, `results/figures/p6_tolerance.png`, `results/figures/p6_swaps.png`
  and the printed log (the committed log carries one extra trailing line `exit 0` from the shell redirect).
* **Graded offsets and SW_half draws.** All **1,879,375** graded offsets (75,175 recording-fold rows × 5 levels × 5 seeds;
  seed strings `p6g:0.02 / 0.05 / 0.1 / 0.2 / 0.4:{k}:{rec_id}`, sign −1 if u < 0.5, |d| = max(1, round(f T_r))) and all
  **375,875** SW_half draws (`p6h:{k}:{rec_id}`, swap if u < 0.5) were recomputed with independent code from the shift log:
  0 mismatches; no T_r fallback.
* **Independent re-derivation of 14 contrasts** (RF, stft; own wide table, own subject resampling with the protocol's
  algorithm and seed, rank-based Mann-Whitney AUROC): Δ_f for all five levels (R1), Δ_0.02 and Δ_0.2 (R2), A − SW_sd,
  A − SW_full, A − SW_half, SW_half − SW_full, SW_half − B̄_P5 (R1), A − SW_sd (R2) and A − B̄_P5: every point estimate and
  every 95 % and 90 % bound equal to `contrasts.csv` within 3.3e-16. Applying the decision rules by hand to these numbers
  gives the committed labels and "meaningful loss established at f = 0.05 (28 ms)".
* **R2 identity.** All 1,650 R2 training ARFFs are byte-identical to R1's `P6A_<rep>` outer-training ARFF of the same
  (repeat, fold); every R2 test ARFF is byte-identical to R1's outer-test ARFF of the same arm. All 576,840 R2 rows carry
  exactly Arm A's R1 `thr_spec80` and `thr_wacc` of the same (repeat, fold, classifier), and y equals A's. (In R1 the
  corrupted arms have their own thresholds, e.g. SW_sd's differ from A's in 8,740/8,740 rows.)
* **Reference agreement.** An independent re-decode of repeat 0, outer fold 0 (HSMM via the project library as the
  protocol prescribes; own onset extraction and brute-force nearest matching) reproduces `seg_error.csv` exactly for all
  594 test recordings of that fold (reference and matched onset counts, S1, S2 and pooled medians). The summary statistics
  in `seg_error_summary.csv` recompute exactly from the per-recording table, and the copies in `configs/protocol_v5.json`
  (`part1_measurements`) equal them to 6 decimals.
* Protocol conformance confirmed in the code: corruption on lab0, then one shared mask, then `aligned_stats`
  (`p6_run.py:189–216` at `7358d75`); eligibility from A (`:224–226`) with identical missingness (`:259–261`); SW_sd support
  identity (`:237–239`); one joint subject bootstrap per (classifier, representation) over R1, R2 and the Phase-5 B_k, with
  repeat-averaged scores and seed-level AUROC averaging (`p6_analyze.py:103–118, 146–156, 213`); CIs 2.5/97.5 and 5/95;
  labels and overall join as section 1.4; tolerance rule (`:283–291`).

## Findings

Line numbers refer to the audited commit `7358d75`. "Locked" = one of the five files in the lock; locked files are not
edited (that would need a new amendment and lock).

| # | file:line | finding | effect | resolution |
|---|---|---|---|---|
| 1 | `docs/PROTOCOL_V5_PREREG.md:217, 234`; `docs/P6_RESULTS.md:75–76` | The pre-registered agreement summary (median, IQR, 90th percentile, share of recordings below each f) is computed over the 2,961 recordings with ≥ 1 matched onset; the 46 recordings without any (45 with all reference onsets unmatched, 1 without reference onsets) are left out of every denominator. `:217` names the 2,961, `:234` (including "100 % below 0.4") does not. | none on any AUROC result; the agreement summary is somewhat optimistic | locked text: documented here. **Post-audit, full denominator** (descriptive; `scripts/p6_agreement_full.py` → `results/tables/p6/agreement_full_denominator.csv`, `results/figures/p6_tolerance_fulldenom.png`; the pre-registered table and figure stay as committed): **46/3,007 recordings (1.5 %) with no matched onset**; **32.1 % of recordings with at least one unmatched reference onset** (of the 3,006 with reference onsets); **6.8 % of reference onsets unmatched**; full-denominator median 0.019 of a cycle (10.25 ms), IQR 0.016–0.048 (10.25–29.75 ms), **90th percentile 0.166 (70.25 ms)**; share of all 3,007 recordings below f = 0.02 / 0.05 / 0.1 / 0.2 / 0.4: 54.7 / 75.8 / 84.8 / 92.3 / 98.5 %. `docs/P6_RESULTS.md` corrected (denominator stated, "100 % below 0.4" no longer presented as a finding, full-denominator numbers added). |
| 2 | `docs/P6_RESULTS.md:176` | "Jaccard with A median 1.0 for unswapped recordings, mean 0.80": the median is over all rows with A features and is seed-dependent (1.0 for seeds 101, 404, 505; 0.78 for 202, 303); means 0.795–0.802. | none (wording) | fixed in `docs/P6_RESULTS.md` (same commit as this file). |
| 3 | `src/ec418/features/phase_shift_p6.py:86, 102–116` (locked); `tests/test_p6.py:124` (locked) | P6-A1 reframing ("agreement with reference annotations") not applied to a section comment ("segmentation error") and to `match_onsets`' parameter name and docstring ("expert"). | none | documented here. |
| 4 | `configs/protocol_v5.json:229, 242–243, 277 ff.` (locked); `results/tables/p6/seg_error*.csv` | The key `seg_error`, the output names and the `part1_measurements` keys keep "seg_error"; their descriptions were reframed. (`PROTOCOL_V5_PREREG.md:186–187` "segmentation errors / real errors" is the interpretation sentence required by the Phase-6 prompt, not the measurement.) | none | documented here. |
| 5 | `scripts/p6_run.py:72` | coverage minimum hard-coded as (10, 40, 40) instead of `extract.MIN_*` | none (equal; the build checked agreement with `aligned_features`) | fixed in commit `5d6b7b2` (`MIN_S1_COLUMNS`, `MIN_SYS_COLUMNS`, `MIN_DIA_COLUMNS`). |
| 6 | `scripts/p6_run.py:192` | the sign check `np.sign(dr) in (-1, 1)` is implied by `abs(dr) == mag >= 1` and never compared the sign with the draw | none (the audit recomputed every draw) | fixed in commit `5d6b7b2`: d_r is compared with an independent recomputation of the draw from the seed string. |
| 7 | `scripts/p6_run.py:215` | `m_ is mask` is true by construction | none | fixed in commit `5d6b7b2`: every arm's mask is compared with an independently recomputed mask (detector probabilities and top-k selection recomputed). |
| 8 | `scripts/p6_run.py:274–275` | shift log and support audit written with `%.6g` (T_r is an integer or a half, so exact; residuals rounded < 1e-6) | none | documented here; unchanged (changing it would change the tagged tables). |
| 9 | `scripts/p6_weka_cross.py:55` | `thr` assigned and shadowed at `:94` | none | fixed in commit `5d6b7b2` (removed). |
| 10 | `scripts/p6_analyze.py:40, 97–99`; `scripts/06_run_patient_level_weka.py:62–64` | Phase-5 seeds, expected row and set counts, and the P6 level codes and seeds hard-coded | none (all equal) | fixed in commit `5d6b7b2`: Phase-5 seeds from `configs/protocol_v4.json`; rows per set = patients × repeats × classifiers from the folds file; set count from `weka.sets_total`; `06_…` builds the P6 entries from `configs/protocol_v5.json` (the set-to-file mapping is identical, 152 entries, checked). |
| 11 | `scripts/p6_analyze.py:309–312` | did not refuse when both a plain and a `.gz` support audit exist | none | fixed in commit `5d6b7b2`. |
| 12 | `scripts/p6_analyze.py:373` | Q5's B̄_P5 SD is the mean of the per-seed SDs; the protocol specifies only the mean | none (descriptive) | documented here; unchanged. |
| 13 | `scripts/p6_analyze.py:380, 396–398` | the agreement shading of `p6_tolerance.png` and the `agreement_with_reference` block of `p6_analysis.json` use the 6-decimal copies in `configs/protocol_v5.json` (`part1_measurements`), not `seg_error_summary.csv` | none (equal to 6 decimals) | **documented, not fixed** — reading full-precision values changes 446 of 1,413,120 pixels of the tagged figure (max 2.3e-7 of a cycle; max channel difference 0.012; no number, curve or label changes); full-precision values are used in the post-audit full-denominator table and figure instead. |
| 14 | `scripts/p6_run.py`, `scripts/p6_weka_cross.py`, `scripts/p6_analyze.py` | not in any lock file; written after the P6-A1 tag | none (the protocol locks five files; gates and this audit cover the scripts) | documented here. |

## Post-results hardening (commit `5d6b7b2`) and its verification

Changed: `scripts/p6_run.py`, `scripts/p6_weka_cross.py`, `scripts/p6_analyze.py` and `scripts/06_run_patient_level_weka.py`
only (findings 5, 6, 7, 9, 10, 11). No locked file, parameter or protocol choice changed.

Verification (2026-11-30), in a clean `git archive` copy of `7358d75` with the hardened scripts (raw data and caches
symlinked): the full build (`p6_run.py`, NPROC=10), the full R1 WEKA run (13,200 jobs), the full R2 run (3,300 jobs) and the
analysis were re-run; then, after reverting the finding-13 change, the analysis was re-run once more.

* **Byte-identical to tag `phase6-results`:** all 1,650 feature files, `results/tables/p6/shift_log.csv`,
  `support_audit.csv.gz`, `results/predictions/p6_r1_predictions.csv`, `p6_r2_predictions.csv`, the nine analysis tables,
  `results/logs/p6_analysis.json`, `results/figures/p6_tolerance.png`, `results/figures/p6_swaps.png` and the printed
  analysis log.
* `results/logs/p6_build_folds.csv` of the rebuild equals the committed one in every column except `seconds` (timings); the
  invariant check counts are unchanged (18,127,312). The committed build logs are kept.
* The first verification run (with the finding-13 change) differed only in `p6_tolerance.png` (446 pixels); that change was
  reverted (finding 13) and the second run is byte-identical.
* Freeze checks: `MANIFEST_v1.sha256` 52/52 OK, `MANIFEST_final.sha256` 311/311 OK; pytest: 110 passed.
