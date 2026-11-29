# PROTOCOL_V4_PREREG — Phase 5: does correct cardiac-phase timing matter?

Pre-registered 2026-11-29, before any Phase-5 feature file, prediction or AUROC exists. Branch `phase5-timing`
(from `phase4-writeup` @ `4966715`, which descends from tag `phase3-results`). Machine-readable copy:
`configs/protocol_v4.json`. Lock: `configs/protocol_v4_lock.sha256` (this file, the JSON,
`src/ec418/features/phase_shift.py`, `tests/test_p5_shift.py`); tag `protocol-v4-prereg`.
Precheck before writing (both freeze manifests 52/52 and 311/311, pytest 81 passed): `results/logs/p5_precheck.txt`.

## 1.1 Question and status

**Question.** When the model sees exactly the same automatically selected audio, does correctly aligning the
automatic cardiac-phase labels (S1, systole, S2, diastole) to the heart sounds improve patient-level murmur detection,
compared with structurally valid but misaligned phase labels?

**Status.** This is a follow-up analysis on CirCor data already analysed in Phases 1–3. Pre-registration controls
analytic flexibility; it does not make the result an independent confirmation. External validation is out of scope
for this phase.

**Why this experiment.** H12a (E4q − (W_stft + SC_q) = +0.046 [−0.001, +0.093], `results/tables/p3/g2_contrasts.csv`)
compares two different feature pipelines, so it is not a direct estimate of the value of timing. This experiment
isolates timing: the selected audio, the feature formulas and the classifier stay fixed; only the phase labels change.

**Relation to Phase-2 E2 (H5d).** E2 already compared expert labels with circularly shifted expert labels
(`E2_<rep>_shift`). That null used `np.roll` on the whole-recording label vector, expert (oracle) labels and no window
selection, and it moved 2.8 % of labels out of the expert spans (erratum E2-1). Phase 5 differs in every one of these
respects (automatic labels, E4q-selected audio, zero-preserving shift applied before the selection mask, five
prespecified shift realizations). It is not a replication of H5d and H5d does not predict its result.

## 1.2 Arms

All arms are built per outer fold (repeat r, outer fold k) exactly as `scripts/p3_g2_run.py` builds E4q: same folds
(`configs/folds_patient_level.csv`), same HSMM models and seeds (1000r + 10k outer; +i+1 inner), same cross-fitting of
training patients, same span detector, same E4q selection (`topk(p, k)`, k = `n_keep(train_annotated_frac, n_win)`,
stable tie-break by window index), same energy maps (`stft_energy_map`, `wpd_energy_map` db4 depth 4; 16 bands of
62.5 Hz on 0–1000 Hz at 2 kHz, hop 16 samples), same patient aggregation, same WEKA settings. Only the phase labels
differ. `lab0 = column_labels(seg, n_cols, 16, 2000)` is the automatic label vector before masking; `mask` is
`SP.column_mask(E4q_selection, n_cols)`.

* **Arm A — correct phases.** `lab = lab0` with `lab[~mask] = 0`, then `aligned_features(E, lab, "<rep>A")` (34
  statistics, coverage minimum included). Must reproduce G2's `E4q_<rep>` exactly (gate G-A).
* **Arm B_k — per-recording random circular shift, k = 1..5.**
  1. Start from `lab0` (before masking).
  2. Zero-preserving shift: `idx = np.flatnonzero(lab0)`; `shifted = zeros_like(lab0)`;
     `shifted[idx] = np.roll(lab0[idx], d_r)`. Zero columns never move; the labelled column set and label counts are
     unchanged and the S1 → systole → S2 → diastole order is kept.
  3. `d_r = round(u · T_r)` labelled positions, `u ~ Uniform(0.2, 0.8)`, one draw from
     `np.random.default_rng(zlib.crc32(f"p5:{seed_k}:{rec_id}".encode()))`. Offsets are independent across
     recordings, including recordings of the same patient; for a given seed and recording, u is the same in every fold
     (T_r may differ because the HSMM differs).
  4. `T_r` = median complete-cycle length of lab0 in columns. A complete cycle is an S1-run onset to the next S1-run
     onset with exactly the runs S1, systole, S2, diastole in between and no unlabelled column
     (`phase_shift.cycle_lengths`). With fewer than 2 complete cycles, `T_r` = median `T_r` of the training-patient
     recordings of the same (r, k) that have ≥ 2 complete cycles.
  5. Then the same mask (`shifted[~mask] = 0`), then the same 34 statistics (`phase_shift.aligned_stats`, identical
     formulas and feature names to `aligned_features`; coverage rule below).
  6. K = 5, `seed_k ∈ {101, 202, 303, 404, 505}`. Inference is conditional on these five prespecified shift
     realizations; the subject bootstrap does not cover the randomness of the shift generator. Seed-to-seed variation
     is reported separately (1.4).
* **Arm C — phase-identity-ablated (secondary).** "Selected-audio features with cardiac-phase identities removed,
  retaining the segmentation's validity support." It is **not** segmentation-free and **not** selection-independent:
  its column set comes from the automatic segmentation and the E4q selection. Exact definition
  (`phase_shift.pooled_features`, prefix `<rep>C`):
  * support = columns with Arm-A label ∈ {1, 2, 3, 4} (selected and labelled) that are valid (no NaN in E; the STFT
    map has NaN columns at the edges, the WPD map none). Arm A itself uses only labels 1, 2, 4; S2 columns (label 3)
    are in C's support but unused by A.
  * `e_b` = mean band energy over the support + 1e-12 (b = 0..15);
  * `<rep>C_poolrel<b> = log(e_b / Σ_b e_b)` (16 features; the single-segment analogue of `sysrel`, normalised by the
    segment's own total because there is no S1 segment);
  * `<rep>C_pool_entropy` = spectral entropy (bits) of e (1 feature; analogue of `sys_entropy`/`dia_entropy`);
  * `sdratio` (a ratio of two phases) has no single-segment analogue and is dropped.
  * **17 features per recording** (A and B: 34); after patient aggregation (median and max over the patient's
    recordings, NaN-aware, as A) **34 patient features** (A and B: 68).
  C has fewer features than A/B, so A − C mixes timing with feature count. **A − B is the primary, capacity-matched
  comparison**; B − C asks whether a four-way split helps even with wrong phases.

**Coverage and missingness (all arms).** The coverage minimum of `aligned_features` (≥ 40 valid systole, ≥ 40 valid
diastole and ≥ 10 valid S1 columns inside the selection) is applied **once, to Arm A's labels**, per recording and
representation. B_k and C have features exactly for the recordings where A has features; otherwise the recording's
row is empty (all NaN), as in G2. B_k's per-phase column counts are not re-checked against the minimum (the shift
changes per-phase counts inside the mask, so an independent check would make missingness differ between arms by
construction). If a recording with A features has zero valid S1, systole or diastole columns under B_k's labels, this
is a hard failure (stop and report). Patients whose recordings are all empty get an all-missing row, handled by WEKA as
in E4/G2.

Representations: `stft` (primary), `wpd` (secondary). Classifiers: RF (decides), SMO (descriptive only). Expert
(oracle) phases and PASCAL are not part of this phase. Feature sets: `P5A_<rep>`, `P5B101_<rep>` … `P5B505_<rep>`,
`P5C_<rep>`.

## 1.3 Invariants (hard failures, asserted for every recording, fold and seed)

* the E4q selection mask is identical in A, B_k and C;
* the zero positions of lab0 are identical before and after the shift;
* the set of selected-and-labelled columns (`lab != 0` after masking) is identical in A and B_k;
* the multiset of non-zero values of lab0 is unchanged by the shift;
* `0.2·T_r − 1 ≤ d_r ≤ 0.8·T_r + 1`;
* recordings with no aligned features in A have none in B_k and C, and recordings with A features have B_k and C
  features (identical missingness pattern).

Logged per recording, fold and seed (`results/tables/p5/shift_log.csv`): rec_id, patient, murmur, repeat, fold, role,
seed, `T_r`, fallback flag, `d_r`, residual agreement (share of selected-and-labelled columns whose B_k label equals
the A label) and chance agreement (Σ_s p_s² of that recording's state shares on the same columns).

## 1.4 Estimand, inference, decision rules

All AUROCs as in `scripts/p3_g2_analyze.py`: patient scores averaged over the 5 repeats (repeat-averaged,
patient-level); subject bootstrap `ec418.evaluation.metrics.subject_bootstrap` (groups = subject_id), 2000 resamples,
seed 2.

* **Primary estimand (RF, stft):** `Δ̄ = (1/K) Σ_k [AUROC(A) − AUROC(B_k)]`. B scores are **not** averaged across seeds.
  Bootstrap: one subject resample per iteration, applied jointly to A, all B_k and C; Δ̄ is computed in each
  iteration. Report the 95 % percentile CI (2.5, 97.5) and the 90 % percentile CI (5, 95).
* **Equivalence margin: ±0.03 AUROC, not widened.**
  (a) Provenance: 0.03 is the minimum meaningful AUROC difference fixed in the Phase-1 protocol
  (`docs/PROTOCOL_LOCKED.md`, root commit `8beac07`, "Lock protocol and folds before modelling") before any CirCor
  result existed. It was carried unchanged into `docs/PROTOCOL_V2_LOCKED.md` (commit `6e5c61c`, also as the E2
  equivalence margin) and Phase 3. It was not chosen after seeing Phase-5 data.
  (b) Relevance: the cycle-aligned automatic pipeline improved on the re-implemented baseline by 0.083 AUROC (H9b, RF,
  E4_stft − B1 = 0.0829 [0.0361, 0.1350], 24/25 folds; repeat-averaged AUROC 0.7259 → 0.8088;
  `results/tables/e4_hypotheses.csv`, `results/tables/e4_auroc.csv`). A timing effect below 0.03 would mean correct
  phase alignment accounts for less than roughly a third (0.03 / 0.083 ≈ 36 %) of that gain, i.e. most of the
  improvement would have to come from something other than timing. That is the scientific claim the margin separates.
  This is a methodological, not a clinical, anchor.
* **Decision labels (two independent checks; both may apply):**
  * Superiority (95 % CI): lower > +0.03 → "timing effect larger than the margin"; 0 < lower ≤ +0.03 → "positive
    timing effect; an effect ≥ 0.03 is not established"; upper < 0 → "misaligned phases score higher — no timing
    benefit; investigate"; otherwise → "no significant difference".
  * Equivalence (TOST, α = 0.05): 90 % CI entirely inside (−0.03, +0.03) → "practically equivalent within ±0.03";
    otherwise → "equivalence not shown".
  * If neither one of the first three superiority labels nor equivalence applies → overall "inconclusive".
* **Seed sensitivity (reported next to the primary result):** each Δ_k with its 95 % CI (same joint resamples); SD and
  range of Δ_k over the 5 seeds; residual phase agreement per seed; the superiority and equivalence labels of the 5
  leave-one-seed-out Δ̄ (K = 4, same resamples). If any label changes, the result is reported as sensitive to the
  shift realization.
* **Secondary (descriptive, 95 % CIs, same resamples):** A − C; B̄ − C (B̄ = mean over seeds of the B_k AUROCs, no
  score averaging); the same for `wpd`; SMO for everything; folds with A > B_k out of 25 (per (repeat, fold) AUROC,
  descriptive only — folds are not independent); residual vs chance agreement by murmur class, summarised over
  outer-fold test recordings.
* **Interpretation limits.** Equivalence of A and B would show that correct timing adds little beyond the selected
  audio; it would not by itself prove that window selection caused the Phase-2 gain (that rests on the G2 shortcut
  controls and Arm C). Random circular shifts are a misalignment control, not a perfect null: some phase-locked
  information can survive (e.g. the labels stay periodic at the heart rate, and shifts near half a cycle partly swap
  systole and diastole). A − C is confounded with feature count.

## 1.5 Precision assessment (historical data only)

`scripts/p5_00_precision.py` → `results/tables/p5/precision_from_history.csv` (+ `_summary.csv`). Inputs: the committed
RF paired contrasts with subject-bootstrap CIs from G2, G4, E1, E1b (hypotheses and descriptive), E2, E4, S1 and the
diagnostics (Phase-1 and post-hoc tables not used); 87 unique contrasts. 95 % half-width = (hi − lo)/2; implied 90 %
half-width = × 1.645/1.96.

| | min | median | max |
|---|---|---|---|
| 95 % half-width | 0.0050 | 0.0462 | 0.0570 |
| implied 90 % half-width | 0.0042 | 0.0388 | 0.0478 |

23 % of these contrasts have an implied 90 % half-width < 0.03. The closest analogues (same pipeline, only the labels
changed: E2 true − perm and true − shift, expert labels) have implied 90 % half-widths of 0.043–0.048; the
narrowest intervals belong to contrasts between two nearly identical feature sets (e.g. G2_Wstft_SCq − W_stft, 0.004).
If the 90 % half-width is near 0.03, equivalence can only be shown if Δ̄ is close to zero; an inconclusive result is a
likely outcome and will be reported as such. With half-widths like the label-null analogues (> 0.03), equivalence
cannot be shown even at Δ̄ = 0. These are different contrasts, so the table is a feasibility guide only and cannot
predict the A − B interval.

## 1.5b Label-structure check (outcome-blind)

`scripts/p5_00_label_structure.py` → `results/tables/p5/label_structure.csv` (+ `_summary.csv`). Each of the 3,007
binary-task recordings decoded once with the repeat-0 outer-fold HSMM of its fold (no energy map, feature, detector
output, prediction, murmur label or metric computed):

* decode failures: 0; recordings with internal zero columns: **0**; T_r fallback needed: **0** (0 %);
* labelled share of columns: median 99.97 % (median 1 leading and 0 trailing unlabelled columns);
* complete cycles per recording: median 38 (5th percentile 16);
* T_r: median 70 columns (0.56 s), 5th–95th percentile 51–107 columns;
* the cached `n_samples` equals the preprocessed signal length for every recording.

So for the repeat-0 outer models the zero-preserving shift is equivalent to a circular shift of almost the whole label
vector, and the fallback is not needed. Inner-fold HSMMs (used for cross-fitted training patients) were not checked;
the zero-preserving shift and the fallback are defined regardless.

## 1.6 Gates (run in Part 2)

* **G1:** detector parameters equal `results/logs/e4_models/r<r>_f<k>.json` (max |Δ| < 1e-8), as in G2.
* **G-A:** Arm-A WEKA predictions equal the `E4q_stft` and `E4q_wpd` rows of `results/predictions/p3_g2_predictions.csv`
  for RF and SMO (same rows; max |score Δ| < 1e-9; max |thr Δ| < 1e-9 for `thr_spec80` and `thr_wacc`). If G-A fails, no
  Phase-5 number is reported.
* The 1.3 invariants pass for every recording, fold and seed.

## 1.7 Execution plan (Part 2, only after approval)

`scripts/p5_run.py` (structure of `p3_g2_run.py`, E4q only; all five seeds) →
`data/interim/p5/features/r<r>_f<k>/rec_features_<SET>.csv`, `results/tables/p5/shift_log.csv`,
`results/logs/p5_build_folds.csv`; a `p5` experiment in `scripts/06_run_patient_level_weka.py` (feature root
`data/interim/p5/features`, nothing else changed) → `results/predictions/p5_predictions.csv`; `scripts/p5_analyze.py`
(G-A first) → `results/tables/p5/{gate,auroc,primary,secondary,agreement}.csv`, `results/logs/p5_analysis.json`;
`docs/P5_RESULTS.md`; figure `results/figures/p5_primary.png`. Both scripts verify the governing lock file and read
every parameter from `configs/protocol_v4.json`.

## Amendments
(none at lock time)

### P5-A1 — 2026-11-29, after review of the Part-1 report (before any Phase-5 feature, prediction or AUROC exists)
Approved by the author with the following changes. Governing lock from now on: `configs/protocol_v4_lock_a1.sha256`
(tag `protocol-v4-prereg-a1`). The original lock `configs/protocol_v4_lock.sha256` is kept unchanged and verifies the
files as they were at tag `protocol-v4-prereg`.

1. **Coverage rule accepted** as written in 1.2: the 40/40/10 minimum is applied once, through Arm A; B_k and C have
   features exactly where A does; B_k uses `aligned_stats` without re-checking the minimum; the run stops only if a
   shifted S1, systole or diastole phase has zero valid selected columns in a recording with A features. Added:
   * a) **Phase-count log.** For every recording, (repeat, outer fold) and representation, the valid selected S1,
     systole and diastole column counts for A and each B_k, with 40/40/10 pass flags, are written to
     `results/tables/p5/phase_counts.csv` (`phase_shift.phase_counts`). Reported: the number of B_k recordings (with A
     features) below 40/40/10, overall and among outer-fold test recordings.
   * b) **Pre-registered sensitivity analysis.** The primary Δ̄ (RF, stft; 95 % and 90 % CIs; superiority, equivalence
     and overall labels) is recomputed on the subset of patients none of whose recordings, in any of the 5 repeats (the
     outer fold in which the patient is a test patient), has A features while any B_k is below 40/40/10. Recordings
     without A features are missing in every arm and do not exclude a patient. The models are unchanged (trained on
     the full sample); only the evaluated patients are restricted; subject bootstrap on the subset, 2000 resamples,
     seed 2. Reported next to the primary result; **the primary result stays the full-sample one.** A stricter subset
     (every recording passes 40/40/10 in A and in all five B_k in every repeat) is reported as descriptive only.
2. **Arm C uses only the columns Arm A uses**: valid selected columns with Arm-A label 1, 2 or 4 (S1, systole,
   diastole); S2 columns are excluded. Feature definition otherwise unchanged: 16 `poolrel` + 1 `pool_entropy` =
   **17 features per recording, 34 patient features** (unchanged count). `phase_shift.pooled_features` and its test are
   updated accordingly.
3. **Interpretation (added to 1.4).** Because A excludes S2 columns, the shift changes which columns enter B_k's
   features: true S2 audio can enter B_k's S1/systole/diastole pools, and columns now labelled S2 drop out. A and B_k
   share the same selected-and-labelled support, not identical audio. A − B therefore measures phase grouping plus
   knowledge of where S2 is, which together are the timing information under test.
4. **Feasibility (added to 1.5).** Given the historical implied 90 % half-widths (0.043–0.048 for label-only
   contrasts), equivalence within ±0.03 is unlikely to be demonstrable; the realistic outcomes are superiority or
   inconclusive. The margin is not changed.
5. Part-1 report items 3–7 accepted as written (margin provenance, all five B seeds built, 3,007 recordings, G-A checks
   `thr_spec80` and `thr_wacc`, relation to E2 H5d).

### P5-A2 — 2026-11-29, added before any Phase-5 prediction or AUROC exists
**State when written.** The Part-2 build under P5-A1 was interrupted by the author on purpose. No build process was
running; no WEKA run, `results/predictions/p5_*` file, analysis script or AUROC existed. The interrupted build had left
140 recording-level feature files (14 sets × folds r0_f0–r1_f4) in `data/interim/p5/` and a log containing only a
multiprocessing warning; these were never read and were deleted. The build is rerun from scratch under this
amendment. Governing lock: `configs/protocol_v4_lock_a2.sha256` (tag `protocol-v4-prereg-a2`); the original and a1
lock files are unchanged.

1. **Secondary support-preserving control S_k** (sets `P5S<seed>_<rep>`, the same five seeds, stft and wpd):
   * P = the columns of lab0 (before selection, in time order) whose label is in {1, 2, 4}. S2 (label 3) and zero
     columns never move.
   * Rotate the label values along P: `shifted = lab0.copy(); shifted[P] = np.roll(lab0[P], d'_r)`
     (`phase_shift.rotate_support`).
   * `d'_r = round(u · T'_r)`; `T'_r` = median number of P-positions per complete cardiac cycle of lab0 (automatic
     segmentation; complete cycles as for T_r; same fallback rule: fewer than 2 complete cycles → median T'_r of the
     training-patient recordings of the same (r, k)); `u ~ Uniform(0.2, 0.8)`, one draw from
     `np.random.default_rng(zlib.crc32(f"p5s:{seed}:{rec_id}".encode()))`.
   * Then the E4q mask, then `aligned_stats`. Eligibility comes from Arm A, as for B.
   * Hard failures, for every recording, fold, representation and seed: the effective feature support (valid selected
     columns with label in {1, 2, 4}) differs from Arm A's; a zero-column S1, systole or diastole phase; a non-finite
     feature value (the non-finite check also applies to B_k and C).
   * S_k is **not a literal temporal shift**: S2 columns stay where they are while the S1/systole/diastole values
     rotate past them, so the phase order across an S2 gap is not preserved. Unlike B_k, S_k feeds exactly the same
     columns (identical audio) into the statistics as A; only their grouping into S1, systole and diastole changes.
2. **Analysis (secondary, descriptive; same joint subject bootstrap, 2000 resamples, seed 2; 95 % CIs; no labels —
   decision labels exist only for the primary):** A − S̄ = phase-grouping component; S̄ − B̄ = S2-location component;
   per-seed A − S_k and S_k − B_k (same seed number). S̄ = mean of the S_k AUROCs (no score averaging). RF and SMO,
   stft and wpd. The S sets are added to the WEKA run list.
3. **Effective-support audit** (`results/tables/p5/support_audit.csv`), for every recording, fold, representation and
   seed: selected column count; effective support count for A, B_k and S_k; intersection, union and Jaccard of A vs
   B_k; valid selected S1/systole/diastole counts for B_k and S_k (A's are in `phase_counts.csv`). Summarised in
   `docs/P5_RESULTS.md`. Log tables larger than 50 MB are committed gzip-compressed (`.csv.gz`, identical content).
4. **Interpretation (added to 1.4).** Inference is conditional on the frozen folds, the fitted models, Arm-A
   eligibility and the five prespecified shift realizations (B and S); the subject bootstrap does not cover model
   retraining or shift-generator randomness.
