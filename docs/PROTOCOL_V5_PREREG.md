# PROTOCOL_V5_PREREG — Phase 6: how much misalignment matters, and why consistent errors look harmless

Pre-registered 2026-11-30, before any Phase-6 feature file, prediction or AUROC exists. Branch `phase6-tolerance` (from
`phase5-timing` @ `484ffa9`, which contains tag `phase5-results`). Machine-readable copy: `configs/protocol_v5.json`
(every parameter below; Part-2 scripts read it after verifying the lock). Lock: `configs/protocol_v5_lock.sha256` over
this file, the JSON, `src/ec418/features/phase_shift_p6.py`, `src/ec418/weka/cross.py` and `tests/test_p6.py`; tag
`protocol-v5-prereg`. Precheck (both freeze manifests 52/52 and 311/311, pytest 98 passed, Phase-5 lock files verified
at their tags, Phase-5 inputs present): `results/logs/p6_precheck.txt`. The locked Phase-5 helper
`src/ec418/features/phase_shift.py` is reused unchanged.

**Amended by P6-A1** (2026-11-30, before any Phase-6 feature, prediction or AUROC exists; see "Amendments"). Governing
lock: `configs/protocol_v5_lock_a1.sha256`, tag `protocol-v5-prereg-a1`. The text below is the amended version (changed
passages are marked "P6-A1"); the original is unchanged at tag `protocol-v5-prereg` and verified by
`configs/protocol_v5_lock.sha256`.

## 1.1 Questions and status

**Status.** Follow-up analysis on CirCor data already analysed in Phases 1–5. Pre-registration controls analytic
flexibility; it is not independent confirmation. No external data.

* **Q1 — Tolerance.** How fast does murmur AUROC fall as the automatic phase labels are misaligned by increasing
  amounts, and where does the automatic segmentation's disagreement with the CirCor reference annotations sit on that
  curve? (P6-A1: framed as agreement with reference annotations, not as "real segmentation error"; 1.5.1.)
* **Q2 — Consistent vs random misalignment.** Is a *consistent* relabelling (the same swap for every recording) as
  harmful as *random per-recording* misalignment? Phase 5 found a large drop for random shifts; prior work found a
  small drop for swapped phases. Q2 tests whether consistency explains the gap.
  **Oliveira et al. 2022** (EMBC, doi 10.1109/EMBC48229.2022.9871111; facts from the full text as checked by the author,
  P6-A1): PhysioNet/CinC 2016 (normal vs abnormal), random 70/30 patient split repeated 10 times, metric "overall
  performance"; the segmentation is used only to start 3-s windows at S1; features are a flattened MFCC image (no
  phase-specific features); RF and SVM. Their "reversed sequence" swaps S1↔S2 and systole↔diastole in a randomly
  selected half of the recordings, present in training ("the algorithm is forced to learn and overcome the embedded
  segmentation faults"), so their setting corresponds to our **R1**. RF overall performance: 0.810 with segmentation,
  0.764 reversed, 0.76 without segmentation. **The comparison is qualitative** (different dataset, task, metric and
  feature design); no numeric comparison of effect sizes is made.
* **Q3 — Retrained vs deployed.** Does the answer change when the model is trained on correct labels and only the
  test-time labels are wrong (a deployed model meeting a faulty segmentation)?
* **Q4 — Murmur grade (descriptive).** Does the Phase-5 timing effect differ by systolic murmur grade (I, II, III/VI)?
  Diastolic murmurs are excluded (P6-A1): Q4 excludes the 5 murmur-present patients with a diastolic murmur (5 in the
  full 942-patient training set as well; 1 diastolic only, 4 with a systolic murmur too) from every grade group
  (`design_numbers.csv`).
* **Q5 — Comparability (descriptive).** The PhysioNet 2022 weighted accuracy (binary-adapted, official function, as
  implemented in `ec418.evaluation.metrics`) next to AUROC.

## 1.2 Arms

Every arm is built per (repeat r, outer fold k) exactly as `scripts/p5_run.py` builds Phase 5 (= `scripts/p3_g2_run.py`
E4q): same folds (`configs/folds_patient_level.csv`, sha256 prefix `c4aa74c7`), HSMM models and seeds (1000r + 10k
outer; +i+1 inner), cross-fitting, span detectors (gate G1), E4q selection, energy maps (stft, wpd db4 depth 4; 16
bands; hop 16 samples = 8 ms per column at 2 kHz), patient aggregation ([median, max] over recordings) and WEKA
settings. `lab0` = automatic labels before masking (0 unlabelled, 1 S1, 2 systole, 3 S2, 4 diastole); `mask` = the E4q
column mask. **Every corruption is applied to lab0 before the mask**, then the same mask, then `aligned_stats` (the 34
statistics of `aligned_features` without its coverage minimum) — as for Phase 5's B_k.

* **A — correct automatic phases.** `aligned_features(E, apply_mask(lab0, mask), "<rep>A")`. Sets `P6A_<rep>`. Must
  reproduce `P5A_<rep>` exactly (gate G-A).
* **Graded random shifts G_f,k.** `f ∈ {0.02, 0.05, 0.1, 0.2, 0.4}` (cycle fractions), seeds `k ∈ {101, 202, 303, 404,
  505}`. Per recording:
  * `d_r = s_r · max(1, round(f · T_r))` labelled positions (Python `round` of the float64 product: round-half-to-even
    on exact halves; |d_r| ≥ 1 so every level differs from A);
  * `s_r = −1` if `u < 0.5` else `+1`, `u` = one draw `np.random.default_rng(zlib.crc32(f"p6g:{f}:{k}:{rec_id}".encode())).random()`,
    with f written by Python's `str(float)`. **Seed strings exactly as generated (P6-A1):** `p6g:0.02:{k}:{rec_id}`,
    `p6g:0.05:{k}:{rec_id}`, `p6g:0.1:{k}:{rec_id}`, `p6g:0.2:{k}:{rec_id}`, `p6g:0.4:{k}:{rec_id}`;
  * `T_r` and its fallback exactly as Phase 5 (median complete-cycle length of lab0 in columns; < 2 complete cycles →
    median T_r of the training-patient recordings of the same (r, k));
  * zero-preserving shift `phase_shift.shift_labels(lab0, d_r)` (positive d_r moves the labels later along the
    labelled positions), then the mask, then `aligned_stats`. f = 0 is Arm A.
  * Sets `P6G<code>k<seed>_<rep>`, code = `02, 05, 10, 20, 40` (`phase_shift_p6.level_code`).
  * Phase 5's B_k used `u ~ U(0.2, 0.8)` forward offsets. G_0.4 shifts every recording by exactly 0.4 of a cycle with
    a random sign (= 0.4 or 0.6 of a cycle forward, circularly). **It is not identical to B and is never described as a
    replication of it.**
* **SW_sd — consistent systole↔diastole swap.** Every recording: labels 2↔4; S1 (1), S2 (3) and zeros unchanged. Sets
  `P6SWsd_<rep>`. The effective support (valid selected columns with label 1, 2 or 4) is identical to A's (hard check).
  At recording level SW_sd is an invertible transform of A's 34 features (`sdratio_b → −sdratio_b`,
  `sysrel_b → sysrel_b − sdratio_b`, systolic and diastolic entropy exchanged; `tests/test_p6.py`). After patient
  aggregation it is **not** an exact relabelling (the max of a negated feature is minus the min, which A does not
  contain), so for tree models it is close to, but not exactly, a pure relabelling. **Under "consistent errors are
  learnable", the expected result is A − SW_sd ≈ 0.**
* **SW_full — consistent full swap.** Every recording: 1↔3 and 2↔4 (S1↔S2 and systole↔diastole; the error type of
  Oliveira et al. 2022, applied here to every recording). Sets `P6SWfull_<rep>`. The support changes: true S2 audio enters (as "S1"), true S1 audio
  leaves; logged per recording in the support audit (as Phase 5). At recording level `sdratio` is negated and the two
  entropies exchange, as in SW_sd, but `sysrel` becomes (true diastole)/(true S2 energy), a new statistic.
* **SW_half_k — random half swap (P6-A1).** k ∈ {101, 202, 303, 404, 505}. Each recording independently receives the
  SW_full swap (1↔3, 2↔4) if `u < 0.5`, `u` = one draw
  `np.random.default_rng(zlib.crc32(f"p6h:{k}:{rec_id}".encode())).random()` (seed string `p6h:{k}:{rec_id}`);
  otherwise its labels are unchanged. Then the E4q mask and `aligned_stats`; eligibility from Arm A; support audit as
  for SW_full (`phase_shift_p6.half_swap_labels`). Sets `P6SWhalfk<seed>_<rep>`. Recordings of the same patient are
  drawn independently; for a given seed and recording the draw is the same in every fold. **Interpretation:** SW_half
  reproduces the Oliveira et al. 2022 "reversed sequence" manipulation within our phase-aware pipeline.

**Eligibility (all arms).** The coverage minimum of `aligned_features` (≥ 40 valid systole, ≥ 40 valid diastole, ≥ 10
valid S1 selected columns) is applied once, to Arm A's labels, per recording and representation. Every other arm has
features exactly where A has (identical missingness); its per-phase counts are not re-checked against the minimum. A
recording with A features and zero valid S1, systole or diastole columns in any arm is a hard failure (stop and report).
For SW_full this means a recording with A features and no valid selected S2 column; section 1.5.2 counts these from
labels.

Representations: `stft` (primary), `wpd` (secondary). Classifiers: RF (decides), SMO (descriptive). 33 sets per
representation (A, 25 G, SW_sd, SW_full, 5 SW_half; P6-A1), 66 in total.

## 1.3 Regimes

* **R1 — retrained.** Every arm trained and tested on its own labelling, with its own inner-fold thresholds, exactly as
  Phase 5 (`scripts/06_run_patient_level_weka.py`; only `P6*` set entries are added, nothing else changes).
  Predictions `results/predictions/p6_r1_predictions.csv`.
* **R2 — deployed.** For each (repeat, outer fold, classifier, representation) the model trained on **Arm A's** outer
  training rows (same ARFF as R1: same patient matrix, row order, features and settings; RF `-S 1` and SMO are
  deterministic) scores the outer test patients' features of the **corrupted arm**, and Arm A's inner-fold thresholds
  (`thr_spec80`, `thr_wacc`) of that (repeat, fold, classifier) are attached. Implemented as a new library module
  `ec418.weka.cross` (locked, tested) and a new script `scripts/p6_weka_cross.py` (Part 2); `06_…` is not changed.
  Test arms: A (gate), every G_f,k, SW_sd, SW_full, every SW_half_k (P6-A1). Predictions `results/predictions/p6_r2_predictions.csv`.
* **Gate G-R2:** R2 with test arm = A must equal Arm A's R1 predictions exactly (same keys and y; max |score Δ| = 0;
  thresholds identical; no missing value, no duplicate key), RF and SMO, stft and wpd.

R1 measures information (can a model learn from these labels?); R2 measures robustness (what happens to a model trained
on correct labels when the labels it meets are wrong?).

## 1.4 Estimands and decision rules

All AUROCs exactly as Phase 5: patient scores averaged over the 5 repeats (repeat-averaged, patient-level),
`roc_auc_score`; subject bootstrap `ec418.evaluation.metrics.subject_bootstrap` (groups = subject_id), 2000 resamples,
seed 2; **one joint resample per iteration shared by every arm and regime within a classifier × representation** (A,
all G_f,k, SW_sd, SW_full, SW_half_k in R1 and R2, and the five Phase-5 B_k read from the committed
`results/predictions/p5_predictions.csv`, not rebuilt). Seed-level AUROCs are averaged; scores are never averaged across
seeds. Percentile CIs: 95 % (2.5, 97.5), 90 % (5, 95). Any missing or non-finite bootstrap value is a hard failure.

**Margin ±0.03 AUROC, not widened** — the same two justifications as Phase 5 (`docs/PROTOCOL_V4_PREREG.md` 1.4):
(a) provenance: 0.03 is the minimum meaningful AUROC difference fixed in the Phase-1 protocol (`docs/PROTOCOL_LOCKED.md`,
root commit `8beac07`) before any CirCor result existed, carried unchanged through `docs/PROTOCOL_V2_LOCKED.md`
(commit `6e5c61c`), Phase 3 and Phase 5; (b) relevance: the cycle-aligned automatic pipeline improved on the
re-implemented baseline by 0.083 AUROC (H9b, RF, E4_stft − B1 = 0.0829 [0.0361, 0.1350]); a loss below 0.03 is less than
about a third of that gain. A methodological, not a clinical, anchor.

**Labels** (Phase 5, verbatim; `configs/protocol_v5.json` "decision"):
* Superiority (95 % CI): lower > +0.03 → "timing effect larger than the margin"; 0 < lower ≤ +0.03 → "positive timing
  effect; an effect ≥ 0.03 is not established"; upper < 0 → "misaligned phases score higher — no timing benefit;
  investigate"; otherwise → "no significant difference".
* Equivalence (TOST, α = 0.05): 90 % CI entirely inside (−0.03, +0.03) → "practically equivalent within ±0.03"; otherwise
  → "equivalence not shown".
* Overall: the applicable superiority label (if one of the first three) and/or the equivalence label (if inside), joined
  by "; "; if neither → "inconclusive".

**Q1 primary (R1, RF, stft).** For each f: `Δ_f = AUROC(A) − (1/5) Σ_k AUROC(G_f,k)`, with 95 % and 90 % CIs and the
superiority, equivalence and overall labels. **Tolerance threshold** = the smallest tested f whose Δ_f 95 % lower bound
exceeds 0.03, reported as "meaningful loss established at f = <f> (<ms> ms)", with ms = f × median T_r × 8 ms, median
T_r = **70 columns = 560 ms** (section 1.5.1), i.e. 11.2, 28, 56, 112 and 224 ms for the five levels. If no level meets
it: "no meaningful loss established up to f = 0.4". If the curve is not monotone (a larger f fails after a smaller one
met the rule), the threshold is still the smallest f that meets it, and the non-monotonicity is reported. No
multiplicity correction; the five levels are reported as one curve. Also reported: Δ_f per seed, the SD of the per-seed
Δ over seeds per level, and the per-level residual label agreement (from the shift log).

**Q2 primary (R1, RF, stft).** `A − SW_sd` and `A − SW_full`, each with 95 %/90 % CIs and the superiority, equivalence and
overall labels. Secondary (95 % CIs, no labels): `SW_sd − B̄_P5` and `SW_full − B̄_P5`, B̄_P5 = mean of the five Phase-5
`P5B<seed>_stft` AUROCs (committed predictions; same joint resamples).

**SW_half (secondary, R1, RF, stft, P6-A1).** `A − mean_k SW_half_k`, `SW_half − SW_full` and `SW_half − B̄_P5`
(SW_half = mean_k of the SW_half_k AUROCs; scores never averaged), each with 95 %/90 % CIs and the Phase-5 superiority,
equivalence and overall labels (labels as written; for contrasts that are not "A − arm" the wording of the labels is
kept verbatim and read as "first − second").

**Q3 (R2, descriptive with CIs).** The same contrasts in R2 — `A − SW_sd`, `A − SW_full`, `A − mean_k SW_half_k`, and Δ_f
for every f (the deployed curve) — with 95 % and 90 % CIs, reported next to R1. No labels and no tolerance threshold are
attached to R2.

**Secondary (descriptive).** Every Q1–Q3 quantity for SMO and for wpd; per-seed AUROCs; folds with A > arm out of 25
(descriptive only).

**Q4 (descriptive, committed Phase-5 predictions only, RF stft).** For each systolic grade g ∈ {I, II, III}: AUROC of the
murmur-present patients with a systolic murmur of grade g (no diastolic murmur) versus **all** 695 murmur-absent
patients, for A (`P5A_stft`) and B̄_P5 (mean of the five per-seed AUROCs), and `A − B̄_P5` with 95 % CI; subject bootstrap
within the restricted patient set (2000 resamples, seed 2, joint across A and the five B_k). n per group: **I 102,
II 27, III 45** present patients (+ 695 absent). Groups are small (II: 27); no test between grades.

**Q5 (descriptive).** Official binary weighted accuracy at the saved inner-fold `thr_wacc`: within each repeat every
patient is classified with its own outer fold's threshold, `threshold_metrics(...)["weighted_accuracy"]`; mean and SD
over the 5 repeats (the definition of `scripts/p4_operating_points.py`). For A (`P5A_stft` = `P6A_stft`), B̄_P5 (mean
over seeds of the per-seed mean) and W_stft (`results/predictions/e1_predictions.csv`); RF and SMO. **Not comparable
with the Challenge leaderboard**: the Challenge scored a hidden test set with a three-class (Present/Unknown/Absent)
task; here patients with Unknown murmur are excluded, the task is binary and the evaluation is cross-validated on the
public training set.

**Interpretation limits (fixed now).**
* The curves are conditional on these folds, fitted models, Arm-A eligibility and the five prespecified shift seeds; the
  subject bootstrap does not cover model retraining or shift-generator randomness.
* R2 is a robustness measurement, R1 an information measurement. A large R2 loss with a small R1 loss means the errors
  are learnable but break a deployed model; it does not mean the labels carry no information.
* A small A − SW_sd shows that a consistent relabelling is learnable; it does not show that segmentation errors are
  harmless. Real errors are neither consistent nor constant.
* Arm A already contains whatever misalignment the automatic segmentation has. Δ_f measures the cost of *additional*
  misalignment of the automatic labels, not the cost of automatic relative to reference labels. Placing the agreement
  with the reference annotations (1.5.1) on the f axis is an approximate comparison: a graded shift moves every boundary
  of a recording by the same amount, whereas disagreements vary from beat to beat and include gross failures
  (unmatched onsets); and the agreement is likely optimistic (1.5.1).
* G_0.4 is not a replication of Phase-5 B. SW_half reproduces the Oliveira et al. 2022 manipulation within our
  phase-aware pipeline, but the dataset, task, metric and features differ; the comparison with that study is
  qualitative only (P6-A1).
* Q4 and Q5 are descriptive; Q4 groups are small.

## 1.5 Outcome-blind measurements (Part 1; no Phase-6 feature, prediction or AUROC)

### 1.5.1 Agreement of the automatic segmentation with the CirCor reference annotations (P6-A1) — `scripts/p6_00_seg_error.py` → `results/tables/p6/seg_error.csv` (+ `_summary.csv`)

**What the reference is.** The CirCor `.tsv` segmentation labels come from voting between three automatic segmentation
algorithms, reviewed beat by beat by cardiac physiologists (manual annotation where the algorithms disagreed or were
not acceptable), and were retained only for sections judged high quality and representative; the rest of a recording
is unannotated (label 0) and may contain both low- and high-quality signal (CirCor DigiScope dataset v1.0.3,
https://physionet.org/content/circor-heart-sound/1.0.3/, "Abstract" and "Methods"). Our LR-HSMM was trained on such
labels. **This is therefore agreement with reference annotations, not error against an independent ground truth, and
it is likely optimistic, especially for noisy recordings.**

Every one of the 3,007 binary-task recordings decoded once with the repeat-0 outer-fold HSMM of its fold (as Phase-5
Part 1). S1 onset = start of an S1 run directly after a diastole run; S2 onset = start of an S2 run directly after a
systole run (reference `.tsv` and automatic `states_to_segments`). Each reference onset is matched to the nearest
automatic onset of the same state; a disagreement ≤ 150 ms counts as matched. Per recording: median |disagreement| over
matched onsets (S1, S2 and pooled S1+S2), share unmatched, and the median |disagreement| as a fraction of T_r
(T_r × 8 ms). No murmur label, feature or prediction used.

| quantity (per-recording medians; 2,961 recordings with matched onsets) | median | IQR | 90th pct |
|---|---|---|---|
| S1 onset \|disagreement\| (ms) | 10.25 | 10.25–20.0 | |
| S2 onset \|disagreement\| (ms) | 10.25 | 10.25–30.25 | |
| pooled S1+S2 \|disagreement\| (ms) | 10.25 | 10.25–28.8 | 69.75 |
| pooled \|disagreement\| / T_r (cycle fraction) | **0.019** | **0.016–0.046** | **0.144** |
| signed S1 / S2 (automatic − reference, ms) | −10.25 / −10.25 | — | |
| T_r (columns; × 8 ms) | 70 (560 ms) | 62–82 | |

* Decode failures 0; T_r fallback needed 0; 122,659 reference onsets.
* **About half of the 10.25 ms median is a half-frame grid offset:** automatic boundaries lie on a 20 ms grid offset by
  half a 50 Hz frame (`(a − 0.5)/50` s); about half of the reference boundaries (133,828 of 262,142 start times) lie on
  a 20 ms grid offset by 0.25 ms, so a same-frame match already shows ≈ 10 ms (signed −10.25 ms). The offset is
  nevertheless present in the labels the pipeline uses. Onset level: 63.4 % within 10.5 ms, 83.0 % within 30.5 ms,
  86.8 % within 50.5 ms, 90.0 % within 100 ms.
* **Gross-failure tail:** 6.8 % of reference onsets are unmatched within 150 ms (S1 6.6 %, S2 7.0 %); **32.1 % of
  recordings have at least one unmatched onset** (P6-A1).
* **Share of recordings whose pooled fraction is below each tested level:** f = 0.02: 55.6 %; 0.05: 76.9 %; 0.1:
  86.2 %; 0.2: 93.8 %; 0.4: 100 %. The matched-only median cannot exceed 150 ms (0.27 of a 560 ms cycle), so 100 %
  below 0.4 holds by construction; gross failures appear only in the unmatched shares.
* **The pooled per-recording fraction (median 0.019, IQR 0.016–0.046, 90th percentile 0.144) is placed on the Q1 curve**
  as "agreement with reference annotations": median and IQR shaded, 90th percentile marked. The median lies at about
  the smallest tested level (f = 0.02).

### 1.5.2 Label structure of the arms — `scripts/p6_00_label_structure.py` → `results/tables/p6/label_structure.csv` (+ `_summary.csv`)

All 25 (repeat, outer fold) built exactly as Phase 5 up to the E4q mask (gate G1 passed in every fold, max |Δ| 0.0;
`results/logs/p6_label_structure_folds.csv`), then from labels only (no energy map, so the STFT NaN-edge validity is
ignored; no feature, prediction, murmur label or metric): selected columns per label, SW support changes, T_r and the
graded offsets with their residual agreement (share of selected-and-labelled columns whose label is unchanged, mean
over the five seeds). 75,175 recording-fold rows (15,035 outer-test); label-only eligibility proxy (selected S1 ≥ 10,
systole ≥ 40, diastole ≥ 40): **74,654 rows**, the same number as Phase 5's rows with A features. T_r fallback: 0.
Medians below are over the 74,654 eligible rows (outer-test rows give the same values to ±3 columns).

| | median |
|---|---|
| selected columns | 1,500 |
| selected S1 / systole / S2 / diastole columns | 324 / 303 / 280 / 590 |
| **SW_sd**: support identical to A | **every row** (75,175 / 75,175) |
| **SW_full**: support A → SW_full (label 1, 2, 4 columns) | 1,193 → 1,147 |
| SW_full: columns entering (true S2) / leaving (true S1) | **280 / 324** (net −44) |
| SW_full: Jaccard(A, SW_full) | **0.603** (5th percentile 0.437, min 0.384) |
| SW_full: eligible rows with no selected S2 column (would be a hard failure) / with fewer than 10 | **0 / 0** |
| residual agreement SW_sd / SW_full | 0.397 (only S1 and S2 unchanged) / 0.000 |

| level f | 0.02 | 0.05 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|---|
| median \|d_r\| (columns) | 1 | 4 | 7 | 14 | 29 |
| ≈ ms (× 8) | 8 | 32 | 56 | 112 | 232 |
| median residual agreement | 0.925 | 0.799 | 0.606 | 0.258 | 0.014 |
| eligible rows with a zero-column phase (any seed) | 0 | 0 | 0 | 0 | 0 |

So SW_full replaces about a quarter of A's support (324 true-S1 columns leave, 280 true-S2 columns enter, per
recording), and no recording is expected to fail the non-empty-phase rule in Part 2 (validity can still remove STFT
edge columns; this is checked in the build). G_0.02 moves most recordings by a single column (8 ms), the size of the
median disagreement with the reference annotations (1.5.1); G_0.4 leaves almost no label in place (Phase-5 B: 0.093).
Across all 75,175 fold-specific decodes the median T_r is 72 columns; the ms conversion in 1.4 uses the 70 columns of
the one-decode-per-recording measurement (1.5.1), as the prompt specifies ("from Part 1"); the difference is 3 %.

### 1.5.3 Precision note — `scripts/p6_00_design.py` → `results/tables/p6/design_numbers.csv`

* Historical RF paired contrasts (87, Phase-5 table): 95 % half-width median 0.046 (0.005–0.057); implied 90 %
  half-width median 0.039 (0.004–0.048). Nearly identical feature sets give the narrowest intervals (0.004–0.005).
* Phase 5: primary Δ̄ 95 % half-width 0.041, 90 % half-width 0.035; **per-seed Δ_k SD 0.030** (range 0.122–0.202). The
  spread between shift realizations was as large as the margin, which is why each level averages five seeds.
* Feasibility: if a Δ_f has a 90 % half-width like Phase 5's (0.035 > 0.03), equivalence cannot be shown even at
  Δ_f = 0. At small f the G arms are close to A and their contrasts may be as narrow as the near-identical historical
  pairs, so equivalence is possible there; at large f, superiority or "inconclusive" are the realistic outcomes. The
  margin is not changed.

## 1.6 Gates and invariants (checked in Part 2; explicit errors, never bare `assert`)

* **G1:** detector parameters equal `results/logs/e4_models/r<r>_f<k>.json` (max |Δ| < 1e-8).
* **G-A:** `P6A_<rep>` R1 predictions equal the `P5A_<rep>` rows of `results/predictions/p5_predictions.csv`, RF and SMO,
  stft and wpd: same keys (patient, classifier, repeat, fold), same row count, identical y, max |score Δ| < 1e-9, max
  |Δ| < 1e-9 for `thr_spec80` and `thr_wacc`, no missing value, no duplicate key.
* **G-R2:** 1.3.
* **Invariants** (every recording, fold, representation, level, seed): one selection mask shared by all arms; every
  shift preserves the zero positions and the multiset of non-zero labels; |d_r| = max(1, round(f T_r)) and s_r ∈ {−1,
  +1}; every swap preserves the zero positions, is its own inverse and permutes the label counts by its mapping; every
  SW_half_k recording equals SW_full's labels if selected and lab0 otherwise (P6-A1); SW_sd's
  effective support equals A's; every eligible recording has non-empty valid S1, systole and diastole columns and finite
  features in every arm; identical missingness across arms.
* If any gate or invariant fails: stop and report; no number is reported.

## 1.7 Execution plan (Part 2, only after approval) and lock

`scripts/p6_run.py` (structure of `p5_run.py`, every parameter from the JSON after verifying the governing lock; NPROC=10)
→ features `data/interim/p6/features/r<r>_f<k>/rec_features_<SET>.csv`, `results/tables/p6/shift_log.csv` (per
recording, fold, level and seed: T_r, fallback, d_r, residual agreement), `results/tables/p6/support_audit.csv` (A vs
SW_full and A vs G_f,k support; SW_sd identity), `results/logs/p6_build_folds.csv` (invariant counts). WEKA R1 via
`06_…` (`P6*` entries added only) → `results/predictions/p6_r1_predictions.csv`; R2 via `scripts/p6_weka_cross.py` →
`results/predictions/p6_r2_predictions.csv`; G-A and G-R2 before any analysis. `scripts/p6_analyze.py` (gates first; no
number printed if a gate fails) → `results/tables/p6/`, `results/logs/p6_analysis.json`. Figures
`results/figures/p6_tolerance.png` (Δ_f, R1 and R2, RF stft, 95 % CIs, against f and against ms; ±0.03 band; median/IQR
of the pooled per-recording disagreement shaded and its 90th percentile marked, labelled "agreement with reference
annotations"; P6-A1) and `results/figures/p6_swaps.png` (AUROC of A, SW_sd, SW_full, SW_half, B̄_P5 with 95 % CIs; R1 and
R2 side by side; B̄_P5 exists only in R1, see below). `docs/P6_RESULTS.md`. Log tables > 50 MB are committed as `.csv.gz` (`gzip -n -9`).

**Clarifications and deviations from the Phase-6 prompt (decided now):**
1. The seed string uses Python's `str(float)` for f, so 0.10, 0.20, 0.40 appear as `0.1`, `0.2`, `0.4`.
2. Q4 excludes the 5 murmur-present patients with a diastolic murmur (5 in the full 942-patient training set as well),
   including the 4 who also have a graded systolic murmur (corrected by P6-A1).
3. The R2 core lives in `src/ec418/weka/cross.py` and is locked with the other four files (five locked files), because
   `tests/test_p6.py` exercises it; the orchestration script `scripts/p6_weka_cross.py` is written in Part 2.
4. B̄_P5 has no R2 version (the Phase-5 B models were not trained on A, and the prompt reads only committed Phase-5
   predictions); the swaps figure shows B̄_P5 in the R1 panel only.
5. Q5 uses W_stft from `e1_predictions.csv` (the baseline used in `docs/P5_POSTHOC.md`).
6. Reference-onset matching counts S1/S2 onsets only after a diastole/systole run (the first run of a recording and
   runs after unannotated stretches are not onsets); matched-only medians are capped at 150 ms by definition.

## Amendments
(none at lock time)

### P6-A1 — 2026-11-30, after review of the Part-1 report (before any Phase-6 feature, prediction or AUROC exists)
Approved by the author with the following changes; the passages above are edited in place and marked "P6-A1".
Governing lock from now on: `configs/protocol_v5_lock_a1.sha256` (tag `protocol-v5-prereg-a1`); the original lock
`configs/protocol_v5_lock.sha256` is kept unchanged and verifies the files at tag `protocol-v5-prereg`.

1. **Q4 diastolic sentence corrected:** Q4 excludes the 5 murmur-present patients with a diastolic murmur (5 in the full
   942-patient training set); the "about 10" claim and the statement that it was a dataset-wide figure are removed.
2. **Seed strings recorded exactly as generated:** `p6g:0.02:{k}:{rec_id}`, `p6g:0.05:…`, `p6g:0.1:…`, `p6g:0.2:…`,
   `p6g:0.4:{k}:{rec_id}` (1.2 and the JSON).
3. **Segmentation measurement reframed** everywhere as agreement of the automatic segmentation with the CirCor reference
   annotations (provenance and optimism stated, half-frame offset, gross-failure tail, share of recordings with any
   unmatched onset = 32.1 %, 90th percentile 0.144 of T_r); `scripts/p6_00_seg_error.py` rerun (columns renamed
   expert → ref, summary extended; all earlier numbers unchanged). The tolerance figure shades median/IQR, marks the
   90th percentile and is labelled "agreement with reference annotations".
4. **Oliveira et al. 2022 facts** (from the full text, checked by the author) added to Q2 and the interpretation limits;
   their setting corresponds to R1; the comparison is qualitative, no numeric comparison of effect sizes.
5. **New arm SW_half_k** (1.2; seed string `p6h:{k}:{rec_id}`, swap if u < 0.5), R1 and R2, stft and wpd, RF and SMO;
   secondary contrasts `A − mean_k SW_half_k`, `SW_half − SW_full`, `SW_half − B̄_P5` (R1, RF stft, 95 %/90 % CIs,
   Phase-5 labels); interpretation: SW_half reproduces the Oliveira et al. 2022 manipulation within our phase-aware
   pipeline. `phase_shift_p6.half_swap_selected` / `half_swap_labels` and their test added.
6. Part-1 report discrepancy items 1, 2, 3, 4, 6 and 7 are accepted as written.
