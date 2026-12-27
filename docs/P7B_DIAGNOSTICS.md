# P7B_DIAGNOSTICS — post-hoc diagnostics of the below-chance Phase-7B AUROCs

**Status: post-hoc, not registered.** Requested after `phase7b-results` because every LOSO AUROC was below 0.5
(H→H 0.441, PF 0.215, pooled H→H 0.275) and training-b H→H was 0.458. This document does not modify or reinterpret any
registered analysis. No registered script, result, lock or tag was changed, and nothing was fixed or rerun.

**Provenance.**
- Script: `scripts/p7b_diag.py {d1..d6}`. It imports `p7b_common`, so the governing A1 lock is verified on every run.
- Outputs: `results/p7b_diagnostics/` (tables `d*.csv`, logs `logs/d*.log`, WEKA logs `logs/weka_*`, figures `figures/`).
- Inputs:
  - the raw CinC files;
  - the Phase-7B feature files (all 78 verified against `results/tables/p7b/p7b_feature_hashes.sha256`);
  - the committed prediction files;
  - the run's ARFF, ids and pred work files in `experiments/p7b_*/arff/`, which are read only.
- Classifier: WEKA RF with the registered options (`-I 300 -K 0 -S 1`), through the same `WekaBatchRunner`, except in
  D6(b), which uses sklearn (stated there).

## D1 Class mapping — pass

**Raw `training-?/REFERENCE.csv` values** (`d1_reference_counts.csv`):

| source | −1 all | +1 all | −1 eligible | +1 eligible | prevalence (eligible) |
|---|---|---|---|---|---|
| training-a | 117 | 292 | 116 | 276 | 0.704 |
| training-b | 386 | 104 | 295 | 73 | 0.198 |
| training-c | 7 | 24 | 7 | 20 | 0.741 |
| training-d | 27 | 28 | 26 | 26 | 0.500 |
| training-e | 1958 | 183 | 1780 | 144 | 0.075 |
| training-f | 80 | 34 | 77 | 31 | 0.287 |

**How the label flows through the code:**
1. `p7b_00_data_audit.py:135` sets y = (class == 1), so −1 becomes 0 and +1 becomes 1.
2. `arff.py:45` writes the class string `CLASS_VALUES[y]`, with `CLASS_VALUES = ('Absent', 'Present')`.
3. The ARFF declaration is `@attribute class {Absent,Present}`, the last of 35 attributes, in both run ARFFs checked:
   LOSO r0 f0 and training-b r0 f0.
4. `WekaBatchRunner.java` reads `distribution[indexOfValue("Present")]` as `p_present`.
5. `p7b_weka.py:110` uses `score = p_present`, i.e. P(abnormal).

**Checks:**
- In both fold training sets, every REFERENCE +1 maps to `Present` and every −1 maps to `Absent`, by source
  (`d1_class_mapping.csv`).
- In the run's prediction files, `p_present > 0.5` agrees with WEKA's predicted class on 100 % of rows.
- In-sample RF (trained and scored on the same outer training set; `d1_insample.csv`):

| design | set | n | in-sample AUROC | with 1 − p |
|---|---|---|---|---|
| LOSO (fold 0, test training-a) | H | 2,479 | 1.000 | 0.000 |
| LOSO (fold 0) | PF | 2,479 | 1.000 | 0.000 |
| training-b (r0 f0) | H | 280 | 1.000 | 0.000 |
| training-b (r0 f0) | PF | 280 | 1.000 | 0.000 |

## D2 Join check by recording ID — pass

**What was joined, by `rec_id`, against labels read directly from the raw `REFERENCE.csv`** (`d2_table_joins.csv`):
- all 78 feature files;
- `eligibility.csv`;
- both fold tables (restricted to eligible recordings);
- all 5 prediction files.

**Table-level result:** 86 tables with 0 duplicated keys, 0 label mismatches and 0 source mismatches. Every LOSO
prediction set scores each of the 2,871 eligible recordings exactly once.

**Row-level result** (`d2_arff_joins.csv`). The run ARFFs checked were H, S and PF stft:
- LOSO: all 6 outer folds.
- training-b: repeat 0, all 5 folds.
- Both the outer train and test files for each fold: 66 files in total.

For each file:
- every ARFF data row, paired with its ids sidecar, equals the feature-file row for that `rec_id`. Comparison is exact:
  0 rows differ;
- 0 class strings disagree with REFERENCE;
- the attribute order equals the feature-file column order.

For every outer test file, the WEKA output scores joined by `rec_id` equal the `.csv.gz` scores. There were 0
mismatches; the tolerance was 5e-11 because WEKA prints 10 decimals.

**Sort-order dependence in the code path:**
- `p7b_run.py` merges features with labels on `rec_id`.
- `p7b_weka.py:88–89` selects ARFF rows by label (`X.loc[df.rec_id]`) and writes the ids sidecar from the same `df`, in
  the same order.
- **Positional joins.** `p7b_weka.py:107–110` and `ec418.weka.cross.read_scores`, used in `p7b_weka_cross.py:69`, attach
  WEKA output rows to the ids sidecar by row position.
  - The only guard is the row count plus equality of the class label (`actual` vs `y`). A permutation within a class
    would pass that guard.
  - D2's ID-based comparisons show no such misalignment for R1.
  - For R2, the registered G-R2 gate already showed that the deployed H→H scores equal the R1 H→H scores by `rec_id`
    (maximum difference 0).
- `p7b_analyze.py:142` maps scores onto a `rec_id`-sorted base table by `rec_id`. The bootstrap draws depend on that
  sorted order, which is deterministic and does not affect correctness.

## D3 Label-permutation null (LOSO fold 4: train a, b, c, d, f; test training-e; H stft) — centred near 0.5, very dispersed

**Setup:**
- The training labels were permuted 20 times (`default_rng(1000+i)`); the test labels were unchanged.
- The rebuilt unpermuted training ARFF equals the run ARFF.
- Training set: 947 recordings (426 abnormal). Test set: 1,924 recordings (144 abnormal).

**Results** (`d3_permutation_null.csv`):
- Unpermuted test AUROC: **0.410**.
- Permuted test AUROC: **mean 0.553**, SD 0.145, range 0.337–0.805. 25 % of permutations fall below the unpermuted
  value.
- For comparison, a fixed score unrelated to the labels would have an AUROC sampling SD of 0.025 on this test set
  (Hanley–McNeil). The observed SD is **5.8×** that.

So the permutation null is centred near 0.5 and the real model falls inside it. The dispersion means that arbitrary
label-free functions of these features rank training-e's classes far from chance, in either direction (see D5 and D6).

## D4 Annotation timing — consistent

**Documentation** (PhysioNet challenge-2016 1.0.0, `annotations/hand_corrected/readme.txt` and
`annotations/springer_alg/readme.txt`):
- "column 1: start point of each state", "column 2: state name (S1, systole, S2 and diastole in turn)".
- "Sample rate: 2,000 Hz".
- Hand-corrected only: noisy segments are marked `(N` at the start and `N)` at the end.
- The unit of column 1 and whether indexing is 1- or 0-based are not stated.
- Main page: "All recordings have been resampled to 2,000 Hz".

**Code:**
- `cinc2016.rows_to_segments`: t = (i − 1) / 2000 s, i.e. a 1-based sample index at 2 kHz.
- Column centre = (16k + 8) / 2000 s.
- STFT frame m is centred at sample 16m + 32 and placed in column m + 2.
- Every recording has fs = 2000.

**Index range, all 3,153 annotated recordings, H and S** (`d4_annotation_index_summary.csv`):
- The minimum index is 1 and the maximum index never exceeds the recording length.
- The median of (maximum index / n_samples) is 0.98–1.00 per source. At 1 kHz indexing it would be about 0.5.
- Median state durations (ms) are in the physiological range:

| state | median duration (ms) |
|---|---|
| S1 | 120–140 |
| systole | 180–200 |
| S2 | 100 |
| diastole | 340–520 |

**Energy by H state.** Mean total stft energy per column for 10 random eligible recordings per source (`default_rng(4)`;
`d4_state_energy_by_source.csv`):

| source | S1 | systole | S2 | diastole | all of S1, S2 > systole, diastole |
|---|---|---|---|---|---|
| training-a | 3.24 | 0.19 | 1.90 | 0.19 | 10/10 |
| training-b | 3.33 | 0.24 | 1.27 | 0.24 | 10/10 |
| training-c | 2.91 | 0.23 | 1.27 | 0.20 | 9/10 |
| training-d | 2.43 | 0.18 | 2.73 | 0.18 | 10/10 |
| training-e | 2.99 | 0.14 | 1.16 | 0.12 | 10/10 |
| training-f | 2.12 | 0.33 | 1.60 | 0.20 | 10/10 |

All four inequalities hold in 59/60 recordings. The exception is one training-c recording, where S2 does not exceed
systole or diastole.

**Figures:** `results/p7b_diagnostics/figures/d4_overlay_{a0289,a0034,e00252}.png`. Each shows the waveform with H
states; in each one the S1 and S2 spans sit on the large deflections.

## D5 Within-source 5-fold CV (recording level, stratified, seed 0; RF stft) — strong within-source signal

AUROC is computed on the pooled out-of-fold scores. The CI is a class-stratified percentile bootstrap (2000 resamples,
seed 2). Results are in `d5_within_source_cv.csv`.

| source | set | n (abnormal) | AUROC [95 % CI] | fold range |
|---|---|---|---|---|
| training-a | H | 392 (276) | 0.659 [0.596, 0.723] | 0.585–0.715 |
| training-a | PF | 392 (276) | 0.712 [0.652, 0.768] | 0.646–0.799 |
| training-e | H | 1,924 (144) | 0.995 [0.992, 0.997] | 0.992–0.997 |
| training-e | PF | 1,924 (144) | 0.999 [0.998, 1.000] | 0.997–1.000 |

No eligible recording in training-a or training-e shares a duplicate or subject group with another, so recording-level
folds do not leak across subjects.

## D6 Source-confound probe (run because D1–D5 found no bug)

**(a) Source is almost perfectly predictable from PF features** (WEKA RF, one-vs-rest, 5-fold stratified on source;
`d6_source_predictability.csv`):
- One-vs-rest AUROC by source:

  | source | AUROC |
  |---|---|
  | training-a | 0.986 |
  | training-b | 0.993 |
  | training-c | 0.951 |
  | training-d | 0.979 |
  | training-e | 0.996 |
  | training-f | 1.000 |

- Macro AUROC 0.984.
- Argmax accuracy 0.935, against a majority-class rate of 0.670.

**(b) The top-5 PF features reverse sign across sources** (`d6_top5_pf_sign.csv`):
- Importance comes from sklearn `RandomForestClassifier(300, random_state=1)` impurity importance, fitted on label y over
  all eligible recordings.
- The table gives each feature's AUROC for abnormal; values above 0.5 mean the feature is higher in abnormal recordings.

| feature | pooled | a | b | c | d | e | f | sources opposite to pooled |
|---|---|---|---|---|---|---|---|---|
| frame_entropy | 0.233 | 0.520 | 0.508 | 0.236 | 0.726 | **0.101** | 0.628 | 4 |
| burst09 | 0.785 | 0.464 | 0.495 | 0.343 | 0.226 | **0.929** | 0.574 | 4 |
| burst10 | 0.793 | 0.427 | 0.498 | 0.336 | 0.361 | **0.927** | 0.554 | 4 |
| burst11 | 0.793 | 0.416 | 0.512 | 0.400 | 0.373 | **0.946** | 0.537 | 3 |
| burst08 | 0.764 | 0.399 | 0.498 | 0.350 | 0.179 | **0.879** | 0.584 | 4 |

The pooled association follows training-e. Three or four of the six sources show the opposite sign: a Simpson's-paradox
pattern.

**(c) LOSO RF stft by held-out source** (`d6_loso_prevalence.csv`). "Pair share" is the source's share of within-source
positive–negative pairs, which is its weight in the stratified AUROC.

| held-out | prevalence held-out / train | H mean score | H AUROC | PF mean score | PF AUROC | pair share |
|---|---|---|---|---|---|---|
| training-a | 0.704 / 0.119 | 0.314 | 0.643 | 0.299 | 0.564 | 0.102 |
| training-b | 0.198 / 0.199 | 0.535 | 0.517 | 0.486 | 0.587 | 0.069 |
| training-c | 0.741 / 0.193 | 0.329 | 0.579 | 0.440 | 0.564 | 0.000 |
| training-d | 0.500 / 0.193 | 0.344 | 0.653 | 0.303 | 0.624 | 0.002 |
| training-e | 0.075 / 0.450 | 0.626 | **0.410** | 0.738 | **0.136** | **0.819** |
| training-f | 0.287 / 0.195 | 0.429 | 0.403 | 0.521 | 0.593 | 0.008 |

The pair-weighted mean of these per-source AUROCs reproduces the registered stratified AUROCs: H 0.4413 and PF 0.2155.
Without training-e it would be **0.585 (H) and 0.575 (PF)**.

## Diagnosis

**No pipeline bug was found:**
- The class mapping, probability column and in-sample fit are correct (D1).
- Features, labels, ARFF rows, WEKA outputs and predictions agree by recording ID (D2).
- The annotation time base is correct, and S1/S2 sit on the high-energy columns (D4).
- The label-permutation null is centred near 0.5 (D3).

**The below-chance AUROCs come from a source confound in the LOSO design, amplified by the pair weighting of the
stratified estimand:**

1. **training-e dominates the primary estimand.** It holds 67 % of eligible recordings and **81.9 % of the within-source
   positive–negative pairs**. The stratified LOSO AUROC is therefore essentially training-e's held-out AUROC: H 0.410 and
   PF 0.136. The other five sources score 0.40–0.65 (H) and 0.56–0.62 (PF). Their pair-weighted mean is 0.585 (H) and
   0.575 (PF).
2. **In training-e the classes are almost perfectly separable** (within-source CV AUROC 0.995 for H and 0.999 for PF).
   But the separating feature directions are reversed, or absent, in the other sources. For example, PF frame entropy has
   AUROC 0.101 in training-e and 0.51–0.73 in a, b, d and f; PF burst09–11 have 0.93–0.95 in training-e and 0.23–0.57
   elsewhere. A model trained without training-e learns the other sources' relations, so it ranks training-e's abnormal
   recordings low. For PF this gives 0.136; this is the "strong inverted signal".
3. **The features encode source** (one-vs-rest AUROC 0.95–1.00), so the classifier can learn source-linked structure.
4. **The pooled AUROC of 0.27 comes from LOSO prevalence inversion.** Held-out sources with high prevalence (a 0.70,
   c 0.74, d 0.50) are scored by models trained at prevalence 0.12–0.19 and receive low mean scores (H 0.31–0.34).
   training-e (prevalence 0.075) is scored by a model trained at prevalence 0.45 and receives the highest mean score
   (H 0.63).
5. **The wide permutation null in D3 follows from point 2.** Features that separate training-e's classes so strongly let
   even label-free functions of them reach AUROCs far from 0.5 in either direction.

**Not determined here:**
- *Why training-e's classes are so separable, in directions not shared with other sources.* Acquisition or recording
  differences between training-e's normal and abnormal recordings would produce this pattern, but D1–D6 do not test that.
- *training-b.* Its near-chance registered result (H→H 0.458 [0.356, 0.568]) is a within-source result and is not
  explained by the cross-source confound. Its top-5 PF features have AUROC 0.495–0.512 within training-b, and no
  within-training-b CV beyond the registered design was run.

**Scope.** These are post-hoc diagnostics. Whether, and how, the confound bears on the registered contrasts is for the
researcher to decide. Nothing in Phase 7B has been changed or rerun.

## Closing (researcher decision, after these diagnostics)

The researcher accepts the diagnosis: no bug was found. No new Phase-7B design will be registered or run.

**The registered results stand as computed** (`docs/P7B_RESULTS.md`, tag `phase7b-results`). However, they **do not test
annotation-method fragility**. Every H-vs-S contrast compares models that rely on source-specific shortcuts, not on the
annotation-dependent phase structure. The reasons:

- **D5: within-source separability is a shortcut.** training-e's classes are almost perfectly separable within the
  source (CV AUROC 0.995 for H, 0.999 for PF, which uses no phase labels). The separating directions are reversed or
  absent in the other sources (D6(b)).
- **D6: the features identify the source.** PF features predict source with a macro one-vs-rest AUROC of 0.984, so
  cross-source models can learn source-linked structure.
- **Pair weighting concentrates the estimand on training-e.** training-e carries 81.9 % of the within-source
  positive–negative pairs, so the stratified primary is essentially training-e's held-out AUROC (H 0.410, PF 0.136).
  The deployment-loss contrasts are differences between models that rank training-e below chance.

**The usable finding is the outcome-blind P7B-A1 reconciliation** (`results/tables/p7b/a1_diff_partition.csv`). Of all
columns on which H and S differ, **81.8 % (about 82 %) lie outside the eligible common support**:
- 80.9 % lie in H noisy spans that S labels (65.3 % in excluded recordings and 15.6 % in eligible recordings);
- 0.8 % are S-only-labelled columns;
- 0.06 % are in the common support of excluded recordings.

Only 18.2 % lie in the common support of eligible recordings, which is the region the registered contrasts can see.
The recording-level share of 10.0 % (definition (a)) versus the published 22.8 % remains unexplained, as documented in
P7B-A1.

**Not determined:**
- The cause of training-e's within-source separability is untested.
- training-b's near-chance result in its own subject-grouped design (H→H 0.458 [0.356, 0.568]) is unexplained.
