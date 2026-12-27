# P7_AUDIT — Phase-7A pre-registration audit (provenance, data, splits, perturbations, prior results)

Date 2026-12-01. Scope: everything Phase 7A depends on, checked before any Phase-7 feature, prediction or AUROC exists.
Only metadata, frozen tables, the keys and labels of committed predictions, synthetic data and run logs were read; no
model output was computed. Scripts: `scripts/p7_00_flow.py`, `scripts/p7_00_agreement_audit.py`,
`scripts/p7_00_dose_design.py` (logs `results/logs/p7_flow.{log,json}`, `p7_agreement_audit.log`,
`p7_dose_design.{log,json}`; tables `results/tables/p7/`).

## 0. Repository state and prechecks

| check | result |
|---|---|
| Start state | branch `phase6-tolerance`, clean apart from untracked `experiments/p6_r*` job files and `submission/` (never committed) |
| Remote | `origin` = https://github.com/pm2m1/CirCor-Heart-Murmur-Research.git; fetched without rewriting |
| Tags | `phase5-results` → `e42eb6c`; `phase6-results` → `7358d75`; `phase5-results` is an ancestor of `phase6-results` |
| Phase-6 descendants | exactly one: `phase6-tolerance` = `origin/phase6-tolerance` = **`626404a`** (expected), descends from `phase6-results`; no competing descendant |
| New branch | `phase7-reliability` from `626404a` |
| Freeze manifests | `MANIFEST_v1.sha256` 52/52 OK; `MANIFEST_final.sha256` 311/311 OK |
| Protocol locks (files at their tags) | `protocol-v4-prereg-a2` 4/4; `protocol-v5-prereg` 5/5; `protocol-v5-prereg-a1` 5/5; working tree vs the governing Phase-6 lock `protocol_v5_lock_a1.sha256` 5/5 (the original `protocol_v5_lock.sha256` verifies the files at its own tag; 4 of its 5 files were superseded by P6-A1, as documented) |
| pytest | 110 passed before Phase 7; 122 passed with `tests/test_p7.py` (12 new, synthetic only) |
| Author config | `Parth Mishra <205018893+pm2m1@users.noreply.github.com>` |
| Rules read | `docs/PROJECT_RULES.md`, `PROTOCOL_V4_PREREG.md`, `PROTOCOL_V5_PREREG.md` (+ P6-A1), `P5_RESULTS.md`, `P5_POSTHOC.md`, `P5_AUDIT.md`, `P6_RESULTS.md`, `P6_AUDIT.md`, `DATASET_AUDIT.md`; code: `circor.py`, `splits.py`, `extract.py`, `phase_shift.py`, `phase_shift_p6.py`, `weka/arff.py`, `weka/cross.py`, `metrics.py`, `p6_run.py`, `p6_weka_cross.py`, `p6_analyze.py`, `06_run_patient_level_weka.py` |

## 1. Prior-result reconciliation (handoff figures vs committed outputs)

| handoff figure | committed value | denominator | status / provenance | verdict |
|---|---|---|---|---|
| "≈ +0.16 AUROC aligned vs misaligned" | Phase-5 primary Δ̄ = mean_k [A − B_k] = **+0.1578**, 95 % [0.1170, 0.1994], 90 % [0.1235, 0.1930] (RF stft) | 874 patients, 816 subjects, 179 Present; 2,000 joint subject resamples, seed 2 | pre-registered (`PROTOCOL_V4_PREREG` + A1/A2); `results/tables/p5/primary.csv` | matches; B_k are random per-recording shifts u ~ U(0.2, 0.8) of a cycle, not "misaligned" in general |
| "+0.049 vs whole-signal (post hoc)" | A − W_stft = **+0.0487**, 95 % [+0.0005, +0.0976] | same 874 patients | **post hoc** (`docs/P5_POSTHOC.md`), not adjusted for multiplicity | matches; lower bound barely above 0 |
| "≈ −0.20 for a deployed convention swap" | R2 loss A − SW_sd = **+0.2032** [0.1445, 0.2567]; A − SW_full = **+0.1936** [0.1336, 0.2465] | same | pre-registered, descriptive (Q3 has no labels) | matches as an AUROC *loss* of about 0.20 (AUROC change ≈ −0.20); retrained (R1) losses are +0.009 and +0.008 |

These are follow-up analyses of the same CirCor training data; none is independent replication. The frozen values stay as
committed.

## A0.1 Patient and recording flow, linkage, splits

**Flow** (per-patient headers, checksum-verified copy; `results/tables/p7/flow.csv`):

| step | n |
|---|---|
| patient IDs | 942 |
| recordings | 3,163 |
| murmur Unknown (excluded; never relabelled Absent) | 68 patients, 156 recordings |
| labelled patient IDs (Present 179, Absent 695) | **874** |
| linked biological-subject groups among the 874 | **816** (verified; the prompt's figure was correct) |
| canonical subjects among all 942 IDs | 872 |
| binary-task recordings (Present 616, Absent 2,391) | **3,007**, every one with a reference `.tsv` listed (`50782_MV_1` is a degenerate 6-byte file, as documented in `DATASET_AUDIT.md`) |

**Linkage** (`canonical_subjects`: union-find over `Additional ID`, transitive; `linkage_components.csv`): 140 patients
carry an Additional ID = 70 linked pairs; maximum component size 2 (so transitivity adds nothing beyond pairs); no
dangling or asymmetric link. 58 pairs lie entirely in the binary task (874 − 58 = 816), 11 have one Unknown member.
**15 pairs carry different murmur labels; 4 are Present/Absent conflicts** (49963+68204, 50115+68377, 50291+68567,
50643+68874). Policy preserved from Phase 1: patient-level labels are kept as recorded, both patients of a pair share one
`subject_id` and are always on the same side of every split, Unknown patients are excluded. No re-labelling is proposed.

**Splits** (`split_audit.csv`): the frozen fold table (sha256 `c4aa74c7…2339`) passes `verify_fold_table` (100 checks: no
subject or patient overlap between outer train/test or between any inner train/validation pair); its subject IDs equal the
canonical linkage and its labels equal the header labels for all 874 patients; every patient is tested exactly once per
repeat; each outer test fold has 174–175 patients and 574–630 recordings; no recording crosses a split (each recording
belongs to one patient). Learned quantities are fitted on training data only: LR-HSMM per outer/inner training set
(cross-fitted decoding), span detectors per outer/inner training set (gate G1 against the saved E4 models), WEKA models on
outer training rows, SMO's normalization inside WEKA on training data, thresholds from inner out-of-fold predictions.
Aggregation (median, max over recordings) is fixed and not learned.

**No outcome or ID in features:** all 66 Phase-6 feature-file headers have the 5 metadata columns (`rec_id`, `patient_id`,
`subject_id`, `location`, `murmur`) followed by 34 feature columns with no ID- or label-like name;
`06_run_patient_level_weka.patient_matrix` drops the metadata columns before aggregation and `ec418.weka.arff` refuses
ID-like attribute names. **Paired keys:** in both committed Phase-6 prediction files every one of the 66 sets × 2
classifiers has 4,370 rows with identical (patient, subject, repeat, fold, y) keys; y equals the fold table.

## A0.2 Perturbation definitions and support layers

Layers, for one recording (medians over 74,654 eligible recording-fold rows, `results/tables/p6/label_structure_summary.csv`):
1. **Selected-window mask** (E4q): 1,500 columns; identical for every arm (hard check in Phase 6 and 7).
2. **Non-zero support** (selected and labelled 1–4): S1 324, systole 303, S2 280, diastole 590 columns.
3. **Finite energy support:** columns with NaN energy (STFT frame edges) are invalid; `valid` is applied before every
   count and statistic.
4. **Phase-dependent exclusion:** `aligned_stats` uses S1, systole and diastole only; **S2 is excluded** (effective
   support 1,193 columns).
5. **Eligibility / missingness:** the 10/40/40 coverage minimum on Arm A's labels; other arms have features exactly
   where A has; 16–25 recordings per fold without A features.

**Swap algebra, verified on synthetic data** (`tests/test_p7.py`):
* SW_sd (2↔4): support identical; recording-level features are an invertible linear map of A's (`sdratio → −sdratio`,
  `sysrel → sysrel − sdratio`, entropies exchanged); the inverse map recovers A exactly. After patient aggregation it is
  not a pure relabelling (max(−x) = −min(x)).
* SW_full (1↔3, 2↔4): **ratio inversion + entropy exchange + a changed S2 exclusion**: `sysrel` becomes log(true
  diastole / true S2 total), which changes when only S2 energy changes while A's features stay byte-identical, so it is
  not a function of A's features; true S2 columns enter and true S1 columns leave the support.
* Pure feature permutation and phase-label perturbation are therefore genuinely distinct only for SW_full (support and an
  S2-referenced statistic); Phase 7A separates them with family D (support-preserving) on the same recording subsets, and
  does not add a permutation arm (a retrained permutation is a classifier sanity check, and RF with `-S 1` is not even
  invariant to column order).
* Exact bijective recoding: relabelling {1,2,3,4} by any of the 24 permutations and back reproduces the labels and
  the 34 statistics byte-for-byte. PF is byte-identical under all 24 relabellings and changes when the support changes.

**Agreement computation** (Phase 6, `scripts/p6_00_seg_error.py`; audited in `docs/P6_AUDIT.md`): reference S1/S2 onsets
(after a diastole/systole run) matched to the nearest automatic onset of the same state within 150 ms; one decode per
recording (repeat-0 outer HSMM). Unchanged here.

## A0.3 Matched support, agreement failures by class, confounding

**Matched-support eligibility rule for 7A (deterministic, outcome-free).** Every Phase-7A set uses the same audio
(E4q mask), the same valid columns and Arm A's eligibility; F changes the support of swapped recordings (documented,
isolated by D); PF uses the union support; denominators are identical across all sets (874 patients × 5 repeats), with
no complete-case restriction. **A real annotation-method comparison is not possible within 7A:** CirCor provides one
reference annotation (itself derived from automatic segmenters reviewed by physiologists, only on spans judged high
quality) and our automatic labels cover the whole recording, so reference and automatic arms cannot be restricted to a
second, independent annotation of identical spans. This comparison is deferred to Phase 7B (hand-corrected vs Springer
annotations of PhysioNet 2016), where a matched-support rule (identical time spans, valid energy support, paired
denominators, explicit failure flow) will be pre-registered.

**Agreement failures and unmatched beats by murmur status** (`agreement_by_class.csv`; subject-clustered bootstrap over
816 subjects, 2,000 resamples, seed 2; descriptive):

| quantity | Present (616 rec.) | Absent (2,391 rec.) | Present − Absent [95 % CI] |
|---|---|---|---|
| no matched onset (failure) | 7 (1.1 %) | 39 (1.6 %) | −0.5 pp [−1.5, +0.7] |
| ≥ 1 unmatched reference onset (of recordings with onsets) | 26.9 % | 33.4 % | −6.4 pp [−11.7, −1.0] |
| reference onsets unmatched within 150 ms | 5.6 % | 7.1 % | −1.6 pp [−3.3, +0.3] |
| median matched disagreement (fraction of T_r) | 0.0204 | 0.0190 | +0.0014 [+0.0005, +0.0034] |
| Arm-A eligibility (share of outer-test rows) | 99.2 % | 99.4 % | −0.2 pp [−1.1, +0.6] |

Patients with ≥ 1 failed recording: 6/179 Present, 35/695 Absent. One failed recording has no reference onsets.
Failures are not concentrated in Present recordings; Present recordings have slightly fewer recordings with an
unmatched onset and a slightly larger matched disagreement (≈ 0.001 of a cycle, under 1 ms at 560 ms). Coverage by class is
essentially equal.

**Descriptive strata** (`agreement_strata.csv`; associations, not evidence of label leakage):
* Reference annotated fraction (quality proxy; CirCor annotated only spans judged high quality): failed recordings have a
  median annotated fraction of 0.33 vs 0.54; failure rate 2.4–2.7 % in the lowest tertile (< 0.366) vs 0–0.8 % in the
  highest (> 0.748), similar in both classes.
* Duration: failed recordings are slightly shorter (median 19.9 vs 21.5 s); among short recordings (< 19.95 s) 3.0 % of
  Absent and 0 % of Present recordings fail.
* Age: infants have the highest share of unmatched onsets (Absent 29.9 %, Present 21.3 % of onsets).
* Heart rate (60 / T_r × 8 ms; T_r comes from the automatic labels, so this is partly circular for poorly segmented
  recordings): the high-HR tertile (> 115 bpm) has more unmatched onsets and a larger matched disagreement.
* Location: AV recordings have the most unmatched onsets (≈ 10 % in both classes), TV the fewest.

Agreement is conditional on the reviewed reference spans and is not representative of all raw audio.

**Summary recorded under amendment P7A-A1 (descriptive).** Agreement failures (no reference onset matched within
150 ms) are **not concentrated in murmur-present recordings**: 7/616 Present vs 39/2,391 Absent recordings, difference
−0.5 percentage points, 95 % CI −1.5 to +0.7 (subject-clustered bootstrap). They are associated with **infants, shorter
recordings and a low reference-annotated fraction** (descriptive associations, not evidence of label leakage).

## Dose design (outcome-blind; `results/tables/p7/dose_design.csv`, `patient_mix.csv`)
See `docs/PROTOCOL_PHASE7A.md` 2.2: u distinct for every seed, no u equal to a dose, nesting verified, the dose-0.5
subset equal to the Phase-6 SW_half_k flags in all 75,175 recording-fold rows, realized fractions per dose, class and
fold, and patient composition. Reference hashes of the 400 Phase-6 feature files used by the reproduction gates:
`results/tables/p7/p6_feature_reference.sha256`.

## Discrepancies and notes
1. **Oliveira et al. DOIs.** `10.1109/EMBC48229.2022.9871111` (EMBC 2022, PMID 36086341, "The robustness of Random
   Forest and Support Vector Machine Algorithms to a Faulty Heart Sound Segmentation") is the swap study cited in Phase 6;
   a different paper by the same group, `10.1109/EMBC46164.2021.9630559` (EMBC 2021, "Do we really need a segmentation
   step…?"), appears in searches and must not be conflated (`docs/P7_LITERATURE_LEDGER.md`). The Phase-6 full-text facts
   were recorded by the author; they were not re-read here.
2. **Ahmad et al.** (`10.1093/eurheartj/ehag785.4329`) is a 2026 ESC conference abstract (Eur Heart J 47 Suppl 1) on
   murmur grading/timing/shape with ECG-guided gating; abstract-level evidence only; fold grouping not stated.
3. **SW_half is a Bernoulli(0.5) assignment**, not exactly half: realized 0.490–0.504 of the 3,007 recordings. Phase 7A
   keeps this definition so that p = 0.5 reproduces Phase 6 exactly; nominal doses are used in the estimand.
4. **"0 % and 100 % endpoints reproduce prior outputs":** implemented as byte identity of the rebuilt feature files
   with the Phase-6 files (p = 0, 0.5 in F, 1.0 in F and D), a deterministic R1/R2 rerun of one set (G-REPRO) and the
   G-R2 gate; the committed Phase-6 predictions are then used for those knots.
5. **Patients with all recordings ineligible in a fold:** 0–2 of 874 per (repeat, fold) receive all-missing features and
   are still scored by WEKA (Phases 5–6 behaviour), keeping the paired denominator at 874.
6. **The original Phase-6 lock** (`protocol_v5_lock.sha256`) shows 4 mismatches against the working tree because P6-A1
   superseded those files; it verifies 5/5 at its own tag. Not a defect.
7. **Heart rate as a confounder** is derived from the automatic segmentation and is partly circular for failed
   recordings (noted above).
8. **Untracked files** `experiments/p6_r1/jobs_*.tsv`, `experiments/p6_r2/` and `submission/` were left untouched and
   are not committed.

No check failed.
