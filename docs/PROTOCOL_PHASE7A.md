# PROTOCOL_PHASE7A — Phase 7A: mixing cardiac-phase conventions, retrained vs deployed

Pre-registered 2026-12-01, before any Phase-7 feature file, prediction or AUROC exists. Branch `phase7-reliability`
(from `phase6-tolerance` @ `626404a`, which descends from tags `phase6-results` (`7358d75`) and `phase5-results`
(`e42eb6c`)). Machine-readable copy: `configs/protocol_phase7a.json`. Lock: `configs/protocol_phase7a_lock.sha256`
over this file, the JSON, `src/ec418/features/convention_mix_p7.py`, `src/ec418/evaluation/p7_estimands.py` and
`tests/test_p7.py`; tag `protocol-phase7a-prereg`. Audit of data, labels, splits, perturbations and prior results:
`docs/P7_AUDIT.md`. Literature evidence ledger: `docs/P7_LITERATURE_LEDGER.md`. The Phase-6 pipeline and locked
modules (`phase_shift.py`, `phase_shift_p6.py`, `ec418.weka.cross`) are reused unchanged.

**Amended by P7A-A1** (2026-12-01, before any Phase-7 feature, prediction or AUROC exists; see "Amendments"). Governing
lock: `configs/protocol_phase7a_lock_a1.sha256`, tag `protocol-phase7a-prereg-a1`; changed passages are marked "P7A-A1".
The original text is unchanged at tag `protocol-phase7a-prereg` and verified by `configs/protocol_phase7a_lock.sha256`.

**Run authorization.** Nothing below is run until the researcher replies `APPROVE PHASE 7A RUN`. Any change after the
lock is a timestamped amendment with a new lock file and a new immutable tag, committed before the affected run, and
needs renewed approval. Phases 7B and 7C are not covered by this protocol.

## 1. Status, question and what is already known

**Status.** Prospectively specified follow-up on CirCor data already analysed in Phases 1–6 (same patients, folds,
pipeline). It controls analytic flexibility; it is not independent replication, and no result is a clinical validation.

**Question.** Does mixing cardiac-phase conventions degrade phase-dependent murmur classification differently when the
model is retrained on the mixed labels (R1) than when a model trained on correct labels is deployed on them (R2), relative
to the same model and audio under the original convention?

**Dose points already observed in Phase 6** (`docs/P6_RESULTS.md`; RF, stft, 874 patients):

| dose p | family F (full swap, 1↔3 and 2↔4) | family D (systole↔diastole, 2↔4) |
|---|---|---|
| 0 | Arm A (`P6A`) | Arm A (`P6A`) |
| 0.5 | **SW_half_k** (`P6SWhalfk<seed>`): R1 loss 0.0827 [0.0512, 0.1147], R2 loss 0.1434 [0.1063, 0.1772] | not observed |
| 1.0 | **SW_full** (`P6SWfull`): R1 0.0079 [−0.0157, 0.0297], R2 0.1936 [0.1336, 0.2465] | **SW_sd** (`P6SWsd`): R1 0.0094 [−0.0108, 0.0296], R2 0.2032 [0.1445, 0.2567] |

Phase 7A reuses these arm definitions exactly: F at p = 0.5 *is* SW_half_k (same seeds, same seed string, same
recordings) and F at p = 1 *is* SW_full; D at p = 1 *is* SW_sd. The p = 0.5 deployed-minus-retrained contrast in family F
is therefore **replication of existing evidence** (Phase-6 point estimates imply 0.1434 − 0.0827 = 0.0607; Phase 6 did
not report this difference or its interval). The new doses are 0.1, 0.25, 0.75 and 0.9 in family F and 0.1–0.9 in
family D.

**Phase-6 tolerance result (context only).** Under the Phase-6 rule a meaningful loss was established at f = 0.05 (28 ms)
and not at f = 0.02. That is an empirical region for *global, per-recording offsets* of the automatic labels in this
pipeline; it is not a clinical threshold for beat-to-beat segmentation errors and no "10-ms safety threshold" is implied.

## 2. Design

### 2.1 Pipeline (unchanged from Phase 6)
Per (repeat r, outer fold k), exactly as `scripts/p6_run.py` up to the E4q mask: frozen folds
(`configs/folds_patient_level.csv`, sha256 `c4aa74c7…2339`; 874 patients, 816 linked subjects, 5 repeats × 5 outer folds,
3 inner folds), fold-wise LR-HSMM (seeds 1000r + 10k outer, + i + 1 inner) trained on training patients only
(cross-fitted decoding: test patients with the outer model, training patients with their inner model), span detectors
(gate G1), E4q selection mask, energy maps (stft primary, wpd secondary; 16 bands; 8 ms per column), `lab0` = automatic
labels before masking. Every relabelling is applied to `lab0` **before** the mask; then the same mask; then
`aligned_stats` with prefix `<rep>A` (34 statistics from S1, systole and diastole columns; S2 is not used). Patient
vector = [median, max] over recordings; WEKA RF (`-I 300 -K 0 -S 1`, decides) and SMO (descriptive) exactly as Phase 6.

### 2.2 Dose assignment (locked: `convention_mix_p7`)
* Unit: the **recording**. Seeds k ∈ {101, 202, 303, 404, 505} (five, fixed now; the Phase-6 SW_half seeds).
* Hash rank: `u = np.random.default_rng(zlib.crc32(f"p6h:{k}:{rec_id}".encode())).random()` (the Phase-6 SW_half draw).
* Dose p ∈ {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0}: the recording is swapped iff **u < p** (strict).
* Consequences, verified outcome-blind (`scripts/p7_00_dose_design.py`): subsets are **nested** in p for every seed;
  p = 0 swaps nothing, p = 1 everything; the 3,007 u values are distinct for every seed and none equals a dose
  (minimum |u − p| 2.9e-9 … 6.9e-4), so there are no ties and no rounding; the p = 0.5 subset equals the Phase-6
  SW_half_k flags in all 75,175 recording-fold rows of the Phase-6 shift log.
* No stratification (by murmur status, patient, site or fold); no fixed number of swapped positives or negatives. The draw
  depends only on (seed, rec_id), so it is identical in every repeat, outer and inner fold, role, regime, family,
  representation and classifier. Recordings of one patient, and of linked patients, are drawn independently (by design).
* **Realized fractions** (all 3,007 recordings; range over seeds): 0.1 → 0.094–0.103; 0.25 → 0.241–0.257; 0.5 →
  0.490–0.504; 0.75 → 0.732–0.760; 0.9 → 0.887–0.905; per outer-test fold of eligible recordings 0.069–0.131 at p = 0.1
  and 0.870–0.929 at p = 0.9. By class (chance imbalance, not corrected): e.g. seed 101, p = 0.1: 8.1 % of Present vs
  9.9 % of Absent recordings. Full table: `results/tables/p7/dose_design.csv`; patient composition (unswapped / mixed /
  swapped, mean over seeds): p = 0.1 0.71/0.28/0.01, 0.25 0.38/0.59/0.03, 0.5 0.12/0.75/0.13, 0.75 0.03/0.58/0.39,
  0.9 0.01/0.30/0.70 (`patient_mix.csv`). The analysis uses the **nominal** doses; realized fractions are reported.
* Patient-level assignment is **not** registered (no patient-level sensitivity analysis).

### 2.3 Families
* **F (primary) — full swap, the Phase-6 SW_full / SW_half convention:** swapped recordings get 1↔3, 2↔4. Effective
  support changes for swapped recordings (true S2 columns enter as "S1", true S1 columns leave; Phase-6 median 280 in,
  324 out per recording). At recording level the swap is a ratio inversion (`sdratio → −sdratio`), an entropy exchange,
  and a *new* S2-referenced statistic (`sysrel` becomes log(true diastole / true S2 energy)), which is not a function of
  A's features (synthetic test, `tests/test_p7.py`). It is therefore not a pure feature permutation.
* **D (secondary mechanism control) — systole↔diastole swap:** swapped recordings get 2↔4; support identical to A
  (hard check). At recording level an invertible linear map of A's 34 statistics; not a permutation after patient
  aggregation (max of a negated feature = −min). F and D use the **identical recording subsets** at every dose and seed,
  so F − D isolates the S1↔S2 support exchange.
* A pure feature-column permutation arm is **not** added: under retraining it is a sanity check of the classifier, not
  evidence about phases (and RF with `-S 1` is not invariant to column order, so it would not even be exact).

### 2.4 Phase-free baseline PF
`whole_features` (the 34 whole-signal statistics: 16 relative band energies, 16 burst ratios, spectral entropy, mean frame
entropy) computed on the **valid selected columns with label in {1, 2, 3, 4}** of each eligible recording (Arm-A
eligibility; prefix `<rep>PF`). Every swap here permutes {1, 2, 3, 4} and keeps zeros, so PF is identical under every
family, dose and seed (gate G-PF): it is built and evaluated once (R1); its R2 equals R1 by construction. PF has the same
number of features as A (34), the same eligible units and the union of A's and SW_full's audio. Descriptive comparators from
committed predictions: Phase-5 C (pooled {1, 2, 4} support, 17 features; changes under F) and W_stft (whole recording; all
recordings, not only eligible ones).

### 2.5 Eligibility, missingness and denominators
Eligibility is Arm A's (coverage minimum ≥ 10 S1, ≥ 40 systole, ≥ 40 diastole valid selected columns), applied once per
recording, fold and representation; every other set has features exactly where A has (hard check), so the paired
denominator is identical in every set: 874 patients (816 subjects, 179 Present) × 5 repeats; 16–25 recordings without A
features per fold (stft = wpd). A patient whose recordings are all ineligible in a fold enters WEKA with missing
features (as in Phases 5–6: 0–2 of the 874 patients per (repeat, fold), `results/logs/run_p6_r1.log`). No complete-case restriction.

### 2.6 Regimes
* **R1 — retrained.** Each set trained and tested on its own labels with its own inner-fold thresholds
  (`scripts/06_run_patient_level_weka.py`; only `P7*` set entries are added). Training and test recordings carry the same
  mixture (same draw per recording).
* **R2 — deployed.** For each (repeat, outer fold, classifier, representation) Arm A's R1 model (same ARFF, same
  settings; deterministic) scores the set's outer-test features; Arm A's inner-fold thresholds (`thr_spec80`,
  `thr_wacc`) are attached. No preprocessing, threshold, calibration or other learned quantity is refitted. Script
  `scripts/p7_weka_cross.py` on the locked `ec418.weka.cross`.

## 3. Estimands and decision rules

All AUROCs as Phase 6: patient scores averaged over the 5 repeats, `roc_auc_score`; seed-level AUROCs are averaged, scores
are never averaged across seeds. L_R(p) = AUROC_R1(A) − mean_k AUROC_R(set_{p,k}) (loss relative to the correct
convention; A's R2 AUROC equals its R1 AUROC by gate). D(p) = L_R2(p) − L_R1(p) = mean_k AUROC_R1(set_{p,k}) −
mean_k AUROC_R2(set_{p,k}).

### 3.1 Primary endpoint (P7A-A1: new doses only)
**MD_F = ¼ Σ_p D_F(p)** over the **new** doses p ∈ {0.1, 0.25, 0.75, 0.9} only, equally weighted, family F, RF, stft;
each D_F(p) uses the arithmetic mean of the five seed-level AUROCs (scores never averaged); joint subject bootstrap as in
section 4. **Dose 0.5 is excluded from the primary endpoint because it was already observed in Phase 6** (SW_half_k:
retrained loss 0.083, deployed loss 0.143, RF stft); dose 1.0 is also already observed and D(0) = 0 by construction.
(P7A-A1; the endpoint registered at tag `protocol-phase7a-prereg` was the trapezoid ID_F of 3.3 item 0, in which the
observed dose 0.5 carried 5/16 of the weight.)

95 % CI (estimation) and 90 % CI (equivalence), labels (`p7_estimands`): lower 95 % > +0.03 → "deployed loss exceeds
retrained loss by more than the margin"; 0 < lower ≤ 0.03 → "deployed loss exceeds retrained loss; a difference ≥ 0.03
is not established"; upper < 0 → "retrained loss exceeds deployed loss"; otherwise "no significant difference".
Equivalence: 90 % CI inside (−0.03, +0.03) → "practically equivalent within ±0.03". Overall: as Phase 5/6.

**Margin ±0.03, not widened.** Justification: (a) provenance — fixed in the Phase-1 protocol before any CirCor result and
used unchanged in Phases 2–6; (b) relevance — a difference below 0.03 is less than about a third of the 0.083 gain of the
cycle-aligned pipeline over the re-implemented baseline; (c) scale — ID is a difference of two AUROC losses on the same
patients, still in AUROC units. It is a methodological comparison margin, not a clinical one.

### 3.2 Replication contrast
D_F(0.5) with 95 %/90 % CIs and the same labels, reported as **"replication of existing Phase-6 evidence"** (same arm,
same predictions; only the contrast and its interval are new).

### 3.3 Secondary (descriptive; 95 % CIs and simultaneous bands; no labels; no per-dose significance claims)
0. (P7A-A1) **ID_F = Σ_p w_p D_F(p)** over p ∈ {0.1, 0.25, 0.5, 0.75, 0.9} with the normalized trapezoid weights
   w = (3/32, 1/4, 5/16, 1/4, 3/32) = (0.09375, 0.25, 0.3125, 0.25, 0.09375) (the endpoint originally registered as
   primary), with 95 %/90 % CIs and the labels of 3.1 reported for information; it includes the observed dose 0.5.
1. Curves L_R1,F(p), L_R2,F(p), D_F(p) for p ∈ {0.1, 0.25, 0.5, 0.75, 0.9, 1.0}: pointwise 95 % CIs and 95 % max-|t|
   simultaneous bands over the six doses (`simultaneous_band`); per-seed values and the SD over seeds.
2. Locked shape summaries (the hypothesis "retrained loss peaks at intermediate inconsistency, deployed loss grows" is
   examined only through these): H_R,F = IL_R,F − ½[L_R,F(0) + L_R,F(1)], IL = trapezoid mean over the intermediate doses
   (positive = intermediate doses lose more than the endpoint average); G_R2,F = L_R2,F(0.9) − L_R2,F(0.1). The dose with
   the largest point estimate is reported descriptively, never tested.
3. Family D: every quantity above, including ID_D; support mechanism: IL_R,F − IL_R,D (R1, R2) and ID_F − ID_D.
4. Phase-free comparison: AUROC(set) − AUROC(PF) for A and every set, R1 and R2; plus W_stft and Phase-5 C
   (committed predictions) descriptively.
5. AUPRC and Brier (joint bootstrap CIs); sensitivity and specificity at the frozen `thr_spec80` and `thr_wacc` (per
   repeat with each patient's own outer-fold threshold — A's in R2 — mean and SD over repeats; per seed, mean over seeds);
   calibration intercept (offset model) and slope on repeat-averaged scores clipped to [0.001, 0.999], where estimable;
   coverage.
6. Pair-type decomposition (patient level; there are no recording-level scores in this pipeline): patients classed
   unswapped / mixed / swapped from their recordings with Arm-A features in at least one outer-test row; per pair type
   (positive status × negative status) the number and share of pairs and the concordance; RF stft, R1 and R2, F and D, per
   seed. Descriptive; it is not a recording-level decomposition.
7. SMO and wpd: every quantity, descriptive.

## 4. Uncertainty
One joint subject bootstrap per classifier × representation (`subject_bootstrap`, groups = `subject_id`, 816 subjects,
2,000 resamples, seed 2), shared by every set, dose, seed, family, regime and PF, on the wide table keyed by
[patient_id, subject_id, y] sorted by patient_id (as `scripts/p6_analyze.py`, so A and the Phase-6 arms reproduce their
committed intervals; gate G-P6). Percentile CIs: 95 % (2.5, 97.5), 90 % (5, 95). Any missing or non-finite bootstrap
value is a hard failure. Folds, repeats and seeds are never treated as independent patients.

**Limits fixed now.** The intervals are conditional on the fitted models, folds, Arm-A eligibility and the five fixed
seeds: the bootstrap does not cover model retraining or assignment randomness; the five seeds are averaged and their
spread reported. Calibration and threshold metrics have no intervals. Training is deterministic (RF `-S 1`, SMO); the
reproducibility gate G-HALF checks it on the ten rerun dose-0.5 sets (P7A-A1).

## 5. Gates and invariants (explicit errors; never bare `assert`)
* **G-LOCK** — the lock is verified by every Phase-7A script before any parameter is read.
* **G1** — detector parameters equal `results/logs/e4_models` (max |Δ| < 1e-8), all 25 folds.
* **G-F0, G-F50, G-F100, G-D100** — the rebuilt `P7A`, `P7F050k<seed>`, `P7F100`, `P7D100` feature files are
  byte-identical to the Phase-6 files `P6A`, `P6SWhalfk<seed>`, `P6SWfull`, `P6SWsd` (400 files; reference hashes
  `results/tables/p7/p6_feature_reference.sha256`, computed in Part 1). Only after these pass are the committed Phase-6
  predictions used for p = 0, 0.5 (F) and 1.0.
* **G-PF** — PF computed from every set's labels equals PF from A's labels (`np.array_equal`), every recording, fold and
  representation (phase-free invariance when annotations change without a change in eligibility or support).
* **G-HALF (P7A-A1; replaces G-REPRO): dose 0.5 of family F reproduces Phase-6 SW_half exactly.** For every seed and
  both representations: the `P7F050k<seed>` feature files are byte-identical to `P6SWhalfk<seed>` (G-F50), the swapped
  flags equal the Phase-6 shift-log flags, and the rerun R1 and R2 predictions of `P7F050k<seed>_<rep>` (RF and SMO) equal
  the committed `P6SWhalfk<seed>_<rep>` predictions exactly (same keys and y; max |score Δ| = 0; identical thresholds).
  This also serves as the deterministic training-reproducibility check.
* **G-R2** — R2 with test arm A equals `P6A_<rep>` R1 exactly.
* **G-KEYS** — every set × classifier × regime: 874 patients × 5 repeats with identical keys, subject and y; no missing
  or duplicate key.
* **G-P6** — A, SW_sd, SW_full, SW_half_k (and seed means) R1/R2 AUROCs and 95 % CIs equal `results/tables/p6/auroc.csv`
  (|Δ| ≤ 1e-12).
* **Invariants** — one selection mask for all sets; nested swapped subsets per seed; F/D labels equal the swap of `lab0`
  when selected and `lab0` otherwise; zeros preserved; swaps involutive; D's effective support equals A's; every eligible
  recording has non-empty valid S1, systole and diastole columns in every phase set and a non-empty PF support; finite
  features; identical missingness across all sets.
* Unit tests (`tests/test_p7.py`, synthetic only): the draw equals Phase-6 SW_half; nesting and endpoints; family
  mappings; the SW_sd linear map and its inverse; SW_full ratio inversion plus an S2-referenced statistic that is not a
  function of A's features; support entering/leaving; PF invariance under all 24 relabellings and sensitivity to a
  support change; exact bijective recoding round trip; trapezoid weights; simultaneous-band coverage; labels;
  calibration; pair-type decomposition reconstructing the AUROC.
* If any gate or invariant fails: stop and report; no outcome number is computed or printed.

## 6. Execution plan (only after `APPROVE PHASE 7A RUN`)
1. `scripts/p7_run.py` (structure of `p6_run.py`; lock and folds hash first; NPROC = 10): builds `P7A`, `P7F…`, `P7D…`,
   `P7PF` for both representations → `data/interim/p7/features/` (gitignored), `results/tables/p7/mix_log.csv` (per
   recording, fold, seed: u, swapped flags), `support_audit.csv` (A vs F/D support, PF support), `results/logs/
   p7_build_folds.csv`, `results/tables/p7/p7_feature_hashes.sha256`; checks G1, invariants, G-PF, G-F0/F50/F100/D100.
2. R1: `scripts/06_run_patient_level_weka.py p7_r1 <P7 sets>` (P7 entries added only) → `results/predictions/
   p7_r1_predictions.csv`. R2: `scripts/p7_weka_cross.py` → `p7_r2_predictions.csv`. G-HALF, G-R2, G-KEYS (P7A-A1).
3. `scripts/p7_analyze.py` (gates first, then G-P6; nothing printed if a gate fails) → `results/tables/p7/*.csv`,
   `results/logs/p7_analysis.json`, `results/figures/p7_dose_response.png` (L_R1, L_R2 vs dose with pointwise CIs and
   simultaneous bands, F and D, RF stft; already-observed knots marked); `docs/P7A_RESULTS.md`; freeze checks and pytest
   rerun; output hashes recorded.
* **Model fits:** R1 20,400 WEKA jobs (46 new sets × 2 representations × 2 classifiers × 25 outer folds × 4 fits incl.
  3 inner, + 2,000 for G-HALF: 10 sets); R2 5,100 (45 × 2 × 2 × 25, + 100 for G-R2, + 500 for G-HALF) (P7A-A1).
* **Compute** (from Phase-6 logs only; no pilot on real outcomes): R1 13,200 jobs took 510 s and R2 3,300 jobs 207 s
  with 8 JVMs → about 13 and 5.5 minutes (P7A-A1 job counts); build 25 folds at 114–148 s each with NPROC = 10 (about 10 minutes).
* Failed and null results are saved and reported; no silent retry or substitution. Log tables > 50 MB are committed as
  `.csv.gz` (`gzip -n -9`).

## 7. Interpretation limits (fixed now)
* A swap of convention is a *global, known* relabelling; real segmentation disagreement is beat-to-beat, partial and
  includes gross failures (`docs/P6_RESULTS.md`, `docs/P7_AUDIT.md` A0.3). Phase 7A measures sensitivity to convention
  inconsistency in this phase-aware classical pipeline, not the cost of real segmentation errors.
* R1 measures information under mixed conventions; R2 robustness of a model trained on the correct convention. A large
  ID means mixing breaks a deployed model more than it removes learnable information; it does not identify a clinical
  failure rate.
* The F-family effect includes the S1↔S2 support exchange; D isolates the systole/diastole relabelling on identical
  support; F − D is descriptive.
* AUROC of a mixture depends on how swapped and unswapped patients are ranked against each other; the pair-type table
  describes this at patient level only.
* CirCor only; no external data; murmur detection (not diagnosis); results apply to this pipeline and these classifiers.
* The real annotation-method comparison with a matched-support eligibility rule (hand-corrected vs Springer
  annotations) belongs to Phase 7B and needs its own protocol; CirCor has no second complete annotation method for the
  same spans, so no reference-vs-automatic classification arm is part of 7A (`docs/P7_AUDIT.md` A0.3).
* Not in 7A: patient-level assignment, temporal-shift arms (the Phase-6 f = 0.4 dip and a 50 % shift remain a later,
  separately pre-registered option), deep models (7C).

## Amendments
(none at lock time)

### P7A-A1 — 2026-12-01, after review of the Part-1 report (before any Phase-7 feature, prediction or AUROC exists)
Approved by the researcher together with the run authorization. Passages above edited in place and marked "P7A-A1".
Governing lock from now on: `configs/protocol_phase7a_lock_a1.sha256` (tag `protocol-phase7a-prereg-a1`); the original
lock `configs/protocol_phase7a_lock.sha256` is kept unchanged and verifies the files at tag `protocol-phase7a-prereg`.
1. **Primary endpoint:** equally weighted mean of D_F(p) over the new doses 0.1, 0.25, 0.75, 0.9 only (family F, RF,
   stft; seed-mean AUROCs; joint subject bootstrap; 95 % CI for estimation, 90 % for equivalence; labels unchanged).
   Dose 0.5 is excluded because it was already observed in Phase 6. The registered trapezoid over 0.1–0.9 becomes
   secondary (3.3 item 0); D_F(0.5) stays the replication contrast.
2. Part-1 decisions 1–3 accepted as written: family D and PF kept; Bernoulli assignment with the `p6h` seed strings
   kept; the literature ledger unchanged (no "first" claims). Gate G-HALF makes the exact reproduction of Phase-6
   SW_half at dose 0.5 explicit (all seeds, both representations, features and R1/R2 predictions); job counts updated.
3. `docs/P7_AUDIT.md` records that agreement failures are not concentrated in murmur-present recordings and are
   associated (descriptively) with infants, shorter recordings and a low reference-annotated fraction; the results
   document repeats it.
4. New test file `tests/test_p7_protocol.py` (JSON consistency of the amended endpoint and gates), added to the lock.
