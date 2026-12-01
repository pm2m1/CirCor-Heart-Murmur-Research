# PROTOCOL_PHASE7B — Phase 7B: real annotation-method mismatch on PhysioNet/CinC 2016

Pre-registered 2026-12-01, before any Phase-7B feature, prediction or AUROC exists. Branch `phase7-reliability` (parent
`7de9f90`; Phase 7A closed at tag `phase7a-results`). Machine-readable copy: `configs/protocol_phase7b.json`. Lock:
`configs/protocol_phase7b_lock.sha256` over this file, the JSON, `src/ec418/data/cinc2016.py`,
`src/ec418/evaluation/p7b_estimands.py` and `tests/test_p7b.py`; tag `protocol-phase7b-prereg`. Part-1 scripts
(outcome-blind): `scripts/p7b_00_data_audit.py`, `p7b_00_annotation_disagreement.py`, `p7b_00_folds.py`,
`p7b_00_eligibility.py` → `results/logs/p7b_data.txt`, `results/logs/p7b_{annotation_disagreement,folds,eligibility}.log`,
`results/tables/p7b/`, `configs/p7b_folds_{loso,trainingb}.csv` (all reproduced byte-for-byte by a second run; hashes in the
JSON `data.frozen_sha256`).

**Run authorization.** Nothing below is run until the researcher replies `APPROVE PHASE 7B RUN`. Any later change is a
timestamped amendment with a new lock and a new immutable tag before the affected run.

**Amended by P7B-A1 (see "Amendments" at the end; it governs where it differs from the text above).** Governing lock
`configs/protocol_phase7b_lock_a1.sha256`, tag `protocol-phase7b-prereg-a1`; the original lock is unchanged and verifies the
files at tag `protocol-phase7b-prereg`.

## 1. Status and question

**Status.** Replication of the Phase-6/7A *mechanism* (sensitivity of phase-aligned features to a change of cardiac-phase
annotation) on a different dataset and a different task: PhysioNet/CinC Challenge 2016, **normal vs abnormal** heart-sound
recordings. It is not external validation of the CirCor murmur model (no CirCor model is transferred), not a comparison
with the hidden Challenge test set or leaderboard, and nothing is clinically validated.

**Question.** When a classifier trained on phase-aligned features from hand-corrected annotations (H) is deployed with
features from the automatic Springer segmenter (S), how much discrimination is lost, compared with the simulated label
misalignment of Phase 6?

**Annotation provenance (H is not independent of S).** Liu et al. 2016 (Physiol Meas 37:2181–2213, section 5.2, read in
the PMC author manuscript PMC7199391): "The reference annotations were obtained by using Springer's segmentation
algorithm … and subsequently manually reviewing and correcting each beat labels, resulting in a total of 84,467 beats in
training set and 32,575 beats in test set after hand correction." and "22.8% of the recordings in the training set and
20.2% of the recordings in the test set required hand correction". H is therefore a corrected version of S: **the real
mismatch studied here is a correction-level mismatch** (automatic output vs its reviewed correction), not a comparison of
two independent annotation methods. The paper does not say who corrected or with which criteria.

## 2. Data (Part-1 audit; `results/logs/p7b_data.txt`)

* Source https://physionet.org/content/challenge-2016/1.0.0/ (licence Open Data Commons Attribution License v1.0; cite Liu
  et al. 2016 and PhysioNet). Archives fetched 2026-12-01 via the PhysioNet redirect to
  `physionet-open.s3.amazonaws.com/challenge-2016/1.0.0/`; no top-level checksum list exists (HTTP 404):
  `training.zip` 190,112,103 bytes sha256 `e750fbfd…6dcb`; `validation.zip` 18,379,542 bytes `3808beb2…1f0b`;
  `annotations.zip` 10,542,695 bytes `142e2650…1f0b`. Data stay in the gitignored `data/external/`.
* **Documentation mismatch (accepted by the researcher, option (a)).** The project-page prose says the training set
  "consists of five databases (A through E) containing a total of 3,126 heart sound recordings" and a "169 MB" zip; the
  file set has six databases (training-a … training-f), 3,240 recordings and a 190,112,103-byte zip. Server folder dates
  are after the 2016-03-04 release (f 2016-09-02, a 2016-09-03, b/d/e 2017-04-25, c 2018-11-09, annotations 2022-07-28);
  every shipped per-folder `SHA256SUMS` verifies (6/6); TriFusion-PCGNet (Life 2026;16(9):1417) reports the same 3,240.
* **Inventory** (all 2 kHz, mono, 16-bit): a 409, b 490, c 31, d 55, e 2,141, f 114 recordings. Labels: the updated
  `annotations/updated/*/REFERENCE_withSQI.csv` (identical to `REFERENCE.csv` and to the Online Appendix class on all 3,153
  annotated recordings). Unsure (SQI = 0): a 17, b 122, c 4, d 3, e 128, f 5.
* **Excluded: 87 training-e recordings without annotations** (no H and no S file; also absent from the Online Appendix and
  the updated labels; all labelled normal in `REFERENCE.csv`; no reason given in the files or on the page). Outcome-
  independent exclusion from every arm. 3,153 annotated recordings remain.
* **Validation set excluded:** 301/301 validation WAV files are byte-identical (raw SHA-256) to the training file of the same
  name, with identical PCM and labels (verified here, not taken from TriFusion).
* **Duplicates:** none among the 3,240 training recordings (raw-WAV and PCM hashes). Near-duplicates are not searched.
* **Subject mapping.** Official PhysioNet metadata (`annotations/Online Appendix_training set.csv`, column `Subject ID`) gives
  subject IDs for training-b only (490 recordings, 106 subjects). TriFusion-PCGNet Table S2 (supplement
  `life16091417_s1.zip`, sha256 `aa54000c…0afc`) has the same 490 recordings and 106 subjects, identical to the official IDs in
  every row, and states that IDs for the remaining recordings "were not inferred from filenames or recording identifiers".
  The mapping is credible but incomplete (490/3,240). Decision (b): **leave-one-source-database-out** primary; the project
  page notes "Files from the same patient are unlikely to be numerically adjacent", so outside training-b a subject can
  contribute several recordings that cannot be identified. In training-b no subject has recordings of both classes;
  1–6 recordings per subject (median 5).

## 3. Annotations, common support, eligibility, strata

**Parsing (locked, `cinc2016`).** Row = (1-based sample index at 2 kHz, label); a state lasts until the next row; time
(i − 1)/2000 s. **Last state: ends at the recording end** for H and S alike (the Springer segmenter assigns a state to every
sample, so its change-point list has no closing row). H noisy spans `(N` … `N)` (428 spans in 399 recordings; none in S) are
unlabelled; states inside a span are ignored; an unclosed span runs to the recording end. Column labels on the 8 ms grid
(`column_labels`, hop 16 samples).

**Common support** = columns labelled in both H and S and outside H noisy spans; H and S labels outside it are set to 0,
so the H and S arms always use identical audio. Columns removed (share of all columns, by source × class, normal/abnormal):
a 1.8 %/5.7 %, b 24.1 %/30.0 %, c 0.0 %/11.0 %, d 10.7 %/14.2 %, e 5.5 %/38.8 %, f 9.7 %/21.0 %
(`common_support_summary.csv`). 280 recordings have an empty common support: 278 of the 279 SQI = 0 recordings are
entirely noise-marked in H, plus 2 SQI = 1 recordings; 121 SQI = 1 recordings lose part of their audio (median 30 %).

**Eligibility (registered rule, computed in Part 1 from annotations and energy-map validity only;
`results/tables/p7b/eligibility.csv`).** The Phase-5/7A coverage minimum (≥ 10 valid S1, ≥ 40 valid systole, ≥ 40 valid
diastole columns) must hold under **both** H and S on the common support; the eligible set is identical for every arm and
for stft and wpd. **2,871 of 3,153 eligible** (normal 2,301, abnormal 570); 2 training-e abnormal recordings pass under H
but not S and are excluded from both arms.

| source | eligible normal | eligible abnormal | label-difference stratum | identical-label stratum |
|---|---|---|---|---|
| training-a | 116 | 276 | 96 | 296 |
| training-b | 295 | 73 | 33 | 335 |
| training-c | 7 | 20 | 17 | 10 |
| training-d | 26 | 26 | 14 | 38 |
| training-e | 1,780 | 144 | 112 | 1,812 |
| training-f | 77 | 31 | 16 | 92 |
| **all** | **2,301** | **570** | **288 (10.0 %)** | **2,583** |

**Strata (fixed now from annotations only).** Label-difference stratum = eligible recordings whose H and S labels differ on
at least one common-support column (288: normal 159, abnormal 129); identical-label stratum = the other 2,583, where H and S
features are identical, so the H→S deployment loss is exactly 0 by construction (gate G-IDENT). The stratum is enriched in
abnormal recordings (45 % vs 20 % overall); this is descriptive, not evidence of leakage.

**H vs S disagreement (outcome-blind; `annotation_disagreement{,_summary}.csv`).** On the 2,873 recordings with a non-empty
common support: 89.9 % have identical labels. Pooled share of common-support columns with different labels 2.2 %
(S1↔S2 swaps 0.2 %, systole↔diastole swaps 0.9 % of columns). Per-recording column-disagreement share — median / 90th /
99th percentile: all 0 / 0.001 / 0.64; a 0 / 0.066 / 0.37; b 0 / 0 / 0.38; c 0.007 / 0.25 / 0.52; d 0 / 0.14 / 0.44;
e 0 / 0 / 0.64; f 0 / 0.10 / 0.64. Within the label-difference stratum the median recording differs on 10 % of its columns,
68 recordings on more than half. Onsets (S1 after diastole, S2 after systole, H matched to the nearest S onset within
150 ms): per-recording median |S − H| 0 ms (90th percentile 0 ms; training-c 25 ms); 98.3 % of matched onsets identical;
2.7 % of H onsets unmatched (a 2.0 %, b 1.2 %, c 5.7 %, d 3.8 %, e 2.6 %, f 5.6 %). The 10 % of eligible recordings with any
difference is lower than the paper's 22.8 % of training recordings that "required hand correction" (the paper's figure
includes corrections outside our common support, e.g. in noisy and unsure recordings; not reconciled further).

## 4. Pipeline and designs

**Features (per recording; no patient aggregation).** `preprocess(load_wav(fs 2000), 2000, 2000, 25, 900)` (no resampling;
band-pass; z-score); energy maps stft (primary) and wpd db4 depth 4 (secondary), 16 bands, 8 ms columns; phase-aligned
statistics (`aligned_features`/`aligned_stats`, 34, prefix `<rep>A`) from the common-support H or S labels; phase-free PF
(`phase_free_features`, 34, prefix `<rep>PF`) on the common support (identical under H and S). **Not used:** LR-HSMM,
CirCor-trained span detector, E4 window selection — all were trained on CirCor; CinC provides its own annotations.

**Primary design: leave-one-source-database-out (LOSO)** (`configs/p7b_folds_loso.csv`): 6 outer folds (held-out source a … f;
test sizes 409, 490, 31, 55, 2,054, 114 annotated recordings); inner folds = leave-one-source-out among the 5 training
sources; thresholds (`thr_spec80`, `thr_wacc`) from inner out-of-fold predictions only. Recording-level estimand; duplicate
groups (none) and training-b subjects stay within their source. Every held-out source has both classes after eligibility
(smallest: training-c, 7 normal / 20 abnormal).

**Secondary design: training-b, subject-grouped** (`configs/p7b_folds_trainingb.csv`): 5 repeats × 5 label-stratified folds
grouped by official subject ID (106 subjects), 3 inner folds (make_fold_table, repeat seeds 0–4); test folds 97–100
recordings, 20–23 abnormal, 20–22 subjects; scores averaged over repeats per recording; target normal vs abnormal.
**Dropped:** training-b murmur target (74 "present" recordings from 15 subjects, all abnormal: nested in the normal/abnormal
task, not a separate task; the ≥ 20-subjects-per-class rule was set after the counts were seen); Oliveira et al. 2022
adaptation (full text not re-verified in this phase); SQI sensitivity analysis (moot: only 1 SQI = 0 recording is eligible).

**Classifiers:** WEKA RF (`-I 300 -K 0 -S 1`, decides) and SMO (descriptive), settings of Phase 7A.

**Arms and regimes.**
* 2×2 real mismatch: H→H (trained and tested on H), H→S (trained on H, tested on S features, H's thresholds; deployed,
  `ec418.weka.cross`), S→S, S→H (trained on S, tested on H, S's thresholds). PF on the same audio.
* Simulated (on H; LOSO): graded random shifts G_f,k (f 0.02, 0.05, 0.1, 0.2, 0.4; seeds 101–505; seed string
  `p7bg:{f}:{k}:{rec_id}`; d = s·max(1, round(f·T_r)), T_r = median complete-cycle length of the H column labels, fallback
  needed by 0 eligible recordings; shift of the H labels, then the common support), consistent SW_sd (2↔4), consistent
  SW_full (1↔3, 2↔4), random-half SW_half_k (SW_full iff u < 0.5, `p7bh:{k}:{rec_id}`); R1 retrained and R2 deployed (trained
  on H). **Achieved shifts** (median |d|): 2, 5, 10, 21, 42 columns = 16, 40, 80, 168, 336 ms (median T_r 104 columns =
  832 ms; CinC cycles are longer than CirCor's 560 ms, so f = 0.05 is ≈ 40 ms here vs 28 ms on CirCor).

## 5. Estimands, prediction and decision rules

**AUROC for LOSO.** Each held-out source is scored by a different model, so the primary AUROC is the **stratified
(within-source) AUROC**: the concordance over positive–negative pairs from the same source (pair-weighted mean of the
per-source AUROCs; `p7b_estimands.stratified_auroc`). Training-e contributes 81.9 % of the within-source pairs (a 10.2 %, b 6.9 %, f 0.8 %, d 0.2 %, c 0.04 %).
Secondary: pooled AUROC over all held-out predictions; equal-weight mean of per-source AUROCs; per-source AUROCs. A source
that is single-class (none at registration) has an undefined per-source AUROC and contributes only to the pooled AUROC.

**Primary: DL_HS = AUROC(H→H) − AUROC(H→S)** (LOSO, RF, stft), 95 % CI (estimation) and 90 % CI (equivalence), margin ±0.03
(the Phase-1 methodological margin used in Phases 2–7A; not widened). Labels (`p7b_estimands`): 95 % lower > 0.03 →
"deployment loss larger than the margin"; 0 < lower ≤ 0.03 → "positive deployment loss; a loss ≥ 0.03 is not established";
95 % upper < 0 → "negative deployment loss (the mismatched annotation scores higher)"; otherwise "no significant difference";
90 % CI inside (−0.03, +0.03) → "practically equivalent within ±0.03"; overall as in Phase 6/7A.

**Pre-registered prediction (written before any outcome).** From the measured disagreement (2.2 % of columns, 0.9 %
systole/diastole swaps, 0.2 % S1/S2 swaps, median onset difference 0 ms) and the Phase-6 tolerance region (meaningful loss
not established at f = 0.02 and established from f = 0.05, about 28 ms on CirCor), we predict that **DL_HS lies within ±0.03
(90 % CI)**. Meaning of the outcomes, fixed now: *equivalent* = the real automatic-vs-corrected mismatch on CinC sits inside
the tolerance region; *a loss above the margin* = fragility to real annotation differences beyond what the simulated dose
predicts; any other label = the real mismatch is not resolved by this design at this precision.

**Secondary (95 % CIs; labels only where stated):**
1. DL_SH = AUROC(S→S) − AUROC(S→H); within-method AUROC(H→H) − AUROC(S→S); each 2×2 cell − PF.
2. **Strata:** DL_HS within the label-difference stratum (288) and within the identical-label stratum (2,583; exactly 0, gate
   G-IDENT), stratified AUROC within each stratum.
3. **Simulated replication:** AUROC(H→H) − AUROC(arm) for every G level (seed mean and per seed), SW_sd, SW_full and SW_half
   (seed mean), R1 and R2, with the achieved shift in ms. Compared with Phase 6 (RF stft) on signs and ordering only, not raw
   AUROCs; registered descriptive checks: (i) the R1 loss increases from f = 0.02 to f = 0.2; (ii) R1 consistent swaps (SW_sd,
   SW_full) are within ±0.03; (iii) R1 SW_half exceeds the R1 consistent swaps; (iv) R2 consistent swaps exceed their R1
   losses; (v) R2 ≥ R1 for f ≥ 0.1. Each reported as holds / does not hold with the CIs.
4. Every quantity above for SMO and wpd, and with pooled and equal-weight AUROC.
5. **Training-b design:** the 2×2 and PF (subject-grouped, subject bootstrap), RF stft labelled as in the primary; descriptive
   otherwise.
6. Sensitivity/specificity at the frozen inner-fold thresholds (descriptive).

**Uncertainty.** LOSO: `stratified_cluster_bootstrap` — clusters (training-b subjects; otherwise single recordings) resampled
within each source, 2,000 resamples, seed 2, one resample shared by all arms, regimes and cells within a
classifier × representation; percentile CIs. Training-b: `subject_bootstrap` over the 106 subjects (2,000, seed 2, joint).
**Limits:** outside training-b, recordings of the same subject cannot be grouped, so LOSO CIs treat them as independent within
a source and are too narrow by an unknown amount; the bootstrap does not cover model retraining; a per-source CI skips
resamples in which that source is single-class (counted and reported). Folds are fixed and seeds are not treated as patients.

## 6. Gates (explicit errors; stop and report on any failure, even if the check itself appears wrong)

G-LOCK (lock verified by every Phase-7B script); G-DATA (archive hashes, every file in `file_inventory.csv`, and the frozen
Part-1 tables match); G-VAL (validation excluded; 301/301 identical); G-GROUP (fold tables equal the frozen hashes; groups
before folds; no group across train/test in any split); G-SUPPORT (per recording and representation: identical common
support for H, S and every simulated arm; PF byte-identical under H and S; eligibility equals `eligibility.csv`); G-KEYS
(identical keys, folds and labels across arms); G-REPRO (H, LOSO, stft, RF and SMO trained twice → identical predictions);
G-R2 (deployed H→H equals retrained H→H exactly); G-IDENT (identical-label stratum: H→S scores equal H→H scores for every
recording, every block). No outcome number is computed or printed until all gates pass.

## 7. Reproducibility scope (pre-registered)

Result artefacts — feature files and their hash manifest, prediction files, analysis tables, JSON, figures and the analysis
log — must reproduce byte-for-byte. Run logs and timing tables are checked line by line with timing, timestamp and absolute-
path fields excluded. Prediction files are written as `.csv.gz` (`gzip -n -9`).

## 8. Execution plan and compute (only after approval)

`scripts/p7b_run.py` (features for both designs, G-DATA, G-VAL, G-GROUP, G-SUPPORT) → `data/interim/p7b/features/`,
`results/tables/p7b/p7b_feature_hashes.sha256`; `scripts/p7b_weka.py` (R1 per design; inner thresholds) and
`scripts/p7b_weka_cross.py` (H→S, S→H, simulated R2, G-R2) → `results/predictions/p7b_{loso,trainingb}_{r1,r2}_predictions.csv.gz`;
`scripts/p7b_analyze.py` (gates first) → `results/tables/p7b/`, `results/logs/p7b_analysis.json`, figures
`results/figures/p7b_two_by_two.png` and `p7b_simulated.png`; `docs/P7B_RESULTS.md`. WEKA jobs: LOSO R1 5,112 (35 sets ×
2 representations × 2 classifiers × 6 outer folds × 6 fits, + 72 for G-REPRO), LOSO R2 840, training-b R1 1,200, R2 300.
Estimate (from Phase-7A logs: 0.045 s per R1 job and 0.089 s per R2 job with 8 JVMs on ~560–700 rows × 68 features; CinC
LOSO trains on 1,099–3,122 rows × 34 features, assumed 3–5× slower): WEKA 20–40 min, features 5–10 min, analysis ~5 min. No
pilot on real outcomes.

## 9. Interpretation limits (fixed now)

* H is a corrected version of S; the real mismatch is correction-level and concentrated in 10 % of eligible recordings.
* The common support removes noisy spans and almost all unsure recordings, so results apply to annotated, reasonably clean
  audio; agreement is conditional on the reviewed spans.
* LOSO measures transfer across databases with different devices, sites, populations and prevalences; the stratified AUROC
  is dominated by training-e (81.9 % of pairs); subject clustering is unknown outside training-b.
* Normal vs abnormal is not murmur detection; the comparison with CirCor concerns signs and ordering of a mechanism, not
  effect sizes.
* Simulated shifts are global per-recording offsets; real disagreements are local and partial.

## 10. Differences from the Phase-7B prompt and notes

1. Documentation mismatch (5 databases / 3,126 vs 6 / 3,240) — accepted, recorded above and in `p7b_data.txt`.
2. No top-level checksum list on PhysioNet; per-folder lists verified instead.
3. The label-difference stratum is 288 / 2,871 eligible recordings (10.0 %), not the ≈ 18 % mentioned at decision time: that
   figure counted the 280 recordings without common support as "not identical". Among recordings with a non-empty common
   support, 89.9 % (not 82 %) have identical labels.
4. Murmur-proxy subset dropped (rule set after counts were seen); Oliveira adaptation not registered; SQI sensitivity moot.
5. The first run of `scripts/p7b_00_folds.py` stopped at a wrongly formulated group check (it flagged one recording per
   training-b subject); the check was replaced as approved by the researcher before any fold table was written.
6. The paper's 22.8 % hand-corrected recordings vs the 10 % label-difference stratum is not reconciled further.
7. The choice of the stratified within-source AUROC as primary (rather than pooled) is a design decision made here, before any
   outcome, because LOSO scores come from six different models.

## Amendments
(none at lock time)

### P7B-A1 — 2026-12-01, after review of the Part-1 report (before any Phase-7B feature, prediction or AUROC exists)

Requested by the researcher on review of the Part-1 report. The text above is unchanged except the "Amended by P7B-A1" line
at the top; where this section differs from it, this section governs. Governing lock from now on:
`configs/protocol_phase7b_lock_a1.sha256` (tag `protocol-phase7b-prereg-a1`); `configs/protocol_phase7b_lock.sha256` is kept
unchanged and verifies the files at tag `protocol-phase7b-prereg`. New outcome-blind script `scripts/p7b_a1_00_reconcile.py`
→ `results/tables/p7b/a1_{reconcile_recordings,reconcile_summary,diff_partition,stratum_classes,sfull_support}.csv`,
`results/logs/p7b_a1_reconcile.log` (reproduced byte-for-byte by a second run; hashes in the JSON
`amendment_a1.frozen_sha256`). Class labels are used only to count recordings (A1.2).

**Confirmations (researcher, 2026-12-01).** (i) The stratified within-source AUROC stays primary. (ii) Every simulated result
(tables and figures) is reported with both the dose f and the achieved median shift in ms. (iii) No Oliveira adaptation in
Phase 7B. (iv) The missing top-level checksum list is noted.

#### A1.1 Reconciliation of the 10.0 % stratum with the paper's 22.8 % (replaces "not reconciled further" in §3 and §10.6)

Liu et al. 2016: "22.8% of the recordings in the training set … required hand correction, with corresponding percentages of
hand corrected heart beats at 13.8%"; 84,467 training beats after correction. All 3,153 annotated recordings, outcome-blind:

| definition of "H differs from S" | recordings | share |
|---|---|---|
| (a) any label difference on the common support — eligible recordings (registered stratum) | 288 / 2,871 | 10.0 % |
| (a) same, recordings with a non-empty common support | 290 / 2,873 | 10.1 % |
| (a) same, all annotated (empty support = no difference) | 290 / 3,153 | 9.2 % |
| (b1) full H timeline incl. noisy spans (noisy span labelled by S = different) | 657 / 3,153 | 20.8 % |
| (b2) union of the H and S timelines | 657 / 3,153 | 20.8 % |
| (c) (a) with the 280 recordings without common support counted as different | 570 / 3,153 | 18.1 % |
| (d1) annotation rows differ (noise marks included) | 657 / 3,153 | 20.8 % |
| (d2) state rows outside noisy spans differ (noise marks ignored) | 372 / 3,153 | 11.8 % |
| paper's figure: 22.8 % of 3,153 | 719 | 22.8 % |

| beat level (H beat = H S1 row to the next S1 row, noisy-span start or recording end) | beats | share of 84,426 H beats |
|---|---|---|
| H beats outside noisy spans (paper: 84,467) | 84,426 | — |
| beat whose state rows differ between H and S | 4,244 | 5.0 % |
| S beats (S1 rows) inside H noisy spans, i.e. replaced by a noise mark | 7,331 | — |
| differing beats + S beats replaced by a noise mark | 11,575 | **13.7 %** (paper 13.8 %) |

* **Beat level is reproduced:** 13.7 % vs the paper's 13.8 % when beats the reviewer replaced with a noisy-span mark count as
  corrected; 63 % of the "hand-corrected" beats are such noise replacements, 37 % are changed state boundaries.
* **Recording level is not reproduced exactly.** The widest definition (any change to the annotation, noise marks included:
  b1 = b2 = d1) gives 657 / 3,153 = 20.8 %, 62 recordings short of the paper's 719. Not explained by these files (not tested:
  the shipped `springer_alg` files, folder dated 2022, may not be the exact output that was corrected, or the paper counted
  differently). 285 of the 657 differ only by noise marks (d1 but not d2); 278 of these are the SQI = 0 recordings, which are
  entirely noise-marked.
* **Our 10.0 % is lower mainly because the common support removes the noisy spans** (and with them almost all edited
  unsure recordings), not because of a different reading of the files.
* **Where the differing columns are** (b2; 952,664 columns; `a1_diff_partition.csv`): common support of eligible recordings
  (seen by the primary H→S contrast) 18.2 %; H noisy spans labelled by S in excluded recordings 65.3 %, in eligible recordings
  15.6 %; columns S labels and H leaves unlabelled outside noisy spans 0.8 % (eligible) and 0.01 % (excluded); common support
  of excluded recordings 0.06 %. **81.8 % of all differing columns lie in H noisy spans or excluded recordings**, outside the
  primary contrast.
* **Consequence (registered now):** the primary DL_HS is computed where 90 % of eligible recordings have identical H and S
  features and only 18.2 % of the differing columns are visible, so **DL_HS is expected near zero by construction**. The arm
  H→S_full (A1.3c) is the more informative test of what the automatic segmenter costs a deployed pipeline. It adds the 16.4 %
  of differing columns that lie in eligible recordings (15.6 % in noisy spans + 0.8 %); the 65.4 % in excluded recordings
  (mostly fully noise-marked SQI = 0 recordings) stays outside every arm, because eligibility is unchanged.

#### A1.2 Class counts of the label-difference stratum (`a1_stratum_classes.csv`)

| source | label-difference normal | label-difference abnormal | within-source pairs (share) |
|---|---|---|---|
| training-a | 26 | 70 | 1,820 (53.4 %) |
| training-b | 25 | 8 | 200 (5.9 %) |
| training-c | 2 | 15 | 30 (0.9 %) |
| training-d | 1 | 13 | 13 (0.4 %) |
| training-e | 99 | 13 | 1,287 (37.7 %) |
| training-f | 6 | 10 | 60 (1.8 %) |
| **all** | **159** | **129** | **3,410** |

129 abnormal ≥ 50, so the label-difference stratum analysis (§5 secondary 2) **stays inferential**: stratified AUROC within the
stratum, DL_HS with 95 % and 90 % CIs and the registered labels (TOST at ±0.03). Per-source results inside the stratum are
descriptive only (several sources have fewer than 10 recordings of one class). The rule is `p7b_a1_estimands.stratum_inferential`
(≥ 50 abnormal).

#### A1.3 Added secondaries (registered before any outcome; LOSO design)

Computed for every classifier × representation block. Labels are attached for RF stft only, using the §5 rules and the margin
of ±0.03; SMO and wpd are descriptive. All CIs come from the primary's shared `stratified_cluster_bootstrap`: 2,000 resamples,
seed 2, with the same resamples for every arm, so all contrasts are paired.

* **a. Per-source and equal-weight deployment losses.**
  * Per-source DL_HS,s = AUROC_s(H→H) − AUROC_s(H→S) for each held-out source, with 95 % and 90 % CIs. These are the
    within-source rows of the shared resamples; single-class resamples are skipped for that source and counted.
  * A source with fewer than 10 eligible recordings in either class is **descriptive only**: point estimate and CI, no label.
    At registration this applies to training-c (7 normal). Rule: `descriptive_only_sources`.
  * Equal-weight deployment loss = unweighted mean of the six per-source losses (`equal_weight_loss`), with CIs and labels.
* **b. Stratified AUROC excluding training-e.** DL_HS on the held-out predictions of training-a, b, c, d and f
  (`stratified_auroc_excluding`), with CIs and labels.
  * These sources hold 18.1 % of the within-source pairs (§5).
  * Their LOSO models are unchanged: training-e stays in their training sources.
* **c. Deployment-realistic arm H→S_full.**
  * **Training and thresholds.** Models are trained on H on the common support, exactly as in the primary. Each model keeps
    its H inner thresholds and is deployed with `ec418.weka.cross` on S_full features.
  * **S_full features.** The 34 aligned statistics are computed on `cinc2016_a1.sfull_labels`: every column S labels, with
    no restriction to the common support and no H-noisy-span exclusion.
  * **Recordings.** The arm uses the same 2,871 eligible recordings, folds and outcome labels, because eligibility is
    unchanged. H→H and H→S_full are therefore paired.
  * **Audio differs from the H arm by design** in 117 eligible recordings (4.1 %: a 12, b 8, c 0, d 18, e 56, f 23).
    There, S_full adds 155,709 columns, 1.9 % of S_full columns: 148,350 inside H noisy spans and 7,359 that H leaves
    unlabelled (`a1_sfull_support.csv`).
  * In the other 2,754 recordings, S_full features equal the common-support S features.
  * **Estimands.**
    * DL_HSfull = AUROC(H→H) − AUROC(H→S_full): stratified AUROC, with 95 % and 90 % CIs and labels for RF stft.
    * The same contrast per source, equal-weight and excluding training-e (rules a and b).
    * DL_HSfull − DL_HS, the part attributable to the added audio and labels: descriptive, with a CI.
  * **Interpretation (fixed now).** This arm estimates the realistic deployment loss of an automatic-segmenter pipeline
    relative to the hand-corrected one. It is not a pure annotation contrast, because audio and annotation change together.
    Per A1.1 it is the more informative test.
  * No PF contrast is defined for this arm. The training-b design is not extended.

#### A1.4 Predictions

The primary prediction (§5) is unchanged. **H→S_full: no directional prediction.** A1.1 fixes how much audio is added
(117 recordings; 1.9 % of S_full columns, almost all of it marked noisy by the reviewer). It does not show how features
computed over that audio move the scores, so any direction would be a guess.

#### A1.5 Gates added (explicit errors; stop and report on any failure)

* **G-A1-SFULL** (`cinc2016_a1.check_sfull`, per eligible recording × representation; failure stops the run):
  * S_full covers the common support and equals the S labels there.
  * The coverage minimum holds.
  * The number of recordings where S_full adds columns equals 117 (`a1_sfull_support.csv`).
  * S_full features are byte-identical to S features in the other 2,754 recordings.
* **G-A1-KEYS:** H→S_full rows have the same recording keys, folds and labels as H→H. They are scored by the same H-trained
  models and inner thresholds as H→S.
* **G-A1-IDENT:** in identical-label recordings where S_full adds no column, H→S_full scores equal H→H scores exactly, in
  every block.
* **G-LOCK** now verifies `configs/protocol_phase7b_lock_a1.sha256`.

#### A1.6 Compute (updated)

* **WEKA:** +24 R2 jobs for H→S_full (1 arm × 2 representations × 2 classifiers × 6 outer folds), giving LOSO R1 5,112,
  LOSO R2 864, training-b R1 1,200 and R2 300. Estimated 20–40 min; the 24 extra jobs are under a minute.
* **Features:** 5–10 min. The S_full set adds well under a minute, because the energy maps are shared.
* **Analysis:** 5–10 min. The per-source bootstraps and the extra arm add a few minutes.
* **Total:** about 30–60 min. There is no pilot on real outcomes.

#### A1.7 Files

New and locked:
* `src/ec418/data/cinc2016_a1.py` (S_full labels, gate G-A1-SFULL);
* `src/ec418/evaluation/p7b_a1_estimands.py` (per-source and equal-weight losses, the training-e exclusion, the descriptive
  and stratum rules; built only on the locked `p7b_estimands`);
* `tests/test_p7b_a1.py` (synthetic tests, plus consistency of the amended JSON with this text and the frozen A1 tables).

The lock also covers the five original lock files: this document and the JSON, both amended, and three unchanged files.
