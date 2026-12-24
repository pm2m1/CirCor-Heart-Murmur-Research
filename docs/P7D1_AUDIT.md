# P7D1_AUDIT: independent audit of Phase 7D-1

**Date:** 2026-12-25. **Branch:** `phase7d-segmenter`. **Audited state:** `3164aae`, tag `phase7d1-results`.
**Governing protocol:** `docs/PROTOCOL_PHASE7D1.md` with P7D1-A1 (tag `protocol-phase7d1-prereg-a1`).

The audit was read-only: no existing file, result, lock or tag was changed, and nothing was fixed. It adds this file and
`scripts/audit_p7d1.py`. That script has its own AUROC (a weighted Mann–Whitney statistic), bootstrap draws, supports,
coverage rule, eligibility, disagreement counts, sensitivity and specificity. It does not import `scripts/p7d_*.py` or
`ec418.evaluation.*`. It calls project code only to refit CinC-seg (`ec418.segmentation.lr_hsmm`) and to read the CinC 2016
annotations. With seed 2 and 2,000 resamples its draws are the registered resamples. Every number below comes from that
script; its outputs are named in brackets, e.g. [stats_contrasts]. Analyses marked "post hoc" were not registered.

## Outcome

- **No critical finding.** All 445 values of the committed result tables are reproduced (largest difference 6 × 10⁻¹⁶), and
  so are both labels ("loss shown" for RF and CNN) and the "below phase-free" decisions.
- **CinC-seg used no CirCor data.** CinC-seg was refitted from its training list alone and the refit equals the committed
  model exactly. Paired arms differ only in their labels.
- **The CNN label is stable but marginal.** With 10,000 resamples, its 97.5 % lower bound stays above 0 for all 5 seeds
  (0.0016 to 0.0022).
- **Three major findings.** Two concern interpretation: how marginal the CNN loss is, and how much of the loss comes from
  heart rates outside CinC-seg's range. The third is a timing disclosure that is not accurate. No number depends on it.
- **Nine numbers in `docs/P7D1_RESULTS.md` are 0.001 off,** from rounding twice. No conclusion changes.

## Findings

### Critical

None.

### Major

**M1. The CNN co-primary "loss shown" holds, but at the edge.** The loss is 0.0269. Its 97.5 % lower bound is 0.0015, and
0.6 % of the registered resamples give a loss ≤ 0, against the 1.25 % that the rule allows.
- **Robustness.** With 10,000 resamples and seeds 1–5 the lower bound is 0.0017, 0.0022, 0.0018, 0.0019 and 0.0016; the
  label holds in 5 of 5 [stats_robustness_10000]. At the registered size (2,000 resamples) and 200 other seeds, the lower
  bound is above 0 in 194 of 200 (minimum −0.0007, median 0.0020) [stats_robustness_2000x200]. The RF bound is above 0 for
  all 200 seeds (minimum 0.0078).
- **Unlabelled variants are as close.** With scores averaged over seeds first, the 97.5 % lower bound is 0.0006 on the common
  support and −0.0009 without exclusions (A1). These carry no label; the doc reports only their 95 % CIs, which exclude 0.
- **What the results doc says.** It states that the CNN result "is not a strong one". The label is correct under the
  registered rule and stable to Monte Carlo error. But "loss shown in both", and the registered meaning built on it, rests on
  a lower bound of about 0.002 AUROC.

**M2. Most of the loss comes from heart rates CinC-seg cannot represent, and that part rests on few patients.** All post hoc.
- **Group difference.** Loss above 125 bpm minus loss within the range: RF 0.150 [−0.017, 0.321], CNN 0.146 [0.015, 0.268]
  (95 %, registered draws). With 10,000 resamples: RF [−0.016, 0.319], CNN [0.019, 0.267] [hr_group_difference].
- **Within the range.** The losses are RF 0.025 [−0.002, 0.050] and CNN 0.009 [−0.009, 0.028].
- **Age, campaign and recording count do not explain it** (section 3). Children only: RF 0.178 above vs 0.016 within; CNN
  0.152 vs 0.006. The same pattern holds within CC2015 and within patients with four recordings [hr_strata].
- **The interval above 125 bpm is fragile.** Of its 24 Present patients, the 3 that contribute most carry 56 % (RF) and
  52 % (CNN) of the loss [hr_influence].
  - Removing the single most influential patient gives RF 0.141 [−0.023, 0.293]. For the CNN, removing two gives 0.106
    [−0.006, 0.214].
  - Several of these patients sit at the original segmenter's own limit (finding m3). Five patients (3 Present) have a
    measured heart rate above 154.9 bpm, the lowest upper limit among the CirCor fold models. Without them, the loss above
    125 bpm is RF 0.142 [−0.026, 0.294] and CNN 0.095 [−0.022, 0.200] [hr_circor_limit].
- **What the results doc says.** It applies the registered meaning correctly, and its section 6 lists the 125 bpm limit. But
  "A real segmenter change harms both models. The deployment warning does not rest on simulation alone" should not be quoted
  without that limit. The evidence for harm from a real change *within* CinC-seg's range is inconclusive for the RF and small
  for the CNN. Above the range, much of the evidence comes from a few patients near the reference segmenter's own limit.

**M3. The analysis-timing disclosure is not accurate.** Section 7 of the results says `p7d_analyze.py` was committed (02:57:50)
"before any CNN gate had finished" and that "the CNN scores did not exist then".
- **What the file times show.** `run_gates_cnn.csv` was created at 02:57:01, when G-FROZEN (CNN) passed. Sixteen of the 250
  CNN inference files were written between 02:57:17 and 02:57:38 [repo_file_times, summary.json]. They are
  `data/interim/p7d/cnn_infer/REF_j*_r0_k*.csv.gz`, and they hold REF-cs and DEP-cs scores for repeat 0.
- **What still holds.** Nothing indicates that they were read: the RF and linear logs print only gate lines and row counts.
  The analysis script and run code are unchanged after `8b845e6` and `0c74aaf`. The decision rules were locked at the
  pre-registration. The statement should still be corrected, because the commit order is part of the integrity record.

### Minor

- **m1. Rounding.** 9 of 255 checked numbers in `P7D1_RESULTS.md` are off by 0.001 [doc_checks]. Each comes from a 4-decimal
  value in `p7d_analyze.log` ending in 5 that was rounded a second time.

  | section | item | doc | correct |
  |---|---|---|---|
  | 4.5 | RF `thr_spec80` specificity change | 0.013 | 0.014 |
  | 4.5 | RF `thr_wacc` sensitivity, DEP-cs | 0.529 | 0.528 |
  | 4.5 | CNN `thr_wacc` sensitivity, DEP-cs | 0.702 | 0.701 |
  | 4.7 | lowest tertile, RF upper bound | 0.057 | 0.056 |
  | 4.7 | highest tertile, RF lower bound | 0.037 | 0.038 |
  | 4.7 | unmatched onsets, Present | 0.138 | 0.139 |
  | 4.8 | above 125 bpm, RF REF-cs | 0.756 | 0.755 |
  | 4.8 | above 125 bpm, CNN lower bound | 0.027 | 0.028 |
  | 5 | RF expert loss, upper bound | 0.018 | 0.017 |

  The protocol's disagreement of 0.453 above the original cut, repeated in A1, is 0.4525 and rounds to 0.452
  [labels_hr_groups].
- **m2. The column `input_sha256` differs between paired CNN arms by design.** It hashes the pooling masks and the variant
  name. The encoder-input identity that G-LABELS refers to is `frames_sha256`, which is equal in REF-cs, DEP-cs, RET-cs and
  PF-cs for all 21,850 rows, and in REF-es vs DEP-es [summary.json: pairing_keys_cnn_frames]. Someone re-checking the column
  named `input_sha256` would think the gate failed.
- **m3. The heart-rate measure comes from the original segmenter.** The 7E patient heart rate is the median complete-cycle
  length of the CirCor segmenter's labels, in 8 ms steps. Consequences:
  - It is quantised: 19 patients sit at exactly 125.0 bpm (60 columns), which is what caused the A1 correction.
  - It is bounded by that segmenter's own range: largest value 159.6 bpm.
  - The protocol's "about 0.38–0.92 s" for the CirCor models is 0.380–0.387 to 0.91–0.96 s in the 25 outer fold models
    [provenance_circor_segmenter_range].
  - "Cannot represent heart rates above 125 bpm" is accurate for CinC-seg's period search, not for every decoded cycle. The
    original segmenter shows the difference: 5 measured rates lie above its lowest search limit, because state durations
    may vary within ±3 SD.
- **m4. A1's deviation disclosure is incomplete.** It mentions only the agreement script. The forecast and describe logs
  were also rewritten after the tag (02:49:45–46). Their content and all locked outputs are unchanged [repo_file_times;
  git shows no diff].
- **m5. "For the CNN, retraining recovers the loss" (4.2) says a little more than was tested.** RET-cs − DEP-cs = 0.035
  [0.016, 0.057] shows that retraining helps. REF-cs − RET-cs = −0.008 [−0.030, 0.012] is consistent with full recovery, but
  no equivalence was tested.
- **m6. Same support, CNN scores not bit-identical.** Where the common support equals the full Arm-A support (3,811 of 4,370
  patient-repeats), REF-cs reproduces the committed full-support score exactly for the RF, linear model and contrast. For the
  CNN, 14,726 of 19,055 rows are exact and the largest difference is 2.0 × 10⁻⁷, inside the registered 10⁻⁶ tolerance
  [pairing_same_support]. No effect on any number.

## 1. Co-primaries, below phase-free and secondaries

All AUROCs, contrasts, intervals and labels were recomputed from the saved scores. Each block (model × arm × seed) was checked
against the folds file for patients, repeats, folds and classes, and the point AUROCs against scikit-learn (difference
2 × 10⁻¹⁶). 445 values of `res_auroc`, `res_primary`, `res_below_pf`, `res_secondary`, `res_maxauc`, `res_sens_spec`, `res_hr`,
`res_tertiles` and `res_murmur` are equal up to 6 × 10⁻¹⁶ [stats_vs_committed]. The labels equal `res_summary.json`.

| endpoint | RF | CNN |
|---|---|---|
| REF-cs − DEP-cs, 97.5 % CI | 0.0446 [0.0084, 0.0788] | 0.0269 [0.0015, 0.0515] |
| label | loss shown | loss shown |
| PF-cs − DEP-cs, 97.5 % CI | −0.023 [−0.083, 0.032] | −0.106 [−0.151, −0.056] |
| below phase-free | no | no |
| 97.5 % lower bound, 10,000 resamples, seeds 1–5 | 0.0101 to 0.0111 | 0.0016 to 0.0022 |
| resamples with loss ≤ 0 (10,000 × 5) | 0.08 % to 0.26 % | 0.66 % to 0.89 % |
| lower bound > 0, 2,000 resamples × 200 seeds | 200 / 200 | 194 / 200 |

**The question asked:** with 10,000 resamples the CNN's 97.5 % lower bound stays above 0 for all 5 seeds. Each CNN seed alone
gives a loss of 0.023 to 0.028.

## 2. CinC-seg used no CirCor data; paired arms differ only in labels

**Data.**
- All 3,946 files in `seg_files_read.csv` lie under `data/external/cinc2016/extracted` (3,153 annotation files and 787 WAV
  files), none is a class-label file, and all hashes are unchanged.
- The 787 recordings of the training list carry CinC names and hashes equal to the read list, and the list hash equals the
  one in the model.
- The training script imports no CirCor reader and references no CirCor path; "CirCor" appears only in its docstring.
- **Refit.** CinC-seg was refitted from these files with the registered seed. Coefficients, intercepts, mean, covariance and
  all duration parameters equal the committed model exactly [summary.json: cincseg_refit_vs_committed_max_abs_diff].
- **Order.** The model was committed (`d5ecb8f`) before the first CirCor decoding script (`6159281`) and is unchanged since.
- **Why the refit matters.** The script's audit hook sees only files opened by Python (`soundfile` opens WAVs in C). The
  exact refit shows that nothing else entered the fit.

**Pairing.**
- **RF.**
  - Thresholds and folds are identical in REF-cs, DEP-cs, REF-es, DEP-es and DEP-all for all 4,370 patient-repeats.
  - REF-cs and DEP-cs feature files have the same rows and columns, and the same recordings are eligible in all 25 folds.
  - Every outer-test recording has at least one column on which the segmenters disagree (no row has zero disagreement). The
    features of all 14,698 eligible rows differ; the 337 ineligible rows are empty in both.
  - Phase-free feature files on cs are byte-identical from either label set (25/25), and the rebuilt full-support files equal
    the frozen P6A files (25/25).
- **CNN.** Encoder inputs (`frames_sha256`), imputation flags and thresholds are identical between REF-cs and DEP-cs in all
  21,850 rows. RET-cs and PF-cs share the same encoder inputs. RET-cs has its own thresholds because it is refitted.
- **Supports.** cs, es and the coverage rule were rebuilt from the saved label arrays. Every count in `agreement_rows.csv.gz`
  matches: columns, disagreements, swaps and all eligibility flags, 0 differences in 15,035 rows.

## 3. Heart rate

**The split** [labels_hr_groups].
- **Counts.** ≤ 125 bpm: 736 patients (155 Present, 581 Absent). > 125 bpm: 138 (24, 114).
- **Disagreement.** Row means 0.180 and 0.492; medians 0.045 and 0.608; patient means 0.190 and 0.512.
- **The A1 correction.** The original cut of 60 / 0.4800000000000004 = 124.99999999999989 bpm puts the 19 patients at exactly
  125 bpm above, which gives 157 / 717.

**Post-hoc group difference.** See M2.

**Composition of the groups** [hr_composition, hr_site_share].
- **Age.** Patients above 125 bpm are younger: infants 34 of 138 (25 %) vs 67 of 736 (9 %).
- **Recordings.** They have fewer: 2.9 vs 3.5 per patient; four recordings in 41 % vs 70 %.
- **Unchanged.** Campaign mix (CC2015 57 % vs 58 %) and auscultation sites (each within 3 points) are similar. The Present
  share is 17 % vs 21 %.

**Losses within strata** [hr_strata]. Above vs within, 95 % CI; only strata with at least 10 patients of each class.

| stratum | RF above | RF within | CNN above | CNN within |
|---|---|---|---|---|
| Child (16 / 116 Present) | 0.178 [−0.026, 0.382] | 0.016 [−0.010, 0.044] | 0.152 [−0.015, 0.297] | 0.006 [−0.008, 0.022] |
| CC2015 (19 / 97) | 0.192 [0.023, 0.360] | 0.007 [−0.023, 0.038] | 0.166 [0.056, 0.289] | 0.020 [−0.006, 0.049] |
| four recordings (10 / 106) | 0.196 [−0.003, 0.380] | 0.021 [−0.011, 0.050] | 0.169 [0.037, 0.328] | 0.015 [−0.003, 0.037] |
| other recording counts (14 / 49) | 0.158 [−0.109, 0.432] | 0.037 [−0.025, 0.101] | 0.135 [−0.069, 0.333] | 0.005 [−0.035, 0.047] |
| highest disagreement tertile (21 / 29) | 0.177 [−0.014, 0.377] | 0.105 [−0.008, 0.214] | 0.179 [0.033, 0.317] | 0.033 [−0.039, 0.100] |

- **Age, campaign and recording count.** In every stratum the loss above 125 bpm is far larger than within, with similar point
  estimates, so these variables do not explain the difference. The strata are small and their intervals wide.
- **Disagreement.** Within the highest-disagreement tertile, the CNN still loses more above 125 bpm.
- **Infants above 125 bpm** (6 Present) are too few to estimate.

**Influence.** See M2: the top three Present patients carry about half of the loss above 125 bpm. Still, 17 (RF) and 21 (CNN)
of the 24 Present patients rank lower among the Absent after the change, so the loss is not carried by a single patient.

## 4. The 125 bpm limit

**Where it comes from in the code.**
- `src/ec418/segmentation/lr_hsmm.py`, `learn_duration_params`, sets `period_range` to the 1st and 99th percentiles of the
  training recordings' median S1-onset-to-S1-onset interval. `heart_rate()` searches the envelope autocorrelation only inside
  that range.
- This is the project's pre-registered deviation from the reference (`docs/PROTOCOL_V2_LOCKED.md`, "heart-period search range
  … replaces 0.5–2 s"). The reference's fixed range would itself stop at 120 bpm.

**The training data** [provenance_training_hr_by_source].
- The 787 CinC training recordings have a median heart rate of 70 bpm.
- Five are above 125 bpm and the fastest is 153 bpm. The 1st percentile of their periods is exactly 0.480 s, equal to the
  committed range.

**So the limit is both.** The value comes from the training data (mostly adults). The implementation choice to trim at the 1st
percentile turns it into a hard bound. Using the minimum instead would have given 153 bpm.

**The CirCor segmenter has the same kind of limit.** It is built by the same rule from CirCor annotations, per fold. Its search
range is 0.380–0.387 s to 0.91–0.96 s, i.e. an upper limit of 155–158 bpm and a lower limit of 62.5–66 bpm.
- 5 patients have a measured heart rate above 154.9 bpm.
- 12 are below 65.9 bpm, the highest lower limit; none is below CinC-seg's lower limit of 43.5 bpm.
- Because the heart-rate measure comes from this segmenter, rates beyond its range cannot be measured reliably (m3).

## 5. Expert-label arm

Recomputed exactly (838 patients, 171 Present, 667 Absent). Loss REF-es − DEP-es [stats_contrasts]:

| model | loss | 95 % CI | width | 90 % CI | 95 % CI inside ±0.03 |
|---|---|---|---|---|---|
| RF | −0.008 | [−0.035, 0.017] | 0.052 | [−0.031, 0.014] | no |
| CNN | −0.018 | [−0.049, 0.012] | 0.061 | [−0.044, 0.007] | no |
| linear | −0.001 | [−0.026, 0.024] | 0.051 | [−0.021, 0.020] | yes |
| contrast | 0.002 | [−0.032, 0.037] | 0.068 | [−0.026, 0.031] | no |

- **What the arm shows:** no evidence of a loss. It does not show equivalence: no equivalence rule was registered for this
  arm, and for the RF, CNN and contrast even the 90 % interval leaves ±0.03.
- **The loss side.** The 95 % upper bounds of the RF (0.017), CNN (0.012) and linear model (0.024) are below 0.03, so a loss as
  large as the margin is not supported. The intervals extend beyond −0.03 on the side of a gain.
- **Precision.** These intervals are about as wide as the co-primary ones (95 % widths 0.061 RF, 0.044 CNN), but on another
  support.
- **The results doc's wording is correct** ("Null result … not claims of equivalence").

## 6. Amendment A1, counts, commit order and the results document

**Locks.**
- All entries of the 7D-1 lock (5), the A1 lock (13), the 7D-1 input manifest (858), both 7E locks (5 + 9) and both 7E input
  manifests (823 + 150) hold. That makes 1,831 frozen files, as reported [repo_locks].
- No locked file changed between the tags, `p7d_analyze.py` is unchanged after `8b845e6`, and the run code after `0c74aaf`.

**A1.**
- **CNN AUROC method.** The primary uses the seed-mean AUROC and the seed-averaged version is reported without a label, as
  amended.
- **Heart-rate table.** Reproduced exactly (section 3), including the 19 patients at 125 bpm and the 157 / 717 of the original.
- **DEP-all.** Per repeat: 584.8 Present and 2,366.6 Absent recordings; Arm A 611.2 / 2,376.4; common support 581.8 / 2,357.8
  (−4.8 % and −0.8 %) [labels_eligibility].
- **Supports.** 453 of 23,093,703 columns are lost to the common support, and the expert labels cover 64.3 % of the columns.

**Commit order** [repo_commits, repo_file_times]. File times come from this computer's file system: they support the timeline
but are not proof.
- `bb92b25` changed only the agreement script, and `6d987af` only its log. No output locked at `protocol-phase7d1-prereg`
  changed.
- The agreement script was modified at 02:43:21, after its commit at 02:42:07, and its outputs were created at 02:43:30. This
  matches the A1 disclosure; see m4 for what it leaves out.
- A1 (02:53:26) precedes the run: the RF log was created at 02:55:14, the second of the run-code commit.
- The section 7 timing statement is inaccurate (M3).

**Numbers in `docs/P7D1_RESULTS.md`.**
- 255 numbers were checked against the recomputation, all found in the text [doc_checks]. 246 match; the 9 others are m1.
- Counts, gate details (754 CNN tasks, all exit codes 0, highest footprint 4.5 GB, no swap; 375 checkpoints; 3,946 files)
  and the 67 score blocks match.

**Overclaims.**
- **The registered meaning (M2).** Correctly applied, but it needs the heart-rate qualifier wherever it is quoted.
- **Section 2, "The CNN lower bound is close to 0 …".** Accurate; see M1.
- **4.2 (m5).** "Recovers" says a little more than was tested.
- **Checked and fair as descriptive reading aids:**
  - 4.9, "The exclusions do not explain the loss". The DEP-all losses are 0.045 and 0.027.
  - 4.3, "The contrast … interval excludes the forecast".
  - 4.4. Every deployed max-AUROC lower bound is above 0.5.
  - 4.5, "7 to 10 more Present patients per 100".
  - Section 5's null result.

## Limits of this audit

- It uses the same saved scores, label arrays, feature files and segmenter code. The RF, linear and CNN models were not refitted.
- Dataset-level overlap between CinC 2016 and CirCor recordings was not tested. They are separate collections, and their
  sampling rates differ, so file hashes cannot show it.
- File creation times are local evidence only.
- All heart-rate, stratum and influence analyses are post hoc and were not registered. Strata with few Present patients are
  imprecise.

## Reproduce

```
.venv/bin/python scripts/audit_p7d1.py --out /some/dir/outside/the/repo
```

The run takes about 1 minute and needs the caches in `data/interim` and the CinC 2016 files in `data/external`, which are not in
the repository. The outputs cited here were written to a folder outside the repository.
