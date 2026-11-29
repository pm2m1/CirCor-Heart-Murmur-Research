# P5_POSTHOC — post-hoc analysis of Phase 5 (NOT pre-registered)

> **Status: post-hoc, not pre-registered.** Specified on 2026-11-29, after the Phase-5 results (tag `phase5-results`)
> and the audit (`docs/P5_AUDIT.md`) were known. Nothing here is a confirmatory test, nothing changes a tagged result or
> a locked file, and the pre-registered Phase-5 conclusion (`docs/P5_RESULTS.md`) stands as written. Confidence
> intervals are not adjusted for the several comparisons below.

Script: `scripts/p5_posthoc.py` → `results/tables/p5_posthoc/{auroc,contrasts,univariate_features,univariate_groups}.csv`,
`results/logs/p5_posthoc.json`, `results/logs/p5_posthoc.log`, `results/figures/p5_posthoc_auroc.png`. Every table row
carries `status = post-hoc (not pre-registered)`. Two runs gave byte-identical outputs.

## 1. Arms against the whole-signal baseline (RF, stft)

Same 874 patients (816 subjects, 179 Present) in every set; patient scores averaged over the 5 repeats; one joint subject
bootstrap (2,000 resamples, seed 2) over all sets, so every contrast is paired. B̄ and S̄ are the means of the five
per-seed AUROCs (scores are never averaged across seeds). Sources: A, B_k, S_k, C from
`results/predictions/p5_predictions.csv`; W_stft from `results/predictions/e1_predictions.csv` (rerun in tag `e1`, same
folds and WEKA RF settings); W_stft + SC_q = `G2_Wstft_SCq` from `results/predictions/p3_g2_predictions.csv` (Phase-3 G2: W_stft plus the three
selection-shortcut variables `sc_pred_frac`, the share of a recording's windows selected by E4q, and `sc_n_nofeat`,
`sc_frac_nofeat`, the number and share of the patient's recordings without E4q features). Both
baselines cover exactly the same 874 patients, with the same subject, label and outer fold in every repeat.

**Consistency check (passed):** the rows and resamples are those of `scripts/p5_analyze.py`, so A, every B_k, every S_k
and C reproduce the AUROCs and 95 % CIs of `results/tables/p5/auroc.csv` exactly (the script fails otherwise).
W_stft's point estimate equals `docs/E1_RESULTS.md` (0.751); its CI differs slightly because E1 used bootstrap seed 1.

| set | features / recording | AUROC | 95 % CI |
|---|---|---|---|
| W_stft (whole signal) | 34 | 0.7508 | [0.7030, 0.7954] |
| W_stft + SC_q | 37 | 0.7540 | [0.7074, 0.7983] |
| C (pooled selected audio, no phase identities) | 17 | 0.6491 | [0.6051, 0.6923] |
| B̄ (shifted phases, mean of 5 seeds) | 34 | 0.6417 | [0.6060, 0.6749] |
| S̄ (support-preserving regrouping, mean of 5 seeds) | 34 | 0.6471 | [0.6109, 0.6845] |
| A (correct phases) | 34 | 0.7995 | [0.7567, 0.8413] |

| paired contrast | Δ AUROC | 95 % CI | share of resamples > 0 |
|---|---|---|---|
| **A − W_stft** | **+0.0487** | **[+0.0005, +0.0976]** | 0.978 |
| **C − W_stft** | **−0.1017** | **[−0.1567, −0.0433]** | 0.001 |
| A − (W_stft + SC_q) | +0.0455 | [−0.0010, +0.0929] | 0.969 |
| C − (W_stft + SC_q) | −0.1049 | [−0.1582, −0.0479] | 0.001 |
| B̄ − W_stft | −0.1090 | [−0.1529, −0.0619] | 0.000 |
| S̄ − W_stft | −0.1037 | [−0.1491, −0.0520] | 0.000 |
| W_stft + SC_q − W_stft | +0.0032 | [−0.0019, +0.0080] | 0.888 |

Per-seed B_k and S_k values are in `auroc.csv`. Reading: with correct phases the aligned features score above the
whole-signal baseline, but the lower bound is at zero (+0.0005), and against W_stft + SC_q the interval includes zero, so
this post-hoc advantage is fragile. C, B̄ and S̄, which all use the same selected audio as A, score about 0.10 below
W_stft, and their intervals exclude zero. Adding the selection-shortcut variables SC_q to W_stft changes little (+0.003).

### Why C can score below a whole-signal model

The feature definitions (`src/ec418/features/extract.py:whole_features`, `src/ec418/features/phase_shift.py:pooled_features`;
stft maps with 16 nominal 62.5 Hz bands, columns of 16 samples at 2 kHz):

* **W_stft** (34 per recording), over **every valid column of the whole recording** (all heart sounds including S2, all
  intervals, unselected audio):
  * `rel_b = log(mean_t E_b / Σ_b mean_t E_b)`: band share of the time-averaged spectrum (16);
  * `burst_b = log(q90_t(E_b) / q50_t(E_b))`: within-band **temporal contrast**, the 90th over the 50th percentile of
    the band's energy across time (16);
  * spectral entropy of the mean spectrum, and the mean frame entropy over time (2).
* **C** (17 per recording), over **only the E4q-selected columns labelled S1, systole or diastole** (S2 excluded,
  P5-A1): `poolrel_b = log(e_b / Σ_b e_b)` with `e_b` the time-averaged band energy (16), and the spectral entropy of
  `e` (1).

So C is one time-averaged, total-normalised spectral shape. It has **no within-recording temporal statistic**: neither
W's burstiness nor A's phase contrasts. It also sees less audio than W (selected windows only, no S2), and it has
half as many features. A murmur adds energy between the heart sounds. This raises a band's median energy relative to
its 90th percentile, so `burst_b` falls, and a time average cannot express that contrast.

The univariate results below fit this explanation (descriptive, not a proof of mechanism):
* W_stft's strongest single features are all burstiness features in the low bands (`burst01`–`burst04`, oriented AUROC
  0.648–0.662, all lower in Present; 24 of 32 burst features are lower in Present).
* W's band shares are weak (best 0.592).
* C's band shares are individually at least as strong as W's (best `poolrel02__med` 0.646; median 0.564 vs 0.569).

So C's deficit lies in the information it lacks, not in a worse spectral shape. Correct phase labels give that
temporal information back as a systole-vs-diastole contrast (A), and wrong ones do not (B̄, S̄ ≈ C).

## 2. Which Arm-A features carry the signal, and what the shift does to them (stft)

Univariate patient-level AUROC (murmur Present vs Absent) of each of A's 68 patient features: 34 recording features ×
{median, max} over a patient's recordings. Features are fold-specific. In each repeat a patient's value comes from the
fold in which the patient is an outer-test patient, and it is averaged over the 5 repeats (as the scores are). All 874
patients have A features. AUROC is **oriented by A's direction** (A ≥ 0.5). B uses A's orientation, so B < 0.5 means the
association has **reversed**. Because a classifier can also use a reversed feature, B is also given **direction-free**,
max(AUROC, 1 − AUROC). These are in-sample descriptive statistics on correlated features, with no CIs.

A has no S1-only feature. Its 34 recording features are: `sysrel_b = log(systolic energy_b / total S1 energy)`
(systole vs S1), `sdratio_b = log(systolic energy_b / diastolic energy_b)` (systole vs diastole), and the systolic and
diastolic spectral entropies.

| A feature group (× med, max) | n | A median (max) | B_101 median (oriented) | B̄ median (oriented) | reversed under B_101 | B_101 median direction-free | loss, oriented (B_101) | loss, direction-free (B_101) |
|---|---|---|---|---|---|---|---|---|
| cross-phase: systole / diastole (`sdratio`) | 32 | **0.676** (0.785) | 0.450 | 0.441 | **30 / 32** | 0.555 | **0.231** | **0.108** |
| cross-phase: systole / S1 (`sysrel`) | 32 | 0.547 (0.718) | 0.518 | 0.505 | 11 / 32 | 0.525 | 0.050 | 0.017 |
| systole only (systolic entropy) | 2 | 0.616 (0.633) | 0.493 | 0.511 | 1 / 2 | 0.507 | 0.122 | 0.108 |
| diastole only (diastolic entropy) | 2 | 0.591 (0.605) | 0.486 | 0.488 | 2 / 2 | 0.514 | 0.105 | 0.077 |

(loss = median over the group's features of A − B_101; per-feature values for all five seeds are in
`univariate_features.csv`.)

* **The systole/diastole ratios carry most of A's signal and lose the most.** All 32 are higher in Present. Of A's 12
  strongest single features, 11 are `sdratio` features (the other is `sysrel02__med`), led by the low bands 62.5–375 Hz
  (`sdratio01`–`sdratio05`, median aggregation, 0.723–0.785). Under B_101 their median falls from 0.676 to 0.450, and
  30 of 32 reverse direction (B̄ 31 of 32). The shift puts "systole" labels largely on diastolic audio and vice versa
  (residual agreement below chance, `docs/P5_RESULTS.md`), so the ratio flips sign. Even ignoring direction, they keep
  little (median 0.555).
* **The systole/S1 ratios lose little,** because they carry little to begin with (median 0.547; direction-free loss
  0.017). The best of them, `sysrel02__med` (0.718), does lose (0.485 under B_101).
* **The single-phase entropies** lose about 0.1 and end near 0.5 under the shift.
* B_101 is the seed with the smallest primary loss (Δ = +0.122); the group pattern is the same for B̄.

## 3. Figure

![Post-hoc AUROC comparison](../results/figures/p5_posthoc_auroc.png)

`results/figures/p5_posthoc_auroc.png`: AUROC with 95 % CI (joint subject bootstrap) of W_stft, C, B̄, S̄ and A; RF, stft,
874 patients. Labelled post-hoc in the figure title.

## Limits

* Post-hoc and specified after the results were seen; the comparisons with W_stft were not among the pre-registered
  Phase-5 contrasts, and the CIs are not adjusted for multiplicity.
* W_stft and W_stft + SC_q predictions come from earlier WEKA runs (tag `e1`; Phase-3 G2) with the same folds and classifier
  settings. The contrasts are paired by patient, but A − W_stft also differs in audio (selected vs whole), labels and
  feature definitions, so it is not a timing contrast. The pre-registered timing contrast is Δ̄ (A − B_k).
* The C-vs-W explanation is supported by the feature definitions and by univariate statistics. It was not tested by an
  ablation, for example W_stft without its burst features, or C with burstiness added.
* The univariate AUROCs are in-sample, on correlated features, without CIs. They describe where the signal sits, not
  model performance.
