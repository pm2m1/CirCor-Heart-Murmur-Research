# PROTOCOL_PHASE7D1: a real segmenter change on CirCor (Part 1: pre-registration)

Pre-registered 2026-12-25. Branch `phase7d-segmenter`, created from tag `phase7e-closed` (`d8edfb0`). No model has been
scored or retrained with the new segmenter's labels, or on the common support.

- Machine-readable copy: `configs/protocol_phase7d1.json`. Decision rules as code: `src/ec418/evaluation/p7d_estimands.py`.
- Lock: `configs/protocol_phase7d1_lock.sha256`, tag `protocol-phase7d1-prereg`. Frozen inputs:
  `configs/protocol_phase7d1_inputs.sha256`, which also pins the two Phase-7E manifests.
- Real-data scoring and retraining need the reply `APPROVE PHASE 7D-1 RUN`. Later changes are amendments with a new lock
  and a new tag, committed before the affected run.

## 1. Question

All deployed losses so far come from simulated label changes. Does a real change of segmenter, trained independently on
other data, also harm models trained with the original segmenter's labels? This is still CirCor data: it tests a real
change of labelling procedure, not external validity.

## 2. The second segmenter (CinC-seg)

One LR-HSMM trained by the unchanged project code (`ec418.segmentation.lr_hsmm`) on the CinC 2016 hand-corrected
annotations. `scripts/p7d_00_seg_train.py`; list `results/tables/p7d/seg_training_list.csv` (SHA-256 `7312d3d0…008c`), model
`cincseg_model.json` (`feae9770…b576`). All 3,946 files read lie in the CinC 2016 folder (`seg_files_read.csv`). No CirCor file
and no class-label file was read.

| source | recordings | annotated | usable (a labelled state outside noise) | used |
|---|---|---|---|---|
| a | 409 | 409 | 392 | 200 |
| b | 490 | 490 | 368 | 200 |
| c | 31 | 31 | 27 | 27 |
| d | 55 | 55 | 52 | 52 |
| e | 2,141 | 2,054 | 1,926 | 200 |
| f | 114 | 114 | 108 | 108 |

Sampling: the 200 smallest draws of `default_rng(crc32("p7d:seg:{rec_id}"))` per source. The class-balanced subsampling inside
training needs one more seed, which the prompt did not give: `crc32("p7d:seg:train")`.

**Differences from the CirCor LR-HSMM.** Front end, state model, heart-rate estimation and decoding code are identical.
1. CinC audio is stored at 2 kHz, CirCor audio at 4 kHz; each is resampled to the same 1 kHz input (1:2 instead of 1:4).
2. CinC states come from `StateAns` files. Noisy spans are unlabelled, and a state cut by one is shortened.
3. One model decodes every CirCor recording. The CirCor segmenter is refitted per fold and cross-fitted for training patients.
4. The duration and heart-period parameters are learned from the training annotations, so they differ. CinC-seg searches
   heart periods of 0.48–1.38 s (43–125 bpm); the CirCor models search about 0.38–0.92 s. CinC-seg therefore cannot
   represent heart rates above 125 bpm. This is kept as it is: tuning on CirCor is not allowed.

**Sanity check** (2,086 usable recordings that were not sampled). The median absolute onset error is 9 ms in each of
training-a, -b and -e (90th percentile 29 ms), 1.7–2.6 % of onsets are unmatched within 150 ms, and mean column
disagreement is 0.070–0.085. For training-b recordings of subjects outside the training list (31) the values are similar.
Sources c, d and f were used completely and cannot be checked. The stop rule (> 60 ms in every checkable source) did not apply.

## 3. Outcome-blind agreement on CirCor

`scripts/p7d_00_agreement.py`; outer-test rows (3,007 recordings × 5 repeats), Arm-A windows; not split by murmur status.
Tables: `agreement.csv` (site, campaign, age group, heart-rate tertile), `agreement_onsets.csv`, `heart_rate_limit.csv`,
`disagreement_bands.csv`.

- Decode failures: 0.
- Column disagreement: mean 0.222, median 0.057, 90th percentile 0.634. The distribution has two groups: 56 % of rows
  are below 0.10 and 23 % are above 0.50.
- S1/S2 swaps 3.0 % and systole/diastole swaps 4.5 % of columns. More than half of the systole/diastole columns are
  swapped in 1.9 % of rows.
- Onsets: 20.0 % unmatched within 150 ms. Matched onsets: median difference 0 ms, 90th percentile 60 ms; 65 % equal, 21 %
  earlier, 14 % later. S2 tends to be earlier (mean −9 ms), S1 slightly later (+3 ms). There is no consistent overall offset.
- Heart rate: mean disagreement is 0.453 in the 157 patients above 125 bpm and 0.180 in the other 717. By tertile: low 0.173, mid
  0.183, high 0.321. Infants 0.445, neonates 0.417, children 0.210, adolescents 0.148.

So this change is mostly a loss of cycle tracking in some recordings, not a small shift and not a clean swap.

**Common support and eligibility.** Both segmenters label nearly every column (453 of 23.1 million are lost).

| per repeat (mean) | Arm A | common support, eligible under both |
|---|---|---|
| recordings | 2,987.6 | 2,939.6 |
| Present recordings | 611.2 | 581.8 |
| Absent recordings | 2,376.4 | 2,357.8 |
| patients (Present / Absent) | 179 / 694.2 | 179 / 694.2 |

The coverage rule removes 4.8 % of Present and 0.8 % of Absent recordings. REF-cs has the same removal, so the primary
contrast is paired; the frozen full-support values are reported beside it.

**Predicted loss, written before any outcome** (`scripts/p7d_00_forecast.py`; curves in `forecast_curves.csv`). This is a rough
forecast, not a test.

| model | (i) shift-like, at disagreement 0.222 | (ii) swap-like, at swapped share 0.019 | registered range |
|---|---|---|---|
| RF | 0.088 | 0.004 | 0.004 to 0.088 |
| CNN | 0.015 | 0.014 | 0.014 to 0.015 |
| linear | 0.015 | 0.012 | 0.012 to 0.015 |
| contrast | 0.013 | 0.014 | 0.013 to 0.014 |

Known weakness: both values use averages, but disagreement is concentrated in a minority of recordings and the CNN, linear
and contrast curves are convex, so the forecast may be too low for them. The narrow ranges are not a sign of precision.

## 4. Models and arms

Models: RF/stft (frozen Arm A) and the phase-pooled CNN (frozen 7C REF checkpoints), both co-primary; the 7E linear model
and the 7E contrast, both secondary because their correct-phase performance was already known.

| arm | model | test labels | support |
|---|---|---|---|
| REF-cs | frozen | original | cs |
| DEP-cs | frozen, frozen thresholds | CinC-seg | cs |
| RET-cs | retrained on CinC-seg labels on cs; same folds, seeds, settings | CinC-seg | cs |
| PF-cs | frozen phase-free RF and CNN | none (any label of the support) | cs |
| REF-full, PF-full | committed scores | original | full |
| REF-es, DEP-es | frozen, inference only | original / expert `.tsv` | es |

- cs = columns in the Arm-A window that both segmenters label; es = the same with the expert labels. A recording is used if
  the coverage rule (≥ 10 S1, ≥ 40 systole, ≥ 40 diastole valid columns) holds under both label sets. That one decision
  is shared by every paired arm, for training and test rows.
- The CNN encoder sees the same audio in every arm; only its pooling masks change.
- The contrast is not fitted, so its RET-cs equals its DEP-cs.
- cs arms use all 874 patients. A patient without an eligible recording in a repeat gets the model's frozen treatment,
  the same in every paired arm.
- **Expert labels.** No earlier phase deployed Arm-A models on the expert `.tsv` labels: E1, E1b, E2 and E4 compare separately
  trained models, and D1 only restricts automatic labels to expert spans. The arm is therefore registered. The expert labels
  cover 64 % of the labelled window columns, so it is evaluated on the 838 patients (171 Present, 667 Absent) with an eligible
  recording in every repeat.

## 5. Endpoints and rules

AUROC: patient scores averaged over the 5 repeats and, for the CNN, the 5 training seeds, then one AUROC. Phases 7C and 7E instead
averaged seed-level AUROCs; that version is reported as a sensitivity analysis and has no label. One joint linked-subject
bootstrap (2,000 resamples, seed 2) is shared across all arms.

- **Floor.** REF-cs AUROC 95 % lower bound ≥ 0.65; otherwise the model is descriptive only.
- **Co-primary.** AUROC(REF-cs) − AUROC(DEP-cs), for the RF and for the CNN.
  - "Loss shown": 97.5 % CI lower bound > 0. "Loss larger than the margin": that bound > 0.03.
  - "Practically equivalent": 95 % CI inside ±0.03. Otherwise "inconclusive".
  - The 97.5 % CI is two-sided (percentiles 1.25 and 98.75). Both choices are Bonferroni adjustments for two endpoints.
  - A small, precise loss can satisfy "loss shown" and "practically equivalent" at once. Both are then reported.
- **"Below phase-free"**: only if PF-cs − DEP-cs has a 97.5 % CI lower bound > 0 (RF and CNN).
- **Secondary, 95 % CI, no confirmatory label:** RET-cs loss; deployed minus retrained loss; the linear model and contrast;
  max(AUROC, 1 − AUROC) of every deployed arm; change in sensitivity and specificity at both frozen thresholds (`thr_spec80`,
  `thr_wacc`); the expert-label loss REF-es − DEP-es; the loss in patient tertiles of disagreement (mean over the
  patient's recordings and repeats; descriptive); agreement by murmur status, computed after the primary (descriptive).

**Meaning, registered now.**
- Loss shown in both: a real segmenter change harms both models. The deployment warning does not rest on simulation alone.
- Loss shown in the RF only: harm depends on the features, in line with the 7E timing result.
- Practically equivalent in both: a real change between two similar segmenters is within tolerance on CirCor. The large
  simulated losses then describe convention changes that this pair of segmenters does not produce, and the papers must say so
  prominently.
- Inconclusive: reported as inconclusive. Any other pattern: each endpoint is reported by itself, without a joint meaning.

No outcome counts as a failed experiment. No further segmenter is added after seeing the result.

## 6. Gates (any failure stops the run)

| gate | check |
|---|---|
| G-LOCK, G-FROZEN | tag `phase7e-closed` is an ancestor; both 7E locks, this lock and all manifests hold |
| G-CINC | `seg_files_read.csv`: every file under the CinC 2016 folder, hashes unchanged |
| G-ZERO | original labels on the full support reproduce the committed scores: RF Arm A and RF PF exactly, linear and contrast exactly, CNN REF and PF within 1e-6 with identical input SHA-256 |
| G-LABELS | between arms only the labels differ: audio hashes, windows, eligible recordings, folds and thresholds are identical |
| G-KEYS | recording and patient keys are identical across paired arms; scores are bound by ID and hash |
| G-PF | PF inputs and scores on cs are identical whether built from the original or the CinC-seg labels |
| G-REPRO | RET-cs repeat 0, fold 0 rerun in fresh processes is identical: RF, linear, CNN (seed 1, three fits). The contrast has no fit |

`results/tables/p7d/gate_entries.csv` lists the files and rows G-ZERO needs; all exist. A trial of the G-ZERO refit for the linear
model and contrast (original labels, fold 0/0) matched the committed scores exactly
(`scripts/p7d_00_gate_trial.py`, `gate_trial.csv`).

## 7. Compute

At the measured 7C-A3 rate: 378 CNN fits and 126 scoring tasks for RET-cs, about 66 min with 8 slots; 250 inference tasks, about 18 min;
WEKA under 1 min. Total about 1.4 h, plus feature building and analysis. Each CNN task runs in a fresh process
under the P7C-A3 memory guard (`results/tables/p7d/compute_estimate.csv`).

## 8. External cohorts

Access findings only: `docs/P7D_EXTERNAL_ACCESS.md`. No audio was downloaded and no analysis was done. Any external study is Phase 7D-2.

AI assistance (Claude) was used to write the code and this draft.
