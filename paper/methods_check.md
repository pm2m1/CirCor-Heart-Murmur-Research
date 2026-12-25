# Check of paper_methods_draft.tex against the repository

Draft line = line in the original draft. Verdict on the draft's text; corrections are in `paper/methods.tex`.
"7C" = `docs/PROTOCOL_PHASE7C.md`, "7E" = `docs/PROTOCOL_PHASE7E.md`, "7D1" = `docs/PROTOCOL_PHASE7D1.md`, "A1" = `docs/PROTOCOL_PHASE7D1_A1.md`.

| draft line | statement | verdict | source |
|---|---|---|---|
| 7 | 942 patients; 68 unknown excluded; 874 (179 / 695); 3,007 recordings; 816 subjects | correct | `results/tables/p7/flow.csv:2-13` |
| 7 | mostly paediatric | correct (868 have a paediatric age group, 74 have no age) | `src/ec418/data/circor.py:89`, data headers |
| 7 | up to four chest positions | **wrong** in detail: 4 recordings are from another position (Phc), and one patient has five positions | `circor.py:24`, `docs/DATASET_AUDIT.md:44` |
| 7 | children in two campaigns under different identifiers, linked | correct (58 pairs) | `circor.py:10-12, 128-138` |
| 7 | all data of a subject in one fold | correct | `src/ec418/evaluation/splits.py:25-27` |
| 10 | 2 kHz, 25-900 Hz band-pass, normalised | correct for the classifiers, **not** for the segmenter | `src/ec418/preprocessing/signal.py:57-59` |
| 10 | LR-HSMM (Springer) | correct | `src/ec418/segmentation/lr_hsmm.py:3-12` |
| 10 | it labelled each 8 ms frame | **wrong**: it decodes at 50 Hz (20 ms); 8 ms frames take the label at their centre | `lr_hsmm.py:25, 295-318`, `src/ec418/wavelets/bands.py:79-88` |
| 10 | trained on expert annotations of the training folds only | correct; training patients are labelled by models from the other inner folds | `scripts/21_e1b_run.py:66-69, 95-101` |
| 10 CHECK | segmenter input rate | **4 kHz recording, resampled to 1 kHz**, filtered 25-400 Hz; features at 50 Hz | `lr_hsmm.py:24-25, 60-67`, `21_e1b_run.py:56` |
| 10 | detector trained only within the training folds | correct | `scripts/p6_run.py:159-164` |
| 10 CHECK | window detector | **logistic regression on 6 features per 1 s window** (two band-power ratios, envelope periodicity, kurtosis, clipping, segmenter confidence); target: expert annotated at least half of the window; per recording the top windows are kept, share = annotated share in training (0.54-0.56) | `src/ec418/segmentation/spans.py:3-11, 78-79, 106-113`, `p6_run.py:115-122, 181` |
| 12 | RF: WEKA, 300 trees | correct | `src/ec418/weka/arff.py:86` |
| 12 | 34 statistics of short-time Fourier energy in S1, systole, diastole | correct (16 + 16 + 2), per recording | `src/ec418/features/extract.py:48-67` |
| 12 | median and maximum over recordings | correct | `extract.py:107-116` |
| 12 | CNN: 55,585 parameters, four 1-D convolutions, 32 log-mel bands | correct | 7C:106-123, `src/ec418/deep/model.py:39-40` |
| 12 | separate averages in S1, systole, diastole; mean and maximum over recordings | correct | `model.py:110-116`, `src/ec418/deep/frames.py:80-83` |
| 12 | S2 frames were not used by either model | **wrong for the CNN**: S2 is not pooled by the RF, CNN or linear model, but S2 audio is CNN input (128 ms receptive field) | `extract.py:51-53`, `frames.py:35, 80-83`, 7C:94-96, 110 |
| 12 | phase-free models use the same audio, including S2 | unclear: same windows; S2 frames are added to the pool | `src/ec418/features/convention_mix_p7.py:62-73`, 7C:135-143 |
| 12 | 34 phase-free RF features; phase-free CNN of matched size | correct (55,581 parameters) | `convention_mix_p7.py:67-73`, 7C:143 |
| 12 | regularised logistic regression on the mean log-mel spectrum of each phase; exploratory | correct; phases S1, systole, diastole, **not S2** | `scripts/p7e_e6.py:50-56, 77-82`, 7E:268-283 |
| 15 | same audio, same analysed frames | **wrong**: the windows are the same, the pooled frames change (true S2 enters the "S1" pool when all phases are exchanged) | 7C:94-96, `src/ec418/features/convention_mix_p7.py:11-13` |
| 17 | circular shift by f of the median cycle, 0.02 to 0.5, random direction, five seeds | correct (rounded to 8 ms frames, at least one frame) | `src/ec418/features/phase_shift_p6.py:30-43`, `phase_shift.py:103-109`, `configs/protocol_v5.json:51-66`, `configs/protocol_phase7e.json:103` |
| 19 | S1 with S2 and systole with diastole; mixed version p = 0.5 | correct, but **incomplete**: the systole/diastole-only exchange of `table_swaps.tex` is not described | `phase_shift_p6.py:24-25, 61-69` |
| 21 | 787 recordings, hand-corrected, at most 200 per source | correct | `scripts/p7d_00_seg_train.py:8-12, 47`, `results/tables/p7d/cincseg_model.json:82` |
| 21 | same design; no CirCor data; not adjusted | correct | 7D1:15-43 |
| 21 | range set from training data, ends at 125 bpm | correct (0.48 s) | `lr_hsmm.py:153, 158-166`, `cincseg_model.json:75` |
| 21 | planned estimates above and below the limit | unclear: 19 patients at exactly 125 bpm are in the lower group; planned in amendment A1, before any outcome | A1:16-31 |
| 21 | expert labels where both were available | correct; only 838 patients | 7D1:107, 114-117 |
| 23 | each change applied in one of two ways | unclear: most changes were applied in both ways | `docs/PROTOCOL_V5_PREREG.md:100-113` |
| 23 | not retrained: threshold fixed | correct for the RF and CNN; the linear model has no threshold | `PROTOCOL_V5_PREREG.md:105-110`, 7C:166-167 |
| 23 | expert labels only without retraining | correct for this comparison (Phase 2 also trained on them) | 7D1:114-117 |
| 26 | five repeats of five folds | correct | `configs/protocol.json:6-7` |
| 26 CHECK | stratification | **yes, by murmur status, grouped by subject** (outer and inner folds) | `splits.py:25-26, 39`, `scripts/04_make_folds.py:12-16` |
| 26 | thresholds and early stopping from inner folds only | correct | 7C:161-167, `scripts/06_run_patient_level_weka.py:182-186` |
| 26 | five CNN training seeds | correct | 7C:148 |
| 26 | patient-level AUROC; loss = original minus changed | correct | 7C:198-202 |
| 26 CHECK | averaging, RF | **scores over 5 repeats, then one AUROC** (random label changes: one AUROC per seed, then the mean) | `scripts/p6_analyze.py:119, 130-143` |
| 26 CHECK | averaging, CNN | **score = mean of 3 inner-fold networks; then over 5 repeats; one AUROC per training seed; mean of 5 AUROCs**. Training seed j is paired with label seed j | 7C:154, 162, 199-201, `scripts/p7c_analyze.py:91, 114-125`; 7D-1: A1 section 1 |
| 28 | 2,000 subject resamples, shared | correct (seed 2 in every analysis) | `src/ec418/evaluation/metrics.py:117-126`, 7C:204-209 |
| 28 | 97.5 % CIs for the two primary comparisons | correct; the two "below phase-free" tests also use 97.5 % | 7D1:127-131 |
| 28 | losses within ±0.03 treated as equivalent | **wrong**: the whole CI must lie inside (90 % CI; 95 % CI in Phase 7D-1) | 7C:239, 7D1:128 |
| 28 | methodological, not clinical margin | correct | `docs/PROTOCOL_PHASE7A.md:138` |
| 30 | every experiment fixed before its results | **wrong for the linear model**: its approximate AUROC was known before registration | 7E:270-272 |
| 30 CHECK | repository | **public**: https://github.com/pm2m1/CirCor-Heart-Murmur-Research (opened without login, 2026-12-25) | GitHub |
| 30 | later experiments planned after earlier results | correct | 7E:21-24 |
| 30 | added analyses are labelled | correct in `paper_numbers.csv` (status column) | `scripts/paper_numbers.py:12-13` |

## References

| key | Crossref record of the DOI | second source | result |
|---|---|---|---|
| circor | title, authors, 26(6):2524-2535, 2022 | PubMed 34932490 | verified |
| springer | title, authors; no volume or pages | PubMed 26340769: 63(4):822-832, 2016 | verified |
| weka | title without subtitle, authors, 11(1):10-18, 2009 | none (ACM page blocks automated reading) | subtitle "An Update" kept by the author's decision (2026-12-25); not verified here |
| cinc2016 | title, authors, 37(12):2181-2213, 2016 | PubMed 27869105, IOP page | verified; names kept as in the DOI record (Crossref, all 24 compared on 2026-12-25), by the author's decision |

The IEEE and ACM DOI pages could not be read automatically, so circor, springer and weka were checked against records, not the pages.

## Sentences added on 2026-12-25

| statement | source |
|---|---|
| systole/diastole-only exchange | `src/ec418/features/phase_shift_p6.py:24-25, 61-69` |
| the mixed version exchanges all phases, p = 0.5 | `src/ec418/features/convention_mix_p7.py:36-38`, 7C:179 |
| expert-label test: 838 patients with an eligible recording in every repeat | 7D1:114-117 |
| 97.5 % CIs for the phase-free comparisons in the replacement-segmenter experiment | 7D1:131 |
| fixed threshold for the RF and CNN only | `docs/PROTOCOL_V5_PREREG.md:105-110`, 7C:166-167 |

`methods.tex` was shortened on 2026-12-25; the removed details are in `paper/methods_details.md`. The facts and sources above still apply.

Statements added on 2026-12-25:

| statement | source |
|---|---|
| Patient heart rate from the median cycle length in the original segmenter's labels | `docs/PROTOCOL_PHASE7E.md:141` (60 / median over the patient's test rows of the median complete-cycle length), `scripts/p7e_00_design.py:181`; used by `scripts/p7d_analyze.py:73-74` |
| Exchanging only systole and diastole reorders the inputs of the CNN and the logistic regression | CNN: `docs/PROTOCOL_PHASE7C.md:178, 269`, `src/ec418/deep/model.py` (one pooled block per phase). Logistic regression: 32 band means per phase, L2 penalty (`scripts/p7e_e6.py`). Not true of the RF, whose features treat the two phases differently (`src/ec418/features/extract.py:59-64`) |
| Dated amendments are recorded with the protocols | "Amendments" sections of `docs/PROTOCOL_*.md`; `docs/PROTOCOL_PHASE7E_A1.md`, `docs/PROTOCOL_PHASE7D1_A1.md` |
