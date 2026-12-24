# P7D1_RESULTS: a real segmenter change on CirCor

> **Read with [P7D1_ADDENDUM.md](P7D1_ADDENDUM.md)**, which corrects wording, two disclosures and nine rounded numbers of this
> document after the independent audit ([P7D1_AUDIT.md](P7D1_AUDIT.md)). "A real segmenter change harms both models" must
> always carry the heart-rate and few-patients qualifier given there. The text below is unchanged.

**Governing protocol:** `docs/PROTOCOL_PHASE7D1.md` with amendment P7D1-A1 (`docs/PROTOCOL_PHASE7D1_A1.md`), tag
`protocol-phase7d1-prereg-a1` (`89d3151`), lock `configs/protocol_phase7d1_lock_a1.sha256`. The original tag and lock are unchanged.
Run approved and completed on 2026-12-25.

**Scope.** The frozen CirCor models are tested with labels from CinC-seg, a segmenter trained only on CinC 2016. The patients
are the same 874 as in earlier phases. This tests a real change of labelling procedure, not external validity.

**Main result.** Both co-primary losses are shown: RF 0.045, CNN 0.027. Neither is larger than the 0.03 margin by the
registered rule, neither is practically equivalent, and neither model falls below its phase-free version. The intervals exclude 0
in patients above 125 bpm, which is outside CinC-seg's range, but not in patients within the range (section 4.8).

## 1. Gates

All gates passed.

| gate | result |
|---|---|
| G-LOCK, G-FROZEN | both 7D-1 locks and both 7E locks hold; 1,831 frozen files equal the manifests, before the run and again before the analysis; `phase7e-closed` is an ancestor |
| G-CINC | 3,946 segmenter-training files, all in the CinC 2016 folder, hashes unchanged |
| G-ZERO | RF Arm A and RF phase-free 4,370/4,370 scores exact; linear and contrast 4,370/4,370 exact; CNN REF and PF 21,850 scores each, max difference 0, identical input SHA-256 |
| G-LABELS | RF: 25/25 rebuilt Arm-A and 25/25 phase-free feature files byte-identical to the frozen ones; CNN: encoder-input hashes identical across the cs arms, across the es arms, and to the committed ones on the full support |
| G-KEYS | 67 model × arm × seed blocks, each 874 patients × 5 repeats equal to the folds file |
| G-PF | phase-free inputs on cs identical from either segmenter's labels (RF 25/25 folds; CNN inputs and scores) |
| G-REPRO | RET-cs repeat 0, fold 0 identical in fresh processes: RF, linear, CNN (seed 1, three fits) |
| G-BOOT | 2,000 joint linked-subject resamples, all finite |

CNN: 754 tasks, each in a fresh process under the P7C-A3 memory guard with 8 slots; every exit code 0, highest footprint 4.5 GB, no swap.

## 2. Co-primary: deployed loss, REF-cs − DEP-cs

| model | REF-cs [95 % CI] | DEP-cs | loss | 97.5 % CI | 95 % CI | label | predicted loss |
|---|---|---|---|---|---|---|---|
| RF | 0.799 [0.755, 0.840] | 0.754 | **0.0446** | [0.0084, 0.0788] | [0.0143, 0.0752] | **loss shown** | 0.004 to 0.088 |
| CNN | 0.907 [0.872, 0.938] | 0.880 | **0.0269** | [0.0015, 0.0515] | [0.0042, 0.0487] | **loss shown** | 0.014 to 0.015 |

- The floor (REF-cs lower bound ≥ 0.65) holds for both.
- "Loss larger than the margin" is not met (lower bounds below 0.03). "Practically equivalent" is not met (upper bounds above 0.03).
- The CNN lower bound is close to 0, so this result is not a strong one. The loss is similar in all five training seeds
  (0.023 to 0.028).
- The RF loss lies inside its wide forecast. The CNN point estimate is about twice its forecast. The protocol had named this
  weakness: the forecast used averages, while disagreement is concentrated in a minority of recordings. The CNN interval
  still includes the forecast.
- Full-support AUROC of the frozen models: RF 0.7995, CNN 0.9067.

## 3. Below phase-free: PF-cs − DEP-cs

| model | PF-cs | DEP-cs | difference | 97.5 % CI | below phase-free |
|---|---|---|---|---|---|
| RF | 0.731 | 0.754 | −0.023 | [−0.083, 0.032] | **no** |
| CNN | 0.775 | 0.880 | −0.106 | [−0.151, −0.056] | **no** |

The deployed CNN stays clearly above its phase-free version. For the RF the difference is not resolved in either direction.

## 4. Secondary results, in registered order (95 % CI, no labels)

### 4.1 Loss after retraining on CinC-seg labels, REF-cs − RET-cs

| model | RET-cs | loss [95 % CI] |
|---|---|---|
| RF | 0.771 | 0.028 [−0.004, 0.057] |
| CNN | 0.915 | −0.008 [−0.030, 0.012] |
| linear | 0.887 | 0.014 [−0.008, 0.035] |

No interval excludes 0. The RF interval is wide and also allows a loss of 0.057.

### 4.2 Deployed minus retrained loss, RET-cs − DEP-cs

| model | difference [95 % CI] |
|---|---|
| RF | 0.017 [−0.003, 0.038] |
| CNN | 0.035 [0.016, 0.057] |
| linear | 0.007 [−0.008, 0.023] |

For the CNN, retraining recovers the loss. This is not shown for the RF or the linear model.

### 4.3 Linear model and contrast, deployed loss

| model | REF-cs | DEP-cs | loss [95 % CI] | predicted loss |
|---|---|---|---|---|
| linear | 0.901 | 0.880 | 0.021 [−0.001, 0.041] | 0.012 to 0.015 |
| contrast | 0.860 | 0.794 | 0.066 [0.029, 0.103] | 0.013 to 0.014 |

The contrast loses far more than predicted. Its interval excludes the forecast.

### 4.4 max(AUROC, 1 − AUROC)

Every deployed AUROC is above 0.5, also in all intervals, so this measure equals the AUROC in every arm
(`res_maxauc.csv`). There is no sign of reversed scores.

### 4.5 Sensitivity and specificity at the frozen thresholds, change DEP-cs − REF-cs

| model | threshold | sensitivity | change [95 % CI] | specificity | change [95 % CI] |
|---|---|---|---|---|---|
| RF | `thr_spec80` | 0.635 → 0.537 | −0.097 [−0.151, −0.044] | 0.807 → 0.820 | 0.013 [−0.008, 0.034] |
| RF | `thr_wacc` | 0.618 → 0.529 | −0.089 [−0.136, −0.043] | 0.802 → 0.819 | 0.017 [−0.003, 0.037] |
| CNN | `thr_spec80` | 0.852 → 0.783 | −0.068 [−0.105, −0.035] | 0.819 → 0.814 | −0.005 [−0.023, 0.012] |
| CNN | `thr_wacc` | 0.801 → 0.702 | −0.099 [−0.141, −0.061] | 0.890 → 0.889 | −0.001 [−0.016, 0.013] |

Both models miss 7 to 10 more Present patients per 100 at unchanged thresholds. No specificity change is shown.

### 4.6 Expert-label arm: see section 5

### 4.7 Loss by tertile of patient disagreement (descriptive), and agreement by murmur status (descriptive)

| tertile | Present / Absent | mean disagreement | RF loss [95 % CI] | CNN loss [95 % CI] |
|---|---|---|---|---|
| low | 58 / 234 | 0.051 | 0.027 [0.002, 0.057] | 0.002 [−0.002, 0.007] |
| middle | 71 / 220 | 0.202 | 0.005 [−0.030, 0.036] | 0.014 [−0.013, 0.045] |
| high | 50 / 241 | 0.471 | 0.141 [0.037, 0.246] | 0.102 [0.029, 0.173] |

The loss is largest in the third of patients whose recordings disagree most. The RF interval also excludes 0 in the lowest third.

| measure (recording means) | Present | Absent | difference [95 % CI] |
|---|---|---|---|
| column disagreement | 0.213 | 0.225 | −0.012 [−0.037, 0.014] |
| unmatched onsets | 0.138 | 0.185 | −0.046 [−0.077, −0.016] |
| systole/diastole swaps | 0.040 | 0.046 | −0.007 [−0.017, 0.003] |
| disagreement above 0.5 | 0.175 | 0.247 | −0.073 [−0.115, −0.027] |

Mean column disagreement does not differ detectably by class, but unmatched onsets and strong disagreement are more frequent in
Absent recordings.

### 4.8 Heart-rate range (A1)

| group | patients | Present | Absent | mean column disagreement |
|---|---|---|---|---|
| ≤ 125 bpm (within CinC-seg's range) | 736 | 155 | 581 | 0.180 |
| > 125 bpm | 138 | 24 | 114 | 0.492 |

| group | model | REF-cs | DEP-cs | loss [95 % CI] |
|---|---|---|---|---|
| ≤ 125 bpm | RF | 0.804 | 0.780 | 0.025 [−0.002, 0.050] |
| ≤ 125 bpm | CNN | 0.904 | 0.895 | 0.009 [−0.009, 0.028] |
| > 125 bpm | RF | 0.756 | 0.581 | 0.175 [0.007, 0.348] |
| > 125 bpm | CNN | 0.926 | 0.771 | 0.155 [0.027, 0.274] |

- As stated in advance, a loss seen only above 125 bpm reflects a segmenter used outside its training range. The intervals exclude 0
  only in that group, for both models.
- This does not show that there is no loss within the range. The RF interval there reaches 0.050 and is inconclusive. For the CNN,
  the interval lies inside ±0.03, but no equivalence test was registered for subgroups.
- The upper group has 24 Present patients, so its loss is imprecise. No test of the difference between the groups was registered.

(Disagreement is the mean over recording rows, as in A1. The mean over patients, in `res_hr.csv`, is 0.190 and 0.512.)

### 4.9 Deployment without exclusions (A1): REF on all originally eligible recordings − DEP-all

The primary excludes recordings that CinC-seg cannot support, and this removes more Present (4.8 %) than Absent (0.8 %)
recordings. Here nothing is excluded for that reason.

| model | REF | DEP-all | loss [95 % CI] |
|---|---|---|---|
| RF | 0.799 | 0.755 | 0.045 [0.014, 0.076] |
| CNN | 0.907 | 0.880 | 0.027 [0.004, 0.049] |
| linear | 0.902 | 0.880 | 0.022 [0.00004, 0.042] |
| contrast | 0.861 | 0.790 | 0.071 [0.034, 0.108] |

The results are nearly the same as on the common support. The exclusions do not explain the loss.

### 4.10 Sensitivity analysis: CNN scores averaged over seeds first

| contrast | estimate [95 % CI] | method of the primary |
|---|---|---|
| REF-cs − DEP-cs | 0.026 [0.003, 0.048] | 0.027 [0.004, 0.049] |
| REF-cs − RET-cs | −0.009 [−0.031, 0.011] | −0.008 [−0.030, 0.012] |
| PF-cs − DEP-cs | −0.106 [−0.148, −0.062] | −0.106 [−0.147, −0.061] |
| REF − DEP-all | 0.026 [0.003, 0.048] | 0.027 [0.004, 0.049] |

## 5. Expert-label arm: REF-es − DEP-es

The frozen models are tested with the expert `.tsv` labels; 838 patients (171 Present, 667 Absent), 95 % CI, no label.

| model | REF-es | DEP-es | loss [95 % CI] |
|---|---|---|---|
| RF | 0.828 | 0.836 | −0.008 [−0.035, 0.018] |
| CNN | 0.895 | 0.913 | −0.018 [−0.049, 0.012] |
| linear | 0.901 | 0.902 | −0.001 [−0.026, 0.024] |
| contrast | 0.855 | 0.853 | 0.002 [−0.032, 0.037] |

**Null result:** no loss is shown when the models meet the expert labels. The point estimates of the RF and CNN are slightly in
favour of the expert labels. The intervals of the RF, CNN and contrast extend beyond ±0.03, so these are not claims of equivalence.
The expert labels cover 64 % of the window columns, on another support than the primary; the two losses should not be subtracted.

## 6. Registered meaning (protocol, section 5)

"Loss shown in both" applies:

> A real segmenter change harms both models. The deployment warning does not rest on simulation alone.

What must be reported with it:
- CinC-seg cannot represent heart rates above 125 bpm. The loss is largest there, and it is not shown within its range. The result
  is evidence about this segmenter on this paediatric cohort. It does not show that every segmenter change is harmful.
- The change to expert labels shows no loss.
- One segmenter was tested, on CirCor only. By rule, no further segmenter is added after seeing this result.

## 7. Deviations and disclosures

- **Disclosed in A1:** one uncommitted fix to the agreement script, and two commits after the first tag (A1, section 5).
- **Analysis script timing.** `scripts/p7d_analyze.py` was committed (`8b845e6`, 02:57:50) about one minute after the RF and linear score files
  were written (02:56:48 and 02:56:59), and before any CNN gate had finished. No performance value had been computed or displayed.
  The script was not changed afterwards. The CNN scores did not exist then.
- **Order of gates.** Each part ran its own gates before its scores were saved, but RF and linear scoring finished before the CNN gates.
- **Reading aid.** Statements such as "largest in" and "nearly the same" describe the tables. They are not registered tests.

## 8. Files

- Scripts: `scripts/p7d_run_common.py`, `p7d_rf.py`, `p7d_linear.py`, `p7d_cnn.py` (`0c74aaf`), `p7d_analyze.py` (`8b845e6`).
- Scores: `results/predictions/p7d_{rf,linear,cnn}_predictions.csv.gz`.
- Tables: `results/tables/p7d/res_*.csv`, `res_summary.json`, `run_gates_*.csv`, `run_build_rf.csv`, `cnn_fits.csv`, `cnn_task_memory.csv`.
- Logs: `results/logs/p7d_*.log`. The 375 CNN checkpoints are local (`data/interim/p7d/checkpoints`); their state hashes are in `cnn_fits.csv`.

AI assistance (Claude) was used to write the code and this draft.
