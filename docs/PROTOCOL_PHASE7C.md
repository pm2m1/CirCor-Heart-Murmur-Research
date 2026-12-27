# PROTOCOL_PHASE7C: deep model forced to use cardiac phase (architectural replication of Phases 5–7A)

Pre-registered 2026-12-02. At this point no Phase-7C real-data input, fit, prediction or AUROC exists, and the synthetic
controls have not been run on the trained pipeline. Branch `phase7c-deep` comes from `phase7-reliability` @ `6d545ed`,
which descends from tags `phase7a-results` and `phase7b-closed`.

- Machine-readable copy: `configs/protocol_phase7c.json`.
- Lock: `configs/protocol_phase7c_lock.sha256`, tag `protocol-phase7c-prereg`. It covers this file, the JSON,
  `src/ec418/deep/{__init__,frames,model,synthetic,bind}.py`, `src/ec418/evaluation/p7c_estimands.py`,
  `tests/test_p7c.py` and `tests/test_p7c_protocol.py`.
- Part-1 evidence (outcome-blind):
  - `results/tables/p7c/frame_grid_audit.csv` and `results/logs/p7c_frame_grid_audit.log`;
  - `results/tables/p7c/benchmark{,_concurrency}.csv`, `results/logs/p7c_benchmark.{json,log}`;
  - `configs/environment_deep.txt`.

**Amended by P7C-A1** (2026-12-02, before any synthetic-control fit and before any real-data input, fit, prediction
or AUROC; see "Amendments"). Governing lock: `configs/protocol_phase7c_lock_a1.sha256`, tag
`protocol-phase7c-prereg-a1`. Changed passages are marked "P7C-A1". The original text is unchanged at tag
`protocol-phase7c-prereg` and verified by `configs/protocol_phase7c_lock.sha256`.

**Amended by P7C-A2** (2026-12-24, compute only, during the run and before any outcome; see "Amendments").
Governing lock: `configs/protocol_phase7c_lock_a2.sha256`, tag `protocol-phase7c-prereg-a2`. The A1 text is unchanged at
tag `protocol-phase7c-prereg-a1` and verified by `configs/protocol_phase7c_lock_a1.sha256`.

**Amended by P7C-A3** (2026-12-24, compute only, during the run and before any outcome; see "Amendments").
Governing lock: `configs/protocol_phase7c_lock_a3.sha256`, tag `protocol-phase7c-prereg-a3`. Earlier texts are unchanged at
their tags and verified by their own locks.

**Authorization.**
- The synthetic controls run on the trained pipeline only after the researcher replies `APPROVE PHASE 7C CONTROLS`.
- Real-data fits need, in addition, that both controls pass and the reply `APPROVE PHASE 7C RUN`.
- Any change after the lock is a timestamped amendment with a new lock file and a new tag, committed before the affected run.

## 1. Status and question

**Status.** This is an *architectural* replication, not an exact one. A different model family (a small CNN trained
from scratch) is used on the same CirCor patients, folds, E4q-selected audio and automatic phase labels as Phases 5–7A.
It is not independent data, and nothing here is clinically validated.

**Question.** Does the Phase 5–7A pattern hold for a deep model that is forced to use cardiac phase? The pattern has
three parts, with the Phase-6/7A RF stft values (874 patients) as context:

1. **Upside.** Correct phases help relative to a matched phase-free model. A − PF = +0.065 [0.015, 0.113].
2. **Retrained swap is nearly free.** A consistent swap costs almost nothing when the model is retrained. SW_full R1
   loss = 0.008 [−0.016, 0.030].
3. **Deployed mismatch is costly.** A deployed convention mismatch is costly and falls below phase-free.
   - SW_full R2 loss = 0.194 [0.134, 0.247].
   - PF − deployed SW_full = +0.129 [0.075, 0.181].
   - At p = 0.5: deployed − retrained loss = 0.061 [0.040, 0.083].

**Lesson from Phase 7B: a discrimination floor (section 4.1).** Swap contrasts are only interpretable when the
correct-phase model discriminates.

## 2. Models (fixed before any outcome)

### 2.1 Same inputs as Arm A

**Pipeline.** Per (repeat r, outer fold k), the build path of `scripts/p7_run.py` up to the E4q mask is reused
unchanged:
- frozen folds `configs/folds_patient_level.csv` (sha256 `c4aa74c7…2339`; 874 patients, 816 subjects; 5 × 5 outer,
  3 inner);
- fold-wise LR-HSMM with the Phase-5–7A seeds and cross-fitted decoding;
- span detectors (gate G1) and the E4q selection mask;
- `lab0` = the automatic labels before masking. Every relabelling is applied to `lab0` before the mask.

**Eligibility.** Arm A's eligibility: at least 10 S1, 40 systole and 40 diastole valid selected columns, applied once
under the correct labels. Every arm uses the same eligible recordings (gate G-ELIG).

**Frame grid.** One log-mel frame per existing label column.
- Label column t covers samples [16t, 16t + 16) at 2 kHz and is labelled at its centre, sample 16t + 8.
- Log-mel frame t is centred on the same sample.
  - Window: periodic Hann, 64 samples (32 ms, Arm A's STFT window), on [16t − 24, 16t + 40), zero-padded to a
    128-point FFT.
  - 32 Slaney mel bands over 25–900 Hz (each band covers 3–4 FFT bins); ln(power + 1e-6).
  - Samples outside the signal are zeros.
- Phase masks therefore need no re-quantisation.
- **Validity = Arm A's:** a column is valid iff its STFT column is finite. So the pooled columns and the coverage counts
  are exactly Arm A's.

**Frame-grid verification.**
- Tests (`tests/test_p7c.py`), all passing:
  - frame centres equal the label-column centres used by `column_labels`;
  - an impulse anywhere strictly inside column t peaks in frame t;
  - frame count = ceil(n/16) = STFT columns;
  - mask counts equal `phase_counts`;
  - eligibility equals Arm A's rule.
- Real-recording audit, outcome-blind (`scripts/p7c_00_frame_grid_audit.py`), all 3,007 recordings pass:
  - preprocessed length = window-cache `n_samples`;
  - frames = ceil(n/16) = STFT columns (median 2,686; 644–8,064; 8,605,450 in total);
  - the valid columns form one block starting at column 2 (3–4 invalid columns per recording);
  - the last valid frame contains 8 zero samples in every recording (a 64-sample window centred 8 samples before the
    signal end); no other valid frame contains padding.

**S2 is not pooled by the phase-pooled model.** Arm A excluded S2, so this matches Arm A. Under SW_full the "S1" pool
then contains true-S2 frames, as in Phase 7A. S2 audio is selected audio and appears only as encoder context, which is
the same in every arm.

**Encoder input.**
- Columns that are E4q-selected and valid carry the log-mel frame, normalised per mel band with the mean and SD over the
  fit's training patients' active frames. Every other column is zero.
- No input depends on the phase labels. Every arm therefore sees identical audio, and a relabelling changes only the
  pooling (gate G-INPUT).

### 2.2 Phase-pooled CNN (primary)

**Encoder** (`ec418.deep.model`), trained from scratch:
- Layers: Conv1d(32→64, k 5) – ReLU – Conv1d(64→64, k 5) – ReLU – Conv1d(64→64, k 3) – ReLU – Conv1d(64→32, k 3) –
  ReLU.
- Stride 1, dilation 1, "valid" padding, no normalisation layers, no dropout. **49,376 parameters.**
- **Receptive field:** 13 frames, t − 6 … t + 6. That is ±48 ms of frame centres and 256 audio samples = **128 ms** of
  audio centred on the frame.
- **Padding and validity rule:**
  - Each maximal run of active columns is laid out with 6 zero frames on each side (12 between runs and between
    recordings), and the valid convolutions return one embedding h_t ∈ R^32 per active column.
  - Each h_t depends only on its own run's frames and zeros. It never depends on unselected audio, another recording or
    a label (tests: run isolation, receptive field = 13 frames).

**Pooling:**
- Per eligible recording: masked mean of h_t within the S1, systole and diastole masks, giving 96 values.
- Patient vector = [mean, max] over the patient's eligible recordings, giving 192 values. Arm A used [median, max];
  mean is used here as the differentiable analogue.

**Head:** Linear(192→32) – ReLU – Linear(32→1). **6,209 parameters; total 55,585.**

**Training:**
- AdamW: lr 1e-3, weight decay 1e-4, betas (0.9, 0.999).
- BCE-with-logits with **class weighting** pos_weight = n_neg/n_pos of the fit's training patients.
- **Batches** of 16 patients, with all eligible recordings of a patient in one batch.
- At most **30 epochs**, with **early stopping** on the held-out inner fold's weighted BCE: patience 6, best epoch
  restored, ties go to the earlier epoch.
- float32, `torch.use_deterministic_algorithms(True)`, MPS.

**Inner folds only** (section 2.5). No hyperparameter is tuned, and nothing is chosen on held-out data.

### 2.3 Phase-free CNN (matched control)

- Identical encoder on the same active columns (the same audio support), with identical encoder initialisation.
- One pool over all labelled active columns, label ∈ {1, 2, 3, 4}. This is the Phase-7A PF support.
  - It is invariant under every relabelling used here (each permutes {1, 2, 3, 4} or rolls label values along the
    labelled positions, and keeps zeros), so PF is trained and evaluated once (gate G-PF).
  - Like Phase-7A PF, its support includes S2 audio, which the phase-pooled pools do not.
- Patient vector [mean, max] = 64 values.
- Capacity-matched head: Linear(64→94) – ReLU – Linear(94→1), **6,205 parameters (total 55,581, vs 55,585)**.
- Same training budget, procedure and seeds.

### 2.4 Seeds and pairing

- **Training seeds:** j ∈ {1, 2, 3, 4, 5}.
- **Initialisation:** `torch.manual_seed(crc32("p7c-init:{j}:{r}:{k}:{v}"))` on CPU, encoder built before the head.
  - Every arm gets the same encoder initialisation.
  - Every phase-pooled arm gets the same head initialisation.
- **Batch order:** `default_rng(crc32("p7c-batch:{j}:{r}:{k}:{v}:{epoch}"))`, a permutation of the training patients
  sorted by ID, identical in every arm.
- **Assignment / shift seeds:** paired, j ↔ k_j ∈ {101, 202, 303, 404, 505}. They are used for F050 (`p6h:{k}:{rec_id}`)
  and G005 (`p6g:0.05:{k}:{rec_id}`), in both R1 and R2.
- 5 seeds × 25 folds per arm.

### 2.5 Inner scheme, thresholds, missing patients

**Inner fits.** For each (r, k, j, arm), 3 inner fits v ∈ {0, 1, 2}:
- fit v trains on the training patients with `inner_fold` ≠ v and early-stops on `inner_fold` = v;
- the outer-test score is the mean of the 3 fits' P(Present);
- inner fold v is scored by fit v (out-of-fold).

**Thresholds** `thr_spec80` and `thr_wacc` come from these out-of-fold scores (`ec418.evaluation.metrics`), as in
Phases 5–7A. Deployed arms use REF's models, normalisation and thresholds; nothing is refitted.

**Missing patients.** A patient without an eligible recording (0–2 per fold) is not trained or validated on. As a test
patient it gets the Present fraction among the outer-training patients with an eligible recording. This is identical in
every arm.

## 3. Arms

| arm | model | labels in training / at test | role |
|---|---|---|---|
| REF | phase-pooled | correct / correct | phase-correct reference |
| R1_SW_full | phase-pooled | SW_full (1↔3, 2↔4) / same | retrained consistent swap |
| R1_SW_sd | phase-pooled | SW_sd (2↔4) / same | retrained swap; for this model an exact permutation of the systole/diastole pooled blocks, i.e. the **pure feature-block permutation sanity check** |
| R1_F050 | phase-pooled | family F, p = 0.5, Phase-7A nested Bernoulli (u < 0.5), seed k_j / same | retrained mixed convention |
| R1_G005 (optional, registered: fits the budget) | phase-pooled | Phase-6 graded shift f = 0.05, seed k_j / same | retrained temporal offset |
| PF | phase-free | (invariant) | matched phase-free control |
| R2_SW_full (**primary**) | REF models | correct / SW_full | deployed swap |
| R2_SW_sd, R2_F050, R2_G005 | REF models | correct / the arm's labels | deployed |

**Deployed exact permutation check (gate G-PERM).** Take REF with the head's input blocks permuted to match the SW_sd
masks, and score it on the SW_sd masks. It must reproduce REF's scores within 1e-6.

**Deletion probe** (real data; a measurement, not a gate). REF models score the outer-test patients:
- with **uniform masks**, where all three pools use the {1, 2, 4} union;
- with each of the **5 non-identity permutations** of the (S1, systole, diastole) masks.

Seed-mean AUROC with 95 % CIs is reported.

**Fits:** 6 trained arms × 5 seeds × 25 folds × 3 inner fits = **2,250**.

## 4. Endpoints and statistics

**AUROC.**
- For each training seed, patient scores are averaged over the 5 repeats (never across seeds) and passed to
  `roc_auc_score`.
- The arm AUROC is the mean of the 5 seed-level AUROCs.
- Losses are AUROC(REF) − AUROC(arm).

**Bootstrap.** One joint subject bootstrap: `subject_bootstrap`, subjects, **2,000 resamples, seed 2**.
- It runs on the wide table keyed by [patient_id, subject_id, y], sorted by patient_id.
- The table has one column per (arm, seed) plus the RF stft columns from the committed Phase-7A/6 predictions
  (A, PF, F100, D100, F050k*, P6G05k*; R1 and R2).
- The bootstrap is shared by every arm, so the RF columns reproduce their committed intervals (gate G-RF).
- Percentile CIs: 95 % (2.5, 97.5), 90 % (5, 95). Any missing or non-finite bootstrap value is a hard failure.

**Other metrics** (descriptive):
- AUPRC and Brier, with bootstrap CIs.
- Sensitivity and specificity at the train-selected `thr_spec80` and `thr_wacc`. These are computed per repeat and seed
  with each patient's own outer-fold threshold (REF's in R2); the mean and SD are reported.
- Per-seed AUROCs and the SD over seeds.
- Best epochs, and the share of fits reaching the 30-epoch cap.

### 4.1 Discrimination floor (registered before outcomes)

**Rule:** REF's seed-mean AUROC must have a 95 % CI lower bound **≥ 0.65**.

If it does not:
- every swap contrast is **descriptive only**;
- no superiority, equivalence or overall label is attached;
- no "replicated" (or "not replicated") claim is made.

### 4.2 Primary endpoint

**L_dep = AUROC(REF) − AUROC(R2_SW_full)**, the deployed loss of the phase-pooled CNN, with 95 % and 90 % CIs and the
±0.03 margin. The Phase-7A label rules are worded for a loss:

| condition | label |
|---|---|
| lower 95 % > +0.03 | "loss larger than the margin" |
| 0 < lower 95 % ≤ 0.03 | "positive loss; a loss ≥ 0.03 is not established" |
| upper 95 % < 0 | "the other arm scores higher than correct phases" |
| otherwise | "no significant difference" |

- **Equivalence:** a 90 % CI inside (−0.03, +0.03) is labelled "practically equivalent within ±0.03".
- **Overall:** as in Phase 7A (`p7c_estimands.labelled`).

The ±0.03 margin has been unchanged since the Phase-1 protocol (justification in `PROTOCOL_PHASE7A.md` 3.1).

### 4.3 Key secondaries

These carry labels (for information) when the floor is met:

1. **Upside:** AUROC(REF) − AUROC(PF). Uses the loss labels.
2. **Below phase-free?** AUROC(PF) − AUROC(R2_SW_full). Uses the loss labels; positive means the deployed model is
   below PF.
3. **Retrained swap loss:** AUROC(REF) − AUROC(R1_SW_full). Uses the loss labels and the equivalence label.
4. **D050** = deployed loss − retrained loss at p = 0.5 = AUROC(R1_F050) − AUROC(R2_F050). Uses the verbatim Phase-7A
   difference labels.
5. **RF on identical held-out units:** the primary and items 1–4 for RF stft from the committed Phase-7A predictions
   (same 874 patients, folds and resamples), and CNN − RF for each contrast. Descriptive.

**Other secondaries** (descriptive):
- R1_SW_sd and R2_SW_sd losses;
- G005 R1 and R2 losses and their difference (RF: Phase-6 `P6G05k*`);
- the deletion probe;
- the metrics listed under "Other metrics" in section 4.

### 4.4 Pre-registered directional predictions (from Phases 6 and 7A)

- **P1 (upside):** REF > PF.
- **P2:** the retrained SW_full loss is ≈ 0, with its 90 % CI inside ±0.03.
- **P3:** the deployed SW_full loss is large (> 0.03) and the deployed model falls **below** PF.
- **P4:** D050 > 0.
- **P5:** R1_SW_sd ≈ REF. For this architecture it is a block permutation, so equality up to seed noise is expected.
- **P6:** the G005 retrained loss is > 0. Phase 6 RF: 0.073.

### 4.5 What each outcome means (fixed now)

**Replication rule (P7C-A1; replaces the original three-part pattern reading, which is kept at tag
`protocol-phase7c-prereg`).** Composite verdict for the phase-pooled CNN (`p7c_estimands.replication_verdict`):

| condition | requirement |
|---|---|
| (a) | the discrimination floor passes (REF lower 95 % ≥ 0.65) |
| (b) | the deployed SW_full loss, AUROC(REF) − AUROC(R2_SW_full), has a 95 % CI lower bound > 0 |
| (c) | the retrained SW_full loss, AUROC(REF) − AUROC(R1_SW_full), is practically equivalent: 90 % CI inside ±0.03 |
| (d) | deployed minus retrained loss at p = 0.5 (D050) has a 95 % CI lower bound > 0 |

| verdict | when |
|---|---|
| **REPLICATED** | (a), (b), (c) and (d) all hold |
| **PARTIALLY REPLICATED** | (a) and (b) hold, but (c) or (d) does not |
| **NOT REPLICATED** | (a) holds and (b) fails |
| **DESCRIPTIVE ONLY** | (a) fails |

- **Below phase-free.** "The deployed model falls below phase-free" is claimed only if AUROC(PF) − AUROC(R2_SW_full)
  has a 95 % CI lower bound > 0 (`below_pf_claim`). The PF pool includes S2 audio, which the phase-pooled pools do not,
  so this comparison is **conservative** (PF has more audio than the phase-pooled model's pools).
- **Same rule for RF.** The rule is applied identically to the Phase-7A RF stft columns, on the same 874 patients and
  the same bootstrap resamples: floor on R1:A; (b) A − R2:F100; (c) A − R1:F100; (d) mean_k R1:F050k − mean_k R2:F050k;
  below-PF with R1:PF − R2:F100. The two architectures are therefore judged identically.
- The section-4.2 labels are still reported for every contrast; the verdict uses only (a)–(d). The upside (REF − PF)
  remains a key secondary and is read with the table below.

| outcome (floor met) | meaning |
|---|---|
| REPLICATED (P7C-A1 rule) | the Phase 5–7A pattern replicates architecturally in a phase-forced CNN |
| REF ≈ PF (upside 90 % CI inside ±0.03) **and** no deployed loss (primary 90 % CI inside ±0.03) | **the CNN does not use phase**. It treats the three pools interchangeably. This is a valid result, not a failure. |
| REF ≈ PF, but a large deployed loss | the model relies on phase identity but gains nothing from it. Correct phases are needed for deployment but give no upside. |
| upside > 0, but no deployed loss | the gain is not carried by phase identity (for example by support differences, since PF includes S2). The deletion probe is read here. |
| retrained SW_full loss above the margin | the consistent swap is not learnable for this model (for example, S1 pooled from S2 audio is less informative). This is a difference from RF. |
| floor not met | the CNN does not discriminate well enough to test the pattern; every contrast is descriptive |

The deletion probe and R1_SW_sd are read as mechanism checks only.

## 5. Controls (run first; synthetic only; never mixed into real outcomes)

All controls use the registered training and scoring code, 5 training seeds and 3 inner fits on MPS. Each estimand is a
seed-mean AUROC of the out-of-fold scores.

**Synthetic positive control** (`synthetic.positive_control`).
- **Data:** 200 twin pairs (400 patients), 2 recordings × 12 s each, generator seed 7.
  - The audio is wholly synthetic: clicks A/B drawn from one distribution, intervals A/B from one distribution, a
    band-limited noise cue in every interval A, and background noise. It is then preprocessed like CirCor audio.
  - The class-1 twin labels interval A as systole. The class-0 twin has the **same audio** with the full swap, so the cue
    is in diastole.
  - So positions, lengths, amplitudes and every phase-free cue statistic are identical across classes (tests).
  - All columns are selected, with Arm-A validity.
- **Folds:** 5 outer folds grouped by pair, 3 inner folds grouped by pair (`synthetic.control_folds`, tags
  `p7c-pos-folds`, `p7c-pos-inner:{k}`, seed 1). **(P7C-A1)** Both twins of a pair are always in the same outer fold and,
  in every outer training set, the same inner fold. **Gate G-TWIN** (`synthetic.check_twin_folds`) fails if any pair is
  split; it is checked before any control fit (test: `test_g_twin_control_folds_keep_pairs_together_and_gate_fails_on_split`).
- **Seed key (P7C-A1 clarification):** the controls use the registered seed strings with r = 0, that is
  `p7c-init:{j}:0:{k}:{v}` and `p7c-batch:{j}:0:{k}:{v}:{epoch}`.
- **Fixed criteria:**

| model | criterion |
|---|---|
| phase-pooled clean | AUROC **≥ 0.95** |
| phase-free | AUROC **≤ 0.60** |
| phase-pooled deployed under the full swap | collapse (clean − deployed) **≥ 0.30** |

**Negative control** (`synthetic.negative_control`).
- **Data:** 400 independent synthetic patients (2 × 12 s, seed 8). The cue is in systole for everyone. Labels come from a
  seeded random permutation (200/200) and are independent of the audio.
- **Folds:** as for the positive control.
- **Criterion:** the seed-mean AUROC of the phase-pooled clean, phase-free and phase-pooled deployed-full-swap models
  each lies in **[0.40, 0.60]**. This band is the researcher's decision of 2026-12-02; the Phase-7C prompt fixed no
  number.

**If any criterion fails: STOP and diagnose the pipeline.** Nothing is retuned on real data. Results go to
`results/tables/p7c/controls.csv`.

**Deletion probe on real data:** a measurement only (section 3).

## 6. Compute (benchmark on synthetic data; `scripts/p7c_benchmark.py`)

**Environment.**
- `.venv-deep` contains the packages of `.venv` at identical versions plus torch 2.15.0 (`configs/environment_deep.txt`).
  Python 3.12.14, numpy 2.5.4, macOS 26.6, Apple M5 Pro, MPS.
- The registered `.venv` is unchanged.

**Benchmark data.** Random frames only. The sizes come from outcome-blind metadata:
- recordings per patient: mean 3.44;
- E4q windows per eligible recording: median 12.

**One inner fit:** 466 training patients (2.55 M active frames), 233 validation patients, 175 test patients.

**Time per epoch:**

| setting | phase-pooled | phase-free |
|---|---|---|
| MPS, single process | 0.93 s | 0.75 s |
| MPS, 4 concurrent worker processes, effective (1.98 epochs/s in total) | 0.50 s | 0.41 s |
| CPU, single process | 2.4 s | not measured |

Scoring 175 patients takes < 0.2 s.

**Peak memory:** MPS driver 2.2 GB; RSS 4.2 GB.

**Estimate:**
- 2,250 fits, with every fit assumed to run to the 30-epoch cap: an upper bound of **9.4 h**.
- Plus about 0.6 h for the build (25 folds, about 10 min, from Phase-7A logs), the controls (2 × 150 synthetic fits)
  and scoring. In total < 12 h.
- **No cuts are needed.** The optional G005 arm is therefore registered.

**Workers and checkpoints.**
- The run uses NPROC = 4 MPS worker processes. **(P7C-A2: 8 workers, reading one shared read-only memory-mapped log-mel
  cache; compute only.)** **(P7C-A3: A2's 8 workers withdrawn; one fresh process per fit and per scoring task, a memory
  guard, and worker slots = min(8, floor(30 GB / measured peak footprint per task process)).)**
- Checkpoints are kept out of the repository (`data/interim/p7c/checkpoints`, gitignored). Only their checksums
  (`model.state_sha256`: SHA-256 of every tensor in key order) are committed.

## 7. Reproducibility scope

**Benchmark result.**
- MPS reruns of the same fit are **bit-exact**: max |score difference| 0 and max |parameter difference| 0, both with and
  without `torch.use_deterministic_algorithms(True)`.
- MPS vs CPU after one epoch differs by at most 8.3e-6. This is reported, not a gate.

**Registered tolerance: exact for MPS reruns.**
- **G-REPRO:** a rerun of repeat 0, outer fold 0, seed 1, REF (3 inner fits) on MPS must reproduce the scores,
  thresholds and state checksums with |difference| = 0.
- MPS vs CPU on that fold is reported descriptively.
- Because MPS is bit-exact, no CPU fallback tolerance is needed. If G-REPRO fails, the run stops (section 8).

**Output reproducibility.**
- Result tables, prediction files (`.csv.gz`, written with `gzip -n -9`), JSON and figures must be byte-identical when
  the analysis is run twice.
- Logs are compared line by line, excluding timing, timestamp and path fields.

## 8. Gates (explicit errors, never `assert`; any failure stops the run and nothing is printed)

| gate | requirement |
|---|---|
| G-LOCK | the governing lock is verified by every Phase-7C script before any parameter is read |
| G-FOLDS | the folds file hash matches |
| G1 | the detectors equal `results/logs/e4_models` (max \|Δ\| < 1e-8) |
| G-A7 | the Arm-A stft feature files rebuilt from the same labels and masks are byte-identical to the Phase-7A `P7A_stft` hashes, for all 25 folds. This shows the CNN's labels and masks are Arm A's. |
| G-ELIG | CNN eligibility equals Arm A's, and the mask counts equal `phase_counts` |
| G-NONEMPTY | every eligible recording has non-empty masks in every arm |
| G-SET | the F050 flags equal the Phase-7A mix log, and the G005 offsets equal the Phase-6 shift log |
| G-PF | the phase-free masks are identical under every labelling |
| G-INPUT | the encoder-input fingerprints are identical across arms |
| G-BIND | every score table is bound by patient ID and input SHA-256 (`ec418.deep.bind`; ID, fingerprint and score come from the same batch object, never joined by position) |
| G-KEYS | 874 patients × 5 repeats for every arm and seed |
| G-PERM | see section 3 |
| G-REPRO | see section 7 |
| G-RF | the RF columns reproduce `results/tables/p7/auroc.csv` and `results/tables/p6/auroc.csv` (\|Δ\| ≤ 1e-12) |
| G-CTRL | both controls passed before any real-data fit |
| G-TWIN (P7C-A1) | positive control: every twin pair in exactly one outer fold and one inner fold per outer training set |
| G-A3 (P7C-A3) | at the registered worker count, 4 consecutive completed fits per slot (fresh process each) reproduce the saved weight checksums, epochs and scores exactly, and memory stays flat from round 2 |
| G-A2 (P7C-A2) | 8 completed fits refitted at once by 8 workers on the memory-mapped cache reproduce the saved weight checksums, epochs and scores exactly |

## 9. Execution plan (scripts are written after the lock and implement this specification)

1. **After `APPROVE PHASE 7C CONTROLS`:** `scripts/p7c_controls.py` writes `results/tables/p7c/controls.csv` and a log.
   STOP and report.
2. **After `APPROVE PHASE 7C RUN`** (and only if both controls passed):
   1. `scripts/p7c_build.py` runs the per-fold labels, masks, log-mel cache and gates G1, G-A7, G-ELIG, G-SET, G-PF,
      G-INPUT and G-NONEMPTY. Its outputs go to `data/interim/p7c/` (gitignored) and to the build log and tables.
   2. `scripts/p7c_run.py` runs the fits and scoring, NPROC = 4. It writes `results/predictions/p7c_predictions.csv.gz`
      (bound) and the checkpoint hashes, and runs G-REPRO and G-PERM.
   3. `scripts/p7c_analyze.py` checks the gates first, then G-RF. It writes the tables, JSON and figure, then
      `docs/P7C_RESULTS.md`.
3. Failed and null results are saved and reported. There is no silent retry or substitution.

## 10. Interpretation limits (fixed now)

- **Same data as Phases 5–7A.** The CNN, its hyperparameters and the swap definitions differ, but the patients, folds and
  automatic labels are shared. Agreement with RF is an architectural replication, not independent evidence.
- **Swaps are global, known relabellings.** Real segmentation disagreement is beat-to-beat and partial (Phase 7B could
  not test it).
- **Phase-forced pooling.** The phase-pooled model is forced to pool by phase. A null upside or deployed loss means this
  model does not *use* phase identity. It does not show that phase is irrelevant to murmurs.
- **What the bootstrap covers.** Intervals are conditional on the fitted models, folds, eligibility and the five seeds.
  The bootstrap does not cover retraining randomness, which is averaged over the seeds and whose spread is reported.
  Calibration and threshold metrics have no intervals.
- **Scope.** CirCor only; murmur detection, not diagnosis.

## Amendments

(none at lock time)

### P7C-A1 — 2026-12-02 (before any synthetic-control fit and before any real-data input, fit, prediction or AUROC)

Requested by the researcher before approving the controls. Passages above are edited in place and marked "P7C-A1".
Governing lock from now on: `configs/protocol_phase7c_lock_a1.sha256` (tag `protocol-phase7c-prereg-a1`). The original
lock `configs/protocol_phase7c_lock.sha256` is kept unchanged and verifies the files at tag `protocol-phase7c-prereg`.

1. **Positive-control grouping.** Both twins of a pair are always in the same outer and inner fold. New gate G-TWIN
   (`synthetic.check_twin_folds`, called by `synthetic.control_folds`) and a test that it passes on the registered
   construction and fails on a split pair (outer and inner).
2. **Composite replication rule** (section 4.5): conditions (a)–(d) with the verdicts REPLICATED / PARTIALLY
   REPLICATED / NOT REPLICATED / DESCRIPTIVE ONLY (`p7c_estimands.replication_verdict`); the "below phase-free" claim
   rule (`below_pf_claim`), noted as conservative because PF includes S2; applied identically to the Phase-7A RF
   columns. It replaces the original pattern reading (`p7c_estimands.pattern`, removed).
3. **Clarification:** the synthetic controls use the registered seed strings with r = 0.

### P7C-A2 — 2026-12-24 (compute only; during the run, before any outcome)

Requested by the researcher after the run had been interrupted three times. Passages above are marked "P7C-A2".
Governing lock from now on: `configs/protocol_phase7c_lock_a2.sha256` (tag `protocol-phase7c-prereg-a2`). The original
and A1 locks and tags are unchanged.

**State at amendment.** No AUROC or any other performance number of a real-data arm has been computed or viewed. 61 fits
and 19 job files exist; all were verified by checksum after the third interruption (`scripts/p7c_verify_state.py` ->
`results/tables/p7c/state_verify_20261224T042149.csv`; nothing partial or unverifiable).

**Why.** The run reached about 20 jobs per hour against an expected ~60.
- Each of the 4 workers was CPU-bound at about one core, while the GPU was about 25 % utilised and about 11 of 15 cores
  were idle.
- Each worker held a private 1.1 GB copy of the log-mel cache while swap was nearly full.
- No thermal warning was recorded.

**Changes (compute only).**
1. **Shared cache.** `scripts/p7c_build_cache.py` writes one cache, `data/interim/p7c/logmel_mmap/{lm.npy, valid.npy,
   index.csv, manifest.json}`, from the per-recording cache.
   - The files are made read-only (chmod 444).
   - The script verifies that every one of the 3,007 recordings is byte-identical (dtype, shape and bytes of the
     frames and of the validity mask).
   - The run workers open it with numpy `mmap_mode='r'`, and the manifest SHA-256 is checked before any run or gate.
2. **Workers 4 → 8.**
3. **Gate G-A2.** Before the run continues, 8 completed fits are refitted at once by 8 workers on the new cache, into
   `data/interim/p7c/gate_a2_scratch`:
   - the fits are REF ×2, R1_SW_full ×2, R1_SW_sd, R1_F050 ×2 and R1_G005;
   - their weight checksums, best epoch, epochs run, and test and validation scores must equal the saved ones exactly;
   - match or mismatch only is reported, with no AUROC; any mismatch stops the run.
4. **Locked scripts.** `scripts/p7c_run.py` and `scripts/p7c_build_cache.py` are added to the lock.
   - The settings hash stored with every fit stays the SHA-256 of the A1 lock, under which all fit settings were fixed.
     Completed fits are therefore reused only after checksum verification, exactly as before.

**Unchanged.** Every fit, setting, hyperparameter, seed, fold, arm, mask, eligibility rule, estimand, decision rule,
criterion and gate of the protocol and P7C-A1. Each fit is deterministic regardless of the number of concurrent workers;
G-A2 tests this.

### P7C-A3 — 2026-12-24 (compute only; during the run, before any outcome)

Requested by the researcher after the A2 run (8 workers) exhausted memory and the Mac was rebooted. The A2 start command
is withdrawn. Passages above are marked "P7C-A3". Governing lock from now on: `configs/protocol_phase7c_lock_a3.sha256`
(tag `protocol-phase7c-prereg-a3`); the original, A1 and A2 locks and tags are unchanged.

**State at amendment.** No AUROC or other performance number of a real-data arm has been computed or viewed. 85 fits and
27 job files exist and were verified by checksum after the reboot (`results/tables/p7c/state_verify_20261224T050137.csv`;
nothing partial or unverifiable).

**Measured cause** (`scripts/p7c_mem_diag.py`, `scripts/p7c_mem_diag2.py`; `results/tables/p7c/mem_diag*.csv`).
- One worker refitting 5 consecutive completed fits (checksums matched) had a physical footprint (macOS `footprint`) of
  0.31 GiB at start, then 11.45, 19.11, 24.03, 28.45 and 32.52 GiB after fits 1–5.
  - The footprint grew within every fit and was never released.
  - torch.mps current and driver allocations stayed at about 1 and 2.1–2.4 GiB, and swap at 0.
- Localised in one process with 60-step phases:
  - the growth is in the CPU heap (MALLOC_SMALL/LARGE), not the MPS allocator;
  - it is +0.85 GiB per 60 steps with new batch shapes, against +0.05 GiB per 60 steps with shapes already seen;
  - `empty_cache` + `gc` releases part of it.
- So memory grows with the number of distinct batch shapes a process has seen. Each epoch shuffles batches, so every fit
  adds hundreds of new shapes. The most likely holder is the MPS backend's per-shape graph cache; that attribution is an
  inference, but the shape dependence was measured.
- With 8 long-lived workers, the growth exhausted memory.

**Changes (compute only).**
1. **Fresh processes.** Every fit and every job-scoring task runs in its own fresh child process that exits afterwards,
   so the OS reclaims all its memory. The G-REPRO rerun also runs as child processes.
2. **Release points.** `gc.collect()` + `torch.mps.empty_cache()` run after every epoch, through a new optional
   `after_epoch` hook in `ec418.deep.model.train`. The default `None` leaves the function unchanged; a test shows identical
   weights with and without the hook. They also run after every task.
3. **Memory guard.** Before launching any task, if swap used has grown by more than 4 GB since the orchestrator started,
   or available memory is below 6 GB, nothing new is launched until it recovers (checked every 5 s).
   - Available memory = vm_stat free + inactive + speculative + purgeable pages × page size.
   - If memory has not recovered after 10 minutes, nothing more is launched; running tasks finish, a clear message is
     logged, and the run exits with code 3. Completed fits are kept, and a rerun resumes from them.
4. **Worker slots** = min(8, floor(30 GB / the measured peak physical footprint of one task process)).
   - The peak is measured on the longest completed fit (REF j1 r0 k0 v0, 30 epochs) and on one REF scoring task, each in
     a fresh process (`scripts/p7c_run.py --peak` → `results/tables/p7c/peak_a3.csv`).
   - The registered count is written in the JSON (`compute.workers`).
   - **Measured:** the fit process peaked at 3.32 GB (30 epochs; its refit checksum equals the saved fit) and the REF
     scoring process at 2.21 GB, against 11.45 GB after a single fit in a long-lived worker without release.
     **Workers = min(8, floor(30 / 3.32)) = 8**, about 26.5 GB at peak.
5. **Gate G-A3.** At that worker count, every slot refits 4 consecutive completed fits, a fresh process each, into
   `data/interim/p7c/gate_a3_scratch`.
   - Weight checksums, best epoch, epochs run, and test and validation scores must equal the saved fits exactly.
   - Memory must stay flat from round 2: for every round r ≥ 2, swap used at the end of round r ≤ end of round 2 + 0.5 GB,
     and every task's peak footprint in round r ≤ 1.10 × the largest peak in round 2. These numbers were set by the
     researcher on 2026-12-24.
   - Only match/mismatch and the memory table are reported, with no AUROC. Any failure stops the run.

**Unchanged.** Every fit, setting, hyperparameter, seed, fold, arm, mask, eligibility rule, estimand, decision rule,
criterion and gate of the protocol, P7C-A1 and P7C-A2, apart from the worker count. The fit settings hash stays on the A1
lock.

**Order of work.** The worker count was written into the JSON after the peak measurement, which ran under a provisional
A3 lock (identical code; JSON `compute.workers` = 1). The final A3 lock was written before G-A3, and G-A3 ran under it.
