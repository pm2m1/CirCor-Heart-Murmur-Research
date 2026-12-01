# P7B_RESULTS — Phase 7B: real annotation-method mismatch on PhysioNet/CinC 2016

Run as registered in `docs/PROTOCOL_PHASE7B.md` (tag `protocol-phase7b-prereg`) plus amendment P7B-A1 (tag
`protocol-phase7b-prereg-a1`; governing lock `configs/protocol_phase7b_lock_a1.sha256`, verified by every Phase-7B script
before any parameter was read). Authorised by the researcher with `APPROVE PHASE 7B RUN` on 2026-12-01, with both open A1
decisions kept: H→S_full is LOSO only, with no PF comparison, and the 22.8 % recording-level gap stays unexplained.

**Reading rule.** Labels and meanings are the pre-registered ones (`p7b_estimands`, margin ±0.03). No interpretation is
added beyond them. Every number below comes from these committed outputs:
`results/tables/p7b/{gate,auroc,contrasts,simulated_checks,achieved_shift,achieved_shift_per_seed,swhalf_share,
single_class_resamples,threshold_metrics,p7b_sfull_audit,p7b_shift_log}.csv`, `results/logs/p7b_analysis.{log,json}`,
`results/logs/p7b_build.log` and `results/predictions/p7b_*_predictions.csv.gz`.

**Pipeline.**

| step | script | output / scope |
|---|---|---|
| build | `scripts/p7b_run.py` | 78 feature files, hashed in `results/tables/p7b/p7b_feature_hashes.sha256` |
| R1, retrained | `scripts/p7b_weka.py` | LOSO 5,040 jobs, training-b 1,200, G-REPRO 72 |
| R2, deployed | `scripts/p7b_weka_cross.py` | LOSO 864 jobs, training-b 300 |
| analysis | `scripts/p7b_analyze.py` | tables, log, JSON, figures |
| driver | `scripts/p7b_run_all.sh` | runs all of the above |

Analysis units are the 2,871 eligible recordings (normal 2,301, abnormal 570); in the training-b design, the 368 eligible
training-b recordings. Fold tables are the frozen ones, restricted to eligible recordings, because eligibility is identical
in every arm.

## 1. Gates (`results/tables/p7b/gate.csv`, `results/logs/p7b_build.log`)

All gates passed before any outcome number was computed.

| gate | result |
|---|---|
| G-LOCK | A1 lock verified (8 files) by every script |
| G-DATA | 3 archive hashes, 13,550 inventory files, 13 frozen Part-1/A1 tables |
| G-VAL | 301/301 validation files identical to training files; excluded |
| G-GROUP | frozen fold hashes; no group or recording across train/test in any outer or inner split (both designs) |
| G-SUPPORT | eligibility recomputed = `eligibility.csv` for all 3,153 recordings (stft, wpd); every arm's support = the common support; PF byte-identical under H, S and all 32 simulated arms; all sets 34 finite features |
| G-A1-SFULL | S_full covers the common support and equals S there; coverage minimum met; S_full adds columns in 117 recordings; features byte-identical to S in the other 2,754 |
| G-KEYS | identical keys, folds and labels in all 284 LOSO and 24 training-b set × classifier blocks; expected set lists |
| G-REPRO | H, LOSO, stft, RF and SMO trained twice: max abs difference 0 (scores and both thresholds) |
| G-R2 | deployed H→H = retrained H→H exactly (both designs, both representations, RF and SMO) |
| G-IDENT | identical-label stratum: H→S score = H→H score, max abs difference 0 (LOSO 5,166 rows and training-b 3,350 rows per representation); DL_HS in that stratum = 0 exactly, CI [0, 0], in every block |
| G-A1-KEYS | H→S_full: same keys, folds and labels as H→H; trained on H; H's thresholds |
| G-A1-IDENT | identical-label recordings with no added column: H→S_full = H→H, max abs difference 0 (4,992 rows per representation) |

T_r fallback was needed by 0 recordings (median T_r 104 columns). Simulated shifts achieved median |d| of 2, 5, 10, 21 and
42 columns, i.e. **16, 40, 80, 168 and 336 ms** for f = 0.02, 0.05, 0.1, 0.2 and 0.4; this is identical for every seed. The
SW_half share swapped per seed was 0.503, 0.497, 0.489, 0.486 and 0.502.

## 2. Primary (LOSO, RF, stft, stratified within-source AUROC)

| quantity | value |
|---|---|
| AUROC(H→H) | 0.4413 [0.4025, 0.4788] |
| AUROC(H→S) | 0.4367 [0.3988, 0.4740] |
| **DL_HS = AUROC(H→H) − AUROC(H→S)** | **+0.0046**, 95 % CI [−0.0045, +0.0145], 90 % CI [−0.0031, +0.0126] |
| superiority label | no significant difference |
| equivalence (TOST at ±0.03, 90 % CI) | practically equivalent within ±0.03 |
| overall label | **practically equivalent within ±0.03** |
| pre-registered prediction (DL_HS within ±0.03, 90 % CI) | **confirmed** |

Pre-registered meaning of this outcome: *equivalent* = the real automatic-vs-corrected mismatch on CinC sits inside the
tolerance region. P7B-A1.1 registered that DL_HS is expected near zero by construction, because 90 % of eligible recordings
have identical H and S features.

**Fact recorded without interpretation:** the stratified AUROC of every LOSO arm is below 0.5. H→H is 0.441, with a 95 %
upper bound of 0.479; PF is 0.215. The protocol registered no minimum-discrimination condition, so the labels above are
reported as registered. Per-source and other AUROCs are in section 3.4 and `auroc.csv`.

## 3. Secondaries, in registered order

### 3.1 Reverse direction, within-method and PF comparisons (LOSO, stratified AUROC; 95 % CIs)

| contrast | RF stft | RF wpd | SMO stft | SMO wpd |
|---|---|---|---|---|
| DL_SH = S→S − S→H | +0.0029 [−0.0065, +0.0136] | −0.0041 [−0.0180, +0.0090] | −0.0174 [−0.0338, −0.0038] | −0.0192 [−0.0368, −0.0046] |
| H→H − S→S | +0.0041 [−0.0163, +0.0227] | +0.0088 [−0.0082, +0.0255] | +0.0261 [+0.0104, +0.0457] | +0.0083 [−0.0064, +0.0260] |
| H→H − PF | +0.2259 [+0.1791, +0.2698] | +0.3089 [+0.2624, +0.3540] | +0.0253 [−0.0109, +0.0613] | +0.0852 [+0.0454, +0.1235] |
| H→S − PF | +0.2212 [+0.1762, +0.2654] | +0.3073 [+0.2605, +0.3515] | +0.0052 [−0.0278, +0.0392] | +0.0654 [+0.0278, +0.1021] |
| S→S − PF | +0.2218 [+0.1759, +0.2677] | +0.3002 [+0.2521, +0.3465] | −0.0008 [−0.0335, +0.0304] | +0.0769 [+0.0396, +0.1147] |
| S→H − PF | +0.2189 [+0.1721, +0.2649] | +0.3043 [+0.2554, +0.3514] | +0.0166 [−0.0191, +0.0503] | +0.0961 [+0.0567, +0.1352] |

RF stft cell AUROCs (stratified): H→H 0.4413, H→S 0.4367, S→S 0.4373, S→H 0.4344, PF 0.2155
(`results/figures/p7b_two_by_two.png`).

### 3.2 Label-difference and identical-label strata (LOSO)

The label-difference stratum (288 recordings: 159 normal, 129 abnormal) is inferential under P7B-A1.2.

| | RF stft | RF wpd | SMO stft | SMO wpd |
|---|---|---|---|---|
| DL_HS, label-difference stratum | +0.0372 [−0.0274, +0.0999] | +0.0000 [−0.0658, +0.0648] | +0.0842 [+0.0209, +0.1584] | +0.1023 [+0.0347, +0.1794] |
| DL_HS, identical-label stratum | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |

* RF stft label-difference stratum: 90 % CI [−0.0164, +0.0887]; label **inconclusive**.
* Stratified AUROC within the label-difference stratum (RF stft): H→H 0.5639 [0.4688, 0.6540], H→S 0.5267 [0.4356, 0.6173].
* Within the identical-label stratum: H→H = H→S = 0.4321 [0.3907, 0.4728].

### 3.3 Simulated replication (LOSO, RF, stft, stratified AUROC; seed means of AUROCs)

AUROC(H→H) − AUROC(arm), 95 % CI (`results/figures/p7b_simulated.png`):

| arm | f | achieved shift | R1 (retrained) | R2 (deployed, trained on H) |
|---|---|---|---|---|
| G02 | 0.02 | 16 ms | +0.0166 [+0.0018, +0.0328] | +0.0263 [+0.0135, +0.0395] |
| G05 | 0.05 | 40 ms | +0.0618 [+0.0346, +0.0888] | +0.0655 [+0.0409, +0.0903] |
| G10 | 0.1 | 80 ms | +0.0898 [+0.0551, +0.1223] | +0.0674 [+0.0311, +0.1022] |
| G20 | 0.2 | 168 ms | +0.0139 [−0.0298, +0.0553] | +0.0555 [+0.0143, +0.0963] |
| G40 | 0.4 | 336 ms | +0.0732 [+0.0353, +0.1101] | +0.0514 [+0.0128, +0.0905] |
| SW_sd | — | — | −0.0487 [−0.0725, −0.0245] | −0.0616 [−0.0959, −0.0273] |
| SW_full | — | — | −0.0084 [−0.0563, +0.0346] | −0.0167 [−0.0631, +0.0280] |
| SW_half (seed mean) | — | — | −0.0066 [−0.0342, +0.0199] | −0.0023 [−0.0275, +0.0216] |

For comparison, the real mismatch DL_HS = +0.0046 [−0.0045, +0.0145]. Per-seed values are in `contrasts.csv`
(section "S3 simulated per seed"); R1 G20 per seed ranges from −0.0438 to +0.0874.

**Registered descriptive checks** (`simulated_checks.csv`). The operationalisations were fixed in
`scripts/p7b_analyze.py` before any outcome was computed: point estimates decide, and the CIs of the differences are
reported; (ii) uses the 90 % CI.

| check | result | values |
|---|---|---|
| (i) R1 loss increases from f = 0.02 to f = 0.2 | **does not hold** | difference −0.0027 [−0.0415, +0.0361] |
| (ii) R1 consistent swaps within ±0.03 | **does not hold** | SW_sd −0.0487 (90 % [−0.0686, −0.0287]); SW_full −0.0084 (90 % [−0.0485, +0.0284]) |
| (iii) R1 SW_half exceeds the R1 consistent swaps | **holds** | SW_half − SW_sd +0.0422 [+0.0112, +0.0724]; SW_half − SW_full +0.0018 [−0.0291, +0.0360] |
| (iv) R2 consistent swaps exceed their R1 losses | **does not hold** | SW_sd −0.0128 [−0.0489, +0.0226]; SW_full −0.0083 [−0.0501, +0.0363] |
| (v) R2 ≥ R1 for f ≥ 0.1 | **does not hold** | f = 0.1 −0.0224 [−0.0452, +0.0010]; f = 0.2 +0.0415 [+0.0116, +0.0716]; f = 0.4 −0.0218 [−0.0485, +0.0038] |

### 3.4 Other classifiers, representations and AUROC definitions (descriptive)

DL_HS by block and AUROC definition, 95 % CI:

| AUROC | RF stft | RF wpd | SMO stft | SMO wpd |
|---|---|---|---|---|
| stratified | +0.0046 [−0.0045, +0.0145] | +0.0016 [−0.0086, +0.0125] | +0.0200 [+0.0052, +0.0381] | +0.0198 [+0.0066, +0.0366] |
| pooled | −0.0022 [−0.0076, +0.0028] | +0.0040 [−0.0024, +0.0105] | +0.0051 [−0.0003, +0.0110] | +0.0048 [−0.0005, +0.0105] |
| equal-weight | +0.0291 [+0.0049, +0.0545] | +0.0327 [+0.0058, +0.0617] | +0.0068 [−0.0079, +0.0201] | −0.0017 [−0.0206, +0.0122] |

* RF stft H→H AUROC: pooled 0.2749, equal-weight 0.5339.
* RF stft H→H per source: training-a 0.642, b 0.517, c 0.579, d 0.653, e 0.410, f 0.403.
* Every simulated, PF and stratum contrast for every block and AUROC definition is in `contrasts.csv`.
* Single-class resamples (RF stft): training-c 1 of 2,000 (skipped for its per-source value); 0 for every other source.

### 3.5 P7B-A1.3a: per-source and equal-weight deployment loss (LOSO, RF, stft)

| source | DL_HS, 95 % CI | 90 % CI | label |
|---|---|---|---|
| training-a | +0.0119 [−0.0040, +0.0301] | [−0.0020, +0.0270] | practically equivalent within ±0.03 |
| training-b | −0.0048 [−0.0119, +0.0020] | [−0.0106, +0.0007] | practically equivalent within ±0.03 |
| training-c (descriptive only) | +0.0429 [−0.0625, +0.1696] | [−0.0477, +0.1480] | — (1,999 valid resamples) |
| training-d | +0.0806 [+0.0089, +0.1717] | [+0.0185, +0.1502] | positive deployment loss; a loss ≥ 0.03 is not established |
| training-e | +0.0040 [−0.0072, +0.0158] | [−0.0055, +0.0135] | practically equivalent within ±0.03 |
| training-f | +0.0400 [−0.0171, +0.1077] | [−0.0074, +0.0959] | inconclusive |
| **equal-weight loss** | **+0.0291 [+0.0049, +0.0545]** | [+0.0086, +0.0512] | positive deployment loss; a loss ≥ 0.03 is not established |

### 3.6 P7B-A1.3b: stratified AUROC excluding training-e (LOSO, RF, stft)

DL_HS = +0.0077 [−0.0021, +0.0190], 90 % [−0.0007, +0.0170]; label **practically equivalent within ±0.03**.
AUROC(H→H) 0.5846 and AUROC(H→S) 0.5770 over training-a, b, c, d and f.

### 3.7 P7B-A1.3c: deployment-realistic arm H→S_full and its difference from the primary (LOSO)

There is no directional prediction for this arm (P7B-A1.4).

| RF stft | estimate, 95 % CI | 90 % CI | label |
|---|---|---|---|
| **DL_HSfull = AUROC(H→H) − AUROC(H→S_full)** (stratified) | **+0.0114 [−0.0042, +0.0285]** | [−0.0022, +0.0257] | **practically equivalent within ±0.03** |
| DL_HSfull − DL_HS = AUROC(H→S) − AUROC(H→S_full) (descriptive) | +0.0067 [−0.0062, +0.0207] | — | — |
| equal-weight | +0.0448 [+0.0098, +0.0807] | [+0.0159, +0.0755] | positive deployment loss; a loss ≥ 0.03 is not established |
| excluding training-e | +0.0141 [+0.0010, +0.0292] | [+0.0030, +0.0264] | positive deployment loss; a loss ≥ 0.03 is not established; practically equivalent within ±0.03 |
| training-a | +0.0227 [+0.0030, +0.0455] | [+0.0059, +0.0414] | positive deployment loss; a loss ≥ 0.03 is not established |
| training-b | −0.0088 [−0.0206, +0.0009] | [−0.0181, −0.0006] | practically equivalent within ±0.03 |
| training-c (descriptive only) | +0.0429 [−0.0625, +0.1696] | [−0.0477, +0.1480] | — |
| training-d | +0.1309 [−0.0156, +0.2849] | [+0.0059, +0.2541] | inconclusive |
| training-e | +0.0108 [−0.0084, +0.0313] | [−0.0054, +0.0278] | practically equivalent within ±0.03 |
| training-f | +0.0706 [−0.0219, +0.1703] | [−0.0076, +0.1521] | inconclusive |

* AUROC(H→S_full), stratified: 0.4300 [0.3940, 0.4670].
* Other blocks (stratified DL_HSfull): RF wpd +0.0040 [−0.0149, +0.0222], SMO stft +0.0214 [+0.0031, +0.0403], SMO wpd
  +0.0228 [+0.0075, +0.0404].
* Pre-registered interpretation (P7B-A1.3c): this arm estimates the realistic deployment loss of an automatic-segmenter
  pipeline relative to the hand-corrected one; it is not a pure annotation contrast.

### 3.8 Training-b design (subject-grouped, 5 × 5 folds, scores averaged over repeats; pooled AUROC; subject bootstrap)

| RF stft | estimate, 95 % CI | 90 % CI | label |
|---|---|---|---|
| DL_HS = H→H − H→S | +0.0159 [−0.0032, +0.0377] | [−0.0007, +0.0337] | inconclusive |
| DL_SH = S→S − S→H | −0.0178 [−0.0439, +0.0051] | [−0.0399, +0.0018] | inconclusive |
| H→H − S→S | +0.0308 [+0.0027, +0.0588] | [+0.0082, +0.0536] | positive deployment loss; a loss ≥ 0.03 is not established |
| H→H − PF | −0.0363 [−0.1616, +0.1015] | [−0.1415, +0.0764] | inconclusive |
| H→S − PF | −0.0522 [−0.1744, +0.0852] | [−0.1575, +0.0632] | inconclusive |
| S→S − PF | −0.0671 [−0.1891, +0.0676] | [−0.1725, +0.0486] | inconclusive |
| S→H − PF | −0.0493 [−0.1758, +0.0865] | [−0.1556, +0.0641] | inconclusive |

* The label strings are the locked `p7b_estimands` labels ("deployment loss" wording also for the H→H − S→S and PF rows).
* RF stft AUROCs: H→H 0.4579 [0.3563, 0.5680], S→S 0.4271, PF 0.4942, H→S 0.4420, S→H 0.4449.
* SMO and wpd (descriptive) are in `contrasts.csv` / `auroc.csv`; for example, SMO stft DL_HS −0.0038 [−0.0133, +0.0076].

### 3.9 Sensitivity / specificity at the frozen inner-fold thresholds (descriptive; `threshold_metrics.csv`)

| design | thresholds | H→H sens / spec | H→S | S→S | S→H | H→S_full | PF |
|---|---|---|---|---|---|---|---|
| LOSO, RF stft | thr_spec80 | 0.239 / 0.553 | 0.237 / 0.557 | 0.226 / 0.612 | 0.221 / 0.610 | 0.237 / 0.558 | 0.126 / 0.283 |
| LOSO, RF stft | thr_wacc | 0.516 / 0.050 | 0.518 / 0.050 | 0.521 / 0.050 | 0.519 / 0.050 | 0.516 / 0.050 | 0.516 / 0.050 |
| training-b, RF stft | thr_spec80 | 0.192 / 0.813 | 0.186 / 0.818 | 0.181 / 0.808 | 0.189 / 0.803 | — | 0.148 / 0.824 |

## 4. Reproducibility check

The whole pipeline (`sh scripts/p7b_run_all.sh 12`) was rerun from scratch in a separate copy of the repository: a
`git archive` of `0ae4b76` plus the Phase-7B run scripts, with the same `.venv` and the same `data/external`. It was then
compared under the pre-registered scope (protocol section 7):

* **Result artefacts, byte for byte: 21/21 identical.**
  * the 5 prediction files (`p7b_{loso,trainingb}_{r1,r2}`, `p7b_loso_repro`, all `.csv.gz` written with `gzip -n -9`);
  * the 11 analysis tables;
  * the feature-hash manifest;
  * `p7b_analysis.json` and `p7b_analysis.log`;
  * both figures.
* **Feature files, byte for byte: 78/78 identical.**
* **Run logs, line by line in their original order: 66/66 files identical (7,931 lines).** This covers `p7b_build.log`, the
  5 `run_p7b_*` logs and the 60 WEKA JVM logs. Excluded fields:
  * timing: `[Ns]`, `in Ns`, `fit_s`, `predict_s`;
  * timestamps: the Java logger prefix `Dec 01, 2026 h:mm:ss PM` on the 120 `com.github.fommil.netlib.ARPACK <clinit>`
    lines;
  * absolute paths.

  A first comparison pass that did not yet strip that logger timestamp flagged exactly those lines and nothing else.
* **WEKA timing tables: 3/3 identical** in every column except `fit_s` and `predict_s`.

## 5. Run notes (deviations and events)

1. **Eligible-only folds.** Analyses use the frozen fold tables restricted to the 2,871 eligible recordings (registered
   eligibility). The training-b test folds are therefore smaller than the 97–100 annotated recordings reported in Part 1.
2. **Simulated checks (i)–(v)** were registered without a numerical decision rule. The rule in section 3.3 was written into
   `scripts/p7b_analyze.py` before any outcome was computed.
3. **First analysis run crashed.** The bootstrap worker pool used macOS's default spawn start method, so each worker
   re-imported the script. All gates had passed and been written to `gate.csv`; no outcome number had been computed or
   printed. The pool was switched to the fork context (as in `scripts/p7_analyze.py`) and the analysis was rerun from the
   start; its log replaced the crashed run's log.
4. **T_r and achieved shifts.** The Part-1 protocol figures (median T_r 104 columns; 16/40/80/168/336 ms) were computed
   outside a committed script in Part 1. This run reproduces them from `scripts/p7b_run.py` (`p7b_shift_log.csv`).
5. **Prediction files** are written with `gzip -n -9`. WEKA scratch files under `experiments/p7b_*` are not committed.
