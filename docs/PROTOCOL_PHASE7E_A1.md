# PROTOCOL_PHASE7E amendment P7E-A1: gate G-CODEPATH

Timestamp: 2026-12-24, after the run approval and before any Phase-7E build, fit, score or AUROC existed. Governing
protocol: `docs/PROTOCOL_PHASE7E.md` (tag `protocol-phase7e-prereg`, lock `configs/protocol_phase7e_lock.sha256`; both
unchanged). New lock: `configs/protocol_phase7e_lock_a1.sha256`; tag `protocol-phase7e-prereg-a1`. From this tag on, every
Phase-7E script verifies the A1 lock.

## Reason

Gate G-CODEPATH (section 7 of the protocol; JSON `gates.G-CODEPATH`) required the new shift-arm code to rebuild the
Phase-6 `P6G05k*_stft` feature files "byte-identical to `results/tables/p7/p6_feature_reference.sha256`". That reference
never contained the G sets: it holds only P6A, P6SWsd, P6SWfull and P6SWhalf (400 lines). No other committed file holds
hashes of the CirCor `P6G05k*` feature files (`results/tables/p7b/p7b_feature_hashes.sha256` covers Phase-7B CinC-2016
features only). The gate could therefore not be checked as written. This was found when the run started, after the lock
and the frozen-input manifest were verified and before any Phase-7E outcome existed.

**No analysis, arm, seed, level, estimand or decision rule changes.** Only G-CODEPATH is replaced.

## Replacement gate G-CODEPATH (all parts must pass)

1. **Byte identity with the Phase-6 files on disk.** The Phase-7E build code (`scripts/p7e_build.py`), given the Phase-6
   seed strings, rebuilds `P6G05k{101,202,303,404,505}_stft` for all 25 folds (125 files) and `P6G40k303_stft` for all
   25 folds (25 files). Each must be byte-identical to the Phase-6 file in `data/interim/p6/features/r{r}_f{k}/`. The
   SHA-256 of those 150 on-disk files were recorded in `configs/protocol_phase7e_inputs_a1.sha256` before the
   comparison and are part of the A1 lock.
2. **Tie to committed outputs (G05).** One rebuilt G05 set per seed, each on a different fold, is retrained with the Phase-6
   R1 procedure (`scripts/06_run_patient_level_weka.py` ARFF layout, outer and 3 inner pairs, inner-fold thresholds):
   k101 on (r0, f0), k202 on (r1, f1), k303 on (r2, f2), k404 on (r3, f3), k505 on (r4, f4). For RF and SMO, the outer
   scores and both thresholds (`thr_spec80`, `thr_wacc`) must equal the committed `results/predictions/p6_r1_predictions.csv`
   rows of that set, classifier, repeat and fold exactly (bound by patient ID).
3. **Large shift (f = 0.4).** `P6G40k303_stft` (part 1) is retrained the same way on (r4, f0) and must reproduce the
   committed scores and thresholds exactly.
4. **Committed reference sets.** The same build writes `P6A_stft` and `P6SWsd_stft` for all 25 folds; each must match
   `results/tables/p7/p6_feature_reference.sha256` (50 entries).

## Other gates (checked before this amendment was locked)

Every other registered gate was checked for the files, entries and functions it names. All exist and can be checked as
written:
- G-LOCK, G-FROZEN (823 files) and G-FOLDS: verified.
- G1: the 25 `results/logs/e4_models/r*_f*.json` files exist.
- G-LABELS: the 7C fold cache and the Phase-6 shift log exist and were checked in Part 1.
- G-KEYS: checkable from the prediction tables.
- G-R2ZERO: committed Phase-6 R1 `P6A_stft` rows exist, and Phase-6 R2 already holds the zero-shift row
  (`train_set = set = P6A_stft`).
- G-REPRO: needs no frozen input.
- G-E5: `results/predictions/p7c_predictions.csv.gz` holds arms `REF` and `R2_G005` with `input_sha256`, and
  `results/tables/p7c/checkpoint_hashes.sha256` holds the state SHA-256 of all 375 REF checkpoints.
- G-FLOOR: the `R1:A` RF stft row of `results/tables/p6/auroc.csv` exists.
- Named functions: `ec418.weka.rowbind` is a module; `ec418.deep.bind`, `subject_bootstrap`,
  `p7_estimands.calibration`, `phase_shift_p6.onsets` / `match_onsets`, `lr_hsmm.state_probabilities` and
  `phase_shift.phase_counts` all exist.

## Descriptive additions requested with the run approval (recorded here for completeness; not part of this amendment's change)

Labelled "added after lock, before any 7E outcome" wherever reported:
- E1 leakage test 1 repeated without the two heart-rate signals (q3, q4): set `P7EQnoHR_stft`. Descriptive; it does not
  change the registered verdict.
- E1 leakage test 2: Present and Absent patient counts of the high-agreement evaluation set are reported before its AUROC.
