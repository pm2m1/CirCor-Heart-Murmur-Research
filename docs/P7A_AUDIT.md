# P7A_AUDIT — independent audit of Phase 7A and post-results provenance fixes

**Date:** 2026-12-01. **Branch:** `phase7-reliability`. **Audited state:** `1b3345d`, tagged **`phase7a-results`** (tag
object `835eb55`) after the audit. **Governing protocol:** `docs/PROTOCOL_PHASE7A.md` + amendment P7A-A1, tag
`protocol-phase7a-prereg-a1` (`380a3ce`). Locked files were not edited; everything below is either documentation or a
change to unlocked code.

## Scope

An independent review of `docs/PROTOCOL_PHASE7A.md` (with P7A-A1), `configs/protocol_phase7a.json`, both lock files,
`docs/P7_AUDIT.md`, `docs/P7A_RESULTS.md`, `scripts/p7_run.py`, `scripts/p7_weka_cross.py`, `scripts/p7_analyze.py`, the
Phase-7A entries of `scripts/06_run_patient_level_weka.py`, `src/ec418/features/convention_mix_p7.py` and
`src/ec418/evaluation/p7_estimands.py`. Read-only; nothing was modified or committed during the audit.

## Outcome

**Clean.** No finding changes a number, a label, the primary conclusion or any gate result.

Verified:
* **Locks:** `configs/protocol_phase7a_lock.sha256` 5/5 at `protocol-phase7a-prereg` (`1ef72a6`);
  `configs/protocol_phase7a_lock_a1.sha256` 6/6 at `protocol-phase7a-prereg-a1` and at HEAD (the original lock's 2
  mismatches at HEAD are the files P7A-A1 superseded); the prereg tag is an ancestor of the A1 tag; no locked file changed
  after A1; the first Phase-7 feature file was created after the A1 tag commit.
* **Byte-for-byte reproduction:** `scripts/p7_analyze.py` rerun in a clean `git archive` copy reproduced all 10 tables,
  `results/logs/p7_analysis.json`, `results/logs/p7_analysis.log` and `results/figures/p7_dose_response.png`.
* **Dose assignment (recomputed without project code):** u = `default_rng(crc32("p6h:{seed}:{rec_id}")).random()` and all
  swap flags (u < p) match `results/tables/p7/mix_log.csv` in all 75,175 rows; u distinct per seed; subsets nested
  0 ⊂ 0.1 ⊂ … ⊂ 1; dose 0.5 = Phase-6 SW_half flags in all 75,175 rows.
* **Family mappings on the real files:** in all 2,500 F and D mixture files (25 folds × 2 representations × 50 sets) every
  row equals the Phase-6 `SW_full` (F) or `SW_sd` (D) row if u < p and the Phase-6 A row otherwise (0 mismatches); PF has
  34 `<rep>PF_` columns and A's missingness; all 2,700 on-disk P7 feature files match `p7_feature_hashes.sha256`.
* **Endpoints (independent rank AUROC and resampling loop):** primary MD_F, replication D_F(0.5) and trapezoid ID_F equal
  the committed estimates and 95 %/90 % bounds within 1e-16; IL, H, G, MD (F and D) and every curve point within 3e-17;
  label consistent (95 % lower 0.0499 > 0.03; 90 % CI not inside ±0.03).
* **Code vs protocol:** swap before mask; Arm-A eligibility; D support = A; PF construction and invariance check; R2 uses
  A's model and A's thresholds; scores averaged over repeats only, seed-level AUROCs averaged; joint subject bootstrap
  (2,000, seed 2); amended primary, trapezoid secondary, replication, hump/growth summaries and labels as registered.
* **G-KEYS fix (deviation 1):** correct, and the failed first run computed no AUROC (it exits at the gate before the wide
  table or bootstrap; its log holds only gate rows; every outcome table and the figure were first created after it).
* pytest 125 passed; freeze manifests 52/52 and 311/311; every curve value, CI, simultaneous band and PF contrast in
  `P7A_RESULTS.md` matches the tables to rounding.

## Findings

Line numbers refer to the audited state (`phase7a-results`) unless stated.

| # | file:line | finding | effect | resolution |
|---|---|---|---|---|
| 1 | `docs/PROTOCOL_PHASE7A.md:64`; `configs/protocol_phase7a.json:72` | States "minimum \|u − p\| 2.9e-9 … 6.9e-4". | Wording only; the no-ties conclusion holds. | **Erratum (locked files not edited):** the correct minimum \|u − p\| over all seeds and intermediate doses is **1.6e-5** (1.57e-5, seed 101, p = 0.75; the per-seed, per-dose minima range from 1.6e-5 to 6.9e-4), not 2.9e-9; **2.9e-9 is the smallest gap between two u values** (seed 505; `results/logs/p7_dose_design.json`). The no-ties conclusion is unchanged (u values distinct for every seed; no u equals a dose). |
| 2 | `scripts/06_run_patient_level_weka.py:68` (claim at `docs/PROTOCOL_PHASE7A.md:180`, `docs/P7A_RESULTS.md:24`); `results/logs/run_p7_r1.log:1` | The R1 runner read the Phase-7A JSON without verifying the lock ("verified by every Phase-7A script" was not true for it); the R1 set list came from a scratch file and the command was not recorded. | None: the JSON was unchanged (lock verified by `p7_run.py` before and at HEAD after). | Lock check added before the JSON is read (`06_…:69–73` now). The scratch file still existed and is committed unchanged as `experiments/p7_r1/set_list.txt` (sha256 `ab9df661…3a61`; 102 sets, identical to the set names and the order in `run_p7_r1.log`). Exact R1 command below. |
| 3 | `scripts/p7_analyze.py:81–82` | Gate "invariants+G-PF" only checked `n_invariant_checks > 0`; the build's exit status and the feature-hash manifest were not verified by the analysis. | None (build log `exit 0`; manifest 2,700/2,700 verified in the audit). | `p7_analyze.py:66–76` now requires the last line of `results/logs/p7_build.log` to be `exit 0` and every file in `p7_feature_hashes.sha256` (2,700 expected) to match on disk, before any gate or outcome; result in `results/tables/p7/gate_build_checks.csv`; silent on success, so the tagged log is unchanged. |
| 4 | `docs/PROTOCOL_PHASE7A.md:155` vs `scripts/p7_analyze.py:293–295` | Protocol: AUROC(set) − AUROC(PF) "for A and every set"; the analysis reported seed means per dose (an undocumented narrowing). | Secondary, descriptive only. | Committed seed-mean table `pf_contrasts.csv` unchanged. **Post-audit descriptive** table for every seed-level set (A, F and D at every dose and seed, R1 and R2; same joint resamples): `results/tables/p7/pf_contrasts_per_seed.csv` (424 rows; `p7_analyze.py:317–325`, written after the tagged outputs). |
| 5 | `scripts/p7_analyze.py:95` (commit `c99e4c9`); `docs/P7A_RESULTS.md:163`, `:173` | The pre-fix analysis script was never committed (`c99e4c9` holds the fixed line); the saved failed-run log and gate table are copies (timestamps = copy time). "0 of 408 blocks differ" and the 874-patient statement came from inline checks without a committed script or output (project rule 6). | None. | The pre-fix line was `r_ = ref_keys.assign(clf=cl)` (reference with both classifiers, 8,740 rows); recorded here. `scripts/p7_check_keys.py` → `results/tables/p7/check_keys.csv` regenerates "0 of 408 blocks differ" (and 408 of 408 differing under the original reference); `scripts/p7_check_patients.py` → `results/tables/p7/check_patients.csv` regenerates the 874-patient statement (stft and wpd; 4 patient-repeat combinations without an eligible outer-test recording: patient 68269, repeats 0–3). Both cited in `P7A_RESULTS.md`. |

**Code nits**

| file:line | nit | resolution |
|---|---|---|
| `scripts/p7_run.py:70` | G1 tolerance 1e-8 hard-coded. | Parsed from `configs/protocol_phase7a.json` `gates.G1` (`p7_run.py:71–73`; the locked JSON has no numeric field). |
| `scripts/p7_analyze.py:198` | Primary weights `[0.25] * 4` hard-coded; JSON `estimands.primary.weights` not read. | Read from the JSON and checked against the primary doses (`p7_analyze.py:38–40, 215`). |
| `scripts/p7_analyze.py:63` | Unused argument `exact` in `compare`. | Removed. |
| `scripts/p7_run.py:228` | An empty PF support would raise `ValueError` instead of the protocol's `RuntimeError`. | Wrapped as `RuntimeError` (`p7_run.py:229–234`). |
| `configs/protocol_phase7a.json:135` | `gate_only_not_weka` lists `P7A`, but `P7A` is run in R2 as the G-R2 test arm (it is not run in R1). | Documented only (locked file). |

## Exact Phase-7A commands

```
NPROC=10 .venv/bin/python scripts/p7_run.py 0,1,2,3,4 > results/logs/p7_build.log 2>&1; echo "exit $?" >> results/logs/p7_build.log
export PATH="/opt/homebrew/opt/openjdk@21/bin:$PATH"
.venv/bin/python scripts/06_run_patient_level_weka.py p7_r1 "$(cat experiments/p7_r1/set_list.txt)" RF,SMO 8 > results/logs/run_p7_r1.log 2>&1; echo "exit $?" >> results/logs/run_p7_r1.log
.venv/bin/python scripts/p7_weka_cross.py 8 > results/logs/run_p7_r2.log 2>&1; echo "exit $?" >> results/logs/run_p7_r2.log
.venv/bin/python scripts/p7_analyze.py > results/logs/p7_analysis.log 2>&1; echo "exit $?" >> results/logs/p7_analysis.log
```
The original R1 run read the same set list from a scratch copy (`$(cat <scratchpad>/p7_r1_sets.txt)`, identical bytes).

## Verification of the post-results changes

All post-results changes touch unlocked code only. Each affected step was rerun and compared with the tagged outputs
(`git show phase7a-results:<path>`); the tagged files in the repository were not overwritten.

**Analysis (rerun in place with the modified `scripts/p7_analyze.py`):** all 10 tables
(`results/tables/p7/{gate,auroc,contrasts,curves,per_seed,pf_contrasts,threshold_metrics,calibration,coverage,pair_types}.csv`),
`results/logs/p7_analysis.json`, `results/figures/p7_dose_response.png` and the analysis log (`results/logs/p7_analysis.log`)
are **byte-identical** to the tag. New outputs: `gate_build_checks.csv` (build log `exit 0`; 2,700/2,700 feature hashes
match) and `pf_contrasts_per_seed.csv` (424 rows).

**Build, R1 and R2 (rerun in a temporary copy made with `git archive HEAD`, with the modified `p7_run.py`,
`06_run_patient_level_weka.py` and `p7_analyze.py` copied in, `PYTHONPATH` set to the copy's `src`, data read through
symlinks, outputs written inside the copy; commands as above, R1 with `experiments/p7_r1/set_list.txt`):** byte-identical
to the tag: all 2,700 P7 feature files (0 mismatches against the committed `p7_feature_hashes.sha256`),
`results/tables/p7/mix_log.csv`, `support_audit.csv`, `gate_bytes.csv`, `p7_feature_hashes.sha256`,
`results/predictions/p7_r1_predictions.csv` and `p7_r2_predictions.csv`.

**Files that differ (21 run logs and timing tables, non-substantive; accepted by the researcher; the tagged versions are kept
and were not overwritten or recommitted):**

| tagged file | differing fields | identical |
|---|---|---|
| `results/logs/p7_build_folds.csv` | `seconds` column (wall-clock per fold) | all other columns |
| `results/logs/p7_build.log` | per-fold `seconds` values in the printed table | every other line and value |
| `results/logs/run_p7_r1.log` | line `WEKA: 20400 jobs in 965s` (tagged: `923s`) | every other line |
| `results/logs/run_p7_r2.log` | line `WEKA: 5100 jobs in 428s` (tagged: `452s`) | every other line |
| `results/tables/p7_r1_weka_timing.csv` | `fit_s`, `predict_s` | all other columns (set, classifier, part, row counts) |
| `results/logs/weka_p7_r1_jvm{0..7}.log`, `results/logs/weka_p7_r2_jvm{0..7}.log` (16 files) | line 1 (the `java -cp …` command with the copy's absolute path), JVM startup timestamp lines (e.g. `Dec 01, 2026 3:42:03 AM com.github.fommil.netlib.ARPACK <clinit>`), `fit_s=` / `predict_s=` values | every other line in all 16 files (job order, job names, train/test row counts, status) |

Freeze manifests 52/52 and 311/311; pytest 125 passed.

**Incident during the rerun (no effect on any result).** The first wait loop for the copy rerun waited until
`results/logs/run_p7_r2.log` in the copy ended with `exit`. The copy already contained the committed log from
`git archive`, so the loop returned while the build was still running, and a first comparison compared committed files with
themselves. This was noticed because the copy's build log was empty and the WEKA timings equalled the tagged ones exactly;
that comparison was discarded. The comparison reported above was made only after (i) the rerun's own process (the shell
running build → R1 → R2) had exited, (ii) every compared file in the copy had a modification time after the rerun started
(build outputs 03:36, R1 03:58, R2 04:08; start 03:28), and (iii) the run logs showed the rerun's own timings (965 s and 428 s,
not the tagged 923 s and 452 s).

## Reproducibility scope

* **Result artefacts must reproduce byte-for-byte:** feature files and their hash manifest, mix log and support audit,
  prediction files, analysis tables, the analysis JSON, figures and the analysis log.
* **Run logs and timing tables are checked line by line with timing, timestamp and absolute-path fields excluded**
  (build-fold `seconds`, WEKA wall-clock totals, `fit_s` / `predict_s`, JVM startup timestamps, `java -cp` paths).
* **From Phase 7B on, this scope is pre-registered in each protocol.**
