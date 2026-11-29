# P5_AUDIT — independent audit of the Phase-5 results

**Date:** 2026-11-29. **Audited:** branch `phase5-timing` at commit `e42eb6c` (tag **`phase5-results`**), governing
protocol `docs/PROTOCOL_V4_PREREG.md` with amendments P5-A1 and P5-A2 (tag `protocol-v4-prereg-a2`, commit `1023ac6`,
lock `configs/protocol_v4_lock_a2.sha256`).

**Scope.** `docs/PROTOCOL_V4_PREREG.md` (including P5-A1 and P5-A2) and `configs/protocol_v4.json` against
`scripts/p5_run.py`, `scripts/p5_analyze.py`, `src/ec418/features/phase_shift.py` and `tests/test_p5_shift.py`, line by
line: arm definitions, shift generator and seed strings, order of shift and mask, eligibility rule, joint bootstrap (no
averaging of scores across seeds), CI levels and decision labels; reproduction of all analysis outputs; lock-file
hashes against the tags.

**Outcome: clean.** No finding changes any reported number or label.

* **Locks.** The four locked files match `configs/protocol_v4_lock.sha256`, `_lock_a1.sha256` and `_lock_a2.sha256` at
  tags `protocol-v4-prereg`, `protocol-v4-prereg-a1` and `protocol-v4-prereg-a2`; the lock files are unchanged since
  their tags; the locked files and `scripts/p5_run.py` are unchanged between `protocol-v4-prereg-a2` and `e42eb6c`;
  the remote tags point to `20709c0`, `7244ee2` and `1023ac6`.
* **Byte-for-byte reproduction.** `scripts/p5_analyze.py`, re-run in a clean `git archive` copy of `e42eb6c`, reproduced
  all seven analysis tables (`results/tables/p5/{gate,auroc,primary,secondary,agreement,phase_counts_summary,
  support_audit_summary}.csv`), `results/logs/p5_analysis.json`, `results/figures/p5_primary.png` and the printed
  log (`results/logs/p5_analysis.log`) byte-for-byte.
* **Independent re-derivation of Δ̄ and its CIs.** A separately written subject bootstrap (same joint resamples, seed 2,
  2,000 resamples; B scores averaged over repeats within a seed only) gives Δ̄ = 0.157754, 95 % CI [0.116969, 0.199368],
  90 % CI [0.123462, 0.192997] (RF, stft), identical to `primary.csv`.
* **Recomputation of all 375,875 offsets.** d_r (seed string `p5:{seed}:{rec_id}`) and d'_r (`p5s:{seed}:{rec_id}`)
  were recomputed with an independent implementation for every row of `shift_log.csv`: all equal, all within
  [0.2·T, 0.8·T] (resp. T'), no fallbacks.
* **Protocol conformance.** Shift (or rotation) before the mask, then the statistics (`p5_run.py:163–178`); selection
  code identical to G2; Arm A with the coverage minimum, B_k and S_k via `aligned_stats` only where A has features, C
  pooled over labels {1, 2, 4} (P5-A1); S_k keeps S2 and unlabelled columns fixed. One joint subject bootstrap per
  (classifier, representation) for all arms; 2.5/97.5 and 5/95 percentiles; superiority and equivalence rules as in
  section 1.4, including the boundary cases. P5-A1 subset: 9 patients excluded (strict version 28), recounted
  independently. G-A inputs: no missing values, no duplicate keys, identical y. Folds file sha256 starts `c4aa74c7`.

## Superseded text in the locked pre-registration

**`docs/PROTOCOL_V4_PREREG.md:63–65` (Arm C support = labels {1, 2, 3, 4}) is superseded by P5-A1 item 2**: Arm C uses
only the columns Arm A uses (labels 1, 2, 4; S2 excluded). The code (`phase_shift.pooled_features`,
`ARM_A_LABELS = (1, 2, 4)`), `configs/protocol_v4.json` (`arms.C.labels`) and the results follow P5-A1. The locked file is
not edited; this note is the record.

## Findings

Line numbers refer to the audited commit `e42eb6c`. "Locked" = one of the four files in the lock; these are not
edited (that would need a new amendment and lock) and are resolved by this record.

| # | file:line | finding | effect | resolution |
|---|---|---|---|---|
| 1 | `docs/PROTOCOL_V4_PREREG.md:196` (locked), `scripts/p5_run.py:3–4`, `scripts/p5_analyze.py:3` | "Every parameter is read from `configs/protocol_v4.json`" is not literally true. Hard-coded: HSMM seeds `1000r + 10k (+i+1)` (`p5_run.py:106,109`; JSON `:24` describes them only in words); preprocessing and wavelet constants `4000, 25.0, 900.0`, `"db4"`, depth 4 (`p5_run.py:186–187`); feature-name prefixes (`p5_run.py:66`); the `"p5s"` tag (`p5_run.py:172`; defaults `phase_shift.py:93,98`, locked); build-log path (`p5_run.py:246`, instead of JSON `:201`); `.gz` suffix (`p5_analyze.py:256`); folds hash (JSON `:15`) never checked by the scripts. | none on results (every value equals G2 and the JSON) | locked parts (PREREG `:196`, JSON `:24`, `phase_shift.py:93,98`): documented here. Fixed in commit `48625f6`: build-log path, large-log (`.gz`) rule and folds-hash check now come from the JSON; prefixes and the `"p5s"` tag are checked against the JSON at startup; docstrings corrected. **Left as they are, deliberately:** the HSMM seed formula and the preprocessing/wavelet constants (they equal `scripts/p3_g2_run.py` and the JSON's descriptions; gates G1 and G-A confirm the pipeline is G2's). |
| 2 | `docs/P5_RESULTS.md:93–94` | "The counts are identical for stft and wpd" holds for the below-minimum counts among recordings with A features (the summary). Row by row, the pass/fail flags differ in 14 rows, all without A features; the per-phase column counts differ in 20,037 of 75,175 rows, 19,818 of them with A features (STFT NaN edge columns), without changing any pass/fail flag there. | none on results (wording) | fixed in `docs/P5_RESULTS.md` (wording only; same commit as this file). The audit report's original phrasing of this finding was ambiguous; the counts above were re-checked on 2026-11-29. |
| 3 | `configs/protocol_v4.json:157` (locked) vs `docs/PROTOCOL_V4_PREREG.md:125` (locked) | label text ">=" vs "≥". | none on results (label not triggered) | documented here (and in `P5_RESULTS.md`, deviation 3). |
| 4 | `docs/PROTOCOL_V4_PREREG.md:63–65` (locked) | original Arm C definition on labels {1, 2, 3, 4}, without a "superseded" marker. | none on results (code follows P5-A1) | documented here: superseded by P5-A1 item 2 (section above). |
| 5 | `docs/PROTOCOL_V4_PREREG.md:91` (locked); `scripts/p5_run.py:152` | "the E4q selection mask is identical in A, B_k and C" held because one variable is used, but was not checked; the line predates S_k. | none on results | locked text: documented here (the invariant applies to S_k as well). Fixed in commit `48625f6`: explicit per-recording check that A, every B_k, every S_k and C use the same mask object, that the mask is unmodified and that A's labels equal lab0 under it. |
| 6 | `configs/protocol_v4.json:142` (locked) | `bootstrap.joint` lists "A, all B_k and C" and omits S_k, although S_k uses the same resamples (P5-A2). | none on results | documented here. |
| 7 | `src/ec418/features/phase_shift.py:17–18, 132` (locked) | docstrings omit S_k from the eligibility sentence and call `aligned_stats` "for Arm B_k only" (S_k uses it too). | none on results | documented here. |
| 8 | `scripts/p5_run.py:166–218, 237` | invariants checked with `assert` (disabled by `python -O`; the build did not use `-O`); `invariants_pass=True` hard-coded. | none on results | fixed in commit `48625f6`: every check raises `RuntimeError`; `invariants_pass` is computed from the checks; the build log records the number of checks per fold. |
| 9 | `scripts/p5_analyze.py:261`; `scripts/p5_run.py:208` | `S_support_identical_to_A` compared column counts, not sets; the set comparison was only the build assertion. | none on results | fixed in commit `48625f6`: the build compares the column sets in every (recording, representation, seed) row (hard failure) and logs the number compared; the analysis requires that every support-audit row was compared and every fold passed, in addition to equal counts. |
| 10 | `scripts/p5_analyze.py:57–63` | gate G-A: `max()` skips missing values; equal row counts do not exclude duplicate keys; y not compared. | none on results (checked in the data: none occurs) | fixed in commit `48625f6`: G-A fails on any missing value, any duplicate key and any y mismatch (gate.csv layout unchanged). |
| 11 | `scripts/p5_analyze.py:47` | an empty governing-commit string would be written if `git` failed. | none on results (`1023ac6…` written) | fixed in commit `48625f6`: fails unless the tag resolves to a 40-hex commit. |
| 12 | `scripts/p5_analyze.py:107` | `np.percentile` here vs `nanpercentile` in `subject_bootstrap`. | none on results (no missing values) | fixed in commit `48625f6`: any missing or non-finite bootstrap value is a hard failure. |
| 13 | `scripts/p5_analyze.py:145–146` | the format of the overall label when superiority and equivalence both apply ("; "-joined) is not specified by the protocol. | none on results (not triggered) | documented here; unchanged. |
| 14 | `scripts/p5_run.py:248, 250` | log tables rounded to 6 significant digits; agreement means are computed from rounded values (< 1e-6). T_r exact. | none on results (< 1e-6, descriptive) | documented here; unchanged (changing it would change the committed tables). |
| 15 | `scripts/p5_run.py:159` | `is124` assigned, never used. | none | fixed in commit `48625f6` (removed). |
| 16 | `tests/test_p5_shift.py:165` (locked) | comment inside a loop it does not describe; no test that S offsets differ across seeds (not required by the protocol). | none | documented here. |
| 17 | `scripts/p5_run.py`, `scripts/p5_analyze.py` | not in any lock file (the protocol locks four files). `p5_run.py` was committed at the a2 tag and unchanged until `e42eb6c`; `p5_analyze.py` was written after a2, as Part 2 allows. | none | documented here. The results at `phase5-results` were produced by those versions; the post-results hardening (commit `48625f6`) is verified below to reproduce them. |
| 18 | `results/tables/p5/auroc.csv` | arm AUROC CIs use the joint resamples (seed 2); G2's single-arm CIs used seed 1. | none (pre-registered) | documented here and in `P5_RESULTS.md`, deviation 4. |
| 19 | audit report (chat), not a repository file | the lowest leave-one-seed-out 95 % lower bound was quoted as 0.105; it is 0.1048. | none (`P5_RESULTS.md:47` correctly says ≥ 0.104) | documented here. |

## Post-results hardening (commit `48625f6`) and its verification

Changed: `scripts/p5_run.py` and `scripts/p5_analyze.py` only (findings 1, 5, 8–12, 15). No locked file, no
parameter, no protocol choice changed.

Verification (2026-11-29). The hardened build (`NPROC=10 scripts/p5_run.py 0,1,2,3,4`) and analysis were run in a
clean `git archive` copy with the hardened scripts (raw data and caches symlinked from the working tree), then the analysis was
re-run in the working tree:

* build: 0 G1 differences, `invariants_pass` true in all 25 folds (5,402,780 explicit checks; S/A support column sets
  compared in all 751,750 support-audit rows), no fallbacks;
* **byte-identical to tag `phase5-results`:** `results/tables/p5/shift_log.csv`, `phase_counts.csv`,
  `support_audit.csv.gz` (the build now applies the large-log rule itself with `gzip -n -9`), all 600 feature files
  under `data/interim/p5/features/` (24 sets × 25 folds), the seven analysis tables, `results/logs/p5_analysis.json`,
  `results/figures/p5_primary.png` and `results/logs/p5_analysis.log`;
* `results/logs/p5_build_folds.csv` and `results/logs/p5_build.log` were regenerated: two new columns
  (`n_invariant_checks`, `n_S_support_set_compared`, read by the analysis) and new timings (`seconds`); every other
  column is identical;
* freeze checks: `results/v1_freeze/MANIFEST_v1.sha256` 52/52 OK, `results/final_freeze/MANIFEST_final.sha256`
  311/311 OK; `pytest`: 98 passed.

The reported results remain those at tag `phase5-results` (commit `e42eb6c`); the hardening changes no number.
