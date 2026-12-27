# PROTOCOL_PHASE7D1 amendment P7D1-A1

Dated 2026-12-25, before the run. **No Phase-7D-1 outcome exists:** no model has been scored or retrained with CinC-seg
labels, on the common support, or on the expert-label support. Governing protocol: `docs/PROTOCOL_PHASE7D1.md` (tag
`protocol-phase7d1-prereg`, lock `configs/protocol_phase7d1_lock.sha256`; both unchanged). New lock:
`configs/protocol_phase7d1_lock_a1.sha256`; tag `protocol-phase7d1-prereg-a1`. Machine-readable:
`configs/protocol_phase7d1_a1.json`; code: `src/ec418/evaluation/p7d_a1.py`. Everything not named here stands.

## 1. CNN AUROC

The primary uses the 7C/7E method: patient scores are averaged over the 5 repeats within each training seed, one AUROC is
computed per seed, and the arm's AUROC is the mean of the five. The version that averages scores over seeds first becomes
the sensitivity analysis, without a label. The wording in the researcher's prompt was an error. The RF, linear model and
contrast have one seed and are not affected.

## 2. Heart-rate range (secondary, 95 % CI, no verdict label)

The two co-primary losses (REF-cs − DEP-cs, RF and CNN) are also reported separately for patients within CinC-seg's range
(≤ 125 bpm) and above it, using the 7E patient-level heart rate. Class counts come first:

| group | patients | Present | Absent | mean column disagreement | median |
|---|---|---|---|---|---|
| ≤ 125 bpm | 736 | 155 | 581 | 0.180 | 0.045 |
| > 125 bpm | 138 | 24 | 114 | 0.492 | 0.608 |

**Stated in advance:** a loss seen only above 125 bpm reflects a segmenter used outside its training range. The upper group has
24 Present patients, so its intervals will be wide.

**Correction.** The original protocol gives 157 patients above 125 bpm and 717 others (disagreement 0.453 and 0.180). Its cut was
60 / 0.4800000000000004 = 124.9999999999999 bpm, so the 19 patients at exactly 125 bpm were counted as above. They are inside
the range (the shortest period searched is 480 ms). The table above replaces those numbers.

## 3. Deployment without exclusions (secondary, 95 % CI, no verdict label)

The primary excludes recordings that CinC-seg cannot support. This removes more Present than Absent recordings: 611.2 → 581.8
Present (−4.8 %) and 2,376.4 → 2,357.8 Absent (−0.8 %) per repeat. A real deployment has no such filter from the original
segmenter. New arm **DEP-all**: the frozen models and thresholds score every recording that is eligible under CinC-seg labels
alone, in the Arm-A window (584.8 Present and 2,366.6 Absent recordings per repeat). Loss = AUROC(REF, all originally eligible
recordings, committed scores) − AUROC(DEP-all), paired by patient on all 874 patients, for the four models. A patient without an
eligible recording gets the model's frozen treatment.

## 4. Choices confirmed by the researcher

- The phase-free arm uses the frozen phase-free models on the common support.
- A result can carry both "loss shown" and "practically equivalent".
- Sensitivity and specificity are reported at both frozen thresholds. Only the RF and the CNN have frozen thresholds; the linear
  model and contrast have none, so they are not part of that analysis.
- The segmenter's fit seed is `crc32("p7d:seg:train")`.

## 5. Disclosed deviation

The first run of `scripts/p7d_00_agreement.py` stopped on its own round-trip check. The fix (the end of a state at the end of a
recording) was not committed, because the commit command failed, and the outputs locked in `protocol-phase7d1-prereg` were
produced by the uncommitted version. This broke the rule to commit each script before its outputs. It was found after tagging.
Two commits followed the tag: `bb92b25` (the fix) and `6d987af` (log of the rerun). The rerun with the committed script
reproduced every locked output byte for byte. The tag was not moved.

## 6. Gates

All gates were checked for the files and entries they name (`scripts/p7d_a1_design.py`, `results/tables/p7d/a1_gate_check.csv`).
Two are made precise because of section 3 and because the original wording named no measure:
- **G-LABELS.** Same audio means: the rebuilt Arm-A RF feature files are byte-identical to the frozen ones, and the CNN encoder-input
  hash of each patient is identical across paired arms (for REF on the full support, also equal to the committed one). Windows,
  folds and thresholds are identical in every arm. Eligible recordings are identical within the cs arms and within the es arms.
- **G-KEYS.** Patients are identical in every contrast. Recordings are identical within the cs arms and within the es arms. DEP-all
  uses other recordings than REF by design, so there only the patients must match.

AI assistance (Claude) was used to write the code and this draft.
