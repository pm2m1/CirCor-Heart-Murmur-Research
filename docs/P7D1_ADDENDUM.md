# P7D1_ADDENDUM: corrections to P7D1_RESULTS after the independent audit

**Date:** 2026-12-25. **Applies to:** `docs/P7D1_RESULTS.md` (commit `3164aae`, tag `phase7d1-results`). **Audit:**
`docs/P7D1_AUDIT.md` (commit `17e62f1`).

The audit is accepted in full. **No result, table, lock or tag is changed.** `docs/P7D1_RESULTS.md` keeps its text; the only
change to it is a link to this addendum at the top. Where this addendum differs from `docs/P7D1_RESULTS.md`, this addendum
applies.

The audit found no critical issue. All 445 values of the result tables, both co-primary labels, both "below phase-free"
decisions and the A1 counts were reproduced. The corrections below concern interpretation, two disclosures and nine
rounded numbers. Numbers quoted here come from `docs/P7D1_AUDIT.md`. Its heart-rate, stratum and influence analyses are post
hoc and were not registered.

## 1. Required qualifier for the registered meaning

The registered meaning "A real segmenter change harms both models. The deployment warning does not rest on simulation alone"
**must always carry the heart-rate and few-patients qualifier**: in the abstract, the papers, figure captions and any summary.
It must never be quoted alone.

Required wording, or an equivalent that keeps every element:

> A real segmenter change (CinC-seg, trained on CinC 2016) reduced the AUROC of both frozen models on CirCor: RF 0.045
> [97.5 % CI 0.008, 0.079], CNN 0.027 [0.002, 0.051]. The loss was concentrated in the 138 patients whose heart rate is above
> 125 bpm, which CinC-seg cannot represent: RF 0.175 [95 % CI 0.007, 0.348], CNN 0.155 [0.028, 0.274], with 24 murmur
> patients. In the 736 patients within its range it was not shown: RF 0.025 [−0.002, 0.050], CNN 0.009 [−0.009, 0.028].
>
> The loss above 125 bpm rests on few patients. Three of its 24 murmur patients carry about half of it, and removing one (RF)
> or two (CNN) patients makes its interval include 0 (post hoc). The CNN's overall loss is marginal: its 97.5 % lower bound
> is 0.0015.

Two numbers in this wording were corrected after the tag `phase7d1-closed`: the CNN 97.5 % upper bound (0.052 → 0.051) and the
CNN lower bound above 125 bpm (0.027 → 0.028); both had been rounded twice.

The registered meaning therefore says that a real segmenter change *can* harm both models. It does not show harm from a
change within the new segmenter's heart-rate range, and it is not evidence that every segmenter change is harmful.

## 2. Major findings and corrected wording

**M1. The CNN co-primary loss is marginal.**
- **The numbers.** The label "loss shown" is correct under the registered rule and stable to Monte Carlo error: with 10,000
  resamples and 5 seeds the 97.5 % lower bound is 0.0016 to 0.0022. But it rests on a bound of about 0.002 AUROC.
  - 0.6 % of the registered resamples give a loss ≤ 0, against the 1.25 % that the rule allows.
  - At the registered size of 2,000 resamples, 6 of 200 other seeds give a lower bound below 0.
  - The unlabelled seed-averaged versions have 97.5 % lower bounds of 0.0006 (common support) and −0.0009 (no exclusions).
- **Corrected wording** for section 2 and the main result: "The CNN loss is shown by the registered rule, but its 97.5 %
  lower bound (0.0015) is close to 0. The label is stable with 10,000 resamples. It is a marginal result."

**M2. Most of the loss lies above 125 bpm and rests on few patients.** All post hoc.
- **Group difference.** Loss above 125 bpm minus loss within: RF 0.150 [−0.017, 0.321], CNN 0.146 [0.015, 0.268].
- **Not explained by age, campaign or recording count.** Children only: RF 0.178 above vs 0.016 within; CNN 0.152 vs 0.006.
- **Influence.** Three of the 24 murmur patients above 125 bpm carry 56 % (RF) and 52 % (CNN) of the loss there.
  - Removing the most influential one gives RF 0.141 [−0.023, 0.293]. Removing two gives CNN 0.106 [−0.006, 0.214].
  - Five patients (3 with a murmur) have a measured heart rate above 154.9 bpm, the lowest upper limit of the original
    CirCor segmenter. Without them the loss above 125 bpm is RF 0.142 [−0.026, 0.294] and CNN 0.095 [−0.022, 0.200].
- **Corrected wording.** In the main result and section 4.8, add after "but not in patients within the range": "The loss above
  125 bpm rests on few patients; it is no longer shown when one (RF) or two (CNN) patients are removed (post hoc)."
- **Section 6.** Section 1 of this addendum applies.

**M3. The analysis-timing disclosure (section 7) was inaccurate.**
- **Replaced text.** "before any CNN gate had finished" and "The CNN scores did not exist then".
- **Corrected text:** "When `scripts/p7d_analyze.py` was committed (`8b845e6`, 02:57:50), the CNN gate G-FROZEN had passed
  (02:57:01). Sixteen of the 250 CNN inference files were on disk (written 02:57:17–02:57:38):
  `data/interim/p7d/cnn_infer/REF_j*_r0_k*.csv.gz`, which hold REF-cs and DEP-cs scores of repeat 0."
- **What still holds.** No performance value had been computed or displayed: the RF and linear logs print only gate lines and
  row counts. The analysis script and run code are unchanged after `8b845e6` and `0c74aaf`, and the decision rules were
  locked at `protocol-phase7d1-prereg`.

## 3. Correction to the disclosure in A1, section 5

A1 names only the agreement script as rerun after the tag `protocol-phase7d1-prereg`. Two more scripts were rerun then, after
the agreement rerun: **`scripts/p7d_00_forecast.py`** (log rewritten 02:49:45) and **`scripts/p7d_00_describe.py`** (log
rewritten 02:49:46). Their outputs are byte-identical to the locked ones, and their log contents are unchanged in git. A1
itself is locked and keeps its text; this section completes its disclosure.

## 4. Minor findings

**m1. Nine numbers in `docs/P7D1_RESULTS.md` were rounded twice.** Each is a 4-decimal value of `p7d_analyze.log` ending in
5, rounded again to 3 decimals. Correct values:

| section | item | was | correct |
|---|---|---|---|
| 4.5 | RF `thr_spec80`, specificity change | 0.013 | 0.014 |
| 4.5 | RF `thr_wacc`, sensitivity DEP-cs | 0.529 | 0.528 |
| 4.5 | CNN `thr_wacc`, sensitivity DEP-cs | 0.702 | 0.701 |
| 4.7 | lowest tertile, RF loss upper bound | 0.057 | 0.056 |
| 4.7 | highest tertile, RF loss lower bound | 0.037 | 0.038 |
| 4.7 | unmatched onsets, Present | 0.138 | 0.139 |
| 4.8 | above 125 bpm, RF REF-cs | 0.756 | 0.755 |
| 4.8 | above 125 bpm, CNN loss lower bound | 0.027 | 0.028 |
| 5 | RF expert-label loss, upper bound | 0.018 | 0.017 |

The disagreement above the original cut in the protocol and in A1, section 2, is 0.452, not 0.453.

**m2. Encoder-input hash.**
- **The problem.** The CNN column `input_sha256` hashes the pooling masks and the variant name, so it differs between paired
  arms by design.
- **Corrected wording for G-LABELS** (section 1): "CNN: encoder-input hashes (`frames_sha256`) identical across the cs arms,
  across the es arms, and to the committed ones on the full support."

**m3. The heart-rate measure comes from the original segmenter.**
- **What it is.** The 7E patient heart rate is the median complete-cycle length of the CirCor segmenter's labels, in 8 ms
  steps. That quantisation put 19 patients at exactly 125 bpm, and the measure is bounded by the segmenter's own range (at
  most 159.6 bpm).
- **The 125 bpm limit is both a training-data property and an implementation choice.** The pre-registered segmenter code sets
  the heart-period search to the 1st–99th percentile of the training recordings. On the mostly adult CinC data (median
  70 bpm; 5 of 787 recordings above 125 bpm) that percentile is exactly 0.48 s.
- **The CirCor segmenter has the same kind of limit.** Its search range is 0.380–0.387 to 0.91–0.96 s across the 25 outer
  models (about 155–158 bpm upper, 62.5–66 bpm lower), not "about 0.38–0.92 s" as the protocol states.
- **Corrected wording** for "CinC-seg cannot represent heart rates above 125 bpm": "CinC-seg's heart-period search cannot
  return a rate above 125 bpm."

**m4. Disclosure in A1.** See section 3.

**m5. Section 4.2.**
- **Replaced text.** "For the CNN, retraining recovers the loss".
- **Corrected text:** "For the CNN, the retrained model is better than the deployed one (0.035 [0.016, 0.057]). Its own loss
  against REF-cs, −0.008 [−0.030, 0.012], is consistent with full recovery, but no equivalence was tested."

**m6. CNN scores on identical support are not bit-identical.** Where the common support equals the full support, REF-cs
reproduces the committed CNN scores within 2.0 × 10⁻⁷ (inside the registered 10⁻⁶ tolerance). For the RF, linear model and
contrast they are exact. No number changes.

## 5. What stands

- Every registered label, every table value and the A1 counts.
- The expert-label result is a null result: no evidence of loss. It is not equivalence (audit, section 5).
- CinC-seg used no CirCor data, and the paired arms differ only in labels (audit, section 2).
