# Check of the paper text (drafts of 2026-12-25, fourth version)

**Numbers:** all correct; none was changed. `tests/test_paper_results.py` ties every number in the abstract, Results and Discussion to
`results/paper/paper_numbers.csv`, rounded once. It also checks the shift limits (5 %, 10 %, 20 %), "one in five onsets", "no typical
offset" (64.8 % of matched onsets are equal), and the statements on CIs that include zero.

## Claims

All seven points of the third check were applied on 2026-12-25 (Discussion: RF features; Introduction: "annotations", "We found no
heart-sound study that has"; Results 3.4: group difference "checked afterwards", "on average", "with no loss shown"; Figure 2 caption).

Notes on the current wording:
- "with no loss shown" after retraining: correct (RF 0.028 [-0.004, 0.057], CNN -0.008 [-0.030, 0.012]). Equivalence was not tested.
- "We found no heart-sound study that has" rests on a limited search (`docs/P7_LITERATURE_LEDGER.md`).
- 3.4 was shortened: "rather than shifting or exchanging labels" was removed; the numbers before it still show this.

## Supported

- **Abstract:** all statements. With the CIs above 125 bpm, "marginally" and "a few of them were influential" it now carries the
  qualifier required by `docs/P7D1_ADDENDUM.md`, section 1.
- **Results:** equivalence after retraining; "largely in reverse"; the shift limits; "was shown to be below"; the segmenter
  agreement; the phase-free comparisons; the influential patients; sensitivity and specificity; expert labels.
- **Discussion:** the reversal of the CNN and the logistic regression ("appear to" is the right strength); "does not require a deep
  network"; "modest"; "few recordings were mostly exchanged"; missed murmurs; CinC 2016 confounding; "unresolved".

## Added on 2026-12-25

- **Discussion, contrast alone 0.86:** correct (0.861 [0.822, 0.897], `auc_contrast_correct`, exploratory). It is the mean over the 32
  log-mel bands of systole minus diastole, with nothing fitted.
- **Abstract:** AUROC defined; pairs are RF then CNN. "0.01 with retraining" holds for both models (0.008 and 0.013).
- **Table 1:** * marks the values whose status is "computed after results"; the logistic regression is labelled exploratory.
- **Acknowledgements:** the text is the author's own wording. What it says about the author's part was not checked here.
