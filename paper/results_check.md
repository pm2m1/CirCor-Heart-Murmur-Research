# Check of the paper text (drafts of 2026-12-25, third version)

**Numbers:** all correct; none was changed. `tests/test_paper_results.py` ties every number in the abstract, Results and Discussion to
`results/paper/paper_numbers.csv`, rounded once. It also checks the shift limits (5 %, 10 %, 20 %), "one in five onsets", "no typical
offset" (64.8 % of matched onsets are equal), and the statements on CIs that include zero.

## Claims to change (wording left as drafted)

| # | where | claim | verdict | evidence | suggested wording |
|---|---|---|---|---|---|
| 1 | Discussion | "The RF, which used other features, fell towards chance instead" | misleading | 16 of its 34 features are the log ratio of systolic to diastolic energy, 16 are systole relative to S1, 2 are entropies (`src/ec418/features/extract.py:59-64`). Why it did not reverse was not tested | "The RF, which combined this contrast with other features, fell towards chance instead; we did not test why" |
| 2 | Introduction | "To our knowledge, no heart-sound study has" | not verified | our literature search "supports no 'first' or 'only' claim" (`docs/P7_LITERATURE_LEDGER.md`) | keep only after a targeted search, or: "We found no heart-sound study that has" |
| 3 | Introduction | "reversed phase labels in a random half of the recordings" | to confirm by the author | the author's note says a random half of the *annotations*; if labels were reversed within recordings, "recordings" is wrong | "in a random half of the annotations", unless the paper says recordings |
| 4 | Results 3.4 | "The difference between the groups was not shown for the RF" | missing qualifier | correct (0.150 [-0.017, 0.321]), but post hoc (audit) | "In a check made afterwards, the difference ..." |
| 5 | Results 3.4 | AUROC 0.771 and 0.915 after retraining | missing qualifier | loss: RF 0.028 [-0.004, 0.057], CNN -0.008 [-0.030, 0.012]; equivalence not tested | "..., with no loss shown" |
| 6 | Results 3.4 | "Systole and diastole were exchanged in 4.5 % of frames" | missing qualifier | mean over recordings | "in 4.5 % of frames on average" |
| 7 | Figure 2 caption | "a few of these drove its result" | slightly stronger than the abstract ("were influential") | `docs/P7D1_ADDENDUM.md`, M2 | "a few of these were influential" |

## Supported

- **Abstract:** all statements. With the CIs above 125 bpm, "marginally" and "a few of them were influential" it now carries the
  qualifier required by `docs/P7D1_ADDENDUM.md`, section 1.
- **Results:** equivalence after retraining; "largely in reverse"; the shift limits; "was shown to be below"; the segmenter
  agreement; the phase-free comparisons; the influential patients; sensitivity and specificity; expert labels.
- **Discussion:** the reversal of the CNN and the logistic regression ("appear to" is the right strength); "does not require a deep
  network"; "modest"; "few recordings were mostly exchanged"; missed murmurs; CinC 2016 confounding; "unresolved".
