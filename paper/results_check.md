# Check of paper/results.tex (draft of 2026-12-25)

**Numbers:** all correct; none was changed. `tests/test_paper_results.py` ties every number in the Results and in the abstract to
`results/paper/paper_numbers.csv`, rounded once. One value has no row of its own: "median timing difference 0 ms" follows from
`p7d_agree_share_equal` = 64.8 % of matched onsets (`docs/PROTOCOL_PHASE7D1.md:61`).

**Claims to change (wording left as drafted):**

| # | claim | problem | evidence | suggested wording |
|---|---|---|---|---|
| 1 | "retraining no longer recovered the loss" (half exchanged) | too strong | retraining recovered part of it: RF 0.143 to 0.083, CNN 0.356 to 0.067 | "retraining recovered only part of the loss; 0.083 remained for the RF and 0.067 for the CNN" |
| 2 | "Most of the loss came from patients with heart rates above 125 bpm" | too strong: AUROC losses do not add up over groups, and the difference between groups is not shown for the RF | above minus up to 125 bpm (post hoc): RF 0.150 [-0.017, 0.321], CNN 0.146 [0.015, 0.268] | "The estimated loss was much larger in patients above 125 bpm" |
| 3 | 0.175 and 0.155 above 125 bpm | CIs missing; the addendum requires them | RF [0.007, 0.348], CNN [0.028, 0.274] | add the 95 % CIs |
| 4 | "three of them carried about half of the loss" | incomplete | without one (RF) or two (CNN) patients the CI includes 0 (post hoc): [-0.023, 0.293], [-0.006, 0.214] | add this |
| 5 | "fell below their phase-free counterparts, by 0.129 and 0.624" | missing qualifier: this is the exchange of all phases | systole/diastole only: 0.138 and 0.615; half of recordings: 0.079 and 0.228 | "When all phases were exchanged, ..." |
| 6 | "the RF stayed above chance" | true from 30 % on, but incomplete | 30 %: 0.542 [0.505, 0.579]; at 20 % chance is not excluded: 0.522 [0.488, 0.554]; from 10 % on the RF is below its phase-free model | "the RF stayed slightly above chance at 30 % but below its phase-free model" |
| 7 | "Small timing errors affected the two models differently" | too general | at 2 % no difference is shown: 0.010 [-0.000, 0.019] | "From 5 % of the cycle, ..." |
| 8 | "After retraining on the new labels, the CNN reached 0.915" | one-sided | no gain over the original labels is shown: loss -0.008 [-0.030, 0.012]; RF 0.771, loss 0.028 [-0.004, 0.057] | report both models with CIs |
| 9 | CNN loss 0.027 (0.002 to 0.051) | missing qualifier | the lower bound is 0.0015; the audit calls it marginal (`docs/P7D1_ADDENDUM.md`) | "marginal for the CNN" |
| 10 | "The usual problem was therefore a lost heartbeat rhythm" | interpretation, not measured directly | 56 % of recordings differ in under 10 % of frames, 23 % in more than half | "This pattern suggests that the segmenter lost the heartbeat rhythm in some recordings" |
| 11 | "The logistic regression did the same" | missing mark and unclear | AUROC 0.149 [0.112, 0.191]; exploratory; it has no phase-free counterpart of its own | "The exploratory logistic regression also ranked in reverse (0.149)" |
| 12 | "cost little if the classifier was retrained" | too weak | all four RF and CNN losses met the equivalence criterion; the CNN loss for all phases is still above 0 (0.013) | "were practically equivalent to zero" |

**Claims checked and supported:**

- "largely in reverse": CNN 0.154 [0.115, 0.197].
- "The CNN remained above its phase-free counterpart; for the RF this was not established": deployed minus phase-free, 97.5 % CI, CNN
  0.106 [0.056, 0.151], RF 0.023 [-0.032, 0.083].
- "no change in specificity shown": all four 95 % CIs include 0 (from -2.3 to +3.7 points). This is not evidence of no change.
- Segmenter agreement: 22 %, 6 %, 20 %, 0 ms and 1.9 % are correct. They are averages over recordings and the five repeats.
- "Neither loss was shown to exceed 0.03, and neither met our criterion for equivalence".
- "no evidence of a loss" with expert labels: RF -0.008 [-0.035, 0.017], CNN -0.018 [-0.049, 0.012]. This is not equivalence.
