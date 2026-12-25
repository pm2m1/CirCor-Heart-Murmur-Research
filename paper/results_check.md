# Check of the paper text (drafts of 2026-12-25, second version)

**Numbers:** all correct; none was changed. `tests/test_paper_results.py` ties every number in the abstract, Results and Discussion to
`results/paper/paper_numbers.csv`, rounded once. "Median timing difference 0 ms" has no row of its own; it follows from
`p7d_agree_share_equal` = 64.8 % of matched onsets.

## Claims to change (wording left as drafted)

| # | where | claim | verdict | evidence | suggested wording |
|---|---|---|---|---|---|
| 1 | Introduction | "To our knowledge, ... has not been measured for heart sounds" | too strong for now | Oliveira 2022 was read as an abstract only; `docs/P7_LITERATURE_LEDGER.md` says our search "supports no 'first' or 'only' claim" | read Oliveira first, or: "We found no study that separates ..." |
| 2 | Introduction | "How large a timing error can it tolerate?" | not answered in the text | CNN loss practically equivalent to zero up to 5 % (`e5_cnn_largest_equivalent_f`); RF below phase-free from 10 %, CNN from 20 % | add these three values to 3.3 |
| 3 | Results 3.3 | "the RF stayed just above chance" from 30 % onwards | wrong beyond 30 % | 0.542 at 30 %, but 0.644 at 40 % and 0.648 at 50 %; at 20 % chance is not excluded (0.522 [0.488, 0.554]) | "the RF stayed above chance (0.542 at 30 %, 0.505 to 0.579) but below its phase-free model" |
| 4 | Results 3.4 | "The losses were larger in the 138 patients ..." | too strong for the RF | difference between groups (post hoc): RF 0.150 [-0.017, 0.321], CNN 0.146 [0.015, 0.268] | "The estimated losses were larger ..." |
| 5 | Results 3.4 | "leaving out one of them for the RF, or two for the CNN" | missing qualifier | these are the most influential patients, not any patients (`docs/P7D1_ADDENDUM.md`, M2) | "leaving out the most influential one for the RF, or two for the CNN" |
| 6 | Results 3.4 | AUROC 0.771 and 0.915 after retraining | missing qualifier | loss against the original labels: RF 0.028 [-0.004, 0.057], CNN -0.008 [-0.030, 0.012] | add "no loss was shown, but equivalence was not tested" |
| 7 | Results 3.4 | "no evidence of a loss" with expert labels | missing qualifier | RF -0.008 [-0.035, 0.017], CNN -0.018 [-0.049, 0.012] | add "this does not show equivalence" |
| 8 | Abstract | segmenter result | incomplete for the addendum | section 1 requires the CIs above 125 bpm ([0.007, 0.348], [0.028, 0.274]), the influence of one or two patients and the marginal CNN loss, or an equivalent | at least: "but this estimate rests on a few of only 24 patients with a murmur" |
| 9 | Abstract | "compared ... with matched phase-free models" | result missing | phase-free AUROC 0.73 and 0.78 | add "against 0.73 and 0.78 without phase information" |
| 10 | Discussion | "This agrees with measurement-error theory" | too strong | see `paper/citation_check.md` | "This is in line with ..." |
| 11 | Discussion | "a model that relies on it ranks patients backwards" | missing qualifier | only the CNN and the linear model reversed; the RF fell to 0.606 [0.564, 0.651] | add "The RF fell towards chance instead" |
| 12 | Discussion | "matched the CNN" | missing qualifier | no difference shown: 0.004 [-0.012, 0.020]; exploratory | "performed similarly to the CNN" |
| 13 | Discussion | "At the fixed thresholds the cost was missed murmurs, not false alarms" | too strong | no change in specificity shown; that is not evidence of none | "... missed murmurs; no increase in false alarms was shown" |
| 14 | Discussion | "exchanges were rare" | missing qualifier | exchange of most systole and diastole in 1.9 % of recordings; 4.5 % of all frames were exchanged between the two | "exchanges of most of a recording were rare" |
| 15 | Discussion | CinC 2016: "the classes there could be separated by differences between recording sources" | imprecise | features identified the source (AUROC 0.95 to 1.00) and class was tied to source, so models did not transfer between sources; post hoc (`docs/P7B_DIAGNOSTICS.md:169-245`) | "but there the class was confounded with the recording source" |

## Supported

- Abstract: "Up to 125 bpm ... no loss was shown"; "0.01 with retraining" (RF 0.008, CNN 0.013).
- Results 3.2: equivalence after retraining; "largely in reverse"; "retraining recovered only part of the loss".
- Results 3.3: "From a shift of 5 %"; the CNN and the logistic regression in reverse from 30 %.
- Results 3.4: segmenter agreement; "This pattern suggests ..."; "close to zero"; the phase-free comparisons; sensitivity and specificity.
- Discussion: "worse than ignoring the phases"; murmurs raise systolic relative to diastolic energy (that contrast alone reaches
  0.861, exploratory); "does not depend on a deep network"; time or fraction of the cycle "unresolved" (E2 inconclusive, RF only).
