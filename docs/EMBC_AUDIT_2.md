# EMBC_AUDIT_2: second independent audit of `paper_embc/`

**Date:** 2026-12-27. **Audited:** branch `paper-embc` at `7f22db7`; `paper_embc/main.pdf` built 2026-12-27 10:07:56.
No other file was changed. Sections 1 to 13 were written before `docs/EMBC_AUDIT.md` was opened. I had, however, seen git log
subject lines and lines of `AI_USE.md` that give the earlier audit's tally ("one critical, eight major") and say that its C1
concerned the window selector. Section 14 is the comparison. After opening it I
changed only two wordings above (the seed ranges in M2 and section 5) and one pointer in section 9.

**Method.** New code in a temporary folder, with no project imports: own rank AUROC, own union-find for linked individuals, own
bootstrap (2,000 resamples of individuals, seed 2 as registered, repeated with seed 7919). Inputs were `results/predictions/*`,
`results/tables/p7d/agreement_rows.csv.gz`, the raw CirCor files and `configs/`. `paper_numbers.csv` was not used as evidence;
I only looked up the shift sizes in ms and the status labels in it. No model was retrained.

## 1. Verdict

| severity | count |
|---|---|
| critical | 0 |
| major | 9 |
| minor | 16 |

**The numbers are right; the problems are what is said about them and what is left out.** Every AUROC, loss, gain and interval
that I recomputed equals the printed value at three decimals, and no individual is in both training and test data. The weakest parts are the replacement-segmenter
claims (M1 to M4, M7) and the CinC 2016 sentences (M5, M6).

## 2. Critical findings

None. I found no wrong printed result, no leakage, and no protocol committed after its results.

## 3. Major findings

**M1. The abstract omits that no loss was shown within the segmenter's heart-rate range.**
- `abstract.tex:1` gives the overall losses, then only "Estimated losses were larger above the replacement segmenter's heart rate
  limit, although only 24 patients in this group had murmurs."
- For the 736 of 874 patients at or below 125 bpm the losses are RF 0.0248 [-0.0019, 0.0503] and CNN 0.0088 [-0.0090, 0.0280].
  This is in `results.tex:15` but not in the abstract.
- The project's own rule is broken. `docs/P7D1_ADDENDUM.md:18` says the result "must always carry the heart-rate and few-patients
  qualifier" in the abstract, in wording "that keeps every element". The within-range result is one of those elements.
- An abstract-only reader will conclude that a segmenter change harms patients in general. The data do not show that.

**M2. The CNN headline loss depends on one patient, and the paper does not say so.**
- Without patient 84690 (murmur present, 156 bpm) the CNN loss falls from 0.0269 to 0.0230. Its 97.5% lower bound becomes
  -0.00002 with the registered seed, and -0.00015 to -0.00135 with five other seeds. It fails the registered "loss shown" rule.
- The RF result survives the same check (lower bound 0.0073 without patient 50790; 0.0016 without three patients).
- `results.tex:12` says only that the limit is "close to zero" (it is 0.0015). `results.tex:15` reports an influence check, but
  only for the subgroup above 125 bpm. The abstract gives no caution about the CNN interval.
- My check is post hoc and picks the most influential patient, so it measures fragility and is not a new test.

**M3. The conclusion that retraining helped "only for the CNN" is not tested.**
- `discussion.tex:15`: retraining "showed benefit after segmenter replacement only for the CNN".
- Recovery is CNN 0.0351 [0.0162, 0.0570] and RF 0.0169 [-0.0034, 0.0380]. The difference is 0.0182 [-0.0070, 0.0449], which
  includes 0. One interval excluding zero and the other not is not evidence of a difference between the models.
- `results.tex:13` is worded correctly ("no clear benefit for the RF"); the Conclusion is stronger than the Results.

**M4. The retrained RF still has a sizeable estimated loss, and it is not printed.**
- `results.tex:13`: after retraining, "no loss shown in either model". Only AUROCs (0.771, 0.915) are given.
- The RF loss after retraining is 0.0277 [-0.0036, 0.0568], or 62% of the 0.0446 lost without retraining. Its 90% interval is
  [0.0022, 0.0532], so it is not practically equivalent. For the CNN it is -0.0082 [-0.0298, 0.0117].
- "No loss shown" gives both models the same verdict although the RF estimate is close to the 0.03 margin. The RF reference on
  these patients (0.7988) is not given either.

**M5. "Neither ... showed a clear performance loss" on CinC 2016 is selective.** `discussion.tex:12`. Recomputed from
`results/predictions/p7b_loso_r{1,2}_predictions.csv.gz` (own bootstrap, 1,000 resamples; they agree with `docs/P7B_RESULTS.md`):

| RF, stft, loss against hand-corrected labels | weighted by pairs (registered primary) | equal weight per source |
|---|---|---|
| automatic labels | 0.0046 [-0.0041, 0.0146] | **0.0291 [0.0042, 0.0577]** |
| automatic labels, their own full coverage | 0.0114 [-0.0041, 0.0285] | **0.0448 [0.0106, 0.0832]** |
| 5% shift, retrained | **0.0618 [0.0357, 0.0890]** | **0.0823 [0.0279, 0.1347]** |
| 5% shift, not retrained | **0.0655 [0.0416, 0.0903]** | **0.0789 [0.0310, 0.1208]** |

- The sentence holds for the registered primary only. Under equal weighting, a registered secondary, replacing the labels does show
  a loss. The SVM also shows one: 0.0200 [0.0054, 0.0394].
- The timing-shift losses, which *do* replicate on CinC 2016, are not mentioned.
- The primary was expected to be near zero by construction: 90% of recordings have identical features under both label sets
  (`docs/P7B_RESULTS.md:64-65`).
- The project itself concluded that these results "do not test annotation-method fragility" (`docs/P7B_DIAGNOSTICS.md:260-261`).
  The paper uses them as a null result without saying this.
- The systole-diastole exchange *improved* AUROC (loss -0.0487 [-0.0721, -0.0255] retrained; -0.0616 [-0.0948, -0.0292] not
  retrained). That is a symptom of a model that does not work, not evidence of tolerance.

**M6. "The RF performed below chance on unseen recording sources" is too general.** `discussion.tex:12`.
- The pair-weighted AUROC is 0.441 [0.403, 0.481], but training-e supplies 81.9% of the pairs.
- Per source: a 0.642, b 0.517, c 0.579, d 0.653, e 0.410, f 0.403. Four of six are above 0.5; only for e is the whole interval
  below 0.5 (0.366 to 0.460). The equal-weight mean is 0.534 [0.475, 0.595].
- Accurate content would be: below chance overall, driven by one source.

**M7. The replacement test keeps a component that depends on the original segmenter, and this is not disclosed.**
- The window selector's sixth feature is `hsmm_max_state_prob`, the state confidence of the original segmenter
  (`src/ec418/segmentation/spans.py:30-31, 84-88`). The Phase 7D-1 replacement arms reuse the original windows
  (`docs/PROTOCOL_PHASE7D1.md:107, 154`).
- `methods.tex:7, 14` says the windows were fixed, but not that they were chosen partly with the segmenter that was "replaced".
  A real replacement would change that input too, so the experiment is a label replacement inside the old system's windows.
  Neither the limitations nor the advice to developers (`discussion.tex:9`) says so. The direction of the bias is unknown.

**M8. The CNN is an ensemble of three models, and Methods does not say so.**
- For each outer fold and seed, three CNNs are trained, each on two of three inner folds, and their test scores are averaged
  (`scripts/p7c_run.py`, `job()`, loops over `range(3)`; 2,250 fits in `results/tables/p7c/fits.csv`).
- `methods.tex:9, 21` describes one CNN "trained with five random seeds". The RF is one model fitted to the whole outer training set.
- This affects reproducibility and every RF-CNN comparison: architecture, ensembling and training-set size differ together. The
  thresholds were also chosen on single-model scores and applied to three-model averages.

**M9. The paper withholds the one result that bears on why the RF did not reverse.**
- `discussion.tex:5`: "We did not investigate why the RF was less susceptible to ranking reversal." `methods.tex:11` says SVM
  results "are available in the repository" without saying what they show.
- They show that an SVM on **the same 68 features** reverses: full exchange without retraining gives AUROC 0.241, against 0.606 for
  the RF (wavelet features: 0.247 and 0.581; `results/predictions/p6_r2_predictions.csv`). The difference therefore comes from the
  classifier, not the features, and "RF" does not stand for hand-made phase features in general.

## 4. Minor findings

1. **Coverage rule not stated.** A recording needs at least 10 S1, 40 systole and 40 diastole columns (`src/ec418/deep/frames.py:37`).
   2,987.6 of 3,007 recordings per repeat qualify. One patient has none in 4 of 5 repeats and gets the training prevalence as score.
2. **Denominator of the 4.8% and 0.8% not stated** (`methods.tex:16`). It is the eligible recordings per repeat, not the 3,007.
3. **Cutoff timing is true but incomplete** (`methods.tex:30`). The 125 bpm split was added in amendment A1 (`89d3151`, 02:53) after
   label disagreement by heart rate had been seen (`5293b21`, 02:46). No classifier result existed. The original protocol's cut
   misplaced the 19 patients at exactly 125 bpm (157/717 instead of 138/736).
4. **One-segmenter design.** The limit comes from the replacement's training data (shortest period 480 ms). The above-limit loss is a
   foreseeable out-of-range failure of one segmenter; the paper gives the limit but not this reading.
5. **Asterisk rule is hard to follow.** Linear is starred in Table I but not in `results.tex:3, 6, 9`, `discussion.tex:5` or Fig. 2.
   The logic (starred = difference computed outside a protocol; unstarred = registered in Phase 7E) is not explained, and Methods
   says the Linear performance was known beforehand.
6. **"Recovered 0.035" exceeds the 0.027 that was lost.** It is the retrained minus not-retrained difference and needs that definition.
7. **Retraining did not help after a 5% shift**: difference RF 0.0074 [-0.0150, 0.0287], CNN 0.0014 [-0.0052, 0.0081]. The
   Conclusion lists where retraining helped but omits this case.
8. **After mixed exchange the retrained RF is not shown to beat ignoring phases** (-0.0179 [-0.0629, 0.0284] against phase-free);
   the CNN does (0.0614 [0.0406, 0.0822]). Not reported.
9. **"The CNN tolerated small timing errors better"** (abstract) is supported at 5% (0.0698 [0.0365, 0.1007]) and 10%, not at 2%
   (0.0095 [-0.0003, 0.0192]).
10. **Multiplicity** is handled only for the two co-primary losses. All other intervals are uncorrected, which the paper does not say.
11. **"Fig. 2" top axis** has an unlabelled tick at 0.02, so the 2% result in `results.tex:9` cannot be read from the figure.
12. **Acknowledgment names "ChatGPT (OpenAI)" without a model**; the EMBC 2027 rule is to name "the specific AI tool/model used".
13. **"Correct wording" understates `AI_USE.md`,** which records sentences rewritten or written by Claude. The file says they were later
    replaced by the author. I cannot verify authorship.
14. **AI-run audits are not mentioned** in the Acknowledgment, although `AI_USE.md` cites `docs/EMBC_AUDIT.md` as the reason for a revision.
15. **Undefined terms and mixed spelling** (section 11).
16. **"Zhou and Deng studied ... segmenter replacement using a fixed classifier"** (`introduction.tex:6`): the fixed classifier is
    confirmed for timing errors only (section 8).

## 5. Task 1: numbers

**All printed model results match; 0 mismatches.** Values are point [interval], seed 2. With seed 7919 the bounds move
slightly (most in the group above 125 bpm, by about 0.01), and no printed conclusion about 0 changes.

| file:line | quantity | recomputed |
|---|---|---|
| `results.tex:3` | RF, CNN AUROC | 0.7995 [0.7567, 0.8413]; 0.9067 [0.8698, 0.9376] |
| `results.tex:3` | gain over phase-free | 0.0648 [0.0149, 0.1133]; 0.1283 [0.0898, 0.1655] |
| `results.tex:3` | Linear; CNN minus Linear | 0.9023; 0.0044 [-0.0122, 0.0196] |
| `results.tex:6` | below phase-free, full exchange | 0.1288 [0.0749, 0.1812]; 0.6240 [0.5516, 0.6948] |
| `results.tex:6` | CNN, Linear AUROC, full exchange | 0.1544; 0.1494 |
| `results.tex:9` | 5% shift, not retrained | 0.0807 [0.0470, 0.1130]; 0.0109 [0.0036, 0.0183] |
| `results.tex:9` | 10% shift, RF minus CNN | 0.0986 [0.0581, 0.1406] |
| `results.tex:9` | 5% shift, retrained | 0.0733 [0.0420, 0.1039]; 0.0096 [0.0013, 0.0178] |
| `results.tex:12` | replacement, 97.5% | 0.0446 [0.0084, 0.0788]; 0.0269 [0.0015, 0.0515] |
| `results.tex:13` | retrained AUROC | 0.7711; 0.9154 |
| `results.tex:13` | recovery | CNN 0.0351 [0.0162, 0.0570]; RF 0.0169 [-0.0034, 0.0380] |
| `results.tex:15` | up to 125 bpm | 0.0248 [-0.0019, 0.0503]; 0.0088 [-0.0090, 0.0280] |
| `results.tex:15` | above 125 bpm | 0.1747 [0.0068, 0.3480]; 0.1548 [0.0275, 0.2737] |
| `discussion.tex:5` | contrast alone; minus RF | 0.8614; 0.0619 [0.0268, 0.0971] |

- **Table I:** all 18 cells and their intervals match (`table_swaps.tex:12-26`).
- **Shift statements** (`results.tex:9`): equivalence holds for RF at 2% (90% CI 0.0024 to 0.0184) and CNN at 5% (0.0049 to 0.0170), not
  at the next level. AUROC is below phase-free from 10% (RF, upper limit -0.0277) and 20% (CNN, -0.0472), not at 5% and 10%. At 30%
  the upper AUROC limit is 0.354 (CNN) and 0.410 (Linear); the RF stays above 0.5 on average at every level (minimum 0.522 at 20%).
- **Sensitivity** (`results.tex:13`): RF -9.7 and -8.9 points, CNN -6.8 and -9.9; specificity +1.4, +1.7, -0.5, -0.1. "7 to 10" is
  correct after rounding.
- **Disagreement** (`results.tex:12, 15`): mean 22.2%, median 5.7%, more than half exchanged 1.93%; 18.0% up to and 49.2% above 125 bpm.
- **Influence** (`results.tex:15`): RF without one patient 0.1411 [-0.0175, 0.2968]; CNN without one 0.1270 [0.0110, 0.2363], without
  two 0.1057 [-0.0116, 0.2180]. As stated.
- **Post hoc group difference:** RF 0.1500 [-0.0170, 0.3212]; CNN 0.1459 [0.0153, 0.2681]. As stated.
- **Expert labels:** RF -0.0083 [-0.0347, 0.0175]; CNN -0.0183 [-0.0494, 0.0118]. As stated.
- **Counts** (`methods.tex:4, 16`), from raw files: 942 entries, 3,163 recordings, 68 Unknown, 874 (179/695), 3,007, 816; 838 patients;
  736 and 138, with 155 and 24 murmurs; 787 training recordings. All match.
- **55,585 parameters:** 49,376 + 6,209. Match.

## 6. Task 2: Methods against code and locked configurations

| item | verdict | evidence |
|---|---|---|
| Window selector (`methods.tex:7`) | correct, incomplete | Top-k one-second windows per recording, k = training annotated fraction (`p7c_build.py:105-109, 176`). That fraction is 0.527 to 0.565 over the outer models (mean 0.549); the share kept per recording is 0.536 on average (0.43 to 0.60), so "approximately 55%" holds. See M7 for the omission. |
| RF features (`methods.tex:9`) | correct | 16 systole/S1, 16 systole/diastole, 2 entropies; median and maximum give 68 (`src/ec418/features/extract.py`); 300 trees. |
| 4.8% and 0.8% | correct | 611.2 to 581.8 murmur recordings (4.81%), 2,376.4 to 2,357.8 others (0.78%). Losses without exclusions: 0.0449 and 0.0267. |
| Seed pairing (`methods.tex:25`) | correct | CNN seeds 1 to 5 map one to one to label seeds 101 to 505 (`p7c_run.py`, `KJ`), also in the Phase 7E predictions. |
| 125 bpm timing (`methods.tex:30`) | correct, incomplete | Minor 3. |
| CNN training (`methods.tex:9, 21`) | settings correct, ensemble missing | M8. |
| Phase-free models | correct | CNN 55,581 against 55,585 parameters; RF 68 features in both; S2 included. |
| Equivalence rule (`methods.tex:28`) | correct | 90% in 7C and 7E, 95% in 7D-1 (`PROTOCOL_PHASE7D1.md:128`). |
| Averaging, bootstrap, thresholds | correct | My independent implementation gives the printed values. |
| Coverage rule and imputed score | missing | Minor 1. |

The latest amendment lock of phases V4, V5, 7A, 7B, 7C, 7D-1 and 7E verifies against the current files. My script could not parse the
three older lock files of phases 1 to 3, so those are unchecked.

## 7. Task 3: claims

| claim | verdict |
|---|---|
| Abstract: replacement reduced AUROC in both models | supported by the registered rule; **too strong as presented** (M1, M2) |
| Abstract: losses larger above the limit | supported as an estimate; tested difference only for the CNN, post hoc |
| Abstract: both "almost fully recovered" after consistent exchange | supported (equivalent within 0.03); the CNN keeps a small loss, 0.013 [0.005, 0.022] |
| Abstract: losses remained after half exchange | supported |
| Abstract: CNN tolerated small timing errors better | supported at 5% and 10% (minor 9) |
| Results: "no loss shown in either model" after retraining | literally true, **misleading for the RF** (M4) |
| Conclusion: benefit "only for the CNN" | **too strong** (M3) |
| Discussion: contrast 0.861 "higher than the RF" | supported, 0.062 [0.027, 0.097] |
| Discussion: most murmurs are systolic | supported by the raw files (178 of 179); no citation or number given |
| Discussion: exchange reverses the contrast and "may explain" reversal | supported as a hypothesis |
| Discussion: smaller losses "may reflect" label agreement | plausible, untested, worded as such |
| CinC 2016: no clear loss | **too strong** (M5) |
| CinC 2016: below chance on unseen sources | **too strong** (M6) |
| Recommendations to developers | reasonable advice; the heart-rate part rests on 24 murmur patients |

## 8. Task 6: sources

Bibliographic details of all 12 entries match their records; no invented reference.

| ref | opened | citing sentence |
|---|---|---|
| [1] Springer | abstract | correct |
| [2] Oliveira 2022 | abstract; full text not accessible to me | Heart-rate errors worse than exchanges: correct (RF 8% against 4.6%, SVM 6% against 1.9%). "Mixed ... with retraining" is supported only by the project's note of the full text (`docs/P7_LITERATURE_LEDGER.md:25`). |
| [3] Zhou and Deng | full text, searched, not read line by line | Timing errors with a frozen classifier: correct (their section 3.5). For their segmenter comparison I found no statement that the classifier was fixed. **Not confirmed.** |
| [4] Sareshwala | accepted manuscript | correct (omission training against masking) |
| [5] CirCor paper | abstract | correct |
| [6] CirCor dataset | page | correct: 2014 and 2015, 0 to 21 years, 60%, review board, consent |
| [7] PhysioNet | DOI record only (publisher page returned 503) | details correct |
| [8] WEKA | library and index records | correct |
| [9] CinC 2016 | abstract | correct |
| [10] Pajouheshnia | abstract | correct; it also reports that constant structural error leaves the AUC unchanged, which the paper does not mention |
| [11] Luijken | abstract | correct |
| [12] McDonald | full text | correct: search range 30 to 180 bpm instead of 30 to 120 |

Records for [1], [2], [5] and [9] to [12] are from PubMed: [1](https://doi.org/10.1109/TBME.2015.2475278),
[2](https://doi.org/10.1109/EMBC48229.2022.9871111), [5](https://doi.org/10.1109/JBHI.2021.3137048),
[9](https://doi.org/10.1088/0967-3334/37/12/2181), [10](https://doi.org/10.1016/j.jclinepi.2018.09.001),
[11](https://doi.org/10.1002/sim.8183), [12](https://doi.org/10.1371/journal.pdig.0000436).

## 9. Tasks 4 and 5: protocols, asterisks, leakage

**Protocol before results: yes in every phase, by local commit times.**

| phase | last protocol commit | results commit |
|---|---|---|
| 5 | `1023ac6` 11-29 19:44 | `e42eb6c` 11-29 20:01 |
| 6 | `f9af829` 11-30 21:13 | `7358d75` 11-30 21:51 |
| 7A | `380a3ce` 12-01 02:28 | `1b3345d` 12-01 03:10 |
| 7B | `0ae4b76` 12-01 14:05 | `a93741a` 12-01 15:04 |
| 7C | `475fea1` 12-24 05:30 | `f5c70c6` 12-24 15:37 |
| 7E | `30fad23` 12-24 21:04 | `9a84da6` 12-24 21:36 |
| 7D-1 | `89d3151` 12-25 02:53 | `3164aae` 12-25 04:39 |

Limits of this evidence:
- Commit times are set by the author's computer. History was rewritten once, on 10-29, before these phases (`docs/HISTORY_REWRITE.md`).
  Section 14 adds GitHub's own push times.
- In 7A and 7B the run scripts were committed in the same minute as the results. `scripts/p7e_e5.py` and `p7e_e6.py` were committed
  *with* the results. The protocol is shown to come first; the analysis code is not.
- Phase 7D-1 discloses that its locked design outputs came from an uncommitted script version (A1, section 5), and that 16 CNN score
  files existed when the analysis script was committed (`P7D1_ADDENDUM.md`, M3).

**Asterisks.** I found no unregistered analysis printed without a mark. The Linear marking is confusing (minor 5).

**Leakage: none.** From the raw `Additional ID` fields: 816 individuals (58 with two entries); 0 shared between training and test in
all 25 outer splits; 0 split across inner folds; no duplicate audio files. Each prediction file I loaded has one row per patient, repeat and
seed, with fold and class equal to the fold table.

## 10. Tasks 7 and 8: figures, table, format

- **Fig. 1** matches the design. **Fig. 2 and Fig. 3** match the recomputed points and intervals by eye; the n values (179, 155, 24, 171)
  are correct. **Table I** and all captions match the data.
- **EMBC 2027 rules** (embc.embs.org/2027, papers and author-guidelines pages): four technical pages plus a fifth for acknowledgments and
  references only, at most 20 references. The PDF has 5 pages; page 5 holds only the Acknowledgment and references; 12 references.
  **Compliant.**
- **Fonts:** all 11 embedded, Type 1 and TrueType, no Type 3. US letter. **Metadata:** title and author set and correct.
- **AI disclosure:** present in the required place, names tools, sections and scope. Gaps: minor 12 to 14.
- **Outside the text:** the guidelines also require a reciprocal reviewer or a declared exemption at submission.

## 11. Task 9: language (quoted, not rewritten)

**Undefined:** "S1, systole, S2" (`methods.tex:7`; first and second heart sound never named); "Challenge weighted accuracy" (`methods.tex:22`;
no challenge has been introduced or cited); "SVM" (`methods.tex:11`); "PhysioNet/CinC" (`methods.tex:16`); "WEKA", "AdamW", "log-mel"
(`methods.tex:9`); "bpm" (`methods.tex:16`); "HUOC/PROCAPE" (`methods.tex:4`); "CI" in the abstract.

**Grammar and clarity:**
- "contains heart sound recordings from mainly children" (`methods.tex:4`): word order.
- "kept approximately the highest-scoring 55\% of each recording" (`methods.tex:7`): "approximately" modifies the wrong words.
- "patient rankings were largely reversed, with the Linear model showing a similar result at 0.149" (`results.tex:6`): loose attachment.
- "Exchanging these phases reverses the direction of this difference, which may explain why" (`discussion.tex:5`): unclear "which".
- "maximizing" (`methods.tex:22`) beside "regularised", "labelled" and "generalisability": mixed spelling.
- "not retrained", "without retraining" and "fixed" name the same condition; "Systole/diastole exchanged" (Table I) and
  "systole-diastole exchange" (text) name the same exchange.

## 12. Task 10: the five strongest reasons to reject

| reason | answered in the text? |
|---|---|
| 1. The only realistic experiment is weak: one replacement segmenter of the same design, no loss shown within its range, 24 murmur patients above it, and a CNN result that depends on one patient. | **Partly.** Same design and 24 patients are stated; the within-range result is missing from the abstract; the dependence on one patient is not stated. |
| 2. Large effects come from simulated label exchanges that are close to certain by construction; only 1.9% of recordings showed them in practice. | **Partly.** Simulation is a stated limitation and the 1.9% is given, but the abstract leads with 0.752 without it. |
| 3. No external validation: the CinC 2016 repetition failed (below chance overall) and is summarised selectively. | **Poorly** (M5, M6). |
| 4. RF and CNN differ in features, ensembling and training-set size, so "the CNN tolerated ... better" cannot be assigned to a cause; an SVM on the RF features behaves differently. | **No** (M8, M9). |
| 5. Limited novelty and a predictable message (re-evaluate after changing an input), from many analyses of one dataset by one author, with correction only for two comparisons. | **Partly.** Reuse of the dataset is stated; multiplicity beyond the two comparisons is not. |

## 13. Not checked

- No model was retrained and no segmenter rerun, so errors upstream of the saved predictions could be missed.
- The full texts of [1], [2], [5] and [7] to [11] were not read.
- I cannot verify who wrote which sentence, or that commit times are true.

## 14. Comparison with `docs/EMBC_AUDIT.md` (written afterwards)

The earlier audit examined `27ca265`; the text has been revised since. Both audits, with separate code, reproduce all model results
and find no leakage.

| earlier finding | state at `7f22db7` |
|---|---|
| C1 wrong window-selector shares | **Fixed.** The false sentence is gone and `methods.tex:7` describes the selector used. |
| M1 retrained shifts not reported | **Partly fixed.** Only the 5% level was added (see below). |
| M2 CinC 2016 outcomes omitted | **Not resolved.** The rewritten sentences bring new problems: selective null and "below chance" too general (my M5, M6). |
| M3 retrained RF | **Partly fixed.** The recovery is printed; the remaining loss of 0.028 is not (my M4), and "only for the CNN" is untested (my M3). |
| M4 uneven exclusions | **Fixed** (4.8% and 0.8%). The CNN lower bound without exclusions, 0.0002, is not given; "nearly identical losses" is true of the estimates. |
| M5 heart-rate difference not shown for the RF | **Fixed** in Results; the abstract says "estimated". |
| M6 SVM and wavelet models not mentioned | **Partly fixed.** Mentioned, but not what the SVM shows (my M9). |
| M7 contrast beats the RF | **Fixed.** |
| M8 EMBC rules unverified | **Resolved here** for pages, references and AI disclosure, which I could read. I did not compare the template file. |
| Minor: metadata, table asterisks, `main.tex` comment, seed pairing, disagreement by group | **Fixed.** |

**Found by the earlier audit and missed in my sections 1 to 13:**
- Retrained RF shifts were run at 2%, 10%, 20% and 40% too (losses 0.016, 0.106, 0.180, 0.118) and the paper still gives only 5%. I
  recomputed the 10% value (0.106); the others are quoted. This was the registered primary of Phase 6. I would rate it **major**; it
  is not in my count.
- Training patients were labelled by inner-fold segmenters and test patients by another one; and true S2 sound can reach the CNN's S1
  and systole pools through its receptive field. Neither is in the paper. Minor.
- GitHub's push log gives times that the author's computer does not set. I queried it: in every phase the last protocol commit was pushed before the
  results (for example 7D-1: 21:23 and 23:09 UTC on 24 December). This removes most of my first caveat in section 9, but it
  dates the push of results, not the moment they were computed.

**New here:** the within-range result missing from the abstract (M1), dependence of the CNN headline on one patient (M2), the untested
"only for the CNN" (M3), the per-source and equal-weight CinC 2016 results (M5, M6), the selector's dependence on the original segmenter
(M7), and the three-model CNN ensemble (M8).

**Disagreement:** the earlier audit accepts that Zhou and Deng fed other detectors into a frozen probe. I found "frozen" stated only for
the timing test. The author should check this in the paper before relying on the sentence.
