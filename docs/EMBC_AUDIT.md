# EMBC 2027 paper: audit of `paper_embc/`

Date: 2026-12-26. Text audited: branch `paper-embc` at `27ca265`. Nothing except this file was changed. No model was refitted.

**Independence.** The auditor is Claude, in a session that earlier wrote the figure, table and number scripts and some claim wording of the
previous CinC version (`paper/`). The `paper_embc/` text was not written in that session. Treat this as a check by a tool with
prior involvement, not as an outside review.

**Method.** AUROCs, losses, intervals, sensitivities and counts were recomputed by new code in a temporary folder from
`results/predictions/*`, the fold file, the raw CirCor files and the saved label masks. `paper_numbers.csv` was not used as a
source. The bootstrap was rewritten (2,000 resamples of `subject_id`) and run with the paper's seed and with a second seed.

## Verdict

One statement in the paper is false (C1). It is a stated limitation, not a headline result. All AUROCs, losses, intervals and
table cells reproduce. The main weaknesses are omissions that make the story cleaner than the evidence: retrained shift results,
the CinC 2016 non-replication, the retrained RF after segmenter replacement, and excluded recordings.

---

## CRITICAL

### C1. The window-selector limitation describes a selector that the paper's models did not use
`discussion.tex:11`: "The window selector retained 64% of windows for patients with murmurs and 53% for those without murmurs".

* Source of the numbers: `results/tables/e4_span_detector.csv` (0.638 / 0.527; `docs/E4_RESULTS.md:36-37`). This is the Phase 2
  E4 selector, which used one global probability threshold.
* What ran: every model in the paper keeps the **top k windows of each recording**, with k set by the training folds' annotated
  share: `topk(p, n_keep(d.train_annotated_frac, p.size))` in `scripts/p6_run.py` and `scripts/p7c_build.py` (`fold_job`), also in
  `scripts/p7_run.py` and `scripts/p7e_build.py`. The share is therefore fixed by design and cannot depend on murmur status.
* Measured from the masks used (`data/interim/p7c/folds/r*_f*.npz`, `sel`):

| repeat | murmur | no murmur |
|---|---|---|
| 0 | 0.549 | 0.550 |
| 1 | 0.549 | 0.549 |
| 2 | 0.550 | 0.550 |
| 3 | 0.549 | 0.549 |
| 4 | 0.549 | 0.548 |

* The claimed limitation, and the inference that it "may have influenced the absolute AUROC values", do not apply.
* It also contradicts `methods.tex:7` ("approximately 55% of all windows"). With 179/695 patients, 64%/53% is a different selector.
* The same wrong rows are in `paper_embc/NUMBERS.md:47-48` and `scripts/paper_embc_numbers.py:84-97`, so the checker cannot catch it.

---

## MAJOR

### M1. Retrained shift results exist and are not reported
`introduction.tex:6` says the study evaluates "the same phase-label changes with and without retraining". `results.tex:9` and
Fig. 2 give shifts only without retraining, and nothing says the other half was run. Recomputed retrained losses:

| shift | RF retrained | RF not retrained | CNN retrained | CNN not retrained |
|---|---|---|---|---|
| 2% | 0.016 [0.005, 0.027] | 0.010 [0.001, 0.020] | not run | 0.001 [-0.002, 0.004] |
| 5% | 0.073 [0.042, 0.104] | 0.081 [0.047, 0.113] | 0.010 [0.001, 0.018] | 0.011 [0.004, 0.018] |
| 10% | 0.106 [0.072, 0.144] | 0.145 [0.103, 0.186] | not run | 0.046 [0.022, 0.069] |
| 20% | 0.180 [0.133, 0.225] | 0.278 [0.231, 0.328] | not run | 0.226 [0.183, 0.266] |
| 40% | 0.118 [0.076, 0.162] | 0.156 [0.114, 0.201] | not run | 0.685 [0.618, 0.748] |

The retrained RF shift was the **registered primary** of Phase 6 (`docs/PROTOCOL_V5_PREREG.md:142`, `docs/P6_RESULTS.md:35-39`).
Retraining barely helps at 5%. This matters because the paper's advice is to retrain.

### M2. The CinC 2016 experiment is reported without its main outcomes
`discussion.tex:12` gives "below chance" (correct: stratified AUROC 0.441 [0.403, 0.479]) and the class range (correct: 7.5% to 74%).
It omits, from `docs/P7B_RESULTS.md` (values below are read from that file, not recomputed):
* the registered primary was **practically equivalent**: no meaningful loss from real automatic versus corrected labels (line 60),
  and this was expected by construction because 90% of eligible recordings had the same labels (line 64);
* the simulated **exchanges did not reproduce the CirCor pattern**: without retraining, the systole-diastole and full exchanges gave
  losses of -0.062 and -0.017, so no loss. Four of the five registered checks are marked "does not hold". Timing shifts did cause
  losses there (0.066 at 5%);
* the diagnosis was a recording-source confound (`docs/P7B_DIAGNOSTICS.md:226`), found post hoc.

"These results did not establish whether our findings generalise" is true but hides that the exchange effect was tested and not seen.
The below-chance baseline makes it uninformative rather than contradictory; a reader needs both facts.

### M3. "No loss shown in either model" after retraining is weak for the RF, and the advice to retrain rests on it
`results.tex:13`. RF loss after retraining: **0.028, 95% [-0.004, 0.057], 90% [0.002, 0.053]**. It is not equivalent under
the paper's own rule, and the loss and interval are not printed. Retraining minus not retraining: RF 0.017 [-0.003, 0.038] (no
benefit shown); CNN 0.035 [0.016, 0.057]. Above 125 bpm the retrained RF still loses 0.151 [-0.007, 0.310]. `discussion.tex:9` and
`discussion.tex:15` recommend retraining for all models; the evidence supports it for the CNN only.

### M4. The replacement test excluded recordings, unevenly by murmur status, and the paper does not say so
A recording was scored only if both segmenters gave enough S1, systole and diastole. This removed **4.8% of murmur and 0.8% of
non-murmur recordings** per repeat (`docs/PROTOCOL_PHASE7D1.md:77`, `docs/PROTOCOL_PHASE7D1_A1.md:35-36`). A deployed system has no such filter.
The registered run without exclusions gives RF 0.045 (97.5% [0.008, 0.081]) and CNN 0.027 (97.5% [0.0002, 0.052]), so the result
survives, the CNN's only just. It should be stated. Likewise the expert labels cover only 64% of the labelled window
columns (`docs/PROTOCOL_PHASE7D1.md:116`), so "kept the selected audio windows ... fixed" (`methods.tex:14`) does not describe that test.

### M5. The difference between heart-rate groups is not shown for the RF
Above minus up to 125 bpm: **RF 0.150 [-0.017, 0.321]**, CNN 0.146 [0.015, 0.268]. The paper gives separate intervals and
says "Estimated losses were larger" (abstract, `results.tex:15`), which invites a comparison the RF interval does not support. The
interval of the difference was computed in the project's own audit and is not in the paper.

### M6. Registered secondary models are not mentioned
An SVM (WEKA SMO) and wavelet-packet features were run with the RF in Phases 5 to 7B. The paper says neither. The SVM is
relevant: its original AUROC is 0.801, no phase benefit is shown over its phase-free version (0.043 [-0.011, 0.091]), and without
retraining the full exchange costs 0.560 [0.467, 0.645], close to the CNN and unlike the RF. This bears directly on "We did not
investigate why the RF was less susceptible".

### M7. An unfitted one-number score beats the paper's RF, and this is not said
`discussion.tex:5` reports that the systole-diastole difference alone reaches 0.861. That is **0.062 [0.027, 0.097] above the RF**
(0.799). The number is printed without the comparison. It shows that the RF is a weak baseline.

### M8. The template and most 2027 format rules could not be verified
Both EMBC pages returned HTTP 403 to automated requests. No attempt was made to bypass the block. A search summary of the official site
says authors must use the official "Full Paper (4+1)" template and that altered margins or fonts are desk-rejected. The paper uses
`IEEEtran` V1.8b from CTAN (`paper_embc/get_ieee_template.sh`), which is unmodified, but it was **not shown to be the EMBC template**.
Compare it by hand with the file on the EMBC site before submitting.

---

## MINOR

1. **PDF metadata.** `pdfinfo` shows no Title and no Author. `main.tex` sets neither.
2. `results.tex:9` "Performance fell below the phase-free models from 10% and 20%". This is where it was *shown*. The RF point
   estimate is already below at 5% (0.719 against 0.735).
3. `results.tex:6` "showed practical equivalence" is correct for the CNN full exchange (90% [0.006, 0.020]), but its 95% interval
   (0.005 to 0.022) excludes zero: a small loss is shown. The same holds for the RF at 2% and the CNN at 5% shift.
4. Abstract: "Both models recovered" is supported by the ±0.03 rule only; the margin is not mentioned there.
5. Abstract: the above-125 sentence gives the 24 patients but not that removing one (RF) or two (CNN) makes the interval include zero.
6. `results.tex:13` "sensitivity falling by 7 to 10 percentage points": correct (6.8 to 9.9) but no interval is given. All four exclude zero.
7. `methods.tex:9` "Both models excluded S2 from phase-specific pooling": true, but S2 sound still reaches the CNN through its
   128 ms receptive field (`src/ec418/deep/model.py`, docstring). Under the full exchange, true S2 frames enter the "S1" pool.
8. `methods.tex:7`: training patients were labelled by three inner-fold segmenters and test patients by a fourth. Not stated.
9. `methods.tex:7` "approximately 55% of all windows" is a fixed share of *each recording* (0.50 to 0.63), not an outcome.
10. `methods.tex:25`: for the CNN each training seed was paired with one label seed (five runs, not 5 x 5). The sentence reads as crossed.
11. `methods.tex:11`: the RF's phase-free features include frame-variability measures that the phase-aware RF lacks. "Matched size" is
    true (68 patient features each); the content also differs.
12. `methods.tex:30` "specified before analysing the results": true for outcomes. The split was added in amendment A1 after the label
    disagreement by heart rate was known. 19 patients at exactly 125 bpm were moved to the lower group by the same amendment.
13. The disagreement by group (mean 0.18 up to, 0.49 above 125 bpm) is the best evidence for the heart-rate explanation and is missing.
14. Phase 7D-1: a script fix was committed after the lock that contained its outputs (disclosed in amendment A1, not in the paper).
    Phase 7E: a gate was replaced by amendment. "Dated amendments" covers both only in general terms.
15. ZCHSound was used in an earlier phase (`docs/P3_RESULTS.md`). It is not needed here, but "single dataset" describes this paper, not the project.
16. `main.tex:2` says every sentence is by the author; `AI_USE.md` and the acknowledgement say Claude rewrote two. The comment is wrong.
17. Table I: the asterisks in the last column stick out about 0.05 in beyond the column edge (`\rlap`).

---

## 1. Numbers

| Item | Recomputed | Paper |
|---|---|---|
| RF, CNN, Linear AUROC | 0.799 [0.757, 0.841]; 0.907 [0.870, 0.938]; 0.902 | match |
| Gain over phase-free | 0.065 [0.015, 0.113]; 0.128 [0.090, 0.166] | match |
| CNN minus Linear | 0.004 [-0.012, 0.020] | match |
| Table I | all 18 cells and intervals | match |
| Below phase-free, full exchange | 0.129 [0.075, 0.181]; 0.624 [0.552, 0.695] | match |
| Exchanged AUROC, CNN and Linear | 0.154; 0.149 | match |
| 5% shift | 0.081 [0.047, 0.113]; 0.011 [0.004, 0.018] | match |
| 10% shift, RF minus CNN | 0.099 [0.058, 0.141] | match |
| Replacement, 97.5% | 0.045 [0.008, 0.079]; 0.027 [0.002, 0.051 or 0.052] | match |
| Retrained AUROC | 0.771; 0.915 | match |
| Up to 125 bpm (736; 155 murmurs) | 0.025 [-0.002, 0.050]; 0.009 [-0.009, 0.028] | match |
| Above 125 bpm (138; 24 murmurs) | 0.175 [0.007, 0.348]; 0.155 [0.028, 0.274] | match |
| Expert labels (838; 171 murmurs) | -0.008 [-0.035, 0.018]; -0.018 [-0.049, 0.012] | match (Fig. 3) |
| Frame disagreement | mean 22%, median 6%, mostly exchanged 1.9% | match |
| Contrast score | 0.861 | match |
| Data counts | 942; 3,163; 68; 874 (179/695); 3,007; 816 | match |
| CinC 2016 | 787 training files, at most 200 per source; 7.5% to 74% | match |
| CNN size and settings | 55,585; AdamW; 0.001; 16; 30; 6 | match config and `model.py` |
| RF | 34 features per recording; 300 trees | match |
| **Windows kept, 64% / 53%** | **55% / 55%** | **wrong (C1)** |

Not recomputable from saved scores, traced instead: ages 0 to 21, the ethics number, consent and "about 60%" (the dataset page: 5,272
recordings and 1,568 subjects, giving 60.0% and 60.1%); 125 bpm (shortest heart period 0.48 s, `docs/PROTOCOL_PHASE7D1.md:42`).
The CNN was not retrained; its scores were taken as saved.

## 2. Methods against code

Matches: resampling and filter, 1 kHz segmenter input, 20 ms steps, feature list, aggregation (median and max; mean and max), CNN
layers, loss, optimiser and stopping, circular shifts of the median cycle with random direction, exchange definitions, probability 50%
per recording, fold structure, thresholds from inner folds, score averaging, individual-level bootstrap, 97.5% intervals, and the
equivalence rule. Does not match or is incomplete: C1, M1, M4, minor items 7 to 12.

## 3. Claims

| Claim | Verdict |
|---|---|
| Phase information improved both models | Supported |
| Consistent exchanges recover after retraining | Supported within ±0.03; CNN keeps a small shown loss |
| Mixed exchanges remain harmful after retraining | Supported |
| CNN tolerates small timing errors better | Supported (difference at 10%) |
| Rankings "largely reversed" for the CNN | Supported (0.154) |
| Replacement reduced performance in both | Supported; CNN lower limit 0.002, or 0.0002 without exclusions |
| "No loss shown" after retraining | Literally true, too reassuring for the RF (M3) |
| Losses "larger" above 125 bpm | Point estimates only; not shown for the RF (M5) |
| "Consistent with" Pajouheshnia and Luijken | Fair. Pajouheshnia also says the AUC can *increase* or stay unchanged |
| Consistency "can be more important" than names | Fair for simulated exchanges |
| Reversal "appears related" to the energy difference | Suitably hedged |
| Smaller losses "may reflect" label agreement | Hedged and untested |
| Segmentation "should be treated as part of" the classifier | Reasonable recommendation |
| If performance deteriorates, retrain | Too strong: not shown for the RF (M3), and little recovery for shifts (M1) |
| Selector limitation | **False (C1)** |

## 4. Honesty: protocols, asterisks, disclosure

Protocol commits were compared with file dates, commits and GitHub's own push log (UTC), which the author cannot backdate.

| Phase | Last lock pushed before outcomes | Results pushed |
|---|---|---|
| 6 | 30 Nov 15:43 | 30 Nov 16:22 |
| 7A | 30 Nov 20:58 | 30 Nov 21:41 |
| 7B | 1 Dec 08:35 | 1 Dec 09:34 |
| 7C | 2 Dec 09:29 (design); 24 Dec 00:01 (compute only) | 24 Dec 10:07 |
| 7E | 24 Dec 15:35 | 24 Dec 16:06 |
| 7D-1 | 24 Dec 21:23 | 24 Dec 23:09 |

* Every protocol precedes its results. Each phase's latest lock file verifies today. Prediction files are unchanged since their results tags.
* The gaps are short, and each protocol was written knowing earlier results on the same patients. The paper says the second part.
* History was rewritten once, on 2026-10-29, before all of these phases (`docs/HISTORY_REWRITE.md`). It changed names and message lines,
  including the removal of AI co-author lines. File trees are recorded as identical. That record was read, not re-verified.
* Asterisks: all analyses labelled as computed after results are marked (Table I, `0.067*`, "post-hoc check*"). None unmarked was found.
* Failed or uninformative work not disclosed or only partly: M1, M2, M6.

## 5. Leakage

| Component | Check | Result |
|---|---|---|
| Folds | identity graph rebuilt from Additional ID; 816 groups | no individual on both sides of any outer or inner split |
| Duplicated audio | byte comparison of 3,007 files | no duplicate across individuals |
| Segmenter | `fold_job`: outer model trained on training patients only | clean |
| Window selector | `fit_on(set(tr.patient_id))`; k from training share | clean |
| RF thresholds | inner out-of-fold scores (`scripts/06_run_patient_level_weka.py`) | clean |
| CNN thresholds, stopping, normalisation | inner folds or training patients only (`scripts/p7c_run.py`, `model.py`) | clean |
| Replacement segmenter | 787 training files, all CinC 2016 sources | no CirCor file |

One small imperfection: inside a training set, an inner validation patient helped train the segmenters that labelled the *other*
inner folds. This can touch thresholds and early stopping slightly. It cannot reach the outer test patients.

## 6. Citations

Titles, authors and years were checked for all 12 against Crossref, PubMed, arXiv, DataCite or the hosting page. No error was found.
Abstracts of 1, 2 and 10 were read through PubMed: [1](https://doi.org/10.1109/TBME.2015.2475278),
[2](https://doi.org/10.1109/EMBC48229.2022.9871111), [10](https://doi.org/10.1016/j.jclinepi.2018.09.001).

| Ref | Opened | Supports its sentence |
|---|---|---|
| 1 Springer | abstract only | yes |
| 2 Oliveira 2022 | **abstract only** (not open access) | heart-rate errors worse than swaps: yes (RF 8% vs 4.6%, SVM 6% vs 1.9%). "mixed phase exchanges with retraining": **not confirmed**, the abstract does not say |
| 3 Zhou and Deng | full text | yes: rigid shifts, and other detectors feeding a frozen probe |
| 4 Sareshwala | full text | yes: omission-trained against fixed masked model |
| 5 CirCor paper | full text | yes |
| 6 CirCor data | full page | yes: ethics, consent, ages, 60% |
| 7 PhysioNet | abstract and record; the Nature page returned 503 | yes, as a platform citation |
| 8 WEKA | full text | yes |
| 9 CinC 2016 | **record only**; full text not obtained | yes as dataset citation; hand correction not checked there |
| 10 Pajouheshnia | abstract only | yes |
| 11 Luijken | full text | yes |
| 12 McDonald | full text | yes: 30 to 180 bpm "because of the faster paediatric sounds" |

Uncited: AdamW, and the "Challenge weighted accuracy".

## 7. Format

Built in a temporary copy. The repository's `check_paper_embc.py --final` reports 0 errors.

| Rule | Result | Rule source |
|---|---|---|
| At most 4 technical pages plus 1 | pass (technical part ends on page 4) | search summary of the official pages |
| Page 5 only acknowledgement and references | pass | same; one summary line says references only, others allow both |
| At most 20 references | pass (12) | same |
| US letter | pass (612 x 792 pt) | 2027 rule not confirmed |
| Fonts embedded | pass, all subset, no Type 3 | 2027 rule not confirmed |
| Margins | class file unmodified, no `geometry` or `\vspace` | EMBC template not compared (M8) |
| Title and author metadata | **missing** | 2027 rule not confirmed |
| AI disclosure | present: tools, versions, sections, extent, earlier AI draft | exact wording required not seen |

The model versions named in the acknowledgement cannot be verified from the repository.

## 8. Figures and table

* Fig. 1: matches the design. The caption says "Grey boxes"; they are also hatched and dashed. The figure says "Changed labels", the caption "modified".
* Fig. 2: all 24 points and bands (including the original labels at 0 ms) match. The 2% tick has no label, and the caption does not say so.
  In greyscale the CNN and Linear curves overlap and differ only by a small marker.
* Fig. 3: all 8 points and intervals match, and n = 179, 155, 24, 171 are correct. The solid zero line is not described. The expert group is a
  different set of patients (838), which the caption does not say.
* Table I: all cells match.
* Print size: Figs. 2 and 3 text prints at about 9.8 pt; the smallest text in Fig. 1 is 7.5 pt. Legible.

## 9. Language

**Undefined:** "S1", "S2", "CinC", "WEKA", "bpm", "AdamW"; "CI" in the abstract; "Challenge" in "the Challenge weighted accuracy" (no challenge is introduced).

**One thing, several terms:**
* "exchanging all phases" / "full exchange" / "All phases exchanged"
* "mixed exchanges" / "half of the recordings" / "Half of recordings exchanged"
* "modified labels" / "Changed labels"
* "replacement segmenter" / "new segmentation outputs"; "segmentation algorithm" / "segmenter" / "segmentation model"
* "window selection model" / "window selector"
* "phase-free versions" / "phase-free models" / "phase-free reference model" / "phase-free counterpart"
* "expert-reviewed annotations" / "expert-reviewed labels"; "timing errors" / "shifts" / "boundary shifts"

**One term, two meanings:** "source" (CinC recording source; literature sources in the acknowledgement); "recovered" (full in the abstract, "partially recovered" in Results).

**Grammar and style:**
* "maximizing" beside "regularised", "analysing", "labelling", "generalise": mixed spelling.
* "both showed practical equivalence after retraining for the RF and CNN": "both" is ambiguous.
* "or the entire 95% CI for the replacement-segmenter comparisons": condition is hard to parse.
* "one targeting at least 80% specificity ... while no threshold was selected for the Linear model": three ideas in one sentence.
* "post-hoc check*" and "post hoc": hyphenate consistently.

No outright grammatical error was found.

## 10. Five strongest reasons to reject

1. **The large effects are artificial.** The 0.75 loss comes from exchanging every phase in every recording; the real replacement showed that in
   1.9% of recordings and cost 0.027 to 0.045. *Partly answered:* the 1.9% and "simulated" are stated, but the abstract leads with 0.752.
2. **One dataset, and the external test failed.** *Partly answered:* a limitation is given, but the non-replication and its cause are not (M2).
3. **The replacement is not a realistic update.** It has the same design, was trained on other data, and cannot represent rates above
   125 bpm in a paediatric set where 138 of 874 patients exceed it. *Partly answered:* same design and the limit are stated; that the
   failure is largely built in is not.
4. **The practical advice is obvious or unsupported.** "Re-evaluate after changing a component" needs no experiment, and retraining is not shown to
   help the RF (M3) or shifted labels (M1). *Not answered.*
5. **Weak and selectively reported comparisons.** The RF loses to an unfitted one-number score (M7), the SVM is not mentioned (M6), and the
   heart-rate finding rests on 24 patients. *Only the last is answered.*

## Not verified

* The two EMBC 2027 pages, and therefore the official template and exact rules.
* Full texts of references 1, 2, 9 and 10; the publisher page of 7.
* The author's statements about who wrote which sentence, and the AI model versions.
* CNN training was not repeated; only its saved scores, code and configuration were checked.
