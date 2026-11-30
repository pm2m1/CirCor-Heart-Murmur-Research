# P7_LITERATURE_LEDGER — evidence ledger for Phase 7

Compiled 2026-12-01 for the Phase-7A pre-registration. **Evidence level** says what was actually checked in this
session: *metadata* (title, authors, venue, volume/pages, date from Crossref, the publisher page or PubMed), *abstract*
(the abstract text was read), *full text (author)* (facts taken from the full text by the author and recorded earlier,
`docs/PROTOCOL_V5_PREREG.md` P6-A1; not re-read here), *index only* (a search-engine record; not opened). Anything not
listed under "verified claim" is not claimed. The search was limited (a handful of web searches on 2026-12-01), so it is
**not** a systematic review and supports no "first" or "only" claim.

## Measurement heterogeneity (methodological background)

| # | reference | DOI | venue, date | type | evidence level | verified claim (as used here) | endpoint / design |
|---|---|---|---|---|---|---|---|
| 1 | Pajouheshnia R, van Smeden M, Peelen LM, Groenwold RHH. "How variation in predictor measurement affects the discriminative ability and transportability of a prediction model" | 10.1016/j.jclinepi.2018.09.001 | J Clin Epidemiol 105:136–141, 2019 (online 2018) | journal article | metadata (Crossref) | title only: the paper concerns how variation in predictor measurement affects discrimination and transportability | not read; no design claim |
| 2 | Luijken K, Groenwold RHH, Van Calster B, Steyerberg EW, van Smeden M. "Impact of predictor measurement heterogeneity across settings on the performance of prediction models: a measurement error perspective" | 10.1002/sim.8183 | Stat Med 38(18):3444–3459, 2019 | journal article | abstract (Crossref, PMC6619392) | analytical and simulation study using a measurement-error taxonomy; predictor measurement heterogeneity between derivation and validation can induce miscalibration and affect discrimination and overall accuracy | logistic regression, simulated data; no real dataset or split |
| 3 | Luijken K et al. "Changing predictor measurement procedures affected the performance of prediction models in clinical examples" | 10.1016/j.jclinepi.2019.11.001 | J Clin Epidemiol 119:7–18, 2020 | journal article | index only | — (not used as evidence) | — |

Inference (ours, not a claim of these papers): a deployed model meeting a different phase-labelling convention is a case
of predictor measurement heterogeneity between derivation and application; this motivates R2 vs R1.

## Heart-sound segmentation, phase errors and classification

| # | reference | DOI | venue, date | type | evidence level | verified claim | dataset / split / perturbation / metric |
|---|---|---|---|---|---|---|---|
| 4 | Oliveira J et al. "The robustness of Random Forest and Support Vector Machine Algorithms to a Faulty Heart Sound Segmentation" (full author list not retrieved in this session) | 10.1109/EMBC48229.2022.9871111 (PMID 36086341) | 44th IEEE EMBC, Glasgow, July 2022 | conference paper | abstract (PubMed/IEEE record via search) + full text (author, P6-A1) | abstract: errors studied are a badly estimated heart rate and S1/S2 and systolic/diastolic states swapped relative to the ground-truth sequence; expected drop in overall performance 6 % (SVM) and 8 % (RF) for heart-rate errors vs 1.9 % (SVM) and 4.6 % (RF) for swaps | full text (author): PhysioNet/CinC 2016, normal vs abnormal; random 70/30 patient split × 10; "overall performance"; segmentation used only to start 3-s windows at S1; flattened MFCC image; swap ("reversed sequence") in a random half of recordings, present in training (≈ our R1). RF 0.810 → 0.764 (≈ 0.76 without segmentation). **Phase 7B must re-verify the full text before any reproduction; otherwise "adaptation".** |
| 5 | Oliveira J, Nogueira D, Renna F, Ferreira C, Jorge AM, Coimbra M. "Do we really need a segmentation step in heart sound classification algorithms?" | 10.1109/EMBC46164.2021.9630559 | 43rd IEEE EMBC, Nov 2021, pp. 286–289 | conference paper | metadata (Crossref) + abstract snippet (repository record via search) | SVM and RF required an explicit segmentation step; GRU and CNN were the most robust without it | not read further. **Different paper from #4** (different DOI, year and title); not to be conflated |
| 6 | Springer DB, Tarassenko L, Clifford GD. "Logistic regression-HSMM-based heart sound segmentation" | 10.1109/TBME.2015.2475278 | IEEE Trans Biomed Eng 63(4):822–832, 2016 | journal article | index (PubMed 26340769, Oxford record) | LR-HSMM segmentation; 112 patients, 10,172 s of PCG; average F1 95.63 ± 0.85 % vs 86.28 ± 1.55 % for the prior method | the segmenter family our pipeline uses (LR-HSMM); also the source of the PhysioNet 2016 "springer_alg" annotations (to verify in 7B) |
| 7 | Liu C, Springer D, Li Q, Moody B, … Mark RG, Clifford GD. "An open access database for the evaluation of heart sound algorithms" | 10.1088/0967-3334/37/12/2181 | Physiol Meas 37(12):2181–2213, Nov 2016 | journal article (dataset) | abstract (IOP page) | PhysioNet/CinC 2016 database: 2,435 recordings from 1,297 healthy subjects and patients (nine databases); training/test sets, hand-corrected annotations, scoring | Phase-7B dataset paper; recording inventory differs between releases — verify against the v1.0.0 files |
| 8 | Ahmad Z, Perwaiz N, Khan S, Sultana S, Haq I. "Synthetic ECG-guided temporal gating improves paediatric murmur grading, timing, and shape classification on the CirCor DigiScope dataset" | 10.1093/eurheartj/ehag785.4329 | Eur Heart J 47(Suppl 1), Oct 2026 | **conference abstract** | abstract (OUP page) | cGAN-synthesised ECG (trained on 2,267 paired cycles from 23 healthy adult EPHNOGRAM subjects) gates PCG into four phases by fixed ratios; 464 features per phase; MLP and RF vs a PCG-only CNN on 3,163 CirCor recordings / 942 patients; stratified 10- and 5-fold CV; ablation with equal-time segmentation | murmur grading/timing/shape (not presence); patient/subject grouping of the folds not stated in the abstract (unknown); abstract-level evidence only |

## Datasets and challenge papers

| # | reference | DOI | venue, date | evidence level | use |
|---|---|---|---|---|---|
| 9 | Oliveira J et al. "The CirCor DigiScope dataset: from murmur detection to murmur classification" | 10.1109/JBHI.2021.3137048 | IEEE J Biomed Health Inform 26(6):2524–2535, 2022 | index only | CirCor dataset citation |
| 10 | CirCor DigiScope Phonocardiogram Dataset v1.0.3 (PhysioNet) | 10.13026/tshs-mw03 (later version); 10.13026/cy60-yn18 (v1.0.0) | PhysioNet | dataset page (read in Phase 6) | reference annotation provenance: voting of three automatic segmenters, beat-by-beat review by cardiac physiologists, retained only on sections judged high quality (`docs/PROTOCOL_V5_PREREG.md` 1.5.1) |
| 11 | Reyna MA et al. "Heart murmur detection from phonocardiogram recordings: the George B. Moody PhysioNet Challenge 2022" | 10.1371/journal.pdig.0000324 | PLOS Digit Health 2(9):e0000324, 2023 | index only | challenge context (three-class task, hidden test set) |
| 12 | PhysioNet/CinC Challenge 2016 v1.0.0 | — | https://physionet.org/content/challenge-2016/1.0.0/ | not yet read | Phase 7B: licence, inventory, `annotations/hand_corrected`, `annotations/springer_alg` |
| 13 | Çakmak T, Mirzaoğlu Ç, Demir M et al. "TriFusion-PCGNet …" | not verified | Life 2026 (volume/pages not verified) | index only (PhysioNet citations page) | Phase 7B: claimed subject-to-recording mapping — provenance and completeness to be audited; not used yet |

## Robustness / mitigation (found, not yet assessed)

| # | reference | status |
|---|---|---|
| 14 | "The vote hides the failure: aggregation choice and noise robustness in heart murmur detection", arXiv 2609.37161 | preprint, title only; not read; not used |
| 15 | Robust heart sound analysis with MFCC and lightweight CNN, IEEE OJEMB 2025, DOI 10.1109/OJEMB.2025.3615395 | index only; segmentation-free approach; not used |

The searches did not find a study that measures retrained vs deployed loss under mixed phase-labelling conventions in
heart-sound classification; given the limited search this is **not** a novelty claim. Phase 7B/7C protocols must extend
this ledger (newer heart-sound robustness papers, reference annotation methods, measurement-heterogeneity mitigation)
before any novelty statement.
