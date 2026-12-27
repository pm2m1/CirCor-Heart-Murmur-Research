# Citation check (2026-12-25)

Bibliographic data: Crossref record of each DOI, compared with PubMed / Europe PMC. All four DOIs exist and match.

| key | read | record |
|---|---|---|
| pajouheshnia | **abstract only** | J Clin Epidemiol 105:136-141. Online in 2018, issue dated January 2019, so `refs.bib` has 2019. PubMed 30223065 |
| luijken | open full text (PMC6619392): abstract and the passages on measurement heterogeneity | Stat Med 38(18):3444-3459, 2019. PubMed 31148207 |
| oliveira | **full text read by the author (Parth Mishra), not by Claude**, who read the abstract only (closed access) | EMBC 2022, pp. 1989-1992. PubMed 36086341 |
| mcdonald | open full text (PMC11588198): the heart-rate passages | PLOS Digit Health 3(11):e0000436, 2024, DOI 10.1371/journal.pdig.0000436. PubMed 39585836 |

## pajouheshnia
- **Introduction: "a constant measurement error need not reduce discrimination". Supported.**
  > "In contrast, constant, "structural" measurement error does not impact on the AUC of a logistic regression model, provided the magnitude of the error is the same among cases and noncases."
- **Discussion: "in line with measurement-error theory". Acceptable, with a limit.** The theory covers error added to a continuous
  predictor. Exchanged phases permute the predictors. The paper does not predict a result worse than a phase-free model.

## luijken
- **Introduction: a difference in measurement between development and use "can make a model unreliable". Supported.**
  > "The results of our simulations indicate that predictor measurement heterogeneity can induce miscalibration of prediction and affects discrimination and overall predictive accuracy, to extents that the prediction model may no longer be considered clinically useful."
- **Discussion: supported in general terms**, with the limit given above.

## oliveira
- **Introduction: random forests and support vector machines "performed worse". Supported by the abstract.**
- **Discussion: "heart-rate errors harmed classifiers more than exchanged states did". Supported.**
  > "From the tested algorithms, support vector machine (SVMs) and random forest (RFs) shown to be more sensitive to a wrong estimation of the heart rate (an expected drop of 6% and 8% on the overall performance, respectively) than to a swap in the state sequence of events (an expected drop of 1.9% and 4.6%, respectively)."
- **Confirmed by the author from the full text, not seen by Claude:** the errors were simulated, a random half of the annotations was
  reversed, and the classifiers learned from the faulty labels. No quotation is recorded here.
- **Also resting on the author's reading:** the Introduction's "They did not test a reversal applied to every recording, or compare
  errors present in training with errors that appear only in use".
- Their swap costs 4.6 % for the RF; ours costs 0.194 AUROC. "Fits earlier work" holds for the order of the effects only.

## mcdonald
- **Discussion: "the heart-rate search was widened for this dataset". Confirmed, including the reason (fast hearts).**
  > "This search range requires modification for paediatric use as approximately 20% of the dataset has a heart rate above 120 bpm."

  > "We use a range of 30-180 bpm for both methods in this dataset because of the faster paediatric sounds."

  The dataset is CirCor ("we train and evaluate algorithms using the open-access paediatric CirCor DigiScope dataset"). The earlier
  range was 30 to 120 bpm. The second quotation is from a supporting figure caption.
