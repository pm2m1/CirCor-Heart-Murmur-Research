# Method details removed from paper/methods.tex to save space (2026-12-25)

Sources for every item: `paper/methods_check.md`.

## Window detector
- A logistic regression on six signal features scored how likely an expert was to have annotated each 1 s window. The features are
  two band-power ratios, envelope periodicity, kurtosis, clipping and segmenter confidence (`src/ec418/segmentation/spans.py:3-11`).
- In each recording the highest-scoring windows were kept. The share kept (about 55 %) is the annotated share in the training folds.

## S2 and the CNN
- Frames labelled S2 were not pooled by either model, but S2 audio could reach the CNN through its 128 ms receptive field
  (`docs/PROTOCOL_PHASE7C.md:94-96, 110`).

## Averaging
- **Order:** each patient's scores were averaged over the five repeats first. For the RF, one AUROC was computed from these averages.
- **CNN score:** the mean of three networks, one per inner fold. One AUROC was computed per training seed, and the five AUROCs were averaged.
- **Random label changes** (timing shift, half of the recordings exchanged): AUROCs, not scores, were averaged over the five seeds.

## Reworded without losing a fact
- **Mixed version:** "all phases were exchanged" means S1 with S2 and systole with diastole, in each recording with probability 0.5.
- **Fixed threshold:** it applies to the RF and CNN only, because the logistic regression had no threshold.
- **97.5 % CIs:** the two sentences on the primary and the phase-free comparisons were joined.
