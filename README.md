# Heart Murmur Detection Under Segmentation Change

**What happens to a trained murmur classifier when the software that splits heartbeats into phases is replaced?**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-CNN-ee4c2c)](src/ec418/deep/model.py)
[![WEKA](https://img.shields.io/badge/WEKA_3.9.7-random_forest-2f6f9f)](tools/WEKA_DEPENDENCIES.md)
[![Data: CirCor](https://img.shields.io/badge/data-CirCor_v1.0.3-4b8b6f)](https://physionet.org/content/circor-heart-sound/1.0.3/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-555)](LICENSE)

Many murmur detectors first run a *segmenter* that marks S1, systole, S2 and diastole, then compute features inside each phase.
If that segmenter is updated later, the classifier still runs, but its inputs have changed and nothing raises an error.

This project measures that risk. It keeps the audio fixed, changes only the phase labels, and records how much accuracy a random
forest and a CNN lose, with and without retraining.

## Results

874 patients (179 with murmurs), patient-level AUROC, subject-grouped 5×5 cross-validation.

| Model | Original phase labels | Without phase information |
|---|---|---|
| Random forest | 0.799 | 0.735 |
| CNN | **0.907** | 0.778 |

**AUROC lost when the phase labels change** (lower is better):

| Change | RF, not retrained | RF, retrained | CNN, not retrained | CNN, retrained |
|---|---|---|---|---|
| Segmenter replaced | 0.045 | 0.028 | 0.027 | −0.008 |
| Labels shifted by 5% of a heartbeat | 0.081 | 0.073 | 0.011 | 0.010 |
| All phases swapped | 0.194 | 0.008 | **0.752** | 0.013 |
| Phases swapped in half of the recordings | 0.143 | 0.083 | 0.356 | 0.067 |

- **The more accurate model can fail harder.** With swapped labels the CNN drops from 0.907 to 0.154: it ranks patients almost
  backwards.
- **Consistency matters more than the names.** If every label is swapped the same way, retraining almost fully recovers. If only
  half of the recordings are swapped, it recovers only part of the loss.
- **A realistic segmenter change costs less, but isn't free.** The CNN's loss is small and becomes uncertain if one
  patient is removed. Estimated losses are larger above 125 bpm, where only 24 patients have murmurs. After retraining, neither
  model shows a clear loss.

<p align="center">
  <img src="docs/assets/shift_curves.png" width="560" alt="AUROC of the RF, CNN and linear model, not retrained, as the phase labels are shifted by up to half a cardiac cycle. The CNN and linear model fall below chance; the RF does not.">
</p>

Confidence intervals and the source of every number: [`results/paper/paper_numbers.csv`](results/paper/paper_numbers.csv).

## Architecture

![System architecture: signal, label changes, models and evaluation](docs/assets/architecture.svg)

| Module in [`src/ec418/`](src/ec418) | What it does |
|---|---|
| [`segmentation/lr_hsmm.py`](src/ec418/segmentation/lr_hsmm.py) | Python port of the Springer LR-HSMM segmenter, with a duration-aware Viterbi decoder |
| [`segmentation/spans.py`](src/ec418/segmentation/spans.py) | Scores 1-second windows and keeps the best ones, without seeing murmur labels |
| [`features/`](src/ec418/features) | Phase features, plus the seeded label shifts and swaps |
| [`deep/`](src/ec418/deep) | Log-mel frames and a 55,585-parameter CNN that pools its features by cardiac phase |
| [`weka/`](src/ec418/weka) | Runs WEKA from Python, including models trained on one label set and tested on another |
| [`evaluation/`](src/ec418/evaluation) | Subject-grouped folds, metrics, equivalence tests and paired bootstrap |

## Engineering decisions

- **One variable at a time.** Audio, windows, folds and seeds stay the same in every condition, so a change in AUROC comes from
  the labels.
- **No leakage between children.** Some children were recorded twice under different IDs. Linked IDs are merged into 816
  individuals, and the split code raises an error if one appears in both train and test.
- **Fair baselines.** The phase-free CNN has the same encoder and almost the same size (55,581 against 55,585 parameters).
- **Protocols locked before results.** Each experiment's settings were hashed and tagged in Git first. The run scripts refuse to
  start if the hash doesn't match.
- **Long runs can resume safely.** The main CNN run is 2,250 fits. Checkpoints are hashed and are reused only if the hash and the
  settings match.
- **Predictions are tied to their inputs.** Every CNN score table stores the patient ID and a hash of the input, so rows can't be
  mixed up silently.

## Quick start

You need Python 3.11+ and [uv](https://docs.astral.sh/uv/). The clone is large (about 1 GB on disk) because all predictions and
logs are included.

```bash
git clone https://github.com/pm2m1/CirCor-Heart-Murmur-Research.git
cd CirCor-Heart-Murmur-Research
uv venv -p 3.12 .venv && uv pip install -p .venv -e .

.venv/bin/python examples/segment_recording.py      # no dataset needed
```

```text
heart rate: 80 bpm

 start    end  phase     after full swap
  0.00   0.31  diastole  systole
  0.31   0.43  S1        S2
  0.43   0.61  systole   diastole
  0.61   0.71  S2        S1
```

The example uses a synthetic heartbeat. To use your own recording (mono WAV, 4 kHz), pass its path.

**Check the repository** (no dataset needed):

```bash
.venv/bin/python -m pytest -q                       # unit, protocol and number checks
.venv/bin/python scripts/p5_verify_integrity.py     # file hashes, frozen folds, protocol locks
```

## Reproduce

| Level | What you need | What you get |
|---|---|---|
| 1. Verify | This repository | Tests, hashes and protocol locks |
| 2. Rebuild | This repository | Tables and figures from the saved predictions |
| 3. Rerun | CirCor (about 0.6 GB), Java for WEKA, PyTorch for the CNN | Everything from raw audio |

Commands for each level are in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) (Phases 1 to 3) and in the header of each run
script (Phases 5 to 7). The CNN environment is in [`configs/environment_deep.txt`](configs/environment_deep.txt).
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) links every experiment to its protocol, results and Git tag.

```text
src/ec418/    library code             configs/      locked protocols and folds
scripts/      experiment runners       results/      predictions, tables, figures, logs
tests/        test suite               docs/         protocols, results, audits
examples/     small runnable demo      paper_embc/   manuscript source
```

## Limitations

- One dataset, mostly children. On PhysioNet/CinC 2016 the random forest scored below chance (0.441) on unseen sources, so these
  results may not carry over.
- The shifts and swaps are simulated, and the replacement segmenter has the same design as the original.
- The window selector uses the original segmenter's confidence, so the chosen audio still depends on it.
- The linear model and some follow-up checks were added after the first results and are exploratory.
- This is research code. It isn't a medical device and must not be used for diagnosis.

## More

- **Paper:** manuscript source in [`paper_embc/`](paper_embc), experiments in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)
- **All documents:** [`docs/INDEX.md`](docs/INDEX.md)
- **Origin:** started as a course project at NIT Warangal ([`docs/COURSE_PROJECT.md`](docs/COURSE_PROJECT.md)), then continued
  independently
- **AI use:** Claude Code was used to write and run the analysis code ([details](paper_embc/AI_USE.md))
- **Cite:** [`CITATION.cff`](CITATION.cff)
- **Data:** [CirCor DigiScope v1.0.3](https://doi.org/10.13026/tshs-mw03) (Oliveira et al.), used under ODC-By 1.0

**License.** My code is under [GPL-3.0-or-later](LICENSE). Third-party files keep their own licences
([list](THIRD_PARTY_NOTICES.md)). The datasets, data derived from them and the material in `references/` aren't covered.

**Author.** Parth Mishra, final-year ECE student, NIT Warangal · [GitHub](https://github.com/pm2m1) ·
[mishraparth787@gmail.com](mailto:mishraparth787@gmail.com)
