# EMBC 2027 paper: phase labels and murmur classifiers

The paper source is in [`paper_embc/`](paper_embc/) (IEEE conference template; author Parth Mishra). AI use is listed in
[`paper_embc/AI_USE.md`](paper_embc/AI_USE.md).

**Question.** Murmur classifiers that use cardiac-phase features can be fed different phase labels after training, for
example when the segmenter is updated or replaced. On CirCor (874 patients, 816 individuals), with the selected audio
windows kept fixed, the study changes the phase labels and measures the loss in patient-level AUROC for a random forest (RF)
and a CNN, with and without retraining, against phase-free versions of both models. The label changes are consistent and
mixed phase exchanges, timing shifts, and a replacement LR-HSMM segmenter trained on PhysioNet/CinC 2016.

**Which phase each part of the paper comes from.** Each protocol was locked and tagged before its results; amendments are
dated, each with a new lock and tag.

| paper | phase | protocol and amendments | results | tags |
|---|---|---|---|---|
| segmenter (LR-HSMM) and window selector | Phase 2 (E1b, E4) | [PROTOCOL_V2_LOCKED](docs/PROTOCOL_V2_LOCKED.md) ([amendments](docs/PROTOCOL_V2_LOCKED.md#amendments)) | [E1b_RESULTS](docs/E1b_RESULTS.md), [E4_RESULTS](docs/E4_RESULTS.md) | [`protocol-v2-lock`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-v2-lock), [`e1b-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/e1b-prereg), [`e4-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/e4-prereg) |
| RF with original labels | Phase 6 | [PROTOCOL_V5_PREREG](docs/PROTOCOL_V5_PREREG.md) ([amendments](docs/PROTOCOL_V5_PREREG.md#amendments)) | [P6_RESULTS](docs/P6_RESULTS.md) | [`protocol-v5-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-v5-prereg), [`protocol-v5-prereg-a1`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-v5-prereg-a1), [`phase6-results`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase6-results) |
| exchanges with half of the recordings (RF) | Phase 7A | [PROTOCOL_PHASE7A](docs/PROTOCOL_PHASE7A.md) ([amendments](docs/PROTOCOL_PHASE7A.md#amendments)) | [P7A_RESULTS](docs/P7A_RESULTS.md) | [`protocol-phase7a-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7a-prereg), [`protocol-phase7a-prereg-a1`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7a-prereg-a1), [`phase7a-results`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7a-results) |
| CNN; RF and CNN exchanges and the 5 % shift; gains over phase-free | Phase 7C | [PROTOCOL_PHASE7C](docs/PROTOCOL_PHASE7C.md) ([amendments A1–A3](docs/PROTOCOL_PHASE7C.md#amendments)) | [P7C_RESULTS](docs/P7C_RESULTS.md), [P7C_ADDENDUM](docs/P7C_ADDENDUM.md) | [`protocol-phase7c-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7c-prereg), [`protocol-phase7c-prereg-a1`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7c-prereg-a1), [`protocol-phase7c-prereg-a2`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7c-prereg-a2), [`protocol-phase7c-prereg-a3`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7c-prereg-a3), [`phase7c-results`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7c-results), [`phase7c-closed`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7c-closed) |
| shift curves, falling below phase-free, Linear model and systole–diastole contrast (exploratory) | Phase 7E (E3, E5, E6) | [PROTOCOL_PHASE7E](docs/PROTOCOL_PHASE7E.md), [PROTOCOL_PHASE7E_A1](docs/PROTOCOL_PHASE7E_A1.md) | [P7E_RESULTS](docs/P7E_RESULTS.md), [P7E_ADDENDUM](docs/P7E_ADDENDUM.md) | [`protocol-phase7e-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7e-prereg), [`protocol-phase7e-prereg-a1`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7e-prereg-a1), [`phase7e-results`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7e-results), [`phase7e-closed`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7e-closed) |
| replacement segmenter | Phase 7D-1 | [PROTOCOL_PHASE7D1](docs/PROTOCOL_PHASE7D1.md), [PROTOCOL_PHASE7D1_A1](docs/PROTOCOL_PHASE7D1_A1.md) | [P7D1_RESULTS](docs/P7D1_RESULTS.md), [P7D1_ADDENDUM](docs/P7D1_ADDENDUM.md), [P7D1_AUDIT](docs/P7D1_AUDIT.md) (post hoc) | [`protocol-phase7d1-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7d1-prereg), [`protocol-phase7d1-prereg-a1`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7d1-prereg-a1), [`phase7d1-results`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7d1-results), [`phase7d1-closed`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7d1-closed) |
| CinC 2016 comparison (Discussion) | Phase 7B | [PROTOCOL_PHASE7B](docs/PROTOCOL_PHASE7B.md) ([amendments](docs/PROTOCOL_PHASE7B.md#amendments)) | [P7B_RESULTS](docs/P7B_RESULTS.md), [P7B_DIAGNOSTICS](docs/P7B_DIAGNOSTICS.md) (post hoc) | [`protocol-phase7b-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7b-prereg), [`protocol-phase7b-prereg-a1`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7b-prereg-a1), [`phase7b-results`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7b-results), [`phase7b-closed`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7b-closed) |
| values marked * | computed after the results | none | [`results/paper/paper_extra.csv`](results/paper/paper_extra.csv) ([`scripts/paper_extra.py`](scripts/paper_extra.py)) | none |

Phase 5 ([PROTOCOL_V4_PREREG](docs/PROTOCOL_V4_PREREG.md), [P5_RESULTS](docs/P5_RESULTS.md)) first asked whether correct
phase timing matters; the paper reports none of its numbers. Every number in the paper is listed with its source in
[`paper_embc/NUMBERS.md`](paper_embc/NUMBERS.md).

**Rebuild the numbers, figures and PDF** (`.venv`, see Setup below; LaTeX with pdflatex and bibtex):
```bash
.venv/bin/python scripts/paper_extra.py          # results/paper/paper_extra.csv (the values marked *)
.venv/bin/python scripts/paper_numbers.py        # results/paper/paper_numbers.csv, read from the committed outputs
.venv/bin/python scripts/paper_figures.py        # results/paper/fig_shift_curves.pdf, fig_real_segmenter.pdf
.venv/bin/python scripts/paper_embc_design.py    # paper_embc/fig_design.pdf
.venv/bin/python scripts/paper_embc_table.py     # paper_embc/table_swaps.tex
.venv/bin/python scripts/paper_embc_numbers.py   # paper_embc/NUMBERS.md
sh paper_embc/get_ieee_template.sh               # once: IEEEtran.cls and IEEEtran.bst (not committed)
sh paper_embc/build.sh                           # paper_embc/main.pdf
.venv/bin/python scripts/check_paper_embc.py --final
```

**Earlier course project.** Phases 1 to 3, described below, are the earlier EC418 course project; the sections below are
kept as they were.

**Also on `main` (course project documents, kept in this merge).** Start with [`docs/INDEX.md`](docs/INDEX.md) (all
documents, in order), [`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md), [`docs/INTERPRETATION_GUIDE.md`](docs/INTERPRETATION_GUIDE.md)
and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md); errata in [`docs/ERRATA_PHASE2.md`](docs/ERRATA_PHASE2.md).
The WEKA 3.9.7 JARs are no longer tracked in Git: install them with `.venv/bin/python scripts/install_weka_jars.py`
(see [`tools/WEKA_DEPENDENCIES.md`](tools/WEKA_DEPENDENCIES.md)). This replaces the note in Setup below that the JARs are
committed in `tools/`. Citation: [`CITATION.cff`](CITATION.cff); third-party notices: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

# EC418 — Patient-level, leakage-audited wavelet murmur detection on CirCor (WEKA + Python)

NIT Warangal · EC418 Biomedical Instrumentation & Signal Processing · Assignment-2 validation phase.

**Status:** Phase 1 (validation pilot) frozen at tag `v1.0-pilot` + wording errata (`docs/ERRATA_v1.md`).
Phase 2 pre-registered in `docs/PROTOCOL_V2_LOCKED.md` (tag `protocol-v2-lock`). Read `docs/GO_NO_GO.md`,
then `docs/PILOT_RESULTS.md`.

Working title: *Physiology-Aligned Multiresolution Analysis for Patient-Independent Heart-Murmur Detection:
A Comparative Study of Wavelet and Fourier Features*.
Every number in `docs/` comes from a script in this repo run on the real CirCor files.

## Licence
My code in this repository is Copyright (C) 2026 Parth Mishra and licensed under the GNU General Public License, version 3 or (at
your option) any later version (GPL-3.0-or-later, see `LICENSE`). It comes with no warranty.
Third-party and derived files keep their own licences and notices: see `THIRD_PARTY.md`.
The datasets, data derived from them and the literature material in `references/` are **not** covered by my licence.

## What is here
```
configs/      protocol.json (LOCKED), folds_patient_level.csv (+sha256), PROTOCOL copy
docs/         RESEARCH_AUDIT, DATASET_AUDIT, PROTOCOL_LOCKED, BASELINE_AUDIT, PILOT_RESULTS, GO_NO_GO
src/ec418/    data/ (loader, subject linkage) preprocessing/ wavelets/ (WPD, STFT, exact baseline DWT port)
              features/ evaluation/ (splits, metrics incl. OFFICIAL weighted accuracy) weka/ (ARFF + Java runner)
scripts/      01 audit · 02 features · 03 B1 realign · 04 folds · 05 H1 leakage · 06 WEKA runs · 07 analysis
              08 figures · 09 quality (exploratory)
tests/        39 unit/integration tests (pytest)
references/   baseline repo snapshot (MIT), official Challenge scoring code (vendored, unmodified)
results/      tables/ figures/ predictions/ logs/
tools/        WEKA 3.9.7 jars (from the python-weka-wrapper3 0.3.3 sdist on PyPI; committed; WEKA is GPL-3.0)
```

## Setup (macOS Apple Silicon or Linux)
```bash
# Python 3.11+ and a JDK 11+ (macOS: brew install openjdk; or Temurin)
uv venv -p 3.12 .venv && uv pip install -p .venv -e .
# WEKA 3.9.7 jars are already committed in tools/ (WEKA is GPL-3.0); nothing to download.
# To re-obtain them: either the official installer from waikato.github.io/weka-wiki, or
pip download --no-deps python-weka-wrapper3==0.3.3 -d /tmp/pww3 && \
  tar xzf /tmp/pww3/python_weka_wrapper3-0.3.3.tar.gz -C /tmp/pww3 && \
  cp /tmp/pww3/python_weka_wrapper3-0.3.3/python/weka/lib/{weka,mtj,arpack_combined,core}.jar tools/
```

## Data
Official: https://physionet.org/content/circor-heart-sound/1.0.3/ (open, ODC-By). On the Mac:
```bash
wget -r -N -c -np https://physionet.org/files/circor-heart-sound/1.0.3/   # ~0.6 GB
# put training_data/*  ->  data/raw/circor_training_data/   (also training_data.csv, SHA256SUMS.txt)
```
This validation run used the identical training-set copy redistributed in github.com/chihoon1/Murmur
(PhysioNet was unreachable from the build machine); 10,433/10,434 files pass PhysioNet's SHA256SUMS.
See `docs/DATASET_AUDIT.md §1` for how to re-verify against PhysioNet, and note the v1.0.3 `Outcome` column.

## Reproduce everything (≈ 1.5–2 h on 2 CPU cores; faster on an M5 Pro)
```bash
.venv/bin/python -m pytest -q                                  # 39 tests
.venv/bin/python scripts/01_dataset_audit.py
.venv/bin/python scripts/02_extract_features.py                # ~3 min
.venv/bin/python scripts/03_b1_realign_shipped_features.py     # baseline features + 1e-15 verification
.venv/bin/python scripts/04_make_folds.py                      # must reproduce configs/folds_patient_level.sha256
.venv/bin/python scripts/05_h1_leakage_b1.py
.venv/bin/python scripts/06_run_patient_level_weka.py main B0,B1,W_stft,W_wpd_db4,A_stft,A_wpd_db4 RF,SMO,MLP,LR 2
.venv/bin/python scripts/06_run_patient_level_weka.py wavelet_sensitivity W_wpd_db6,W_wpd_sym8,W_wpd_coif3,A_wpd_db6,A_wpd_sym8,A_wpd_coif3 RF 2
.venv/bin/python scripts/07_analyze.py main wavelet_sensitivity
.venv/bin/python scripts/08_figures_signals.py
.venv/bin/python scripts/09_quality_exploratory.py             # optional, exploratory
sha256sum -c <(cat configs/folds_patient_level.sha256 | sed 's/$/  configs\/folds_patient_level.csv/')
```
Single-fold WEKA command line (no GUI), as logged in `results/logs/weka_cli_demo_A_wpd_db4_r0_f0.log`:
```bash
java -cp "tools/*" weka.classifiers.trees.RandomForest -I 300 -K 0 -S 1 \
  -t experiments/main/arff/A_wpd_db4_r0_f0_outer_train.arff -T experiments/main/arff/A_wpd_db4_r0_f0_outer_test.arff -o -v
```

## Integrity notes
* Protocol and folds were frozen (git commit `Lock protocol and folds before modelling`) before any model ran.
* WEKA's row-wise CV is never used; folds are subject-grouped in Python. IDs are never ARFF attributes.
* Aligned-feature results use the dataset's expert-assisted segmentation → "oracle-segmentation-assisted".
* AI assistance (Claude) was used to write code and drafts; every reported number is reproducible from
  the scripts above. Disclose this in the report, and have each team member re-run and explain the pipeline.
