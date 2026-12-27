# Experiments and protocols

Where each result comes from: the locked protocol, its amendments, the results document and the Git tag. Each protocol was
locked (SHA-256) and tagged before its results were computed; amendments are dated, each with a new lock and tag.

| paper | phase | protocol and amendments | results | tags |
|---|---|---|---|---|
| segmenter (LR-HSMM) and window selector | Phase 2 (E1b, E4) | [PROTOCOL_V2_LOCKED](PROTOCOL_V2_LOCKED.md) ([amendments](PROTOCOL_V2_LOCKED.md#amendments)) | [E1b_RESULTS](E1b_RESULTS.md), [E4_RESULTS](E4_RESULTS.md) | [`protocol-v2-lock`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-v2-lock), [`e1b-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/e1b-prereg), [`e4-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/e4-prereg) |
| RF with original labels | Phase 6 | [PROTOCOL_V5_PREREG](PROTOCOL_V5_PREREG.md) ([amendments](PROTOCOL_V5_PREREG.md#amendments)) | [P6_RESULTS](P6_RESULTS.md) | [`protocol-v5-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-v5-prereg), [`protocol-v5-prereg-a1`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-v5-prereg-a1), [`phase6-results`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase6-results) |
| exchanges with half of the recordings (RF) | Phase 7A | [PROTOCOL_PHASE7A](PROTOCOL_PHASE7A.md) ([amendments](PROTOCOL_PHASE7A.md#amendments)) | [P7A_RESULTS](P7A_RESULTS.md) | [`protocol-phase7a-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7a-prereg), [`protocol-phase7a-prereg-a1`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7a-prereg-a1), [`phase7a-results`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7a-results) |
| CNN; RF and CNN exchanges and the 5 % shift; gains over phase-free | Phase 7C | [PROTOCOL_PHASE7C](PROTOCOL_PHASE7C.md) ([amendments A1–A3](PROTOCOL_PHASE7C.md#amendments)) | [P7C_RESULTS](P7C_RESULTS.md), [P7C_ADDENDUM](P7C_ADDENDUM.md) | [`protocol-phase7c-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7c-prereg), [`protocol-phase7c-prereg-a1`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7c-prereg-a1), [`protocol-phase7c-prereg-a2`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7c-prereg-a2), [`protocol-phase7c-prereg-a3`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7c-prereg-a3), [`phase7c-results`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7c-results), [`phase7c-closed`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7c-closed) |
| shift curves, falling below phase-free, Linear model and systole–diastole contrast (exploratory) | Phase 7E (E3, E5, E6) | [PROTOCOL_PHASE7E](PROTOCOL_PHASE7E.md), [PROTOCOL_PHASE7E_A1](PROTOCOL_PHASE7E_A1.md) | [P7E_RESULTS](P7E_RESULTS.md), [P7E_ADDENDUM](P7E_ADDENDUM.md) | [`protocol-phase7e-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7e-prereg), [`protocol-phase7e-prereg-a1`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7e-prereg-a1), [`phase7e-results`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7e-results), [`phase7e-closed`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7e-closed) |
| replacement segmenter | Phase 7D-1 | [PROTOCOL_PHASE7D1](PROTOCOL_PHASE7D1.md), [PROTOCOL_PHASE7D1_A1](PROTOCOL_PHASE7D1_A1.md) | [P7D1_RESULTS](P7D1_RESULTS.md), [P7D1_ADDENDUM](P7D1_ADDENDUM.md), [P7D1_AUDIT](P7D1_AUDIT.md) (post hoc) | [`protocol-phase7d1-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7d1-prereg), [`protocol-phase7d1-prereg-a1`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7d1-prereg-a1), [`phase7d1-results`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7d1-results), [`phase7d1-closed`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7d1-closed) |
| CinC 2016 comparison (Discussion) | Phase 7B | [PROTOCOL_PHASE7B](PROTOCOL_PHASE7B.md) ([amendments](PROTOCOL_PHASE7B.md#amendments)) | [P7B_RESULTS](P7B_RESULTS.md), [P7B_DIAGNOSTICS](P7B_DIAGNOSTICS.md) (post hoc) | [`protocol-phase7b-prereg`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7b-prereg), [`protocol-phase7b-prereg-a1`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/protocol-phase7b-prereg-a1), [`phase7b-results`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7b-results), [`phase7b-closed`](https://github.com/pm2m1/CirCor-Heart-Murmur-Research/tree/phase7b-closed) |
| values marked * | computed after the results | none | [`results/paper/paper_extra.csv`](../results/paper/paper_extra.csv) ([`scripts/paper_extra.py`](../scripts/paper_extra.py)) | none |

Phase 5 ([PROTOCOL_V4_PREREG](PROTOCOL_V4_PREREG.md), [P5_RESULTS](P5_RESULTS.md)) first asked whether correct
phase timing matters; the paper reports none of its numbers. Every number in the paper is listed with its source in
[`paper_embc/NUMBERS.md`](../paper_embc/NUMBERS.md).

Phases 1 to 4 (dataset audit, wavelet and Fourier features, automatic segmentation, external test on ZCHSound) are described in
[`COURSE_PROJECT.md`](COURSE_PROJECT.md) and listed document by document in [`INDEX.md`](INDEX.md).

## Rebuild the paper
**Rebuild the numbers, figures and PDF** (`.venv`, see the README; LaTeX with pdflatex and bibtex):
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
