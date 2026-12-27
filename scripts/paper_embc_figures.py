"""EMBC versions of fig_shift_curves and fig_real_segmenter: the same drawing code and data as scripts/paper_figures.py
(read from results/paper/paper_numbers.csv), at the IEEE column width (252 TeX pt) with 8.5 pt text, so that no text is
scaled in the paper. Heights: shift curves 2.55 in, replacement segmenter 2.35 in. results/paper/ is not written.
Outputs: paper_embc/fig_shift_curves_embc.pdf and .png, paper_embc/fig_real_segmenter_embc.pdf and .png (PDF without creation date).
usage: .venv/bin/python scripts/paper_embc_figures.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_figures as pf  # noqa: E402

OUT = "paper_embc"
WIDTH = 252 / 72.27  # \columnwidth of IEEEtran (conference), inches
FS = 8.5
H_SHIFT = 2.55
H_REAL = 2.35


def main():
    pf.save(pf.draw_shift_curves(width=WIDTH, height=H_SHIFT, fs=FS), "fig_shift_curves_embc", out=OUT)
    pf.save(pf.draw_real_segmenter(width=WIDTH, height=H_REAL, fs=FS), "fig_real_segmenter_embc", out=OUT)
    print(f"figures -> {OUT}/fig_shift_curves_embc.{{pdf,png}}, {OUT}/fig_real_segmenter_embc.{{pdf,png}}")


if __name__ == "__main__":
    main()
