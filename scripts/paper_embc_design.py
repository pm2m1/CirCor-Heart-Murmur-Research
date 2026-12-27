"""paper_embc/fig_design.pdf (and .png): study design diagram for the EMBC paper. No data.

Same audio -> original or changed labels (shifted, exchanged, or from the replacement segmenter) -> three train/test
conditions (original; retrained; not retrained) -> patient-level AUROC -> loss. Original labels: white, solid edge; changed
labels: grey, hatched, dashed edge, so the two read apart in greyscale. One IEEE column (3.5 in), fonts 7.5 pt or larger (STIX, as in the other paper figures),
TrueType fonts embedded, no creation date. usage: .venv/bin/python scripts/paper_embc_design.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = "paper_embc/fig_design"
W, H = 3.5, 2.45
FS = 8.0          # body labels
FS_SMALL = 7.5    # smallest text in the figure
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": FS, "hatch.linewidth": 0.5})
ORIG = {"facecolor": "white", "edgecolor": "black", "linestyle": "-", "hatch": None}
CHG = {"facecolor": "#D9D9D9", "edgecolor": "black", "linestyle": (0, (3, 1.5)), "hatch": "////"}


def box(ax, x, y, w, h, text, style=None, fs=FS, weight="normal", lw=0.8):
    st = style or {"facecolor": "white", "edgecolor": "black", "linestyle": "-", "hatch": None}
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.04", lw=lw,
                                facecolor=st["facecolor"], edgecolor=st["edgecolor"], linestyle=st["linestyle"],
                                hatch=st["hatch"]))
    if text:
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight=weight, linespacing=1.15,
                bbox=None if st["hatch"] is None else {"facecolor": st["facecolor"], "edgecolor": "none", "pad": 0.6})


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color="black",
                                 shrinkA=0, shrinkB=0))


def main():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    box(ax, 1.75, 2.27, 1.9, 0.26, "Same audio, same windows", weight="bold")
    box(ax, 0.85, 1.80, 1.45, 0.30, "Original labels", ORIG)
    box(ax, 2.55, 1.76, 1.75, 0.46, "Changed labels\nshifted, exchanged or\nreplacement segmenter", CHG, fs=FS_SMALL)
    arrow(ax, 1.30, 2.14, 0.95, 1.95)
    arrow(ax, 2.20, 2.14, 2.50, 1.99)

    cols = [(0.62, "Original", ORIG, ORIG), (1.75, "Retrained", CHG, CHG), (2.88, "Not retrained", ORIG, CHG)]
    for x, title, tr, te in cols:
        box(ax, x, 1.03, 1.06, 0.66, None)
        ax.text(x, 1.27, title, ha="center", va="center", fontsize=FS, weight="bold")
        for dy, lab, st in [(0.0, "train", tr), (-0.22, "test", te)]:
            box(ax, x, 1.03 + dy, 0.78, 0.17, lab, st, fs=FS_SMALL, lw=0.7)

    box(ax, 1.75, 0.47, 3.32, 0.24, "Patient-level AUROC")
    for x, *_ in cols:
        arrow(ax, x, 0.70, x, 0.59)
    box(ax, 1.75, 0.15, 3.32, 0.24, "Loss = AUROC (original) \u2212 AUROC (changed labels)")
    arrow(ax, 1.75, 0.35, 1.75, 0.27)

    fig.savefig(OUT + ".pdf", metadata={"CreationDate": None, "Producer": None, "Creator": None})
    fig.savefig(OUT + ".png", dpi=600, metadata={"Software": None})
    plt.close(fig)
    print("wrote", OUT + ".pdf", OUT + ".png")


if __name__ == "__main__":
    main()
