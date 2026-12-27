"""Candidate CinC figures, drawn only from results/paper/paper_numbers.csv (itself read from committed outputs).

fig_shift_curves : AUROC of the not retrained models vs realised shift (median ms) for RF, CNN and linear, with 95 % CIs,
                   the original-label AUROC at 0 ms and the RF / CNN phase-free lines.
fig_swap_losses  : retrained vs deployed AUROC loss (95 % CI) by swap type (SW_sd, SW_full, F p=0.5) for RF and CNN.
                   The CNN F p=0.5 losses (tick marked *) were computed after the results (scripts/paper_extra.py).
fig_real_segmenter: Phase 7D-1 AUROC loss (original - new labels, 95 % CI) for RF and CNN: all patients (co-primary; its
                   registered 97.5 % CI is in the text), heart rate <= 125 bpm and > 125 bpm (A1 secondary), and the expert
                   labels (another support: 838 patients). n = patients with a murmur. Caption must carry the heart-rate and
                   few-patients qualifier of docs/P7D1_ADDENDUM.md section 1.
fig_shift_curves and fig_real_segmenter are drawn at the CinC column width (232.957 TeX pt), so that no text is scaled in the paper;
all their text is 9 pt. fig_swap_losses (3.35 in) is not in the paper. Outputs: results/paper/fig_*.pdf and .png (PDF without creation date).
draw_shift_curves() and draw_real_segmenter() take width, height and font size, so that scripts/paper_embc_figures.py can draw the
same figures at another size; importing this file draws nothing.
usage: .venv/bin/python scripts/paper_figures.py
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = "results/paper"
W = 3.35
WC = 232.957 / 72.27  # \columnwidth of cinc.cls, inches
FS = 9
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans", "svg.hashsalt": "paper"})
BASE = dict(plt.rcParams)


def paper_rc(fs=FS):
    return {"font.size": fs, "axes.labelsize": fs, "xtick.labelsize": fs, "ytick.labelsize": fs, "legend.fontsize": fs,
            "font.family": "STIXGeneral", "mathtext.fontset": "stix"}


PAPER = paper_rc()
# Okabe-Ito (colour-blind safe); every model also has its own marker
COL = {"RF": "#E69F00", "CNN": "#0072B2", "linear": "#009E73"}
MRK = {"RF": "o", "CNN": "s", "linear": "^"}
NAME = {"RF": "RF", "CNN": "CNN", "linear": "Linear (exploratory)"}

with open(f"{OUT}/paper_numbers.csv", newline="") as fh:
    NUM = {r["id"]: r for r in csv.DictReader(fh)}


def g(i):
    if i not in NUM:
        raise RuntimeError(f"paper number {i} missing")
    r = NUM[i]
    v = float(r["value"])
    return v, (float(r["CI_low"]) if r["CI_low"] else None), (float(r["CI_high"]) if r["CI_high"] else None)


def save(fig, name, out=OUT):
    fig.savefig(f"{out}/{name}.pdf", metadata={"CreationDate": None, "Producer": None, "Creator": None})
    fig.savefig(f"{out}/{name}.png", dpi=600, metadata={"Software": None})
    plt.close(fig)


# ------------------------------------------------------------------ figure 1
LEV = [("G02", "0_02"), ("G05", "0_05"), ("G10", "0_1"), ("G20", "0_2"), ("G30", "0_3"), ("G40", "0_4"), ("G50", "0_5")]
FLAB = ["", "0.05", "0.1", "0.2", "0.3", "0.4", "0.5"]
CORRECT = {"RF": "auc_rf_correct", "CNN": "auc_cnn_correct", "linear": "auc_linear_correct"}


def dep_id(m, lev):
    if m == "RF":
        return f"dep_auc_RF_r2_g_f_{lev}"
    if m == "CNN":
        return f"dep_auc_CNN_r2_g_f_{lev}_{'7c' if lev == '0_05' else 'e5'}"
    return f"dep_auc_linear_r2_g_f_{lev}"


def draw_shift_curves(width=WC, height=3.1, fs=FS):
    xs = [0.0] + [g(f"realised_ms_{a}")[0] for a, _ in LEV]

    plt.rcParams.update(paper_rc(fs))
    fig, ax = plt.subplots(figsize=(width, height))
    ax.axhline(0.5, color="#888888", lw=0.6, ls=":", zorder=0)
    ax.text(286, 0.505, "chance", color="#666666", ha="right", va="bottom")
    for m in ["RF", "CNN"]:
        pf = g(f"auc_{m.lower()}_pf")[0]
        ax.axhline(pf, color=COL[m], lw=0.9, ls=(0, (4, 2)), zorder=1)
    ax.text(286, g("auc_cnn_pf")[0] + 0.006, "CNN phase-free", color=COL["CNN"], ha="right", va="bottom")
    ax.text(212, g("auc_rf_pf")[0] - 0.008, "RF phase-free", color="#9A6A00", ha="right", va="top")
    for m in ["RF", "CNN", "linear"]:
        pts = [g(CORRECT[m])] + [g(dep_id(m, lev)) for _, lev in LEV]
        y = [p[0] for p in pts]
        ax.fill_between(xs, [p[1] for p in pts], [p[2] for p in pts], color=COL[m], alpha=0.13, lw=0, zorder=2)
        ax.plot(xs, y, color=COL[m], marker=MRK[m], ms=3.2, mew=0, label=NAME[m], zorder=4)
    ax.set_xlim(-8, 290)
    ax.set_ylim(0.1, 0.95)
    ax.set_xlabel("Median boundary shift (ms)")
    ax.set_ylabel("AUROC, not retrained")
    ax.spines[["right"]].set_visible(False)
    top = ax.secondary_xaxis("top")
    top.set_xticks(xs[1:])
    top.set_xticklabels(FLAB)  # the tick at 0.02 has no label: no room at 9 pt
    top.tick_params(length=2, pad=1)
    top.set_xlabel("Shift (fraction of cardiac cycle)", labelpad=3)
    ax.legend(loc="lower left", frameon=False, handlelength=1.6, borderaxespad=0.2, labelspacing=0.25)
    fig.tight_layout(pad=0.3)
    return fig


# ------------------------------------------------------------------ figure 2
SW = [("SW_sd", "sw_sd"), ("SW_full", "sw_full"), ("F p=0.5", "F050")]
RCOL = {"retrained": "#7F7F7F", "deployed": "#D55E00"}
RMRK = {"retrained": "o", "deployed": "s"}


def draw_swap_losses():
    plt.rcParams.update({k: BASE[k] for k in PAPER})
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.95), sharey=True)
    for ax, m in zip(axes, ["RF", "CNN"]):
        for j, (lab, key) in enumerate(SW):
            for k, reg in enumerate(["retrained", "deployed"]):
                if key == "F050":
                    i = f"x_cnn_loss_{'R1' if reg == 'retrained' else 'R2'}_F050" if m == "CNN" else f"loss_rf_{reg}_F050"
                else:
                    i = f"loss_{m.lower()}_{reg}_{key}_loss"
                x = j + (k - 0.5) * 0.32
                v, lo, hi = g(i)
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt=RMRK[reg], ms=3.6, color=RCOL[reg], mew=0, elinewidth=0.9, capsize=1.6,
                            capthick=0.7, label=reg if (m == "RF" and j == 0) else None)
        ax.axhline(0, color="#888888", lw=0.6)
        ax.set_xticks(range(3))
        ax.set_xticklabels([s + ("*" if (m == "CNN" and k == "F050") else "") for s, k in SW])
        ax.set_xlim(-0.6, 2.6)
        ax.set_title(m, fontsize=7, pad=3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("AUROC loss vs correct phases")
    axes[0].set_ylim(-0.05, 0.85)
    axes[0].legend(loc="upper left", frameon=False, handlelength=1.0, borderaxespad=0.1, labelspacing=0.25)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    return fig

# ------------------------------------------------------------------ figure 3
GRP = [("All\npatients", "p7d_cs_set_present", "p7d_loss_{m}_95"), ("Up to\n125 bpm", "p7d_hr_within_present", "p7d_hr_within_loss_{m}"),
       ("Above\n125 bpm", "p7d_hr_above_present", "p7d_hr_above_loss_{m}"), ("Expert\nlabels", "p7d_expert_set_present", "p7d_expert_loss_{m}")]


def draw_real_segmenter(width=WC, height=2.9, fs=FS):
    plt.rcParams.update(paper_rc(fs))
    fig, ax = plt.subplots(figsize=(width, height))
    ax.axhline(0, color="#888888", lw=0.6, zorder=0)
    ax.axhline(0.03, color="#888888", lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.axvline(2.5, color="#BBBBBB", lw=0.6, zorder=0)
    for j, (lab, n_id, l_id) in enumerate(GRP):
        for k, m in enumerate(["RF", "CNN"]):
            v, lo, hi = g(l_id.format(m=m))
            ax.errorbar(j + (k - 0.5) * 0.3, v, yerr=[[v - lo], [hi - v]], fmt=MRK[m], ms=3.6, color=COL[m], mew=0, elinewidth=0.9,
                        capsize=1.6, capthick=0.7, label=m if j == 0 else None)
    ax.set_xticks(range(len(GRP)))
    ax.set_xticklabels([f"{lab}\n(n = {int(g(n_id)[0])})" for lab, n_id, _ in GRP])
    ax.set_xlim(-0.55, 3.65)
    ax.set_ylim(-0.07, 0.45)
    ax.set_ylabel("AUROC loss")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=False, handlelength=1.0, borderaxespad=0.1, labelspacing=0.25)
    fig.tight_layout(pad=0.3)
    return fig


def main():
    save(draw_shift_curves(), "fig_shift_curves")
    save(draw_swap_losses(), "fig_swap_losses")
    save(draw_real_segmenter(), "fig_real_segmenter")
    print("figures -> results/paper/fig_shift_curves.{pdf,png}, fig_swap_losses.{pdf,png}, fig_real_segmenter.{pdf,png}")


if __name__ == "__main__":
    main()
