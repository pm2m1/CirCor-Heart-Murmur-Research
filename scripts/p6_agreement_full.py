"""POST-AUDIT, FULL DENOMINATOR (descriptive; not pre-registered): agreement of the automatic segmentation with the
CirCor reference annotations over all 3,007 binary-task recordings (docs/P6_AUDIT.md, finding 1).

The pre-registered summary (results/tables/p6/seg_error_summary.csv, docs/PROTOCOL_V5_PREREG.md 1.5.1) is computed over
the 2,961 recordings with at least one reference onset matched within 150 ms; it stays as committed. Here the 46
recordings without any matched onset (45 whose reference onsets are all unmatched, 1 without reference onsets) count as
failures, i.e. above every tested level (their per-recording disagreement is set to +infinity). Reported: the
matched-only summary (2,961, as before), the failure rate (46/3,007), full-denominator quantiles and the share of all
3,007 recordings below each tested f, the share of recordings with any unmatched reference onset and the share of
reference onsets unmatched. Input: results/tables/p6/seg_error.csv only (no murmur label, feature or prediction); the
figure redraws the committed Q1 curve (results/tables/p6/q1_curve.csv, RF stft, R1 and R2) with full-denominator shading.
usage: .venv/bin/python scripts/p6_agreement_full.py
-> results/tables/p6/agreement_full_denominator.csv, results/figures/p6_tolerance_fulldenom.png
"""
import json

import numpy as np
import pandas as pd

STATUS = "post-audit, full denominator (descriptive; not pre-registered)"
CFG = json.load(open("configs/protocol_v5.json"))
LEVELS = CFG["arms"]["G"]["levels"]
M = CFG["margin"]
TR_MS = CFG["decision"]["median_T_r_cols"] * CFG["pipeline"]["ms_per_column"]
L = pd.read_csv(CFG["outputs"]["seg_error"])
N = len(L)
if N != 3007 or not L.rec_id.is_unique:
    raise SystemExit("seg_error.csv does not hold the 3,007 binary-task recordings once each")
matched = L.err_frac.notna()
if not (matched == L.med_abs_err_ms.notna()).all():
    raise SystemExit("matched flags of the fraction and the ms columns differ")
fail = ~matched
frac_full = L.err_frac.where(matched, np.inf).to_numpy()
ms_full = L.med_abs_err_ms.where(matched, np.inf).to_numpy()
rows = []


def put(quantity, denominator, value, note=""):
    rows.append(dict(status=STATUS, quantity=quantity, denominator=denominator, value=float(value), note=note))


for q, p in [("median", 0.5), ("p25", 0.25), ("p75", 0.75), ("p90", 0.9)]:
    put(f"pooled_frac_T_{q}_matched_only", int(matched.sum()), L.err_frac[matched].quantile(p),
        "pre-registered summary: recordings with >= 1 matched onset only")
    put(f"pooled_ms_{q}_matched_only", int(matched.sum()), L.med_abs_err_ms[matched].quantile(p), "as above, ms")
for q, p in [("median", 50), ("p25", 25), ("p75", 75), ("p90", 90)]:
    put(f"pooled_frac_T_{q}_full", N, np.percentile(frac_full, p), "failures counted as above every level (+inf)")
    put(f"pooled_ms_{q}_full", N, np.percentile(ms_full, p), "failures counted as +inf")
put("failures_no_matched_onset", N, int(fail.sum()), "recordings without any reference onset matched within 150 ms")
put("failure_rate", N, fail.mean())
put("failures_with_reference_onsets_all_unmatched", N, int((fail & (L.n_ref_onsets > 0)).sum()))
put("failures_without_reference_onsets", N, int((fail & (L.n_ref_onsets == 0)).sum()))
for f in LEVELS:
    put(f"share_below_f_{f}_full", N, (frac_full < f).mean(), f"f = {f} ({f * TR_MS:g} ms at median T_r); failures count as above")
    put(f"share_below_f_{f}_matched_only", int(matched.sum()), (L.err_frac[matched] < f).mean(), "pre-registered denominator")
has_ref = L.n_ref_onsets > 0
any_un = (L.n_matched_S1 + L.n_matched_S2) < L.n_ref_onsets
put("share_recordings_with_any_unmatched_reference_onset", int(has_ref.sum()), any_un[has_ref].mean(),
    "recordings with >= 1 reference onset")
put("share_reference_onsets_unmatched", int(L.n_ref_onsets.sum()),
    1 - (L.n_matched_S1.sum() + L.n_matched_S2.sum()) / L.n_ref_onsets.sum(), "denominator = reference onsets")
T = pd.DataFrame(rows)
T.to_csv("results/tables/p6/agreement_full_denominator.csv", index=False)
V = T.set_index("quantity").value

# figure: the committed Q1 curve with full-denominator shading
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CUR = pd.read_csv("results/tables/p6/q1_curve.csv")
CUR = CUR[(CUR.clf == CFG["classifiers"]["decides"]) & (CUR.rep == CFG["representations"]["primary"])]
INK, INK2, GRID, BAND = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#eeeeee"
C_R1, C_R2, C_REF = "#257de0", "#f47230", "#8a8a8a"
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, xkey, xlab, unit in [(axes[0], "f", "added misalignment f (fraction of a cardiac cycle, log scale)", "frac_T"),
                             (axes[1], "ms", f"added misalignment (ms, f × median T_r = {TR_MS:g} ms; log scale)", "ms")]:
    scale = 1.0 if xkey == "f" else TR_MS
    med, lo, hi, p90 = (V[f"pooled_{unit}_{q}_full"] for q in ["median", "p25", "p75", "p90"])
    ax.axhspan(-M, M, color=BAND, zorder=0)
    ax.axhline(0, color=INK2, lw=1)
    ax.axvspan(lo, hi, color=C_REF, alpha=0.18, lw=0, zorder=0)
    ax.axvline(med, color=C_REF, lw=1.5)
    ax.axvline(p90, color=C_REF, lw=1.2, ls="--")
    ax.text(med * 1.04, 0.97, "agreement with reference annotations, all 3,007 recordings:\nmedian (line), IQR (shaded), "
            f"90th pct (dashed);\n{int(V['failures_no_matched_onset'])}/3,007 ({V['failure_rate']:.1%}) without any matched "
            "onset counted as failures", transform=ax.get_xaxis_transform(), va="top", fontsize=7.5, color=INK2)
    for reg, col, dx in [("R1", C_R1, 0.97), ("R2", C_R2, 1.03)]:
        d = CUR[CUR.regime == reg].sort_values("f")
        x = d[xkey].values * dx
        ax.plot(x, d.delta, "-", color=col, lw=2, label=f"{reg} ({'retrained' if reg == 'R1' else 'deployed'})")
        ax.vlines(x, d.ci95_lo, d.ci95_hi, color=col, lw=2)
        ax.plot(x, d.delta, "o", ms=7, color=col, mec="white", mew=1.5)
    ax.set_xscale("log")
    ax.set_xticks([f * scale for f in LEVELS], [f"{f:g}" if xkey == "f" else f"{f * scale:g}" for f in LEVELS])
    ax.minorticks_off()
    ax.set_xlabel(xlab, color=INK)
    ax.set_ylabel("Δ AUROC = A − mean_k G_f,k (95 % CI)", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2)
axes[0].legend(frameon=False, fontsize=9, loc="center left")
axes[0].set_title("Tolerance curve, RF, stft — post-audit, full denominator", loc="left", fontsize=11, color=INK)
axes[1].set_title("Same curve in milliseconds (grey band ±0.03)", loc="left", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig("results/figures/p6_tolerance_fulldenom.png", dpi=160)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 80)
print(f"*** {STATUS} ***")
print(T.drop(columns="status").to_string(index=False))
