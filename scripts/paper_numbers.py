"""Paper numbers for the CinC paper: one row per number, read from committed outputs only (never recomputed).

Every number is located by (source_file, source_key) and copied as written in the source (CSV cells are read as text
and parsed with float()). Key grammar (also used by tests/test_paper_numbers.py, which re-reads every source):
  CSV : "<col>=<text> && <col>=<text> :: <value col>[|<low col>|<high col>]"   (exactly one row must match)
  JSON: "json:<dotted.path>[|<dotted.path low>|<dotted.path high>]"         (list items by integer index)
  text: "re:<regular expression with one group, or three: value, low, high>"  (exactly one match; "−" read as "-")
Numbers that exist in no committed output are listed in results/paper/paper_numbers_missing.csv, not computed here.
Phase 7D-1 numbers that exist only in the audit (docs/P7D1_AUDIT.md, post hoc) are read from its text as printed and are not
recomputed; their status is "post hoc (audit)".
Exception: rows from results/paper/paper_extra.csv (scripts/paper_extra.py) were computed after the results from committed
predictions with the registered bootstrap; their status says so and their phase_tag is "none".
Outputs: results/paper/paper_numbers.csv, results/paper/paper_numbers_missing.csv.
usage: .venv/bin/python scripts/paper_numbers.py
"""
import csv
import json
import os
import re

OUT = "results/paper"
COLS = ["id", "value", "CI_low", "CI_high", "CI_level", "unit", "description", "status", "source_file", "source_key", "phase_tag"]
TAGS = [("results/tables/p7d/agreement", "protocol-phase7d1-prereg"), ("results/tables/p7d/disagreement_bands.csv", "protocol-phase7d1-prereg"),
        ("results/tables/p7d/evaluation_sets.csv", "protocol-phase7d1-prereg"), ("results/tables/p7d/forecast.csv", "protocol-phase7d1-prereg"),
        ("results/tables/p7d/a1_", "protocol-phase7d1-prereg-a1"), ("results/tables/p7d/", "phase7d1-results"), ("docs/P7D1_AUDIT.md", "phase7d1-closed"),
        ("results/tables/p6/", "phase6-results"), ("results/tables/p7/", "phase7a-results"), ("results/tables/p7b/", "phase7b-results"),
        ("results/p7b_diagnostics/", "phase7b-closed"), ("results/tables/p7c/", "phase7c-results"), ("results/tables/p7e/", "phase7e-results"),
        ("configs/protocol_phase7e.json", "protocol-phase7e-prereg"), ("results/paper/paper_extra.csv", "none: computed after results (paper-cinc)")]


def phase_tag(path):
    for pre, tag in TAGS:
        if path.startswith(pre):
            return tag
    raise RuntimeError(f"no phase tag for {path}")


def _csv_rows(path):
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    head = [h if h else "Unnamed: 0" for h in rows[0]]
    return [dict(zip(head, r)) for r in rows[1:]]


def _json_get(obj, path):
    for p in path.split("."):
        obj = obj[int(p)] if isinstance(obj, list) else obj[p]
    return obj


def resolve(path, key):
    """-> (value, low, high) as floats (low/high None if the key names no interval)."""
    if key.startswith("json:"):
        parts = key[5:].split("|")
        obj = json.load(open(path))
        vals = [float(_json_get(obj, p)) for p in parts]
    elif key.startswith("re:"):
        m = re.findall(key[3:], open(path).read(), re.M)
        if len(m) != 1:
            raise RuntimeError(f"{path}: {len(m)} matches for {key}")
        vals = [float(x.replace("\u2212", "-")) for x in (m[0] if isinstance(m[0], tuple) else (m[0],))]
    else:
        sel, cols = key.split(" :: ")
        conds = [c.split("=", 1) for c in sel.split(" && ")] if sel else []
        rows = [r for r in _csv_rows(path) if all(r[c] == v for c, v in conds)]
        if len(rows) != 1:
            raise RuntimeError(f"{path}: {len(rows)} rows match {sel!r}")
        vals = [float(rows[0][c]) for c in cols.split("|")]
    return (vals[0], vals[1], vals[2]) if len(vals) == 3 else (vals[0], None, None)


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


ROWS, MISSING = [], []


def add(id_, path, key, unit, desc, status, ci_level=None):
    v, lo, hi = resolve(path, key)
    if (lo is None) != (ci_level is None):
        raise RuntimeError(f"{id_}: CI level given without an interval or vice versa")
    if ci_level is not None and ci_level not in (90, 95, 97.5):
        raise RuntimeError(f"{id_}: CI level {ci_level}")
    ROWS.append(dict(id=id_, value=repr(v), CI_low="" if lo is None else repr(lo), CI_high="" if hi is None else repr(hi),
                     CI_level="" if ci_level is None else ci_level, unit=unit, description=desc, status=status,
                     source_file=path, source_key=key, phase_tag=phase_tag(path)))


def missing(id_, desc, where):
    MISSING.append(dict(id=id_, description=desc, available_only_in=where))


T6, T7, T7B, T7C, T7E = "results/tables/p6/", "results/tables/p7/", "results/tables/p7b/", "results/tables/p7c/", "results/tables/p7e/"
D7B = "results/p7b_diagnostics/"

# ------------------------------------------------------------------ data flow, classes, folds
for i, (step, unit) in enumerate([("patient IDs (per-patient .txt headers)", "patients"), ("recordings listed in headers", "recordings"),
                                  ("murmur Unknown (excluded; never relabelled Absent)", "patients"), ("murmur Unknown recordings (excluded)", "recordings"),
                                  ("labelled patient IDs (Present + Absent)", "patients"), ("  Present", "patients"), ("  Absent", "patients"),
                                  ("linked biological-subject groups among labelled patients", "subjects"), ("binary-task recordings", "recordings"),
                                  ("  of Present patients", "recordings"), ("  of Absent patients", "recordings")]):
    add(f"flow_{i:02d}", T7 + "flow.csv", f"step={step} :: n", unit, f"data flow: {step.strip()}", "descriptive")
add("folds_repeats", "configs/protocol_phase7e.json", "json:data.repeats", "count", "repeats of the patient-level split", "registered")
add("folds_outer", "configs/protocol_phase7e.json", "json:data.outer_folds", "count", "outer folds per repeat", "registered")
add("folds_inner", T7 + "split_audit.csv", "repeat=0 && outer_fold=0 :: inner_folds", "count", "inner folds per outer training set (same in all 25 splits)", "registered")

# ------------------------------------------------------------------ correct-phase and phase-free AUROC, paired differences
add("auc_rf_correct", T6 + "auroc.csv", "clf=RF && rep=stft && column=R1:A :: auroc|ci95_lo|ci95_hi", "AUROC", "RF (stft), correct phases (Arm A)", "registered", 95)
add("auc_rf_pf", T7 + "auroc.csv", "clf=RF && rep=stft && column=R1:PF :: auroc|auroc_ci95_lo|auroc_ci95_hi", "AUROC", "RF (stft), phase-free", "registered", 95)
add("auc_cnn_correct", T7C + "auroc.csv", "model=CNN && arm=REF :: auroc|auroc_ci95_lo|auroc_ci95_hi", "AUROC", "CNN, correct phases (REF)", "registered", 95)
add("auc_cnn_pf", T7C + "auroc.csv", "model=CNN && arm=PF :: auroc|auroc_ci95_lo|auroc_ci95_hi", "AUROC", "CNN, phase-free", "registered", 95)
for m in ["linear", "contrast"]:
    add(f"auc_{m}_correct", T7E + "e6_baselines.csv", f"kind=auroc && model={m} :: estimate|lo95|hi95", "AUROC", f"E6 {m} baseline, correct phases", "exploratory", 95)
for m in ["RF", "CNN", "CNN - RF"]:
    add(f"diff_{m.replace(' - ', '_minus_').lower()}_correct_minus_pf", T7C + "contrasts.csv",
        f"model={m} && contrast=1 upside: correct - phase-free :: delta|ci95_lo|ci95_hi", "AUROC difference",
        f"{m}: correct-phase minus phase-free AUROC" + (" (difference of the two gains)" if " - " in m else ""), "registered", 95)
for m in ["linear", "contrast"]:
    for o in ["RF A", "CNN REF", "RF PF", "CNN PF"]:
        add(f"diff_{m}_minus_{o.replace(' ', '_').lower()}", T7E + "e6_baselines.csv", f"kind=difference && model={m} && other={o} :: estimate|lo95|hi95",
            "AUROC difference", f"E6 {m} minus {o} (correct phases, paired)", "exploratory", 95)

# ------------------------------------------------------------------ swaps: retrained and deployed
for arm, nm in [("SWsd", "SW_sd"), ("SWfull", "SW_full")]:
    for reg in ["R1", "R2"]:
        add(f"auc_rf_{reg}_{arm}", T6 + "auroc.csv", f"clf=RF && rep=stft && column={reg}:{arm} :: auroc|ci95_lo|ci95_hi", "AUROC",
            f"RF {'retrained' if reg == 'R1' else 'deployed'} {nm}", "registered", 95)
        add(f"auc_cnn_{reg}_{arm}", T7C + "auroc.csv", f"model=CNN && arm={reg}_{nm} :: auroc|auroc_ci95_lo|auroc_ci95_hi",
            "AUROC", f"CNN {'retrained' if reg == 'R1' else 'deployed'} {nm}", "registered", 95)
for reg in ["R1", "R2"]:
    add(f"auc_rf_{reg}_F050", T7 + "auroc.csv", f"clf=RF && rep=stft && column={reg}:F050 (mean of seeds) :: auroc|auroc_ci95_lo|auroc_ci95_hi", "AUROC",
        f"RF {'retrained' if reg == 'R1' else 'deployed'} F p=0.5 (mean of 5 seeds)", "registered", 95)
    add(f"auc_cnn_{reg}_F050", T7C + "auroc.csv", f"model=CNN && arm={reg}_F050 :: auroc|auroc_ci95_lo|auroc_ci95_hi", "AUROC",
        f"CNN {'retrained' if reg == 'R1' else 'deployed'} F p=0.5 (half swap)", "registered", 95)
for m in ["RF", "CNN"]:
    for c, d in [("retrained SW_sd loss", "retrained SW_sd loss"), ("deployed SW_sd loss", "deployed SW_sd loss"),
                 ("3 retrained SW_full loss", "retrained SW_full loss"), ("primary: deployed SW_full loss", "deployed SW_full loss"),
                 ("4 D050 = deployed - retrained loss at p = 0.5", "deployed minus retrained loss at F p=0.5"),
                 ("retrained G005 loss", "retrained G f=0.05 loss"), ("deployed G005 loss", "deployed G f=0.05 loss")]:
        add(f"loss_{m.lower()}_{slug(d)}", T7C + "contrasts.csv", f"model={m} && contrast={c} :: delta|ci95_lo|ci95_hi",
            "AUROC loss", f"{m}: {d} (AUROC(correct) - AUROC(arm); Phase 7C)", "registered", 95)
for q, d in [("L_R1", "retrained"), ("L_R2", "deployed")]:
    add(f"loss_rf_{d}_F050", T7 + "curves.csv", f"clf=RF && rep=stft && family=F && quantity={q} && dose=0.5 :: value|ci95_lo|ci95_hi", "AUROC loss",
        f"RF: {d} loss at F p=0.5", "registered", 95)
for lab, arms in [("SWsd", "SWsd"), ("SWfull", "SWfull"), ("F p=0.5", "F050")]:
    add(f"auc_linear_R1_{arms}", T7E + "e6_baselines.csv", f"kind=auroc_R1 && model=linear && other={lab} :: estimate|lo95|hi95", "AUROC",
        f"E6 linear retrained {lab}", "exploratory", 95)

# ------------------------------------------------------------------ deployed arms: AUROC, max(AUROC, 1 - AUROC), AUROC - PF; realised ms; RF/CNN losses
DEP = [("RF", "RF", "R2 SWsd"), ("RF", "RF", "R2 SWfull"), ("RF", "RF", "R2 F p=0.5 (Phase 7A)"),
       ("CNN", "CNN", "R2 SWsd"), ("CNN", "CNN", "R2 SWfull"), ("CNN", "CNN", "R2 F p=0.5"),
       ("linear", "E6 linear (exploratory)", "R2 SWsd"), ("linear", "E6 linear (exploratory)", "R2 SWfull"), ("linear", "E6 linear (exploratory)", "R2 F p=0.5"),
       ("contrast", "E6 contrast (exploratory)", "SWsd (unfitted)"), ("contrast", "E6 contrast (exploratory)", "SWfull (unfitted)"),
       ("contrast", "E6 contrast (exploratory)", "F p=0.5 (unfitted)")]
LEV = [("02", "0.02"), ("05", "0.05"), ("10", "0.1"), ("20", "0.2"), ("30", "0.3"), ("40", "0.4"), ("50", "0.5")]
for c, f in LEV:
    DEP += [("RF", "RF", f"R2 G f={f}"), ("CNN", "CNN", f"R2 G f={f} (7C)" if c == "05" else f"R2 G f={f} (E5)"),
            ("linear", "E6 linear (exploratory)", f"R2 G f={f}"), ("contrast", "E6 contrast (exploratory)", f"G f={f} (unfitted)")]
for ms in ["32", "56"]:
    DEP += [("RF", "RF", f"R2 {ms} ms"), ("CNN", "CNN", f"R2 {ms} ms (E5)"), ("linear", "E6 linear (exploratory)", f"R2 {ms} ms"),
            ("contrast", "E6 contrast (exploratory)", f"{ms} ms (unfitted)")]


for short, model, arm in DEP:
    st = "exploratory" if short in ("linear", "contrast") else "descriptive"
    key = f"model={model} && arm={arm} :: "
    add(f"dep_auc_{short}_{slug(arm)}", T7E + "deployed_arms.csv", key + "auroc|auroc_lo95|auroc_hi95", "AUROC", f"{short} deployed {arm}: AUROC", st, 95)
    add(f"dep_max_{short}_{slug(arm)}", T7E + "deployed_arms.csv", key + "max_auroc|max_lo95|max_hi95", "AUROC",
        f"{short} deployed {arm}: max(AUROC, 1 - AUROC)", st, 95)
    if short in ("RF", "CNN"):
        add(f"dep_minuspf_{short}_{slug(arm)}", T7E + "deployed_arms.csv", key + "minus_pf|minus_pf_lo95|minus_pf_hi95", "AUROC difference",
            f"{short} deployed {arm}: AUROC minus its phase-free model", "descriptive", 95)
for arm, lab in [(f"G{c}", f"G f={f}") for c, f in LEV] + [("ms28", "fixed 28 ms (realised 32 ms)"), ("ms56", "fixed 56 ms")]:
    add(f"realised_ms_{arm}", T7E + "e5_curves.csv", f"arm={arm} && model=RF :: realised_ms_median", "ms",
        f"{lab}: realised shift, median over outer-test rows (same for every model)", "descriptive")
    for m in ["RF", "CNN"]:
        add(f"e5_loss_{m.lower()}_{arm}", T7E + "e5_curves.csv", f"arm={arm} && model={m} :: loss|loss_lo95|loss_hi95", "AUROC loss",
            f"E5 {m} deployed loss, {lab}", "descriptive", 95)
    add(f"e5_rf_minus_cnn_{arm}", T7E + "e5_curves.csv", f"arm={arm} && model=RF :: rf_minus_cnn|rf_minus_cnn_lo95|rf_minus_cnn_hi95", "AUROC loss difference",
        f"E5 RF minus CNN deployed loss, {lab}", "registered" if arm == "G10" else "descriptive", 95)

# ------------------------------------------------------------------ Phase 7A dose-response, hump, growth
for row in _csv_rows(T7 + "curves.csv"):
    if row["clf"] == "RF" and row["rep"] == "stft" and row["family"] == "F":
        q, dose = row["quantity"], row["dose"]
        add(f"p7a_F_{q}_{dose}", T7 + "curves.csv", f"clf=RF && rep=stft && family=F && quantity={q} && dose={dose} :: value|ci95_lo|ci95_hi",
            "AUROC loss" if q != "D" else "AUROC loss difference", f"Phase 7A family F (RF stft), {q} at dose p={dose}", "descriptive", 95)
for c, d in [("MD_F", "mean deployed - retrained loss over doses (primary)"), ("ID_F (trapezoid)", "integrated difference (trapezoid)"),
             ("D_F(0.5)", "deployed - retrained loss at p=0.5"),
             ("IL_R1,F", "retrained integrated loss"), ("IL_R2,F", "deployed integrated loss"), ("MD_D", "family D mean difference")]:
    add(f"p7a_{slug(c)}", T7 + "contrasts.csv", f"clf=RF && rep=stft && contrast={c} :: delta|ci95_lo|ci95_hi", "AUROC loss",
        f"Phase 7A {c}: {d}", "registered", 95)
# hump and growth: every committed value (PROTOCOL_PHASE7A 3.3 item 2: descriptive secondary shape summaries, no labels). IL = trapezoid mean
# of the loss over the intermediate doses 0.1-0.9; L(0) = 0 (Arm A); H = IL - (L(0) + L(1)) / 2; G_R2 = L_R2(0.9) - L_R2(0.1).
HG = {"H_R1": "retrained hump: IL_R1 - [L_R1(0) + L_R1(1)]/2 (positive = intermediate doses lose more than the endpoint average)",
      "H_R2": "deployed hump: IL_R2 - [L_R2(0) + L_R2(1)]/2",
      "G_R2": "deployed growth: L_R2(0.9) - L_R2(0.1)"}
for clf, rep in [("RF", "stft"), ("RF", "wpd"), ("SMO", "stft"), ("SMO", "wpd")]:
    for fam in ["F", "D"]:
        for q, d in HG.items():
            c = f"{q},{fam}"
            id_ = f"p7a_{slug(c)}" if (clf, rep) == ("RF", "stft") else f"p7a_{clf.lower()}_{rep}_{slug(c)}"
            add(id_, T7 + "contrasts.csv", f"clf={clf} && rep={rep} && contrast={c} :: delta|ci95_lo|ci95_hi", "AUROC loss",
                f"Phase 7A {clf} {rep} family {fam}, {c}: {d}", "descriptive", 95)
add("p7a_MD_F_90", T7 + "contrasts.csv", "clf=RF && rep=stft && contrast=MD_F :: delta|ci90_lo|ci90_hi", "AUROC loss", "Phase 7A MD_F, 90 % CI", "registered", 90)

# ------------------------------------------------------------------ E4 sensitivity and specificity changes
for row in _csv_rows(T7E + "e4_calibration_threshold.csv"):
    if row["arm"] == "A":
        continue
    for w in ["sens", "spec"]:
        add(f"e4_d{w}_{slug(row['arm'])}_{row['threshold']}", T7E + "e4_calibration_threshold.csv",
            f"arm={row['arm']} && threshold={row['threshold']} :: d_{w}|d_{w}_lo95|d_{w}_hi95", "proportion",
            f"E4 {row['arm']}: change in {'sensitivity' if w == 'sens' else 'specificity'} vs A at {row['threshold']}", "descriptive", 95)

# ------------------------------------------------------------------ E1, E2, E3, E5 verdict numbers
S = T7E + "summary.json"
add("e1_primary", S, "json:E1_primary.estimate|E1_primary.lo95|E1_primary.hi95", "disagreement share", "E1 Present - Absent mean column disagreement", "registered", 95)
add("e1_primary_90", S, "json:E1_primary.estimate|E1_primary.lo90|E1_primary.hi90", "disagreement share", "E1 primary, 90 % CI", "registered", 90)
add("e1_quality_auc", S, "json:E1_quality.estimate|E1_quality.lo95|E1_quality.hi95", "AUROC", "E1 quality-only RF AUROC", "registered", 95)
add("e1_quality_noHR_auc", S, "json:E1_quality_noHR.estimate|E1_quality_noHR.lo95|E1_quality_noHR.hi95", "AUROC",
    "E1 quality-only AUROC without heart-rate signals (added after lock, before any 7E outcome)", "descriptive", 95)
add("e1_hq_loss", S, "json:E1_hq_loss.estimate|E1_hq_loss.lo95|E1_hq_loss.hi95", "AUROC loss", "E1 high-agreement loss (A - Ahq, evaluation set)", "registered", 95)
for k, u in [("recordings_high_agreement", "recordings"), ("patients", "patients"), ("present", "patients"), ("absent", "patients")]:
    add(f"e1_hq_{k}", S, f"json:E1_hq_counts.{k}", u, f"E1 high-agreement set: {k}", "descriptive")
for arm in ["G005", "G010", "ms28", "ms56"]:
    for lvl, lo, hi in [(90, "lo90", "hi90"), (95, "lo95", "hi95")]:
        add(f"e2_slope_R2_{arm}_{lvl}", T7E + "e2_slopes.csv", f"arm={arm} && regime=R2 && kind=slope :: estimate|{lo}|{hi}", "AUROC loss difference",
            f"E2 deployed-loss slope high - low HR tertile, {arm}" + (" (32 ms realised)" if arm == "ms28" else ""), "registered", lvl)
for t in ["low", "mid", "high"]:
    add(f"e2_tertile_{t}_patients", T7E + "design_hr_tertiles.csv", f"tertile={t} :: patients", "patients", f"E2 {t} heart-rate tertile: patients", "descriptive")
    add(f"e2_tertile_{t}_present", T7E + "design_hr_tertiles.csv", f"tertile={t} :: present", "patients", f"E2 {t} heart-rate tertile: Present", "descriptive")
add("e2_boundary_low", T7E + "design_summary.json", "json:hr_tertile_boundaries_bpm.0", "bpm", "E2 tertile boundary low/mid", "descriptive")
add("e2_boundary_high", T7E + "design_summary.json", "json:hr_tertile_boundaries_bpm.1", "bpm", "E2 tertile boundary mid/high", "descriptive")
add("e3_primary_90", S, "json:E3_primary.estimate|E3_primary.lo90|E3_primary.hi90", "AUROC loss difference", "E3 retrained L(0.5) - L(0.2)", "registered", 90)
add("e3_primary_95", S, "json:E3_primary.estimate|E3_primary.lo95|E3_primary.hi95", "AUROC loss difference", "E3 retrained L(0.5) - L(0.2)", "registered", 95)
for c, f in LEV:
    add(f"e3_overlap_sd24_{c}", T7E + "design_overlap.csv", f"f={f} && overlap_with=sd24 :: mean_per_row", "share", f"E3 systole/diastole swap overlap at f={f}", "descriptive")
    for reg in ["R1", "R2"]:
        add(f"e3_loss_{reg}_{c}", T7E + "e3_curve.csv", f"f={f} && regime={reg} :: estimate|lo95|hi95", "AUROC loss",
            f"E3 RF {'retrained' if reg == 'R1' else 'deployed'} loss, graded shift f={f}", "descriptive", 95)
add("e5_primary_95", S, "json:E5_primary.estimate|E5_primary.lo95|E5_primary.hi95", "AUROC loss difference", "E5 RF - CNN deployed loss at f=0.1", "registered", 95)
add("e5_primary_90", S, "json:E5_primary.estimate|E5_primary.lo90|E5_primary.hi90", "AUROC loss difference", "E5 RF - CNN deployed loss at f=0.1", "registered", 90)
for k, d in [("E5_RF_largest_equivalent_f", "RF largest equivalent graded shift"), ("E5_CNN_largest_equivalent_f", "CNN largest equivalent graded shift"),
             ("E5_RF_smallest_below_pf_f", "RF smallest graded shift below phase-free"), ("E5_CNN_smallest_below_pf_f", "CNN smallest graded shift below phase-free")]:
    add(slug(k), S, f"json:{k}", "fraction of cycle", d, "registered")

# ------------------------------------------------------------------ Phase 7B: annotation-disagreement split and shortcut
for c, d in [("DL_HS = H->H - H->S", "primary DL_HS (all eligible recordings)"), ("DL_HS label-difference stratum", "DL_HS, label-difference stratum"),
             ("DL_HS identical-label stratum", "DL_HS, identical-label stratum")]:
    mt = {"DL_HS = H->H - H->S": "strat", "DL_HS label-difference stratum": "LD", "DL_HS identical-label stratum": "ID"}[c]
    add(f"p7b_{slug(c)}", T7B + "contrasts.csv", f"design=loso && contrast={c} && metric={mt} && clf=RF && rep=stft :: estimate|lo95|hi95", "AUROC difference",
        f"Phase 7B LOSO RF stft: {d}", "descriptive" if mt == "ID" else "registered", 95)
add("p7b_dl_hs_90", T7B + "contrasts.csv", "design=loso && contrast=DL_HS = H->H - H->S && metric=strat && clf=RF && rep=stft :: estimate|lo90|hi90", "AUROC difference",
    "Phase 7B primary DL_HS, 90 % CI", "registered", 90)
for arm, d in [("HH", "H->H"), ("HS", "H->S"), ("PF", "phase-free")]:
    add(f"p7b_auc_strat_{arm}", T7B + "auroc.csv", f"design=loso && clf=RF && rep=stft && arm={arm} && stat=strat :: auroc|lo95|hi95", "AUROC",
        f"Phase 7B LOSO stratified AUROC {d}", "registered", 95)
for col, d in [("recordings", "recordings"), ("recordings_common_nonempty", "recordings with non-empty common support"),
               ("identical_on_common", "recordings with identical labels on common support"), ("share_identical_nonempty", "share identical (non-empty common support)"),
               ("cols_differ_pooled", "pooled share of differing columns")]:
    add(f"p7b_annot_{col}", T7B + "annotation_disagreement_summary.csv", f"group=all :: {col}", "count" if "share" not in col and "pooled" not in col else "share",
        f"Phase 7B automatic vs corrected annotation: {d}", "descriptive")
for src in ["training-a", "training-e"]:
    for s in ["H", "PF"]:
        add(f"p7b_d5_{slug(src)}_{s}", D7B + "d5_within_source_cv.csv", f"source={src} && set={s} :: auroc|ci95_lo|ci95_hi", "AUROC",
            f"Phase 7B diagnostic D5: within-source 5-fold AUROC, {src}, {s}", "exploratory", 95)
for row in _csv_rows(D7B + "d6_source_predictability.csv"):
    add(f"p7b_d6_ovr_{slug(row['source'])}", D7B + "d6_source_predictability.csv", f"source={row['source']} :: ovr_auroc", "AUROC",
        f"Phase 7B diagnostic D6: source predictable from features, one-vs-rest AUROC {row['source']}", "exploratory")
add("p7b_d6_macro", D7B + "logs/d6.log", r"re:^macro OvR AUROC ([0-9.]+);", "AUROC", "Phase 7B diagnostic D6: macro one-vs-rest source AUROC", "exploratory")
missing("p7b_label_difference_stratum_size", "size of the 7B label-difference stratum (288 recordings: 159 normal, 129 abnormal) as one committed value",
        "docs/P7B_RESULTS.md section 3.2 (results/tables/p7b/a1_stratum_classes.csv holds per-source counts only)")

# ------------------------------------------------------------------ Phase 6 segmenter agreement
for k, u, d in [("recordings", "recordings", "recordings"), ("recordings_with_ref_onsets", "recordings", "recordings with reference onsets"),
                ("recordings_with_matched_onsets", "recordings", "recordings with >= 1 matched onset"),
                ("share_recordings_with_any_unmatched_onset", "share", "recordings with >= 1 unmatched onset"),
                ("ref_onsets_total", "onsets", "reference S1/S2 onsets"), ("share_unmatched_overall", "share", "reference onsets unmatched within 150 ms"),
                ("pooled_ms_median", "ms", "median |onset error| (matched)"), ("pooled_ms_p75", "ms", "75th percentile |onset error|"),
                ("pooled_ms_p90", "ms", "90th percentile |onset error|"), ("pooled_frac_T_median", "fraction of cycle", "median |onset error| as fraction of the cycle"),
                ("pooled_frac_T_p90", "fraction of cycle", "90th percentile |onset error| as fraction of the cycle"),
                ("T_r_ms_median", "ms", "median cycle length T_r"), ("onset_share_abs_err_le_30.5ms", "share", "onsets with |error| <= 30.5 ms"),
                ("onset_share_abs_err_le_50.5ms", "share", "onsets with |error| <= 50.5 ms")]:
    add(f"p6_seg_{slug(k)}", T6 + "seg_error_summary.csv", f"Unnamed: 0={k} :: value", u, f"Phase 6 automatic vs reference segmentation: {d}", "descriptive")
add("p6_tolerance_f", T6 + "tolerance.csv", " :: threshold_f", "fraction of cycle", "Phase 6 registered tolerance: smallest f with meaningful loss (R1)", "registered")
add("p6_tolerance_ms", T6 + "tolerance.csv", " :: threshold_ms", "ms", "Phase 6 registered tolerance in ms at the median cycle", "registered")
for c, f in LEV:
    add(f"p7e_residual_agreement_{c}", T7E + "design_overlap.csv", f"f={f} && overlap_with=A :: mean_per_row", "share",
        f"share of selected labelled columns unchanged by the graded shift f={f}", "descriptive")
# ------------------------------------------------------------------ Phase 7D-1: a real segmenter change (CinC-seg) on CirCor
# Status: "registered" = labelled endpoint (co-primary loss, 97.5 % CI; below phase-free); "descriptive" = registered secondary or
# descriptive output without a label (95 % CI; agreement, heart-rate groups, retrained, expert labels, no exclusions, sensitivity /
# specificity, arm AUROCs); "post hoc (audit)" = only in docs/P7D1_AUDIT.md, read as printed there (rounded), never recomputed.
T7D, AUD = "results/tables/p7d/", "docs/P7D1_AUDIT.md"
AGR = T7D + "agreement.csv"
for c, u, d in [("recordings", "recordings", "outer-test recordings"), ("patients", "patients", "patients"), ("rows", "rows", "recording x repeat rows"),
                ("column_disagreement_mean", "share of columns", "mean column disagreement"), ("column_disagreement_median", "share of columns", "median column disagreement"),
                ("column_disagreement_p90", "share of columns", "90th percentile column disagreement"), ("s1_s2_swap_mean", "share of columns", "S1/S2 swapped columns"),
                ("sys_dia_swap_mean", "share of columns", "systole/diastole swapped columns"),
                ("share_rows_majority_swapped", "share of rows", "rows with more than half of the systole/diastole columns swapped"),
                ("unmatched_150ms", "share of onsets", "onsets unmatched within 150 ms"), ("abs_p90_ms", "ms", "90th percentile |onset difference| (matched)"),
                ("share_equal", "share of onsets", "matched onsets equal"), ("share_earlier", "share of onsets", "matched onsets earlier"),
                ("share_later", "share of onsets", "matched onsets later")]:
    add(f"p7d_agree_{c}", AGR, f"group=overall && value=all :: {c}", u, f"Phase 7D-1 agreement CinC-seg vs original segmenter (outcome-blind): {d}", "descriptive")
for st in ["S1", "S2"]:
    add(f"p7d_agree_{st}_signed_mean_ms", T7D + "agreement_onsets.csv", f"state={st} :: signed_mean_ms", "ms", f"Phase 7D-1 mean signed {st} onset difference (CinC-seg - original)", "descriptive")
    add(f"p7d_agree_{st}_unmatched", T7D + "agreement_onsets.csv", f"state={st} :: unmatched_150ms", "share of onsets", f"Phase 7D-1 {st} onsets unmatched within 150 ms", "descriptive")
for b in ["[0.0, 0.05)", "[0.05, 0.1)", "[0.1, 0.2)", "[0.2, 0.3)", "[0.3, 0.5)", "[0.5, 0.7)", "[0.7, 1.0)"]:
    add(f"p7d_agree_band_{slug(b)}", T7D + "disagreement_bands.csv", f"column_disagreement={b} :: share_of_rows", "share of rows",
        f"Phase 7D-1 rows with column disagreement in {b}", "descriptive")
for cls in ["Present", "Absent"]:
    for rule, d in [("arm_A", "Arm A (original labels)"), ("primary_common_support", "common support, eligible under both (primary)"),
                    ("cincseg_alone", "eligible under CinC-seg alone (no exclusions)")]:
        add(f"p7d_recordings_{cls.lower()}_{rule}", T7D + "a1_eligibility.csv", f"cls={cls} && rule={rule} :: recordings_mean", "recordings per repeat",
            f"Phase 7D-1 {cls} recordings per repeat: {d}", "descriptive")
for col in ["patients_every_repeat", "present", "absent"]:
    add(f"p7d_expert_set_{col}", T7D + "evaluation_sets.csv", f"rule=eligible_es :: {col}", "patients", f"Phase 7D-1 expert-label evaluation set: {col}", "descriptive")
    add(f"p7d_cs_set_{col}", T7D + "evaluation_sets.csv", f"rule=eligible_cs :: {col}", "patients", f"Phase 7D-1 common-support set (eligible every repeat): {col}", "descriptive")
for grp in ["within", "above"]:
    gd = "<= 125 bpm (within CinC-seg's range)" if grp == "within" else "> 125 bpm (outside CinC-seg's range)"
    for col, u in [("patients", "patients"), ("present", "patients"), ("absent", "patients"), ("disagreement_mean", "share of columns"),
                   ("disagreement_median", "share of columns"), ("hr_min", "bpm"), ("hr_max", "bpm")]:
        add(f"p7d_hr_{grp}_{col}", T7D + "a1_hr_groups.csv", f"group={grp} :: {col}", u, f"Phase 7D-1 heart-rate group {gd}: {col} (A1; disagreement over recording rows)", "descriptive")
P7DM = {"RF": "RF", "CNN": "CNN", "linear": "linear", "contrast": "contrast"}
for row in _csv_rows(T7D + "res_auroc.csv"):
    m, a = row["model"], row["arm"]
    add(f"p7d_auc_{m}_{a}", T7D + "res_auroc.csv", f"model={m} && arm={a} :: estimate|lo95|hi95", "AUROC", f"Phase 7D-1 AUROC, {m}, arm {a}", "descriptive", 95)
for m in ["RF", "CNN"]:
    k = f"model={m} :: "
    add(f"p7d_loss_{m}", T7D + "res_primary.csv", k + "estimate|lo975|hi975", "AUROC loss", f"Phase 7D-1 co-primary: {m} AUROC(REF-cs) - AUROC(DEP-cs), 97.5 % CI (label: loss shown)", "registered", 97.5)
    add(f"p7d_loss_{m}_95", T7D + "res_primary.csv", k + "estimate|lo95|hi95", "AUROC loss", f"Phase 7D-1 co-primary: {m} AUROC(REF-cs) - AUROC(DEP-cs), 95 % CI", "registered", 95)
    add(f"p7d_forecast_{m}_low", T7D + "res_primary.csv", k + "predicted_low", "AUROC loss", f"Phase 7D-1 forecast range, low end, {m} (written before any outcome)", "descriptive")
    add(f"p7d_forecast_{m}_high", T7D + "res_primary.csv", k + "predicted_high", "AUROC loss", f"Phase 7D-1 forecast range, high end, {m}", "descriptive")
    add(f"p7d_below_pf_{m}", T7D + "res_below_pf.csv", k + "estimate|lo975|hi975", "AUROC difference",
        f"Phase 7D-1 below phase-free: {m} AUROC(PF-cs) - AUROC(DEP-cs), 97.5 % CI (label: not below phase-free)", "registered", 97.5)
    for grp in ["within", "above"]:
        gd = "<= 125 bpm" if grp == "within" else "> 125 bpm"
        add(f"p7d_hr_{grp}_loss_{m}", T7D + "res_hr.csv", f"group={grp} && model={m} :: estimate|lo95|hi95", "AUROC loss",
            f"Phase 7D-1 {m} loss REF-cs - DEP-cs in patients {gd} (A1 secondary, no label)", "descriptive", 95)
    for w in ["sens", "spec"]:
        for t in ["thr_spec80", "thr_wacc"]:
            kk = f"model={m} && threshold={t} && measure={w} :: "
            wd = "sensitivity" if w == "sens" else "specificity"
            add(f"p7d_{w}_{m}_{t}_ref", T7D + "res_sens_spec.csv", kk + "REFcs", "proportion", f"Phase 7D-1 {m} {wd} at {t}, REF-cs", "descriptive")
            add(f"p7d_{w}_{m}_{t}_dep", T7D + "res_sens_spec.csv", kk + "DEPcs", "proportion", f"Phase 7D-1 {m} {wd} at {t}, DEP-cs", "descriptive")
            add(f"p7d_{w}_change_{m}_{t}", T7D + "res_sens_spec.csv", kk + "change_estimate|change_lo95|change_hi95", "proportion",
                f"Phase 7D-1 {m} change in {wd} at {t}, DEP-cs - REF-cs", "descriptive", 95)
SEC = [("RET-cs loss", "ret_loss", ["RF", "CNN", "linear"], "loss after retraining on CinC-seg labels, REF-cs - RET-cs"),
       ("deployed minus retrained loss", "dep_minus_ret", ["RF", "CNN", "linear"], "deployed minus retrained loss, RET-cs - DEP-cs"),
       ("deployed loss", "loss", ["linear", "contrast"], "deployed loss REF-cs - DEP-cs"),
       ("expert labels: REF-es", "expert_ref_auc", ["RF", "CNN", "linear", "contrast"], "AUROC with the original labels on the expert-label support (838 patients)"),
       ("expert labels: DEP-es", "expert_dep_auc", ["RF", "CNN", "linear", "contrast"], "AUROC with the expert labels (838 patients)"),
       ("expert labels: loss", "expert_loss", ["RF", "CNN", "linear", "contrast"], "expert-label loss REF-es - DEP-es (null result, not equivalence)"),
       ("deployment without exclusions: loss", "noexcl_loss", ["RF", "CNN", "linear", "contrast"], "loss without exclusions, REF (all eligible) - DEP-all"),
       ("sensitivity (scores averaged over seeds): REFcs - DEPcs", "seedavg_loss", ["CNN"], "co-primary loss with scores averaged over seeds first (sensitivity analysis)")]
for grp, short, models, d in SEC:
    for m in models:
        add(f"p7d_{short}_{m}", T7D + "res_secondary.csv", f"group={grp} && model={m} :: estimate|lo95|hi95",
            "AUROC" if "auc" in short else ("AUROC difference" if short == "dep_minus_ret" else "AUROC loss"), f"Phase 7D-1 {m}: {d}", "descriptive", 95)
# audit only (post hoc; docs/P7D1_AUDIT.md, values as printed)
N3, CI = r"(−?\d+\.\d+)", r"\s+\[(−?\d+\.\d+),\s+(−?\d+\.\d+)\]"
for id_, key, u, d, lvl in [
        ("p7d_audit_hr_diff_RF", r"re:minus loss within the range: RF " + N3 + CI, "AUROC difference", "post hoc: RF loss above 125 bpm minus loss within", 95),
        ("p7d_audit_hr_diff_CNN", r"re:minus loss within the range: RF [^\n]*?, CNN " + N3 + CI, "AUROC difference", "post hoc: CNN loss above 125 bpm minus loss within", 95),
        ("p7d_audit_above_drop1_RF", r"re:Removing the single most influential patient gives RF " + N3 + CI, "AUROC loss",
         "post hoc: RF loss above 125 bpm after removing the most influential patient", 95),
        ("p7d_audit_above_drop2_CNN", r"re:For the CNN, removing two gives " + N3 + CI, "AUROC loss", "post hoc: CNN loss above 125 bpm after removing the two most influential patients", 95),
        ("p7d_audit_above_no_circor_limit_RF", r"re:125 bpm is RF " + N3 + CI, "AUROC loss",
         "post hoc: RF loss above 125 bpm without the 5 patients above the original segmenter's limit (154.9 bpm)", 95),
        ("p7d_audit_above_no_circor_limit_CNN", r"re:125 bpm is RF [^\n]*? and CNN " + N3 + CI, "AUROC loss",
         "post hoc: CNN loss above 125 bpm without the 5 patients above the original segmenter's limit", 95),
        ("p7d_audit_top3_share_RF", r"re:the 3 that contribute most carry (\d+) % \(RF\)", "percent of the loss", "post hoc: share of the RF loss above 125 bpm from 3 murmur patients", None),
        ("p7d_audit_top3_share_CNN", r"re:\(RF\) and\s+(\d+) % \(CNN\) of the loss", "percent of the loss", "post hoc: share of the CNN loss above 125 bpm from 3 murmur patients", None),
        ("p7d_audit_cnn_lo975_10000_min", r"re:\((\d\.\d+) to \d\.\d+\)\.", "AUROC loss", "post hoc: smallest CNN 97.5 % lower bound, 10,000 resamples x 5 seeds", None),
        ("p7d_audit_cnn_lo975_10000_max", r"re:\(\d\.\d+ to (\d\.\d+)\)\.", "AUROC loss", "post hoc: largest CNN 97.5 % lower bound, 10,000 resamples x 5 seeds", None),
        ("p7d_audit_cnn_seeds_lo975_above0", r"re:bound is above 0 in (\d+) of 200", "seeds of 200", "post hoc: seeds (2,000 resamples each) with CNN 97.5 % lower bound above 0", None),
        ("p7d_audit_cnn_share_le0", r"re:^(\d\.\d+) % of the registered resamples give a loss", "percent of resamples", "post hoc: registered resamples with CNN loss <= 0", None)]:
    add(id_, AUD, key, u, "Phase 7D-1 audit, " + d + " (as printed in docs/P7D1_AUDIT.md)", "post hoc (audit)", lvl)

# ------------------------------------------------------------------ computed after results (scripts/paper_extra.py; missing items 1-6)
PX = OUT + "/paper_extra.csv"
for row in _csv_rows(PX):
    unit = "AUROC difference" if ("minus" in row["id"] or "flipped" in row["id"]) else "AUROC loss"
    add(row["id"], PX, f"id={row['id']} :: estimate|lo95|hi95", unit, row["definition"], row["status"], 95)
    if row["item"] in ("1", "2"):
        add(row["id"] + "_90", PX, f"id={row['id']} :: estimate|lo90|hi90", unit, row["definition"] + ", 90 % CI", row["status"], 90)
missing("e4_cnn", "E4 sensitivity / specificity for the CNN or the E6 baselines", "not computed (audit m5)")

os.makedirs(OUT, exist_ok=True)
ids = [r["id"] for r in ROWS]
if len(ids) != len(set(ids)):
    raise RuntimeError("duplicate id: " + str([i for i in ids if ids.count(i) > 1][:5]))
with open(f"{OUT}/paper_numbers.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(ROWS)
with open(f"{OUT}/paper_numbers_missing.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, ["id", "description", "available_only_in"], lineterminator="\n")
    w.writeheader()
    w.writerows(MISSING)
print(f"{len(ROWS)} numbers -> {OUT}/paper_numbers.csv; {len(MISSING)} missing -> {OUT}/paper_numbers_missing.csv")
