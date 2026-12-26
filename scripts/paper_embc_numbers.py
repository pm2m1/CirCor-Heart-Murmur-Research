"""paper_embc/NUMBERS.md: every number the EMBC text may need, grouped, generated (not typed).

Sources: results/paper/paper_numbers.csv (each row keeps its id, CI, CI level and status) and, for settings that are not
results (model sizes, bootstrap, margin, levels), the committed protocol or code file named on the line; for the few
descriptive numbers that are not in paper_numbers.csv, the committed results table named on their `tab_` line (TABLES). Values are rounded
once, half up, from the full-precision text; the full value is printed next to it. Excluded on purpose: the CNN rows with the
score turned round (x_cnn_*flipped*), as a precaution under the rule that flip-safe results stay out. A setting that cannot be read is
listed under "Missing", never filled in by hand. usage: .venv/bin/python scripts/paper_embc_numbers.py
"""
import csv
import json
import re
from decimal import ROUND_HALF_UP, Decimal

SRC, OUT = "results/paper/paper_numbers.csv", "paper_embc/NUMBERS.md"
EXCLUDE = re.compile(r"^x_cnn_.*flipped")
P7C, P7D, P7E, P7A = "configs/protocol_phase7c.json", "configs/protocol_phase7d1.json", "configs/protocol_phase7e.json", "configs/protocol_phase7a.json"

# (group, subgroup, id pattern); first match wins; order of the groups is the order in the file
RULES = [
    ("Data", "", r"^flow_"),
    ("Original labels", "", r"^(auc_(rf|cnn|linear|contrast)_(correct|pf)|diff_|x_cnn_minus_rf_correct|x_linear_minus_contrast_correct|e4_d(sens|spec)_pf_)"),
    ("Exchanged labels", "", r"^(auc_\w+_R[12]_(SW|F050)|loss_\w*(sw_|F050|f_p_0_5)|dep_\w*(sw|f_p_0_5)|x_\w*(SW|F050)|e4_\w*(sw|f_p_)|p7a_)"),
    ("Shifted labels", "", r"^(realised_|loss_\w*g_f_|dep_\w*(g_f_|_ms)|e5_|e3_|e2_|p6_|p7e_|x_\w*(_G\d\d|ms\d\d))"),
    ("Replacement segmenter", "agreement", r"^p7d_agree_"),
    ("Replacement segmenter", "loss for all patients (not retrained)", r"^(p7d_loss_|p7d_below_pf_|p7d_forecast_|p7d_auc_|p7d_audit_cnn_)"),
    ("Replacement segmenter", "up to and above 125 bpm", r"^(p7d_hr_|p7d_audit_(hr_|above_|top3_))"),
    ("Replacement segmenter", "sensitivity and specificity at fixed thresholds", r"^p7d_(sens|spec)_"),
    ("Replacement segmenter", "after retraining", r"^p7d_(ret_|dep_minus_ret_)"),
    ("Replacement segmenter", "expert labels", r"^p7d_expert_"),
    ("Replacement segmenter", "other: evaluation sets, no exclusions, seed-averaged scores", r"^p7d_"),
    ("Other committed numbers (not in the groups above)", "", r""),
]
GROUPS = ["Data", "Models", "Original labels", "Exchanged labels", "Shifted labels", "Replacement segmenter", "Statistics settings",
          "Other committed numbers (not in the groups above)"]


def _json(path, dotted):
    o = json.load(open(path))
    for k in dotted.split("."):
        o = o[int(k)] if isinstance(o, list) else o[k]
    return o


def _re(text, pattern):
    m = re.findall(pattern, text)
    if len(m) != 1:
        raise KeyError(f"{len(m)} matches for {pattern}")
    return m[0]


# settings: (group, subgroup, id, source file, description, reader returning the value as text)
SETTINGS = [
    ("Models", "", "set_rf_trees", "src/ec418/weka/arff.py", "RF: trees (WEKA RandomForest -I)",
     lambda p: _re(open(p).read(), r'"RF": \("weka\.classifiers\.trees\.RandomForest", "-I (\d+) ')),
    ("Models", "", "set_rf_statistics", P7A, "RF: statistics per phase arm (pipeline.features_phase_arms)",
     lambda p: _re(_json(p, "pipeline.features_phase_arms"), r"\((\d+) statistics")),
    ("Models", "", "set_pf_rf_features", P7A, "RF phase-free: features (phase_free.n_features)", lambda p: str(_json(p, "phase_free.n_features"))),
    ("Models", "", "set_cnn_mel_bands", P7C, "CNN: log-mel bands (frames.n_mels)", lambda p: str(_json(p, "frames.n_mels"))),
    ("Models", "", "set_cnn_conv_layers", P7C, "CNN: convolution layers (models.encoder.layers)", lambda p: str(len(_json(p, "models.encoder.layers")))),
    ("Models", "", "set_cnn_params", P7C, "CNN (phase-pooled): parameters", lambda p: str(_json(p, "models.phase_pooled.total_params"))),
    ("Models", "", "set_cnn_pf_params", P7C, "CNN phase-free: parameters", lambda p: str(_json(p, "models.phase_free.total_params"))),
    ("Models", "", "set_cnn_seeds", P7C, "CNN: training seeds", lambda p: str(len(_json(p, "seeds.training")))),
    ("Models", "", "set_band_hz", P7C, "band-pass filter (pipeline.preprocessing)", lambda p: _re(_json(p, "pipeline.preprocessing"), r"band-pass (\d+-\d+) Hz")),
    ("Models", "", "set_linear_values", P7E, "Linear (exploratory): per-phase mean log-mel values per recording",
     lambda p: _re(_json(p, "E6.baselines.linear"), r"\((\d+) values\)")),
    ("Models", "", "set_linear_C_grid", P7E, "Linear (exploratory): L2 penalty grid C", lambda p: _re(_json(p, "E6.baselines.linear"), r"C in \{([^}]*)\}")),
    ("Shifted labels", "", "set_shift_levels", P7E, "graded shift levels f (fraction of the cycle)", lambda p: ", ".join(str(x) for x in _json(p, "E3.levels_overlap"))),
    ("Replacement segmenter", "agreement", "set_cincseg_recordings", "results/tables/p7d/seg_training_list.csv",
     "CinC-seg: CinC 2016 training recordings (rows)", lambda p: str(sum(1 for _ in csv.DictReader(open(p))))),
    ("Statistics settings", "", "set_bootstrap_n", P7D, "bootstrap resamples (bootstrap.n_boot)", lambda p: str(_json(p, "bootstrap.n_boot"))),
    ("Statistics settings", "", "set_bootstrap_seed", P7D, "bootstrap seed", lambda p: str(_json(p, "bootstrap.seed"))),
    ("Statistics settings", "", "set_bootstrap_unit", P7D, "bootstrap unit: linked subjects", lambda p: _re(_json(p, "bootstrap.unit"), r"\((\d+)\)")),
    ("Statistics settings", "", "set_margin", P7D, "margin (rules.margin)", lambda p: str(_json(p, "rules.margin"))),
    ("Statistics settings", "", "set_floor", P7D, "floor (rules.floor)", lambda p: str(_json(p, "rules.floor"))),
    ("Statistics settings", "", "set_ci_coprimary", P7D, "co-primary loss CI percentiles (rules.ci_loss; 97.5 % CI)",
     lambda p: "-".join(str(x) for x in _json(p, "rules.ci_loss"))),
    ("Statistics settings", "", "set_ci95", P7E, "95 % CI percentiles (bootstrap.ci.95)", lambda p: "-".join(str(x) for x in _json(p, "bootstrap.ci.95"))),
]
E4_SPAN = "results/tables/e4_span_detector.csv"


def _e4_selected(path, murmur):
    """Share of 1-s windows the window selector keeps, for one murmur class; must be identical in every repeat."""
    vals = {r["predicted_annotated_frac"] for r in csv.DictReader(open(path)) if r["group"] == "murmur" and r["value"] == murmur}
    if len(vals) != 1:
        raise RuntimeError(f"{path}: {len(vals)} different predicted_annotated_frac values for murmur={murmur}")
    return vals.pop()


# descriptive numbers from committed results tables: (group, subgroup, id, source file, description, reader -> full-precision text)
TABLES = [
    ("Models", "window selector", "tab_e4_selected_frac_present", E4_SPAN,
     "window selector: share of 1-s windows kept, Present patients (group=murmur, value=Present, predicted_annotated_frac; "
     "identical in every repeat)", lambda p: _e4_selected(p, "Present")),
    ("Models", "window selector", "tab_e4_selected_frac_absent", E4_SPAN,
     "window selector: share of 1-s windows kept, Absent patients (group=murmur, value=Absent, predicted_annotated_frac; "
     "identical in every repeat)", lambda p: _e4_selected(p, "Absent")),
]
CSV_SETTINGS = {"folds_repeats", "folds_outer", "folds_inner"}       # in paper_numbers.csv, listed under statistics settings


def fmt(text):
    if text == "":
        return ""
    d = Decimal(text)
    if d == d.to_integral_value() and abs(d) >= 1:
        return f"{int(d):,}" if abs(d) >= 10000 else str(int(d))
    q = d.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    if q == 0 and d != 0:
        q = d.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    return str(q).replace("-", "\u2212")


def asprinted(row):
    """The audit's own text for an audit-only row, found with the row's committed regular expression (source_key "re:...")."""
    if not row["source_key"].startswith("re:"):
        raise RuntimeError(f"{row['id']}: audit row without a text key")
    m = re.findall(row["source_key"][3:], open(row["source_file"]).read(), re.M)
    if len(m) != 1:
        raise RuntimeError(f"{row['id']}: {len(m)} matches in {row['source_file']}")
    got = list(m[0]) if isinstance(m[0], tuple) else [m[0]]
    if [float(x.replace("\u2212", "-")) for x in got] != [float(row[c]) for c in ("value", "CI_low", "CI_high") if row[c]]:
        raise RuntimeError(f"{row['id']}: audit text differs from paper_numbers.csv")
    return [x.replace("-", "\u2212") for x in got]


def place(i):
    if i in CSV_SETTINGS:
        return "Statistics settings", ""
    for g, sub, pat in RULES:
        if re.search(pat, i):
            return g, sub
    raise RuntimeError(i)


def build():
    with open(SRC, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if not EXCLUDE.search(r["id"])]
    lines = {}
    for r in rows:
        g, sub = place(r["id"])
        if r["status"] == "post hoc (audit)":                              # already rounded in the audit: the text as printed there
            v, *lohi = asprinted(r)
        else:
            v, lohi = fmt(r["value"]), ([fmt(r["CI_low"]), fmt(r["CI_high"])] if r["CI_low"] else [])
        ci = f"{lohi[0]} to {lohi[1]}" if lohi else ""
        lines.setdefault((g, sub), []).append(
            f"| `{r['id']}` | {v} | {ci} | {r['CI_level']} | {r['status']} | {r['value']} | {r['description']} |")
    missing = []
    for g, sub, i, path, desc, read in SETTINGS:
        try:
            v = read(path)
        except (KeyError, IndexError, FileNotFoundError) as e:
            missing.append(f"- `{i}`: {desc} ({path}: {e})")
            continue
        lines.setdefault((g, sub), []).append(f"| `{i}` | {v} |  |  | setting | {path} | {desc} |")
    for g, sub, i, path, desc, read in TABLES:
        v = read(path)
        lines.setdefault((g, sub), []).append(f"| `{i}` | {fmt(v)} |  |  | descriptive | {v} | {desc}; {path} |")
    head = "| source id | value | CI | CI level | status | full value or source file | description |\n|---|---|---|---|---|---|---|"
    out = ["# EMBC 2027 number sheet", "",
           "Generated by `scripts/paper_embc_numbers.py` from `results/paper/paper_numbers.csv` and the committed protocol or code",
           "files named on each `set_` line; `tab_` lines come from the committed results table named on the line.",
           "Do not edit by hand. Values are rounded once (half up, 3 decimals; 4 when 3 would",
           "give 0; audit-only numbers as printed in the audit); take the printed value, do not round the full value again.",
           "Status as in `paper_numbers.csv`:",
           "registered, descriptive, exploratory, post hoc (audit), or computed after the results. Rows of the CNN with the score",
           "turned round (`x_cnn_*flipped*`) are left out on purpose.", ""]
    rank = {(g, sub): n for n, (g, sub, _) in enumerate(RULES)}         # subgroups in the order of RULES
    for g in GROUPS:
        out += [f"## {g}", ""]
        subs = sorted((k for k in lines if k[0] == g), key=lambda k: rank.get(k, -1))
        if not subs:
            out += ["(none)", ""]
        for k in subs:
            if k[1]:
                out += [f"### {k[1]}", ""]
            out += [head] + lines[k] + [""]
    out += ["## Missing", ""] + (missing or ["(none)"]) + [""]
    return "\n".join(out)


if __name__ == "__main__":
    with open(OUT, "w") as fh:
        fh.write(build())
    print("wrote", OUT)
