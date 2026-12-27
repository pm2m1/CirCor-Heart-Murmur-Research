"""Re-read every source of results/paper/paper_numbers.csv and check every value, independently of scripts/paper_numbers.py.

- each source file is tracked by git and byte-identical to its copy at the row's phase tag (rows computed after the
  results, phase_tag "none: ...", come from results/paper/paper_extra.csv: tracked and identical to the staged copy);
- results/paper/paper_extra_vs_audit.csv: every computed quantity is within 0.002 of docs/P7E_AUDIT.md or its committed
  reference;
- each value (and CI bound) equals the source cell exactly (CSV cells read as text with pandas, converted with float());
- the table schema, ids, statuses and CI levels are well formed; missing items are not in the table;
- Phase 7D-1: co-primary and below-phase-free rows carry 97.5 % CIs and the registered status; heart-rate groups carry their
  class counts; numbers that exist only in docs/P7D1_AUDIT.md are labelled post hoc (read as printed, never recomputed).
"""
import json
import os
import re
import subprocess

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE = os.path.join(ROOT, "results/paper/paper_numbers.csv")
MISSING = os.path.join(ROOT, "results/paper/paper_numbers_missing.csv")
COLS = ["id", "value", "CI_low", "CI_high", "CI_level", "unit", "description", "status", "source_file", "source_key", "phase_tag"]


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


@pytest.fixture(scope="module")
def table():
    return pd.read_csv(TABLE, dtype=str, keep_default_na=False)


def test_schema(table):
    assert list(table.columns) == COLS
    assert table["id"].is_unique
    assert set(table["status"]) <= {"registered", "descriptive", "exploratory", "post hoc (audit)",
                                    "computed after results, descriptive", "computed after results, exploratory"}
    after = table["phase_tag"].str.startswith("none")
    assert (table.loc[after, "source_file"] == "results/paper/paper_extra.csv").all()
    assert table.loc[after, "status"].str.startswith("computed after results").all()
    assert not table.loc[~after, "status"].str.startswith("computed after results").any()
    assert len(table) > 0
    for _, r in table.iterrows():
        has_ci = r["CI_low"] != ""
        assert has_ci == (r["CI_high"] != "") == (r["CI_level"] in ("90", "95", "97.5")), r["id"]
        if has_ci:
            assert float(r["CI_low"]) <= float(r["value"]) <= float(r["CI_high"]), r["id"]


def test_hump_growth_descriptive(table):
    # PROTOCOL_PHASE7A 3.3 item 2: hump and growth are descriptive secondary shape summaries (no labels)
    hg = table[table["source_key"].str.contains(r"contrast=(?:H_R1|H_R2|G_R2),[FD] ::", regex=True)]
    assert len(hg) == 24  # 4 classifier x representation, families F and D, H_R1 / H_R2 / G_R2
    assert (hg["status"] == "descriptive").all()
    assert set(hg["source_file"]) == {"results/tables/p7/contrasts.csv"}


def test_p7d_rows(table):
    t = table.set_index("id")
    # co-primaries and below phase-free: registered, 97.5 % CI from the committed result tables
    for i in ["p7d_loss_RF", "p7d_loss_CNN", "p7d_below_pf_RF", "p7d_below_pf_CNN"]:
        assert t.loc[i, "status"] == "registered" and t.loc[i, "CI_level"] == "97.5", i
        assert t.loc[i, "source_file"].startswith("results/tables/p7d/res_") and t.loc[i, "phase_tag"] == "phase7d1-results", i
    assert float(t.loc["p7d_loss_RF", "CI_low"]) > 0 and float(t.loc["p7d_loss_CNN", "CI_low"]) > 0      # "loss shown"
    assert float(t.loc["p7d_below_pf_RF", "CI_low"]) <= 0 and float(t.loc["p7d_below_pf_CNN", "CI_low"]) <= 0   # not below phase-free
    assert t.loc["p7d_loss_CNN_95", "CI_level"] == "95"
    # heart-rate groups (A1) with class counts
    for grp, n in [("within", (736, 155, 581)), ("above", (138, 24, 114))]:
        assert tuple(int(float(t.loc[f"p7d_hr_{grp}_{c}", "value"])) for c in ["patients", "present", "absent"]) == n
        for m in ["RF", "CNN"]:
            assert t.loc[f"p7d_hr_{grp}_loss_{m}", "status"] == "descriptive" and t.loc[f"p7d_hr_{grp}_loss_{m}", "CI_level"] == "95"
    assert [int(float(t.loc[f"p7d_expert_set_{c}", "value"])) for c in ["patients_every_repeat", "present", "absent"]] == [838, 171, 667]
    # audit-only numbers: post hoc, read from the committed audit text
    p7d = table[table["id"].str.startswith("p7d_")]
    aud = p7d["source_file"] == "docs/P7D1_AUDIT.md"
    assert aud.sum() == 12
    assert (p7d.loc[aud, "status"] == "post hoc (audit)").all() and (p7d.loc[aud, "phase_tag"] == "phase7d1-closed").all()
    assert (p7d.loc[aud, "source_key"].str.startswith("re:")).all()
    assert not (p7d.loc[~aud, "status"] == "post hoc (audit)").any()
    assert (table.loc[table["status"] == "post hoc (audit)", "source_file"] == "docs/P7D1_AUDIT.md").all()


def test_missing_not_in_table(table):
    miss = pd.read_csv(MISSING, dtype=str)
    assert list(miss.columns) == ["id", "description", "available_only_in"]
    assert not set(miss["id"]) & set(table["id"])


def test_sources_committed_and_unchanged_since_tag(table):
    for (path, tag), _ in table.groupby(["source_file", "phase_tag"]):
        _git("ls-files", "--error-unmatch", path)
        at_tag = _git("show", f":{path}") if tag.startswith("none") else _git("show", f"{tag}:{path}")
        with open(os.path.join(ROOT, path), "rb") as fh:
            assert fh.read() == at_tag, f"{path} differs from {tag}"


def test_extra_matches_audit():
    c = pd.read_csv(os.path.join(ROOT, "results/paper/paper_extra_vs_audit.csv"))
    extra = pd.read_csv(os.path.join(ROOT, "results/paper/paper_extra.csv"))
    assert (c["abs_diff"] <= 0.002).all(), c[c["abs_diff"] > 0.002]
    assert c[c["audit_location"].str.startswith("docs/P7E_AUDIT.md")]["id"].nunique() == 46  # 11 x 3 section 5 table, 5 x 2 M2, 2 paired, 1 M1
    assert set(c["id"]) - {"x_cnn_D050 (check only)"} <= set(extra["id"])
    assert set(extra["status"]) == {"computed after results, descriptive", "computed after results, exploratory"}
    lin = extra["id"].str.contains("linear|contrast")
    assert (extra.loc[lin, "status"] == "computed after results, exploratory").all()
    assert (extra.loc[~lin, "status"] == "computed after results, descriptive").all()


_CSV = {}


def _csv(path):
    if path not in _CSV:
        _CSV[path] = pd.read_csv(os.path.join(ROOT, path), dtype=str, keep_default_na=False)
    return _CSV[path]


def _reread(path, key):
    if key.startswith("json:"):
        obj = json.load(open(os.path.join(ROOT, path)))
        out = []
        for p in key[5:].split("|"):
            o = obj
            for part in p.split("."):
                o = o[int(part)] if isinstance(o, list) else o[part]
            out.append(float(o))
        return out
    if key.startswith("re:"):
        m = re.findall(key[3:], open(os.path.join(ROOT, path)).read(), re.M)
        assert len(m) == 1, (path, key)
        return [float(x.replace("\u2212", "-")) for x in (m[0] if isinstance(m[0], tuple) else (m[0],))]
    sel, cols = key.split(" :: ")
    df = _csv(path)
    mask = pd.Series(True, index=df.index)
    for cond in (sel.split(" && ") if sel else []):
        c, v = cond.split("=", 1)
        mask &= df[c] == v
    rows = df[mask]
    assert len(rows) == 1, (path, key, len(rows))
    # cells were read as text; Python float() is the exact (correctly rounded) conversion
    return [float(rows.iloc[0][c]) for c in cols.split("|")]


def test_every_value(table):
    bad = []
    for _, r in table.iterrows():
        got = _reread(r["source_file"], r["source_key"])
        want = [float(r["value"])] + ([float(r["CI_low"]), float(r["CI_high"])] if r["CI_low"] else [])
        if got != want:
            bad.append((r["id"], got, want))
    assert not bad, bad[:10]
