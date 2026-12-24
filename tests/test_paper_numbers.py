"""Re-read every source of results/paper/paper_numbers.csv and check every value, independently of scripts/paper_numbers.py.

- each source file is tracked by git and byte-identical to its copy at the row's phase tag;
- each value (and CI bound) equals the source cell exactly (CSV cells read as text with pandas, converted with float());
- the table schema, ids, statuses and CI levels are well formed; missing items are not in the table.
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
    assert set(table["status"]) <= {"registered", "descriptive", "exploratory"}
    assert len(table) > 0
    for _, r in table.iterrows():
        has_ci = r["CI_low"] != ""
        assert has_ci == (r["CI_high"] != "") == (r["CI_level"] in ("90", "95")), r["id"]
        if has_ci:
            assert float(r["CI_low"]) <= float(r["value"]) <= float(r["CI_high"]), r["id"]


def test_missing_not_in_table(table):
    miss = pd.read_csv(MISSING, dtype=str)
    assert list(miss.columns) == ["id", "description", "available_only_in"]
    assert not set(miss["id"]) & set(table["id"])


def test_sources_committed_and_unchanged_since_tag(table):
    for (path, tag), _ in table.groupby(["source_file", "phase_tag"]):
        _git("ls-files", "--error-unmatch", path)
        at_tag = _git("show", f"{tag}:{path}")
        with open(os.path.join(ROOT, path), "rb") as fh:
            assert fh.read() == at_tag, f"{path} differs from {tag}"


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
        return [float(m[0])]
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
