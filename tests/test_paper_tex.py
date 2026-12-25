"""paper/: the table equals its generator's output, no CHECK mark is left, and every citation has a reference."""
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import paper_table_swaps as T  # noqa: E402


@pytest.fixture(autouse=True)
def _root(monkeypatch):
    monkeypatch.chdir(ROOT)


def test_table_is_current():
    assert open(T.OUT).read() == T.build()


def test_rounding_and_missing():
    assert T.fmt("0.0005") == "0.001" and T.fmt("-0.0125") == "$-$0.013" and T.fmt("-0.0001") == "0.000"
    assert T.fmt("0.23449999") == "0.234"                    # rounded once, not via 0.2345
    assert T.cell({}, "no_such_id") == "not available"
    assert T.mark("registered") == T.mark("exploratory") == "" and T.mark("computed after results, exploratory") == r"\rlap{*}"


def test_methods_and_references():
    t, b = open("paper/methods.tex").read(), open("paper/refs.bib").read()
    assert "chk{" not in t and "CHECK" not in t
    paper = "".join(open(f"paper/{n}.tex").read() for n in ("abstract", "introduction", "methods", "results", "discussion"))
    cited = {k.strip() for c in re.findall(r"\\cite\{([^}]*)\}", paper) for k in c.split(",")}
    assert cited == set(re.findall(r"@\w+\{(\w+),", b))
