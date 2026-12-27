"""paper_embc/: the IEEEtran label-exchange table is its generator's output and holds exactly the values of paper/table_swaps.tex;
every section or subsection that still holds the author's mark holds nothing else."""
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import paper_embc_table as E  # noqa: E402


@pytest.fixture(autouse=True)
def _root(monkeypatch):
    monkeypatch.chdir(ROOT)


def _rows(path):
    # every table row: group headings, model rows with their cells, the "(exploratory)" line
    return [ln.strip() for ln in open(path) if ln.rstrip().endswith(r"\\") and "Retrained" not in ln]


def _numbers(path):
    return re.findall(r"(?:\$-\$)?\d+\.\d{3}|not available|\\rlap\{\*\}", "".join(_rows(path)))


def test_table_is_current():
    assert open(E.OUT).read() == E.build()


def test_table_values_equal_paper_table():
    old, new = _rows("paper/table_swaps.tex"), _rows(E.OUT)
    assert len(new) == len(old) == 15
    assert new == old                                     # same rows, cells and marks, in the same order
    assert _numbers(E.OUT) == _numbers("paper/table_swaps.tex") and len(_numbers(E.OUT)) == 9 * 2 * 3 + 8   # 9 model rows x 2 cells x (estimate, low, high) + 8 marks *


def test_table_caption_is_the_authors_text():
    t = open(E.OUT).read()
    caption = (r"\caption{Phase exchange experiments. Values represent AUROC loss relative to the original labels, with 95\% "
               r"confidence intervals in parentheses. ``All phases exchanged'' is the full exchange. An asterisk (*) indicates "
               r"analyses conducted after the results were known.}")
    assert caption in t and r"\vspace" not in t and "placeholder" not in t and "PARTH" not in t


HEADING = re.compile(r"\\(sub)?section\*?\{[A-Za-z ]+\}")


def _blocks(path):
    """The file split at each \\section or \\subsection heading: [(heading or None, [body lines])]."""
    blocks = [(None, [])]
    for ln in open(path):
        s = ln.strip()
        if HEADING.fullmatch(s):
            blocks.append((s, []))
        elif s:
            blocks[-1][1].append(s)
    return blocks


def test_unwritten_parts_hold_only_the_mark():
    for n in ["abstract", "introduction", "methods", "results", "discussion", "acknowledgment"]:
        for heading, body in _blocks(f"paper_embc/{n}.tex"):
            if "% PARTH WRITES HERE" in body:
                assert body == ["% PARTH WRITES HERE"], (n, heading, body)


def test_blocks_split_at_headings(tmp_path):
    f = tmp_path / "m.tex"
    f.write_text("\\section{Methods}\n\n\\subsection{Data}\nText.\n\\subsection{Evaluation}\n% PARTH WRITES HERE\n")
    assert _blocks(str(f)) == [(None, []), ("\\section{Methods}", []), ("\\subsection{Data}", ["Text."]),
                               ("\\subsection{Evaluation}", ["% PARTH WRITES HERE"])]


def test_number_sheet_is_current():
    import paper_embc_numbers as N
    t = open(N.OUT).read()
    assert t == N.build()
    assert "flipped" not in t.split("## Data", 1)[1]                    # rows with the score turned round are left out
    assert t.rstrip().endswith("## Missing\n\n(none)")
    for i, v in [("p7d_loss_CNN", "| 0.027 | 0.002 to 0.051 | 97.5 |"), ("p7d_hr_above_loss_CNN", "| 0.155 | 0.028 to 0.274 | 95 |"),
                 ("auc_cnn_correct", "| 0.907 |"), ("set_cincseg_recordings", "| 787 |"), ("p7d_audit_cnn_lo975_10000_min", "| 0.0016 |")]:
        assert f"| `{i}` {v}" in t, i
