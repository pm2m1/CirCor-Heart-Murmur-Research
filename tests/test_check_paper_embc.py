"""scripts/check_paper_embc.py: each check on small made-up inputs, and the page, size and font checks on the built paper."""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import check_paper_embc as C  # noqa: E402

GOOD = {"embc:techend": 4, "embc:ackstart": 5, "embc:end": 5, "fig:a": 2, "tab:b": 4}


def test_pages_good():
    assert C.page_errors(GOOD, 5, "ACKNOWLEDGMENT\nThe author ...") == []
    assert C.page_errors(dict(GOOD), 5, "A CKNOWLEDGMENT") == []           # small capitals as pdftotext gives them


@pytest.mark.parametrize("change, pages, text, what", [
    ({}, 6, "ACKNOWLEDGMENT", "6 pages"),
    ({"embc:techend": 5, "embc:ackstart": 6, "embc:end": 6}, 6, "ACKNOWLEDGMENT", "technical text runs to page 5"),
    ({"fig:a": 5}, 5, "ACKNOWLEDGMENT", "fig:a is on page 5"),
    ({"embc:end": 4}, 5, "ACKNOWLEDGMENT", "references end on page 4"),
    ({}, 5, "III. RESULTS\nACKNOWLEDGMENT", "does not start with the acknowledgement"),
])
def test_pages_bad(change, pages, text, what):
    errs = C.page_errors({**GOOD, **change}, pages, text)
    assert any(what in e for e in errs), errs


def test_ack_gap_is_separate_from_page_errors():
    gap = {**GOOD, "embc:techend": 3}
    assert C.page_errors(gap, 5, "ACKNOWLEDGMENT") == []                   # not an error in draft mode
    assert len(C.ack_gap(gap)) == 1 and "not right after the technical part (page 3)" in C.ack_gap(gap)[0]
    assert C.ack_gap(GOOD) == [] and C.ack_gap({}) == []


def test_missing_labels():
    assert C.page_errors({}, 2, "") == [f"label {k} missing from main.aux" for k in ["embc:techend", "embc:ackstart", "embc:end"]]


def test_aux_pages():
    aux = r"\newlabel{fig:a}{{1}{3}{}{figure.1}{}}" + "\n" + r"\newlabel{embc:end}{{IV}{5}}" + "\n" + r"\newlabel{x}{{1}{ii}}"
    assert C.aux_pages(aux) == {"fig:a": 3, "embc:end": 5}


def test_sizes_and_fonts():
    assert C.size_errors("Page    1 size: 612 x 792 pts (letter)\nPage    2 size: 612 x 792 pts (letter)\n") == []
    assert C.size_errors("Page    1 size: 595.276 x 841.89 pts (A4)\n") == ["page 1 is 595.276 x 841.89 pts (A4), not US letter (612 x 792 pts)"]
    head = "name                                 type              encoding         emb sub uni object ID\n" + "-" * 90 + "\n"
    ok = "ABCDEF+NimbusRomNo9L-Regu            Type 1            Custom           yes yes yes      7  0\n"
    bad = "Helvetica                            Type 1            WinAnsi          no  no  no       9  0\n"
    assert C.font_errors(head + ok) == []
    assert C.font_errors(head + ok + bad) == ["font not embedded: Helvetica"]


def test_references():
    t = [r"as shown \cite{a, b} and \cite[p.~2]{c}", r"% \cite{commented}"]
    assert C.cited_keys(t) == {"a", "b", "c"}
    assert C.bib_keys("@article{a,\n x}\n @misc{ b ,\n}") == ["a", "b"]


def test_placeholders_and_ack():
    t = "\\newcommand{\\placeholder}[1]{[PLACEHOLDER: #1]}\n\\title{\\placeholder{title}}\n% PARTH WRITES HERE\nText.\n"
    assert C.placeholders("main.tex", t) == ["main.tex:2: \\title{\\placeholder{title}}", "main.tex:3: % PARTH WRITES HERE"]
    note = "Text.\n% PARTH: one sentence goes here\n%PARTH: another\n50\\% PARTH: not a comment\n% Parth wrote this\n"
    assert C.placeholders("methods.tex", note) == ["methods.tex:2: % PARTH: one sentence goes here", "methods.tex:3: %PARTH: another"]
    assert C.ack_is_empty("\\section*{Acknowledgment}\n% PARTH WRITES HERE\n")
    assert not C.ack_is_empty("\\section*{Acknowledgment}\nClaude wrote code.\n")


def test_numbers():
    idx = C.number_index(["0.02690084803665438", "0.0015221747246305568", "874.0", "0.6475090762978963", "-0.0089805"])
    files = [("results.tex", "loss 0.027 (0.002 to 0.0015) in 874 patients; 0.03 and 64.8\\% and 65\\%;\n"
                             "CI $-$0.009 and 0.026 and 2{,}000 resamples % 0.999 in a comment\n")]
    out = C.unmatched_numbers(files, idx, {"0.03": "set_margin", "2000": "set_bootstrap_n"})
    assert out == ["results.tex:2: 0.026", "results.tex:2: 2,000 (in NUMBERS.md settings: set_bootstrap_n)"]
    # printed 0.0015 matches 0.00152 at 4 places; 64.8 % and 65 % match 0.6475 x 100 at 1 and 0 places; 0.03 matches 0.0269 at
    # 2 places (a match at the printed rounding, as specified); the number after % is a comment
    assert C.numbers_in("S1 and 1D but 5-fold") == [("5", "5", False)]


def test_ranges_are_not_minus_signs():
    line = r"aged 0--21 years, 25--900\,Hz, 2\% to 50\%, pages 10---18, CI $-$0.009 to 0.02"
    assert [n for _, n, _ in C.numbers_in(C.clean_line(line))] == ["0", "21", "25", "900", "2", "50", "10", "18", "-0.009", "0.02"]


def test_overlaps():
    old = ["The quick brown fox jumps over the lazy dog near the river bank today."]
    new = [("intro.tex", "Here: the quick brown fox jumps over the lazy\n\\emph{dog} near the river, said nobody at all.\n")]
    out = C.overlaps(new, old)
    assert out == ["intro.tex:1: 12 words: the quick brown fox jumps over the lazy dog near the river"]
    assert C.overlaps([("a.tex", "the quick brown fox jumps over the cat")], old) == []          # 6 shared words only


def test_clean_line():
    assert C.WORD.findall(C.clean_line(r"\begin{figure}[t] see Fig.~\ref{fig:a}, \cite{x} % note").lower()) == ["see", "fig"]
    assert C.clean_line(r"\includegraphics[width=\columnwidth]{fig_design} 3{,}007 $-$0.1 5\%").split() == ["3,007", "-0.1", "5%"]


@pytest.mark.skipif(not (os.path.exists(os.path.join(ROOT, "paper_embc", "IEEEtran.cls")) and shutil.which("pdflatex")),
                    reason="IEEEtran not downloaded or no LaTeX")
def test_built_paper_pages_size_fonts(tmp_path):
    subprocess.run(["sh", "paper_embc/build.sh"], cwd=ROOT, check=True, capture_output=True)
    errors, reports, info = C.check(root=ROOT)                            # draft mode
    assert errors == [] and info["pages"] <= C.MAX_PAGES
    final_errors, _, _ = C.check(final=True, root=ROOT)
    final_only = ("in refs.bib but never cited", "placeholder left", "the acknowledgement is empty", "the acknowledgement starts on page")
    assert all(e.startswith(final_only) for e in final_errors), final_errors
