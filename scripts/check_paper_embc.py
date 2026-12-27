"""Check the EMBC 2027 paper in paper_embc/ (build it first with paper_embc/build.sh).

Two modes: draft (the default) and --final.
Errors in both modes (exit status 1):
- more than 5 pages; technical text, a table or a figure on page 5 (or anywhere at or after the acknowledgement page); the page
  with the acknowledgement not starting with it, or anything other than the acknowledgement and references from there on;
- more than 20 references; a cited key missing from refs.bib;
- a page that is not US letter, or a font that is not embedded;
- a PDF older than its sources.
Errors with --final only (reports in draft mode):
- the acknowledgement not starting on the page right after the technical part;
- a refs.bib entry never cited;
- a placeholder, a "PARTH WRITES HERE" mark or a "% PARTH:" note left, or an empty acknowledgement.
Reports (no error in either mode):
- every number in the author's text without a match in results/paper/paper_numbers.csv at its printed rounding (value or CI
  bound; with % also value x 100), with file and line; a match among the settings of paper_embc/NUMBERS.md is noted;
- every run of 8 or more words that also occurs in paper/*.tex, with file and line.
Page positions come from the labels embc:techend, embc:ackstart and embc:end and every fig:/tab: label in main.aux.
usage: .venv/bin/python scripts/check_paper_embc.py [--final]
"""
import argparse
import csv
import glob
import os
import re
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

DIR = "paper_embc"
TEXT_FILES = ["main.tex", "abstract.tex", "introduction.tex", "methods.tex", "results.tex", "discussion.tex", "acknowledgment.tex"]
NUMBERS_CSV = "results/paper/paper_numbers.csv"
MAX_PAGES, LAST_TECH_PAGE, MAX_REFS, NGRAM = 5, 4, 20, 8
MARK = "PARTH WRITES HERE"
NOTE = re.compile(r"(?<!\\)%\s*PARTH:")                     # "% PARTH: ..." comment: a note the author still has to resolve


class CheckError(Exception):
    pass


def run(*cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise CheckError(f"{' '.join(cmd)} failed: {p.stderr.strip()}")
    return p.stdout


# ------------------------------------------------------------------ LaTeX text
DROP_ARG = r"label|ref|eqref|cite|input|include|includegraphics|graphicspath|documentclass|usepackage|bibliography|bibliographystyle|begin|end|placeholder|IEEEauthorblockN|IEEEauthorblockA"


def strip_comment(line):
    return re.sub(r"(?<!\\)%.*", "", line)


def clean_line(line):
    """The words and numbers of one line of LaTeX: comments, keys, file names and command names removed."""
    s = strip_comment(line)
    if re.match(r"\s*\\(newcommand|renewcommand|providecommand|def)\b", s):
        return ""
    s = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\]|\{[^}]*\})*", " ", s)      # environment names and their options
    s = re.sub(r"\\(?:" + DROP_ARG + r")\*?(?:\[[^\]]*\])*\{[^}]*\}", " ", s)
    s = re.sub(r"-{2,}", " ", s)                           # en and em dashes (0--21, 25--900): ranges, not minus signs
    s = s.replace("$-$", "-").replace("\\textminus", "-").replace("\u2212", "-").replace("{,}", ",").replace("\\%", "%")
    s = re.sub(r"\\[A-Za-z]+\*?", " ", s)                  # remaining command names; their arguments stay
    return re.sub(r"[{}$~\\]", " ", s)


def cited_keys(texts):
    keys = set()
    for t in texts:
        for c in re.findall(r"\\(?:no)?cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", "\n".join(strip_comment(x) for x in t.splitlines())):
            keys |= {k.strip() for k in c.split(",") if k.strip()}
    return keys


def bib_keys(bib):
    return re.findall(r"^\s*@\w+\s*\{\s*([^,\s]+)\s*,", bib, re.M)


def placeholders(name, text):
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if MARK in line or NOTE.search(line) or re.search(r"\\placeholder\{", strip_comment(line)) and not re.match(r"\s*\\newcommand", line):
            out.append(f"{name}:{n}: {line.strip()}")
    return out


def ack_is_empty(text):
    body = "".join(clean_line(ln) for ln in text.splitlines())
    body = body.replace("Acknowledgment", "").replace("Acknowledgement", "")
    return not re.search(r"\w", body)


# ------------------------------------------------------------------ pages, fonts, size
def aux_pages(aux):
    """label -> page number from main.aux (\\newlabel{key}{{ref}{page}...})."""
    out = {}
    for key, page in re.findall(r"\\newlabel\{([^}]*)\}\{\{[^}]*\}\{([^}]*)\}", aux):
        if page.isdigit():
            out[key] = int(page)
    return out


def page_errors(labels, n_pages, ack_page_text):
    errs = []
    for k in ["embc:techend", "embc:ackstart", "embc:end"]:
        if k not in labels:
            errs.append(f"label {k} missing from main.aux")
    if errs:
        return errs
    t, a, e = labels["embc:techend"], labels["embc:ackstart"], labels["embc:end"]
    if n_pages > MAX_PAGES:
        errs.append(f"{n_pages} pages (maximum {MAX_PAGES})")
    if t > LAST_TECH_PAGE:
        errs.append(f"technical text runs to page {t} (must end by page {LAST_TECH_PAGE})")
    for k, p in sorted(labels.items()):
        if re.match(r"(fig|tab):", k) and (p > LAST_TECH_PAGE or p >= a):
            errs.append(f"{k} is on page {p}, with or after the acknowledgement (page {a}) or after page {LAST_TECH_PAGE}")
    if a > MAX_PAGES:
        errs.append(f"the acknowledgement starts on page {a}")
    if e != n_pages:
        errs.append(f"the references end on page {e} but the PDF has {n_pages} pages")
    if not re.sub(r"\s", "", ack_page_text).upper().startswith("ACKNOWLEDG"):
        errs.append(f"page {a} does not start with the acknowledgement: {ack_page_text.strip()[:60]!r}")
    return errs


def ack_gap(labels):
    """The acknowledgement not on the page right after the technical part (an error with --final, a report in draft mode)."""
    t, a = labels.get("embc:techend"), labels.get("embc:ackstart")
    if t is None or a is None or a == t + 1:
        return []
    return [f"the acknowledgement starts on page {a}, not right after the technical part (page {t}): "
            "something (e.g. a float flushed by \\clearpage) sits between them"]


def size_errors(pdfinfo_pages):
    errs = []
    sizes = re.findall(r"^Page\s+(\d+)\s+size:\s+(.*)$", pdfinfo_pages, re.M)
    if not sizes:
        errs.append("no page sizes found")
    for n, s in sizes:
        m = re.match(r"([\d.]+) x ([\d.]+) pts", s)
        if not m or abs(float(m.group(1)) - 612) > 0.5 or abs(float(m.group(2)) - 792) > 0.5:
            errs.append(f"page {n} is {s.strip()}, not US letter (612 x 792 pts)")
    return errs


def font_errors(pdffonts):
    lines = pdffonts.splitlines()
    if len(lines) < 2 or "emb" not in lines[0]:
        raise CheckError("unexpected pdffonts output")
    col = lines[0].index("emb")
    errs = []
    for ln in lines[2:]:
        if ln.strip() and ln[col:col + 3].strip() != "yes":
            errs.append(f"font not embedded: {ln[:col].split()[0] if ln[:col].split() else ln.strip()}")
    return errs


# ------------------------------------------------------------------ numbers
NUM = re.compile(r"(?<![A-Za-z0-9.])(-?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![A-Za-z0-9])(\s*%)?")


def _round(d, places):
    return d.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def number_index(values, max_places=4):
    """printed text -> True for every value (and value x 100) rounded once, half up, to 0..max_places decimals."""
    idx = {False: set(), True: set()}                       # False: as is; True: as a percentage
    for v in values:
        try:
            d = Decimal(v)
        except InvalidOperation:
            continue
        for pct, x in [(False, d), (True, d * 100)]:
            for p in range(max_places + 1):
                idx[pct].add(str(_round(x, p)))
    return idx


def numbers_in(text):
    """(printed text, normalised decimal text, is percent) for each number of a cleaned line."""
    out = []
    for m in NUM.finditer(text):
        sign, whole, frac, pct = m.group(1), m.group(2).replace(",", ""), m.group(3) or "", m.group(4)
        out.append((m.group(0).strip(), sign + whole + frac, bool(pct)))
    return out


def unmatched_numbers(files, idx, settings=None):
    settings = settings or {}
    out = []
    for name, text in files:
        for n, line in enumerate(text.splitlines(), 1):
            for shown, norm, pct in numbers_in(clean_line(line)):
                d = Decimal(norm)
                if str(d) in idx[False] or (pct and str(d) in idx[True]):     # with %: as printed, or value x 100
                    continue
                note = f" (in NUMBERS.md settings: {settings[norm]})" if norm in settings else ""
                out.append(f"{name}:{n}: {shown}{note}")
    return out


# ------------------------------------------------------------------ overlap with paper/*.tex
WORD = re.compile(r"[a-z0-9]+(?:['.\-][a-z0-9]+)*")


def words_with_lines(text):
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        out += [(w, n) for w in WORD.findall(clean_line(line).lower())]
    return out


def ngrams(words, k=NGRAM):
    return {tuple(words[i:i + k]) for i in range(len(words) - k + 1)}


def overlaps(files, old_texts, k=NGRAM):
    old = set()
    for t in old_texts:
        old |= ngrams([w for w, _ in words_with_lines(t)], k)
    out = []
    for name, text in files:
        wl = words_with_lines(text)
        w = [x for x, _ in wl]
        hit = [tuple(w[i:i + k]) in old for i in range(len(w) - k + 1)]
        i = 0
        while i < len(hit):
            if hit[i]:
                j = i
                while j + 1 < len(hit) and hit[j + 1]:
                    j += 1
                run = " ".join(w[i:j + k])
                out.append(f"{name}:{wl[i][1]}: {j - i + k} words: {run[:160]}{'...' if len(run) > 160 else ''}")
                i = j + 1
            else:
                i += 1
    return out


# ------------------------------------------------------------------ main
def settings_from_sheet(path):
    out = {}
    if os.path.exists(path):
        for i, v in re.findall(r"^\| `(set_\w+)` \| ([^|]+?) \|", open(path).read(), re.M):
            for x in re.findall(r"\d+(?:\.\d+)?", v):
                out.setdefault(str(Decimal(x)), i)
    return out


def check(final=False, root="."):
    d = os.path.join(root, DIR)
    pdf, aux, bbl = (os.path.join(d, "main." + x) for x in ("pdf", "aux", "bbl"))
    for f in (pdf, aux):
        if not os.path.exists(f):
            raise CheckError(f"{f} missing: run paper_embc/build.sh first")
    errors, reports = [], {}
    sources = glob.glob(os.path.join(d, "*.tex")) + [os.path.join(d, "refs.bib")] + glob.glob(os.path.join(d, "fig_*.pdf"))
    newest = max(os.path.getmtime(s) for s in sources)
    if os.path.getmtime(pdf) < newest:
        errors.append("main.pdf is older than its sources: run paper_embc/build.sh")

    n_pages = int(re.search(r"^Pages:\s+(\d+)", run("pdfinfo", pdf), re.M).group(1))
    labels = aux_pages(open(aux).read())
    a = labels.get("embc:ackstart", n_pages)
    errors += page_errors(labels, n_pages, run("pdftotext", "-f", str(a), "-l", str(a), "-layout", pdf, "-"))
    final_only = "(errors only with --final)"
    if final:
        errors += ack_gap(labels)
    else:
        reports[f"acknowledgement not right after the technical part {final_only}"] = ack_gap(labels)
    errors += size_errors(run("pdfinfo", "-f", "1", "-l", str(n_pages), pdf))
    errors += font_errors(run("pdffonts", pdf))

    texts = {n: open(os.path.join(d, n)).read() for n in TEXT_FILES}
    bib = open(os.path.join(d, "refs.bib")).read()
    keys, cited = bib_keys(bib), cited_keys(texts.values())
    n_items = len(re.findall(r"\\bibitem", open(bbl).read())) if os.path.exists(bbl) else 0
    if len(keys) > MAX_REFS or n_items > MAX_REFS:
        errors.append(f"{max(len(keys), n_items)} references (maximum {MAX_REFS})")
    errors += [f"cited but not in refs.bib: {k}" for k in sorted(cited - set(keys))]
    uncited = [f"in refs.bib but never cited: {k}" for k in keys if k not in cited]
    if final:
        errors += uncited
    else:
        reports[f"refs.bib entries never cited {final_only}"] = uncited
    if len(keys) != len(set(keys)):
        errors.append("duplicate keys in refs.bib")

    left = [p for n in TEXT_FILES for p in placeholders(n, texts[n])]
    if final:
        errors += [f"placeholder left: {p}" for p in left]
        if ack_is_empty(texts["acknowledgment.tex"]):
            errors.append("the acknowledgement is empty")
    reports[f"placeholders and marks left {final_only}"] = left

    with open(os.path.join(root, NUMBERS_CSV), newline="") as fh:
        vals = [r[c] for r in csv.DictReader(fh) for c in ("value", "CI_low", "CI_high") if r[c]]
    files = list(texts.items())
    reports["numbers without a match in paper_numbers.csv at the printed rounding"] = unmatched_numbers(
        files, number_index(vals), settings_from_sheet(os.path.join(d, "NUMBERS.md")))
    old = [open(p).read() for p in sorted(glob.glob(os.path.join(root, "paper", "*.tex")))]
    reports[f"runs of {NGRAM} or more words also in paper/*.tex"] = overlaps(files, old)
    return errors, reports, {"pages": n_pages, "references": n_items, "labels": labels}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--final", action="store_true", help="also fail on a gap before the acknowledgement page, uncited references, placeholders, marks "
                    "and an empty acknowledgement")
    args = ap.parse_args()
    try:
        errors, reports, info = check(final=args.final)
    except CheckError as e:
        print(f"ERROR: {e}")
        return 1
    print(f"mode: {'final' if args.final else 'draft'}")
    print(f"pages: {info['pages']}; references in the PDF: {info['references']}; label pages: "
          + ", ".join(f"{k}={v}" for k, v in sorted(info["labels"].items())))
    for title, items in reports.items():
        print(f"\n{title}: {len(items)}")
        for it in items:
            print("  " + it)
    print(f"\nerrors: {len(errors)}")
    for e in errors:
        print("  ERROR: " + e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
