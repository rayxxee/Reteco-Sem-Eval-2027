"""
src/a3/consistency_check.py
Phase 11 consistency check for the A3 paper, slides, demo and README. Exit code 1 on any failure.

Checks
  1. macros   every \\Macro used in the paper and slides is defined in paper/results_macros.tex, and
              results_macros.tex equals a fresh regeneration from the output files (nothing stale or hand-edited)
  2. refs     every \\cref/\\ref target has a \\label; every \\cite key is in refs.bib
  3. numbers  no literal result numbers (decimals, percentages) in the paper or slides text
  4. readme   every decimal number in README_A3.md occurs in the generated outputs (macros or main table)
  5. authors  the four author names are spelled identically in paper, slides, README_A3 and demo
  6. strings  no "prior team" / "rayxxee" / "Claude" / "needs human verification" in paper, slides, demo UI, README_A3
  7. testset  the test-set note is present in abstract, setup, limitations and conclusion (and slides, README)
  8. todo     no TODO(human) left in paper, slides or README_A3 (except the allow-list below)
  9. figures  every \\includegraphics target exists

    python -m src.a3.consistency_check
"""
from __future__ import annotations

import re
import sys

import pandas as pd

from src.a3.core import ROOT

PAPER, SLIDES, DEMO = ROOT / "paper", ROOT / "slides", ROOT / "demo" / "a3h"
README = ROOT / "README_A3.md"
AUTHORS = ["Eiman Zahra", "Muhammad Rayyan", "Sadia Ahmad", "Ahsan Haieder Zaidi"]
AUTHOR_VARIANTS = ["Sadia Ahmed", "Ahsan Haider Zaidi", "Ahsan Haider "]
BANNED = [r"prior[- ]team", r"rayxxee", r"\bClaude\b", r"needs human verification", r"annotated by an? LLM",
          r"LLM-rated"]
TODO_ALLOW: list[str] = []
# LaTeX / package commands starting with a capital letter that are not result macros
LATEX_CAPS = {"IfFileExists", "Cref", "Crefname", "Delta", "Large", "LARGE", "Huge", "Huge", "S", "Sigma", "Rightarrow", "Leftarrow",
              "AtBeginSection", "AtBeginSubsection", "FloatBarrier", "LaTeX", "TeX", "Pr", "Lambda", "Omega", "Phi", "Psi"}
FAIL: list[str] = []


def fail(check, msg):
    FAIL.append(f"[{check}] {msg}")


def strip_comments(t: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", t)


def tex_sources():
    files = [PAPER / "main.tex", *sorted((PAPER / "sections").glob("*.tex"))]
    return {f: strip_comments(f.read_text(encoding="utf-8")) for f in files}


def slide_sources():
    f = SLIDES / "main.tex"
    return {f: strip_comments(f.read_text(encoding="utf-8"))} if f.exists() else {}


def table_sources():
    return {f: strip_comments(f.read_text(encoding="utf-8")) for f in sorted((PAPER / "tables").glob("*.tex"))}


def parse_macros(path):
    t = path.read_text(encoding="utf-8")
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", t))


def check_macros():
    defined = parse_macros(PAPER / "results_macros.tex")
    local = set()
    for src in {**tex_sources(), **slide_sources()}.values():
        local |= set(re.findall(r"\\(?:newcommand|renewcommand|def)\{?\\(\w+)", src))
    for f, src in {**tex_sources(), **slide_sources(), **table_sources()}.items():
        for m in set(re.findall(r"(?<!\\)\\([A-Z][A-Za-z]+)", src)):
            if m not in defined and m not in LATEX_CAPS and m not in local:
                fail("macros", f"{f.relative_to(ROOT)} uses undefined \\{m}")
    # fresh regeneration must equal the committed macro file
    from src.a3 import make_tables_a3h as M
    M.MACROS.clear()
    M.main()
    fresh = dict(M.MACROS)
    for k, v in defined.items():
        if fresh.get(k) != v:
            fail("macros", f"\\{k} = {v!r} in results_macros.tex but {fresh.get(k)!r} from the outputs")
    for k in fresh.keys() - defined.keys():
        fail("macros", f"\\{k} generated but missing from results_macros.tex")


def check_refs():
    srcs = {**tex_sources(), **table_sources()}
    labels = set()
    for s in srcs.values():
        labels |= set(re.findall(r"\\label\{([^}]+)\}", s))
    for f, s in srcs.items():
        for grp in re.findall(r"\\(?:[cC]ref|ref|autoref)\{([^}]+)\}", s):
            for lab in grp.split(","):
                if lab.strip() not in labels:
                    fail("refs", f"{f.relative_to(ROOT)}: undefined reference {lab.strip()}")
    bib = (PAPER / "refs.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    for f, s in srcs.items():
        for grp in re.findall(r"\\cite[a-z]*\{([^}]+)\}", s):
            for k in grp.split(","):
                if k.strip() not in keys:
                    fail("refs", f"{f.relative_to(ROOT)}: missing bib key {k.strip()}")
    for lab in labels:
        if lab.startswith(("fig:", "tab:")) and not any(re.search(r"\\[cC]ref\{[^}]*\b" + re.escape(lab) + r"\b", s)
                                                         for s in srcs.values()):
            fail("refs", f"{lab} is never referenced with \\cref")


NUM_ALLOW = [r"BY-SA 4\.0", r"<0\.05", r"95\\%", r"80\\%", r"k_1 = 0\.9", r"b = 0\.4", r"k_1 = 1\.2", r"b = 0\.75", r"v1\.[01]", r"v1\.5", r"0/0"]


def check_numbers():
    for f, s in {**tex_sources(), **slide_sources()}.items():
        body = re.sub(r"\\(?:texttt|url|path|href|includegraphics|label|input|cref|Cref|citep?|citealp)(?:\[[^\]]*\])?\{[^}]*\}",
                      "", s)
        for a in NUM_ALLOW:
            body = re.sub(a, "", body)
        for m in re.finditer(r"(?<![\w.\\{-])(\d+\.\d+|\d+(?:\.\d+)?\s*\\%)", body):
            line = body[:m.start()].count("\n") + 1
            fail("numbers", f"{f.relative_to(ROOT)}:{line}: literal number '{m.group(0)}'")


def check_readme():
    if not README.exists():
        fail("readme", "README_A3.md missing")
        return
    values = {v.replace("\\ensuremath{-}", "-") for v in parse_macros(PAPER / "results_macros.tex").values()}
    mt = pd.read_csv(ROOT / "outputs/a3/hybrid/results/main_table.csv")
    for c in mt.select_dtypes("number").columns:
        values |= {f"{v:.4f}" for v in mt[c].dropna()} | {f"{v:.3f}" for v in mt[c].dropna()}
    t = README.read_text(encoding="utf-8")
    t = re.sub(r"`[^`]*`", "", t)   # code spans: commands, paths, versions
    for m in re.finditer(r"(?<![\w.])([+-]?\d+\.\d{3,4})(?![\w.])", t):
        v = m.group(1)
        if v not in values and v.lstrip("+") not in values:
            fail("readme", f"README_A3.md number {v} not found in the generated outputs")


def check_authors():
    targets = [PAPER / "main.tex", SLIDES / "main.tex", README, DEMO / "README.md", DEMO / "DEMO_SCRIPT.md"]
    for f in targets:
        if not f.exists():
            fail("authors", f"{f.relative_to(ROOT)} missing")
            continue
        t = f.read_text(encoding="utf-8")
        for a in AUTHORS:
            if a not in t:
                fail("authors", f"{f.relative_to(ROOT)}: author '{a}' not found verbatim")
        for v in AUTHOR_VARIANTS:
            if v in t:
                fail("authors", f"{f.relative_to(ROOT)}: variant spelling '{v}'")


def ui_files():
    files = [PAPER / "main.tex", *(PAPER / "sections").glob("*.tex"), *(PAPER / "tables").glob("*.tex"),
             SLIDES / "main.tex", README, DEMO / "app.py", DEMO / "README.md", DEMO / "DEMO_SCRIPT.md",
             DEMO / "data" / "bundle.json", ROOT / "outputs/a3/hybrid/figures/captions.md"]
    return [f for f in files if f.exists()]


def check_strings():
    for f in ui_files():
        t = f.read_text(encoding="utf-8")
        for b in BANNED:
            for m in re.finditer(b, t, flags=re.I):
                line = t[:m.start()].count("\n") + 1
                fail("strings", f"{f.relative_to(ROOT)}:{line}: banned string '{m.group(0)}'")


def check_testset():
    need = {"sections/00_abstract.tex": r"test set will be released",
            "sections/05_setup.tex": r"official test results are not yet available",
            "sections/11_limitations.tex": r"test set covers all 13",
            "sections/10_conclusion.tex": r"official evaluation window"}
    for rel, pat in need.items():
        if not re.search(pat, (PAPER / rel).read_text(encoding="utf-8")):
            fail("testset", f"paper/{rel}: test-set note missing (/{pat}/)")
    for f, pat in ((SLIDES / "main.tex", r"10 Jan(uary)? 2027"), (README, r"10(–31)? January 2027"),
                     (DEMO / "README.md", r"10(–31)? January 2027")):
        if f.exists() and not re.search(pat, f.read_text(encoding="utf-8")):
            fail("testset", f"{f.relative_to(ROOT)}: test-set note missing (/{pat}/)")


def check_todo():
    for f in [PAPER / "main.tex", *(PAPER / "sections").glob("*.tex"), *(PAPER / "tables").glob("*.tex"),
              SLIDES / "main.tex", README]:
        if f.exists():
            for m in re.finditer(r"TODO\(human\)[^\n]*", f.read_text(encoding="utf-8")):
                if not any(a in m.group(0) for a in TODO_ALLOW):
                    fail("todo", f"{f.relative_to(ROOT)}: {m.group(0)[:80]}")


def check_figures():
    for base, srcs in ((PAPER, tex_sources()), (PAPER / "figures", slide_sources())):
        for f, s in srcs.items():
            for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", s):
                if not (base / g).exists():
                    fail("figures", f"{f.relative_to(ROOT)}: missing figure {g}")


def main():
    checks = [check_macros, check_refs, check_numbers, check_readme, check_authors, check_strings, check_testset,
              check_todo, check_figures]
    only = set(sys.argv[1:])
    for c in checks:
        if not only or c.__name__.removeprefix("check_") in only:
            c()
    if FAIL:
        print("\n".join(FAIL))
        print(f"\nFAILED: {len(FAIL)} problem(s)")
        sys.exit(1)
    print("consistency_check: all checks passed")


if __name__ == "__main__":
    main()
