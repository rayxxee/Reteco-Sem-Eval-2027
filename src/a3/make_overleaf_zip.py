"""
src/a3/make_overleaf_zip.py
Packs the A3 paper and slides for Overleaf (both zips are self-contained):

  paper/overleaf_upload.zip   main.tex, acl.sty, acl_natbib.bst, results_macros.tex, refs.bib, sections/, tables/,
                              figures/*.pdf, README_OVERLEAF.md
  slides/overleaf_upload.zip  main.tex, results_macros.tex, tables/*_body.tex, figures/*.pdf, README.txt

Regenerates the macros/tables first and syncs paper/figures/ from outputs/a3/hybrid/figures/, so neither zip can
be stale.

    python -m src.a3.make_overleaf_zip
"""
from __future__ import annotations

import re
import shutil
import zipfile

from src.a3 import make_tables_a3h
from src.a3.core import ROOT

PAPER = ROOT / "paper"
SLIDES = ROOT / "slides"
FIG_SRC = ROOT / "outputs" / "a3" / "hybrid" / "figures"
STAMP = (2026, 1, 1, 0, 0, 0)   # fixed timestamps -> identical bytes for identical inputs

SLIDES_NOTE = """A3 slides (Beamer, 16:9)
1. Upload this zip to Overleaf ("New project" -> "Upload project") and set main.tex as the main document.
2. Compile with pdfLaTeX. To show the speaker notes, uncomment \\setbeameroption{show notes on second screen=right}.
"""


def _write(z: zipfile.ZipFile, arcname: str, data: bytes):
    zi = zipfile.ZipInfo(arcname, date_time=STAMP)
    zi.compress_type = zipfile.ZIP_DEFLATED
    z.writestr(zi, data)


def sync_figures():
    (PAPER / "figures").mkdir(exist_ok=True)
    for f in sorted(FIG_SRC.glob("*.pdf")):
        shutil.copyfile(f, PAPER / "figures" / f.name)


def paper_zip():
    files = [PAPER / n for n in ("main.tex", "acl.sty", "acl_natbib.bst", "results_macros.tex", "refs.bib",
                                 "README_OVERLEAF.md")]
    files += sorted((PAPER / "sections").glob("*.tex")) + sorted((PAPER / "tables").glob("*.tex"))
    files += sorted((PAPER / "figures").glob("*.pdf"))
    out = PAPER / "overleaf_upload.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            _write(z, f.relative_to(PAPER).as_posix(), f.read_bytes())
    print(f"{out.relative_to(ROOT)}: {len(files)} files")


def slides_zip():
    src = (SLIDES / "main.tex").read_text(encoding="utf-8")
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", src)))
    tabs = sorted(set(re.findall(r"\\tbl\{([^}]+)\}", src)))
    out = SLIDES / "overleaf_upload.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        _write(z, "main.tex", src.encode("utf-8"))
        _write(z, "results_macros.tex", (PAPER / "results_macros.tex").read_bytes())
        _write(z, "README.txt", SLIDES_NOTE.encode("utf-8"))
        for t in tabs:
            _write(z, f"tables/{t}.tex", (PAPER / "tables" / f"{t}.tex").read_bytes())
        for g in figs:
            _write(z, f"figures/{g}", (PAPER / "figures" / g).read_bytes())
    print(f"{out.relative_to(ROOT)}: {3 + len(tabs) + len(figs)} files ({len(figs)} figures, {len(tabs)} tables)")


def main():
    make_tables_a3h.MACROS.clear()
    make_tables_a3h.main()
    sync_figures()
    paper_zip()
    slides_zip()


if __name__ == "__main__":
    main()
