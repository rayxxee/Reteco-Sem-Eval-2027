"""
src/a3/make_overleaf_zip.py
Packs the A3 paper for Overleaf: paper/overleaf_upload.zip (main.tex, results_macros.tex, refs.bib, sections/,
tables/, figures/*.pdf, README_OVERLEAF.md). Regenerates macros/tables first so the zip can never be stale.

    python -m src.a3.make_overleaf_zip
"""
from __future__ import annotations

import zipfile

from src.a3 import make_tables_a3h
from src.a3.core import ROOT

PAPER = ROOT / "paper"


def main():
    make_tables_a3h.MACROS.clear()
    make_tables_a3h.main()
    files = [PAPER / "main.tex", PAPER / "results_macros.tex", PAPER / "refs.bib", PAPER / "README_OVERLEAF.md"]
    files += sorted((PAPER / "sections").glob("*.tex")) + sorted((PAPER / "tables").glob("*.tex"))
    files += sorted((PAPER / "figures").glob("*.pdf"))
    out = PAPER / "overleaf_upload.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            zi = zipfile.ZipInfo(f.relative_to(PAPER).as_posix(), date_time=(2026, 1, 1, 0, 0, 0))  # stable bytes
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, f.read_bytes())
    print(f"{out.relative_to(ROOT)}: {len(files)} files")


if __name__ == "__main__":
    main()
