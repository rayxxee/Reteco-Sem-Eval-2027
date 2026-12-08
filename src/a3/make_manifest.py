"""
src/a3/make_manifest.py
Writes MANIFEST.sha256 (sha256sum format, LF line endings) for the generated A3 files:
outputs/a3/hybrid/, the generated paper files (macros, tables, figures, Overleaf zip), slides/ and demo/a3h/data/.
Text files are hashed with CRLF normalised to LF, so the manifest is stable under git's autocrlf; binary files
(pdf, png, zip, parquet) are hashed as stored.

    python -m src.a3.make_manifest           # write
    python -m src.a3.make_manifest --check   # verify; exit 1 on any mismatch
"""
from __future__ import annotations

import hashlib
import sys

from src.a3.core import ROOT

SETS = [
    ("outputs/a3/hybrid", "**/*"),
    ("paper", "results_macros.tex"),
    ("paper/tables", "*.tex"),
    ("paper/figures", "*.pdf"),
    ("paper", "overleaf_upload.zip"),
    ("slides", "**/*"),
    ("demo/a3h/data", "**/*"),
]


TEXT = {".tex", ".md", ".csv", ".json", ".txt", ".bib", ".py", ".yaml", ".sty", ".bst"}
MANIFEST = ROOT / "MANIFEST.sha256"


def digest(p) -> str:
    b = p.read_bytes()
    if p.suffix.lower() in TEXT:
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def check() -> None:
    bad = 0
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        h, rel = line.split("  ", 1)
        p = ROOT / rel
        if not p.exists() or digest(p) != h:
            bad += 1
            print(f"MISMATCH {rel}")
    print(f"manifest check: {bad} mismatch(es)")
    sys.exit(1 if bad else 0)


def main():
    if "--check" in sys.argv:
        return check()
    files = sorted({p for d, g in SETS for p in (ROOT / d).glob(g) if p.is_file()})
    lines = [f"{digest(p)}  {p.relative_to(ROOT).as_posix()}" for p in files]
    MANIFEST.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(f"MANIFEST.sha256: {len(lines)} files")


if __name__ == "__main__":
    main()
