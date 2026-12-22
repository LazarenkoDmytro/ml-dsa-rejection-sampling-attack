"""Render report/report.md to report/report.pdf.

Run: uv run --with pypandoc_binary --with typst python scripts/build_report.py
"""

from __future__ import annotations

from pathlib import Path

import pypandoc
import typst

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"


def main() -> None:
    source = REPORT / "report.typ"
    pypandoc.convert_file(
        REPORT / "report.md", "typst", outputfile=source, extra_args=["--standalone"]
    )
    typst.compile(source, output=REPORT / "report.pdf", root=ROOT)
    source.unlink()
    print(f"saved {REPORT / 'report.pdf'}")


if __name__ == "__main__":
    main()
