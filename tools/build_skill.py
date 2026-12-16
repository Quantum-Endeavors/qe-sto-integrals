#!/usr/bin/env python3
"""Build skills/qe-sto-integrals/SKILL.md from skills/skill-header.md and the docs, so the skill
never drifts from them. `--check` fails if the checked-in file is stale (CI runs it)."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "skills" / "qe-sto-integrals" / "SKILL.md"
SOURCES = [
    ("Input format", ROOT / "docs" / "input-format.md"),
    ("Conventions", ROOT / "docs" / "conventions.md"),
    ("Result file", ROOT / "docs" / "result-format.md"),
    ("Accuracy", ROOT / "docs" / "accuracy.md"),
]


def demote(text: str) -> str:
    """Drop the document title and push every heading down one level."""
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    out = []
    in_code = False
    for line in lines:
        if line.startswith("```"):
            in_code = not in_code
        out.append("#" + line if not in_code and re.match(r"#+ ", line) else line)
    return "\n".join(out).strip()


def build() -> str:
    parts = [(ROOT / "skills" / "skill-header.md").read_text().rstrip()]
    for title, path in SOURCES:
        parts.append(f"## {title}\n\n<!-- generated from {path.relative_to(ROOT)} -->\n\n{demote(path.read_text())}")
    parts.append("## Examples\n\nNext to this file (if you only have SKILL.md, the hosted service also serves them "
                 "at `https://eri.qendeavors.com/skill/examples/<name>`):\n\n"
                 "- `examples/read_result.py`: dense tensor or single entries.\n"
                 "- `examples/to_pyscf.py`: RHF in PySCF on these integrals.")
    return "\n\n".join(parts) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = build()
    if args.check:
        if not OUT.is_file() or OUT.read_text() != text:
            print(f"{OUT.relative_to(ROOT)} is stale: run tools/build_skill.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
