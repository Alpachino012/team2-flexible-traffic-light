"""Pre-freeze check of the paper, slides and contribution report (no LaTeX installation needed).

    python -m src.report.check          # exit code 1 while anything is pending, missing or broken

Checks: every \\R... number macro used is defined in report/generated/numbers.tex; every \\input file
exists; every \\ref has a \\label; every \\cite key is in references.bib; braces balance. Then it lists
what still blocks submission: numbers not computed yet ([pending]), red TODO notes, missing figures,
missing PDFs. Leftover template text is an automatic deduction in the course rules.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from ..utils import ROOT

DOCS = {
    "report/report.tex": ROOT / "report",
    "presentation/presentation.tex": ROOT / "presentation",
    "contribution_report.tex": ROOT,
}
FIGS = [
    "eda_timeline_splits",
    "fig_reliability",
    "fig_risk_coverage",
    "fig_ood",
    "fig_drift",
    "fig_old_era",
    "fig_al",
]


def _strip_comments(s: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", s)


def main() -> int:
    problems, blockers = [], []
    numbers = (
        (ROOT / "report/generated/numbers.tex").read_text(encoding="utf-8")
        if (ROOT / "report/generated/numbers.tex").exists()
        else ""
    )
    defined = dict(
        re.findall(
            r"\\newcommand\*\{\\(R[A-Za-z]+)\}\{(.*)\\xspace\}", numbers)
    )
    bib = (ROOT / "report/references.bib").read_text(encoding="utf-8")
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    for rel, base in DOCS.items():
        path = ROOT / rel
        if not path.exists():
            problems.append(f"{rel}: missing")
            continue
        src = _strip_comments(path.read_text(encoding="utf-8"))
        inputs = re.findall(r"\\input\{([^}]+)\}", src)
        body = src
        for inp in inputs:
            f = (
                (base / inp).with_suffix(".tex")
                if not inp.endswith(".tex")
                else base / inp
            )
            if not f.exists():
                problems.append(f"{rel}: \\input{{{inp}}} not found")
            else:
                body += _strip_comments(f.read_text(encoding="utf-8"))
        if src.count("{") != src.count("}"):
            problems.append(
                f"{rel}: unbalanced braces ({src.count('{')} vs {src.count('}')})"
            )
        used = set(re.findall(r"\\(R[A-Z][A-Za-z]*)", src))
        for m in sorted(used - set(defined)):
            problems.append(
                f"{rel}: number macro \\{m} is not defined in numbers.tex")
        pend = sorted(m for m in used if defined.get(
            m, "").startswith("\\pending"))
        if pend:
            blockers.append(
                f"{rel}: {len(pend)} numbers pending ({', '.join(pend[:6])}{', ...' if len(pend) > 6 else ''})"
            )
        labels = set(re.findall(r"\\label\{([^}]+)\}", body))
        for r in sorted(set(re.findall(r"\\ref\{([^}]+)\}", src)) - labels):
            problems.append(f"{rel}: \\ref{{{r}}} has no \\label")
        for group in re.findall(r"\\cite\{([^}]+)\}", src):
            for k in group.split(","):
                if k.strip() not in keys:
                    problems.append(
                        f"{rel}: \\cite key {k.strip()} not in references.bib"
                    )
        todos = re.findall(r"\\todo\{([^}]*)\}", src)
        if todos:
            blockers.append(
                f"{rel}: {len(todos)} TODO notes, e.g. '{todos[0][:70]}'")
    for f in FIGS:
        if not (ROOT / "report/figures" / f"{f}.pdf").exists():
            blockers.append(f"figure report/figures/{f}.pdf not generated yet")
    for pdf in (
        "report/report.pdf",
        "presentation/presentation.pdf",
        "contribution_report.pdf",
    ):
        if not (ROOT / pdf).exists():
            blockers.append(f"{pdf} not built yet")
    for p in problems:
        print("ERROR  ", p)
    for b in blockers:
        print("PENDING", b)
    if not problems and not blockers:
        print("ready: no errors, nothing pending")
    elif not problems:
        print(
            f"LaTeX sources are consistent; {len(blockers)} item(s) still pending before the freeze"
        )
    return 1 if problems or blockers else 0


if __name__ == "__main__":
    sys.exit(main())
