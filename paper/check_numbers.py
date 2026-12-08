"""Check that the manuscript's numbers all come from macros.

    uv run python p2_dsct_pl_relations/paper/check_numbers.py

Fails (exit 1) if
  1. ms.tex or a generated table uses \\val{key} with a key macros.tex does not define;
  2. ms.tex contains a bare numeral: a digit that is not part of an identifier (DR4, W1, Z_5, 2MASS, A.1), not
     inside \\val, \\ref, \\label, \\cite*, \\input, \\includegraphics, \\url, \\texttt, \\uat or \\documentclass,
     and not on a line that ends with a "% num-ok: reason" comment. Mathematical notation is not data and is
     ignored: superscripts and subscripts (^2, ^{-1}, ^{1/2}, _{0,j}, \\log_{10}) and the zero mean in
     \\mathcal{N}(0, ...) (the script regexes behind the c.prior.* keys assert those zero means);
  3. macros.tex, provenance.csv or a table differs from what build_macros.py generates now (stale build).
It also lists defined keys that nothing uses (information only).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = sorted(HERE.glob("tab_*.tex"))
SKIP_ARG = r"\\(?:val|ref|label|eqref|citet|citep|citealt|cite|input|url|texttt|bibliography|bibliographystyle|documentclass|begin|end|uat)\*?(?:\[[^\]]*\])*\{[^{}]*\}(?:\{[^{}]*\})?"
SKIP_GFX = r"\\includegraphics(?:\[[^\]]*\])?\{[^{}]*\}"
# a digit run that does not touch a letter, underscore, backslash or another identifier character
BARE = re.compile(r"(?<![A-Za-z0-9_\\.])\d+(?:[.,]\d+)*(?![A-Za-z0-9_])")
IDENT = re.compile(r"\b[A-Z]\.\d+\b|\bnum-ok\b")          # e.g. "Table A.1"
NOTATION = re.compile(r"[\^_]\{[^{}]*\}|[\^_]\d|\\mathcal\{N\}\(0,")


def defined_keys() -> set[str]:
    return set(re.findall(r"^\\defval\{([^}]+)\}", (HERE / "macros.tex").read_text(), flags=re.M))


def strip_comment(line: str) -> tuple[str, str]:
    m = re.search(r"(?<!\\)%", line)
    return (line[:m.start()], line[m.start():]) if m else (line, "")


def bare_numerals(path: Path) -> list[tuple[int, str, str]]:
    out = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        code, comment = strip_comment(line)
        if "num-ok:" in comment:
            continue
        code = re.sub(SKIP_GFX, " ", code)
        prev = None
        while prev != code:                              # nested skip-commands
            prev = code
            code = re.sub(SKIP_ARG, " ", code)
        code = IDENT.sub(" ", code)
        code = NOTATION.sub(" ", code)
        for m in BARE.finditer(code):
            out.append((n, m.group(0), line.strip()[:110]))
    return out


def main() -> int:
    keys = defined_keys()
    used: dict[str, list[str]] = {}
    for path in [HERE / "ms.tex", *TABLES]:
        text = "\n".join(strip_comment(line)[0] for line in path.read_text().splitlines())
        for k in re.findall(r"\\val\{([^}]+)\}", text):
            used.setdefault(k, []).append(path.name)
    missing = sorted(k for k in used if k not in keys)
    bad = bare_numerals(HERE / "ms.tex")
    stale = subprocess.run([sys.executable, str(HERE / "build_macros.py"), "--check"], capture_output=True, text=True)
    print(f"{len(keys)} keys defined, {len(used)} used ({sum(len(v) for v in used.values())} uses) in ms.tex and "
          f"{len(TABLES)} tables")
    for k in missing:
        print(f"UNDEFINED  \\val{{{k}}}  in {', '.join(sorted(set(used[k])))}")
    for n, tok, ctx in bad:
        print(f"BARE NUMERAL  ms.tex:{n}  '{tok}'  | {ctx}")
    print(stale.stdout.strip().splitlines()[-1] if stale.stdout.strip() else stale.stderr.strip()[-300:])
    ok = not missing and not bad and stale.returncode == 0
    print("OK: every number in ms.tex is a macro, every macro is defined, and the build is current" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
