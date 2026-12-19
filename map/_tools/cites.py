#!/usr/bin/env python3
"""List every code citation in the map that no longer resolves. Exit 1 if there are any.

    python -I map/_tools/cites.py [ROOT]

ROOT is the map folder (default: the folder that holds _tools/); paths are relative to the repo, its parent.
A citation is a backticked `path::Symbol`: the file must exist and contain Symbol as a whole word. Citations by
line number (`path:123`) are refused, since every edit above the line moves them. Standard library only.
"""

import re
import sys
from pathlib import Path

CITE = re.compile(r"`([A-Za-z0-9_./-]+\.[a-z]{1,5})::([A-Za-z_][\w.]*)`")
LINE_CITE = re.compile(r"`[A-Za-z0-9_./-]*\.[a-z]{1,5}:\d+`|`:\d+`")


def main():
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    repo = root.parent
    broken, checked = [], 0
    for f in sorted(root.rglob("*.md")):
        if {"_archive", "_templates"} & set(f.relative_to(root).parts):
            continue
        rel = f.relative_to(root).as_posix()
        text = f.read_text(encoding="utf-8")
        broken += [f"{rel}: {m.group(0)} cites a line number, cite `path::Symbol`" for m in LINE_CITE.finditer(text)]
        for m in CITE.finditer(text):
            checked += 1
            path, symbol = repo / m.group(1), m.group(2).split(".")[-1]
            if not path.is_file():
                broken.append(f"{rel}: {m.group(0)} (no such file)")
            elif not re.search(rf"\b{re.escape(symbol)}\b", path.read_text(encoding="utf-8", errors="replace")):
                broken.append(f"{rel}: {m.group(0)} (symbol not in file)")
    for b in broken:
        print(b)
    print(f"{checked} citations checked, {len(broken)} broken")
    sys.exit(1 if broken else 0)


if __name__ == "__main__":
    main()
