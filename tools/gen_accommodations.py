#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Randy Northrup
"""Regenerate the inventory body of ACCOMMODATIONS.md from the current code.

Walks `crates/**/*.rs`, `src/**/*.rs`, and `benches/**/*.rs`, skipping
`/tests/` paths and inline `#[cfg(test)]` items (statement- and brace-matched),
and groups flagged lines by category and crate. The category patterns are
pinned here so the ledger is reproducible and cannot silently go stale -- run
`python3 tools/gen_accommodations.py` after closing gaps and paste the output
below the hand-written narrative in ACCOMMODATIONS.md (or run with `--write` to
splice it in automatically).

The narrative sections ("Closed this session", "Remaining GAPs") are
hand-maintained above the `## Live counts` marker; everything from that marker
down is generated.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCAN_ROOTS = [ROOT / "crates", ROOT / "src", ROOT / "benches"]
MARKER = "## Live counts (remaining in current code)"

# (heading, class, compiled regex, case-insensitive?)
CATEGORIES = [
    ("unimplemented!", "GAP", r"\bunimplemented!\(", False),
    ("todo!", "GAP", r"\btodo!\(", False),
    ("TODO comments", "GAP", r"//\s*TODO\b", True),
    ("Stubs / placeholders", "GAP", r"\b(stub|stubbed|placeholder|dummy)\b", True),
    ("Noop / no-op", "GAP", r"\b(Noop[A-Z]\w*|no-op)\b", False),
    ("#[allow(dead_code)]", "GAP", r"#\[allow\([^)]*\bdead_code\b", False),
    (
        "Shortcuts (not-yet/for-now/simplified)",
        "SHORTCUT",
        r"\b(not yet|for now|simplified|fallback to)\b",
        True,
    ),
    ("Follow-up / deferred", "SHORTCUT", r"\b(follow-up|deferred)\b", True),
    ("HACK / FIXME", "TRIAGE", r"\b(HACK|FIXME|XXX)\b", False),
    ("cast_* allows", "AUDIT", r"#\[allow\([^)]*\bclippy::cast_", False),
    ("panic!", "AUDIT", r"\bpanic!\(", False),
    ("unreachable!", "AUDIT", r"\bunreachable!\(", False),
    ("#[allow(missing_docs)]", "SHORTCUT", r"#\[allow\([^)]*\bmissing_docs\b", False),
]


def strip_line_comment_and_strings(line: str) -> str:
    """Return code characters outside double-quoted strings and // comments."""
    out: list[str] = []
    in_str = False
    escaped = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            break
        if ch == '"':
            in_str = True
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def cfg_test_lines(text: str) -> set[int]:
    """1-based line numbers inside inline `#[cfg(test)]` items (modules or single statements)."""
    lines = text.splitlines()
    bad: set[int] = set()
    i = 0
    n = len(lines)
    while i < n:
        code = strip_line_comment_and_strings(lines[i])
        if "#[cfg(test)]" in code:
            bad.add(i + 1)
            k = i + 1
            # Consume consecutive attributes / blank / comment lines attached to this item.
            while k < n:
                s = lines[k].strip()
                if not s or s.startswith("//") or s.startswith("#["):
                    bad.add(k + 1)
                    k += 1
                else:
                    break
            depth = 0
            seen_brace = False
            while k < n:
                bad.add(k + 1)
                c = strip_line_comment_and_strings(lines[k])
                ended = False
                for ch in c:
                    if ch == "{":
                        depth += 1
                        seen_brace = True
                    elif ch == "}":
                        depth -= 1
                        if seen_brace and depth <= 0:
                            ended = True
                            break
                    elif ch == ";" and not seen_brace and depth == 0:
                        ended = True
                        break
                k += 1
                if ended:
                    break
            i = k
            continue
        i += 1
    return bad


def crate_of(path: Path) -> str:
    rel = path.relative_to(ROOT)
    if rel.parts[0] == "crates" and len(rel.parts) >= 2:
        return rel.parts[1]
    return f"ryujinx ({rel.parts[0]})"


def iter_rs_files() -> list[Path]:
    files: list[Path] = []
    for root in SCAN_ROOTS:
        if root.exists():
            files.extend(root.rglob("*.rs"))
    return sorted(files)


def collect():
    # category index -> crate -> list of (path_str, lineno, text)
    hits: list[dict[str, list[tuple[str, int, str]]]] = [dict() for _ in CATEGORIES]
    compiled = [
        (re.compile(rx, re.IGNORECASE if ci else 0)) for _, _, rx, ci in CATEGORIES
    ]
    for path in iter_rs_files():
        if "/tests/" in path.as_posix():
            continue
        text = path.read_text(errors="ignore")
        skip = cfg_test_lines(text)
        crate = crate_of(path)
        rel = path.relative_to(ROOT).as_posix()
        for n, line in enumerate(text.splitlines(), 1):
            if n in skip:
                continue
            for ci, rx in enumerate(compiled):
                if rx.search(line):
                    hits[ci].setdefault(crate, []).append((rel, n, line.strip()))
    return hits


def render(hits) -> str:
    out: list[str] = []
    counts = [sum(len(v) for v in hits[i].values()) for i in range(len(CATEGORIES))]
    total = sum(counts)

    out.append(MARKER)
    out.append("")
    out.append("| Category | Count | Class |")
    out.append("|---|---|---|")
    for (head, cls, _, _), cnt in zip(CATEGORIES, counts):
        out.append(f"| {head} | {cnt} | {cls} |")
    out.append(f"| **TOTAL** | **{total}** | |")
    out.append("")

    for (head, cls, _, _), cnt, by_crate in zip(CATEGORIES, counts, hits):
        out.append("")
        out.append(f"## {head} -- {cnt} ({cls})")
        out.append("")
        for crate in sorted(by_crate):
            entries = by_crate[crate]
            out.append(f"### {crate} ({len(entries)})")
            for rel, n, txt in entries:
                out.append(f"- [ ] {rel}:{n} -- `{txt}`")
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def main() -> int:
    body = render(collect())
    if "--write" in sys.argv:
        doc = ROOT / "ACCOMMODATIONS.md"
        head = doc.read_text().split(MARKER)[0].rstrip() + "\n\n"
        doc.write_text(head + body)
        print(f"wrote {doc}")
    else:
        sys.stdout.write(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
