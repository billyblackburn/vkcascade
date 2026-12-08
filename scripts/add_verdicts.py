#!/usr/bin/env python3
"""Apply the pair verdicts in scripts/pair_verdicts.py to notebooks and chapter HTML.

The verdict answers "which one wins, and on what axis" so the site never says
a method "wins" without naming accuracy, speed or memory. Run from the repo
root; the script is idempotent.

    python scripts/add_verdicts.py
"""
from __future__ import annotations

import html
import re
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pair_verdicts import PAIRS  # noqa: E402

MARKER = "vk-verdict"
HEADING = "Pair verdict: which one wins, and on what"


def markdown_table(pair: dict) -> str:
    lines = [
        f"### {HEADING}",
        "",
        f"| Axis | {pair.get('winner_label', 'Winner')} | Evidence |",
        "|---|---|---|",
    ]
    for axis, winner, detail in pair["rows"]:
        lines.append(f"| **{axis}** | **{winner}** | {detail} |")
    lines += [
        "",
        "Each comparison names its axis explicitly, so a single score never "
        "stands in for the trade-off.",
    ]
    return "\n".join(lines) + "\n"


def verdict_html(pair: dict) -> str:
    rows = []
    for axis, winner, detail in pair["rows"]:
        cls = " is-tie" if winner in ("Near-tie", "Tie", "Neither", "Neither wins") else ""
        win = "" if winner == "\u2014" else f'<span class="vk-verdict-win{cls}">{html.escape(winner)}</span> &mdash; '
        rows.append(
            '  <div class="vk-verdict-row">\n'
            f'    <span class="vk-verdict-axis">{html.escape(axis)}</span>\n'
            f"    <span>{win}{html.escape(detail)}</span>\n"
            "  </div>"
        )
    return (
        f'<aside class="vk-verdict" id="{MARKER}">\n'
        f"  <h3>{HEADING}</h3>\n"
        + "\n".join(rows)
        + "\n</aside>\n"
    )


def add_to_notebook(path: Path, pair: dict) -> bool:
    if not path.exists():
        print(f"  missing notebook: {path}")
        return False
    nb = json.loads(path.read_text(encoding="utf-8"))
    text = markdown_table(pair)
    for cell in nb["cells"]:
        if HEADING in "".join(cell.get("source", [])):
            if "".join(cell["source"]) == text:
                return False
            cell["source"] = text.splitlines(keepends=True)
            path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            return True
    nb["cells"].append(
        {
            "cell_type": "markdown",
            "id": f"vk-verdict-{pair['id']}",
            "metadata": {},
            "source": text.splitlines(keepends=True),
        }
    )
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return True


def add_to_chapter(path: Path, pair: dict) -> bool:
    if not path.exists():
        print(f"  missing chapter: {path}")
        return False
    text = path.read_text(encoding="utf-8")
    panel = verdict_html(pair)
    if f'id="{MARKER}"' in text or HEADING in text:

        new_text, n = re.subn(
            r'<aside class="vk-verdict" id="vk-verdict">.*?</aside>\n?',
            panel,
            text,
            count=1,
            flags=re.S,
        )
        if n and new_text != text:
            path.write_text(new_text, encoding="utf-8")
            return True
        return False
    for anchor in ('<div class="vkdocs-footer">', "</main>", "</body>"):
        pos = text.find(anchor)
        if pos != -1:
            text = text[:pos] + panel + text[pos:]
            path.write_text(text, encoding="utf-8")
            return True
    print(f"  no insertion point in {path}")
    return False


def main() -> int:
    changed = 0
    for pair in PAIRS:
        print(f"{pair['title']}")
        for rel in pair["notebooks"]:
            if add_to_notebook(ROOT / rel, pair):
                print(f"  notebook  {rel}")
                changed += 1
        for rel in pair["chapters"]:
            if add_to_chapter(ROOT / "docs" / "chapters" / rel, pair):
                print(f"  chapter   {rel}")
                changed += 1
    print(f"\nApplied {changed} verdict blocks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
