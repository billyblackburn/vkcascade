"""Keep the landing-page proof table in step with E3's committed output.

The cover and E3 used to quote different runs, and a 3% difference that flipped
between runs read as a contradiction. The notebook is the measurement; the
cover is a rendering of it. This script reads the table out of the committed
notebook and rewrites the marked tbody, so the two cannot drift.

Called from build_book.py, and runnable alone:

    python scripts/sync_cover_table.py
"""
from __future__ import annotations

import json
import pathlib
import re
from datetime import datetime
from typing import List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "examples/00_systems/gpu_crossover.ipynb"
INDEX = ROOT / "docs/index.html"

_ROW = re.compile(
    r"\s*([\d,]+)\s+([\d.]+)u\s+([\d.]+)u\s+([\d.]+)u\s+(?:cpu|gpu)\s*$"
)


def _rows(nb: dict) -> List[Tuple[int, float, float, float]]:
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []):
            if out.get("output_type") != "stream":
                continue
            text = "".join(out.get("text", []))
            if "gpu sync" not in text or "gpu queued" not in text:
                continue
            rows = []
            for line in text.splitlines():
                match = _ROW.match(line)
                if match:
                    rows.append((
                        int(match.group(1).replace(",", "")),
                        float(match.group(2)),
                        float(match.group(3)),
                        float(match.group(4)),
                    ))
            if rows:
                return rows
    raise ValueError("no parsed timing table found in the E3 notebook")


def _run_month(nb: dict) -> Optional[str]:
    """The month the notebook was executed, not the month it was edited."""
    for cell in nb.get("cells", []):
        stamp = cell.get("metadata", {}).get("execution", {}).get("iopub.execute_input")
        if not stamp:
            continue
        try:
            return datetime.fromisoformat(stamp.replace("Z", "+00:00")).strftime("%B %Y")
        except ValueError:
            continue
    return None


def _cell(value: float, winner: bool) -> str:
    cls = ' class="win"' if winner else ""
    return f"<td{cls}>{value:,.1f} &micro;s</td>"


def _winners(sync: float, queued: float, cpu: float) -> Tuple[bool, bool, bool]:
    """Which cells to mark, keeping a close call unmarked."""
    best_gpu = min(sync, queued)
    if abs(best_gpu - cpu) / max(min(best_gpu, cpu), 1e-9) < 0.05:
        return False, False, False
    if sync < cpu and queued < cpu:
        return True, True, False
    if sync > cpu and queued > cpu:
        return False, False, True
    # Mixed: only the GPU modes that actually beat the CPU.
    return sync < cpu, queued < cpu, False


def _html(rows: List[Tuple[int, float, float, float]]) -> str:
    lines = []
    for n, sync, queued, cpu in rows:
        win_sync, win_queued, win_cpu = _winners(sync, queued, cpu)
        lines.append(
            "          <tr>"
            f"<td>{n:,}</td>{_cell(sync, win_sync)}{_cell(queued, win_queued)}"
            f"{_cell(cpu, win_cpu)}</tr>"
        )
    return "\n".join(lines)


def sync_cover() -> str:
    nb = json.loads(NOTEBOOK.read_text())
    rows = _rows(nb)
    html = INDEX.read_text()
    pattern = re.compile(r"(<tbody[^>]*data-cover-table[^>]*>).*?(</tbody>)", re.S)
    if not pattern.search(html):
        raise ValueError("index.html has no marked cover-table tbody")
    html = pattern.sub(
        lambda match: match.group(1) + "\n" + _html(rows) + "\n        " + match.group(2),
        html,
        count=1,
    )
    month = _run_month(nb)
    if month:
        html = re.sub(
            r"(<span data-cover-date>).*?(</span>)",
            lambda match: match.group(1) + month + match.group(2),
            html,
            count=1,
        )
    INDEX.write_text(html)
    return f"cover table: {len(rows)} sizes from E3" + (f" ({month})" if month else "")


def main() -> int:
    print(sync_cover())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
