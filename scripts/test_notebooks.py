#!/usr/bin/env python3
"""Headless Jupyter notebook test runner for vkcascade examples.

Executes notebooks sequentially using nbclient without modifying `.ipynb` files
on disk unless `--in-place` is passed.

Usage:
    pixi run test-notebooks
    pixi run test-notebooks --book-only
    pixi run test-notebooks -k housing -k fashion
    pixi run test-notebooks examples/00_foundations/00a_the_perceptron.ipynb
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mK]")
_REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class NotebookResult:
    """Execution outcome for a single notebook."""

    notebook: str
    status: str  # PASS | FAIL | TIMEOUT | CRASH | ERROR
    elapsed_s: float
    total_code_cells: int
    failed_cell_index: int | None = None
    ename: str | None = None
    evalue: str | None = None
    traceback: str | None = None
    error: str | None = None


def _strip_ansi(text: str) -> str:
    """Remove ANSI color/cursor escape sequences from captured output."""
    return _ANSI_RE.sub("", text)


def _repo_rel_posix(path: Path, repo_root: Path = _REPO_ROOT) -> str:
    """Return a repo-relative POSIX path string when inside repo_root."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _matches_pattern(rel_posix: str, pattern: str) -> bool:
    """Match a pattern as either an fnmatch glob or case-insensitive substring."""
    if any(ch in pattern for ch in "*?["):
        return fnmatch.fnmatch(rel_posix, pattern) or fnmatch.fnmatch(
            rel_posix.lower(), pattern.lower()
        )
    return pattern.lower() in rel_posix.lower()


def _load_book_chapters(repo_root: Path = _REPO_ROOT) -> list[Path]:
    """Parse CHAPTERS from docs/build_book.py via AST without importing it."""
    build_book = repo_root / "docs" / "build_book.py"
    tree = ast.parse(build_book.read_text(encoding="utf-8"), filename=str(build_book))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "CHAPTERS":
                    entries = ast.literal_eval(node.value)
                    return [(repo_root / entry[0]).resolve() for entry in entries]
    raise RuntimeError(f"Could not find CHAPTERS assignment in {build_book}")


def discover_notebooks(
    paths: Sequence[str] | None = None,
    *,
    book_only: bool = False,
    patterns: Sequence[str] = (),
    excludes: Sequence[str] = (),
    repo_root: Path = _REPO_ROOT,
) -> list[Path]:
    """Discover, filter, and deterministically sort target notebooks."""
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        resolved = p.resolve()
        if ".ipynb_checkpoints" in resolved.parts or resolved in seen:
            return
        seen.add(resolved)
        candidates.append(resolved)

    if book_only:
        book_paths = _load_book_chapters(repo_root)
        if paths:
            scope_roots = [
                (Path(raw) if Path(raw).is_absolute() else repo_root / raw).resolve()
                for raw in paths
            ]
            for bp in book_paths:
                if any(bp == r or r in bp.parents for r in scope_roots):
                    _add(bp)
        else:
            for bp in book_paths:
                _add(bp)
    else:
        raw_paths = list(paths) if paths else ["examples"]
        for raw in raw_paths:
            p = Path(raw)
            if not p.is_absolute():
                p = repo_root / p
            if not p.exists():
                raise FileNotFoundError(f"Notebook path does not exist: {raw}")
            if p.is_file():
                if p.suffix == ".ipynb":
                    _add(p)
            else:
                for found in sorted(p.rglob("*.ipynb")):
                    _add(found)

    filtered: list[Path] = []
    for nb_path in candidates:
        rel = _repo_rel_posix(nb_path, repo_root)
        if patterns and not any(_matches_pattern(rel, pat) for pat in patterns):
            continue
        if excludes and any(_matches_pattern(rel, exc) for exc in excludes):
            continue
        filtered.append(nb_path)

    filtered.sort(key=lambda p: _repo_rel_posix(p, repo_root))
    return filtered


def _configure_environment(repo_root: Path = _REPO_ROOT) -> None:
    """Ensure local packages/ is on PYTHONPATH and headless matplotlib is used."""
    packages_dir = str((repo_root / "packages").resolve())
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    if packages_dir not in parts:
        os.environ["PYTHONPATH"] = (
            f"{packages_dir}{os.pathsep}{existing}" if existing else packages_dir
        )
    os.environ.setdefault("MPLBACKEND", "Agg")


def run_notebook(
    nb_path: Path,
    *,
    timeout: int = 600,
    startup_timeout: int = 60,
    in_place: bool = False,
    repo_root: Path = _REPO_ROOT,
) -> NotebookResult:
    """Execute one notebook sequentially in its own directory via nbclient."""
    rel_path = _repo_rel_posix(nb_path, repo_root)
    nb = nbformat.read(nb_path, as_version=4)
    total_code_cells = sum(
        1 for c in nb.get("cells", []) if c.get("cell_type") == "code"
    )

    active_cell_index: int | None = None

    def _on_cell_start(cell, cell_index: int) -> None:
        nonlocal active_cell_index
        active_cell_index = cell_index

    client = NotebookClient(
        nb,
        timeout=timeout,
        startup_timeout=startup_timeout,
        kernel_name="python3",
        allow_errors=False,
        resources={"metadata": {"path": str(nb_path.parent)}},
        on_cell_start=_on_cell_start,
    )

    t0 = time.perf_counter()
    try:
        client.execute()
        elapsed = time.perf_counter() - t0
        if in_place:
            nbformat.write(nb, nb_path)
        return NotebookResult(
            notebook=rel_path,
            status="PASS",
            elapsed_s=round(elapsed, 3),
            total_code_cells=total_code_cells,
        )
    except CellExecutionError as exc:
        elapsed = time.perf_counter() - t0
        tb_clean = _strip_ansi(exc.traceback or "")
        ename = _strip_ansi(exc.ename or "")
        evalue = _strip_ansi(exc.evalue or "")
        if (not ename or ename == "NoneType") and (not evalue or evalue == "None"):
            tb_lines = [ln.strip() for ln in tb_clean.splitlines() if ln.strip()]
            if tb_lines:
                last = tb_lines[-1]
                if ":" in last:
                    ename, evalue = (s.strip() for s in last.split(":", 1))
                else:
                    ename, evalue = last, ""
        ename = ename or type(exc).__name__
        err_msg = f"{ename}: {evalue}".strip(": ")
        return NotebookResult(
            notebook=rel_path,
            status="FAIL",
            elapsed_s=round(elapsed, 3),
            total_code_cells=total_code_cells,
            failed_cell_index=active_cell_index,
            ename=ename,
            evalue=evalue,
            traceback=tb_clean,
            error=err_msg,
        )
    except (CellTimeoutError, TimeoutError) as exc:
        elapsed = time.perf_counter() - t0
        err_msg = _strip_ansi(str(exc)) or f"Timed out after {timeout}s"
        return NotebookResult(
            notebook=rel_path,
            status="TIMEOUT",
            elapsed_s=round(elapsed, 3),
            total_code_cells=total_code_cells,
            failed_cell_index=active_cell_index,
            ename=type(exc).__name__,
            evalue=err_msg,
            error=err_msg,
        )
    except DeadKernelError as exc:
        elapsed = time.perf_counter() - t0
        err_msg = _strip_ansi(str(exc)) or "Kernel died"
        return NotebookResult(
            notebook=rel_path,
            status="CRASH",
            elapsed_s=round(elapsed, 3),
            total_code_cells=total_code_cells,
            failed_cell_index=active_cell_index,
            ename=type(exc).__name__,
            evalue=err_msg,
            error=err_msg,
        )
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        err_msg = _strip_ansi(f"{type(exc).__name__}: {exc}")
        return NotebookResult(
            notebook=rel_path,
            status="ERROR",
            elapsed_s=round(elapsed, 3),
            total_code_cells=total_code_cells,
            failed_cell_index=active_cell_index,
            ename=type(exc).__name__,
            evalue=_strip_ansi(str(exc)),
            error=err_msg,
        )


def _format_concise_error(res: NotebookResult) -> str:
    """Single-line error summary for live progress output."""
    cell_tag = f"cell {res.failed_cell_index}" if res.failed_cell_index is not None else "setup"
    msg = (res.error or "").splitlines()[0] if res.error else res.status
    if len(msg) > 140:
        msg = msg[:137] + "..."
    return f"[{cell_tag}] {msg}"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run vkcascade Jupyter notebooks headless with nbclient."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional notebook files or directories to test (default: examples).",
    )
    parser.add_argument(
        "-k",
        "--pattern",
        action="append",
        default=[],
        help="Filter notebooks by substring or glob pattern (repeatable).",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Exclude notebooks matching substring or glob pattern (repeatable).",
    )
    parser.add_argument(
        "--book-only",
        action="store_true",
        help="Run only the 25 book chapter notebooks listed in docs/build_book.py.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Per-cell execution timeout in seconds (default: 600).",
    )
    parser.add_argument(
        "--startup-timeout",
        type=int,
        default=60,
        help="Kernel startup timeout in seconds (default: 60).",
    )
    parser.add_argument(
        "-x",
        "--fail-fast",
        action="store_true",
        help="Stop immediately after the first failing notebook.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Write executed outputs back to the .ipynb file (disabled by default).",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=None,
        help="Optional path to write structured JSON results.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _configure_environment(_REPO_ROOT)

    try:
        notebooks = discover_notebooks(
            args.paths,
            book_only=args.book_only,
            patterns=args.pattern,
            excludes=args.exclude,
            repo_root=_REPO_ROOT,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if not notebooks:
        print("No matching notebooks found.", file=sys.stderr)
        return 1

    total = len(notebooks)
    mode = "in-place" if args.in_place else "read-only (no .ipynb writes)"
    print(
        f"Running {total} notebook(s) sequentially "
        f"[timeout={args.timeout}s, mode={mode}]",
        flush=True,
    )

    results: list[NotebookResult] = []
    suite_t0 = time.perf_counter()

    for idx, nb_path in enumerate(notebooks, start=1):
        res = run_notebook(
            nb_path,
            timeout=args.timeout,
            startup_timeout=args.startup_timeout,
            in_place=args.in_place,
            repo_root=_REPO_ROOT,
        )
        results.append(res)

        prefix = f"[{idx:2d}/{total:2d}] {res.status:<7s} ({res.elapsed_s:6.1f}s) {res.notebook}"
        if res.status == "PASS":
            print(prefix, flush=True)
        else:
            print(f"{prefix} -- {_format_concise_error(res)}", flush=True)
            if args.fail_fast:
                break

    total_elapsed = round(time.perf_counter() - suite_t0, 3)

    counts = {
        "total_selected": total,
        "executed": len(results),
        "pass": sum(1 for r in results if r.status == "PASS"),
        "fail": sum(1 for r in results if r.status == "FAIL"),
        "timeout": sum(1 for r in results if r.status == "TIMEOUT"),
        "crash": sum(1 for r in results if r.status == "CRASH"),
        "error": sum(1 for r in results if r.status == "ERROR"),
        "total_elapsed_s": total_elapsed,
    }

    print("\n" + "=" * 78, flush=True)
    print(
        f"Summary: {counts['pass']}/{counts['executed']} passed | "
        f"FAIL={counts['fail']} TIMEOUT={counts['timeout']} "
        f"CRASH={counts['crash']} ERROR={counts['error']} | "
        f"total={total_elapsed:.1f}s",
        flush=True,
    )

    failures = [r for r in results if r.status != "PASS"]
    if failures:
        print("\nNon-passing notebooks:", flush=True)
        for r in failures:
            cell_str = f"cell {r.failed_cell_index}" if r.failed_cell_index is not None else "N/A"
            print(f"  - {r.notebook} ({r.status}, {cell_str}, {r.elapsed_s:.1f}s)", flush=True)
            if r.error:
                print(f"    {r.error}", flush=True)
    print("=" * 78, flush=True)

    if args.json_path is not None:
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": counts,
            "results": [asdict(r) for r in results],
        }
        args.json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote JSON report: {args.json_path}", flush=True)

    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
