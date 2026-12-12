"""Build docs/chapters/*.html from the notebooks listed in docs/toc.toml.

Images are written next to the pages instead of being embedded as base64, so a
chapter is a small HTML file plus a folder of PNGs the browser can cache. A
chapter with two sources is one page: the second notebook's body is spliced in
before the first one's closing tag, which keeps the first page's CSS and JS.
"""
from __future__ import annotations

import base64
import re
import sys
import tomllib
from pathlib import Path

from nbconvert import HTMLExporter
from traitlets.config import Config

ROOT = Path(__file__).resolve().parent.parent
CHAPTER_DIR = ROOT / "docs" / "chapters"
DIVIDER = (
    '<div class="vk-part-divider" style="margin:56px 0 8px;border-top:2px solid '
    'var(--border,#333);padding-top:8px;font-size:0.8em;letter-spacing:.12em;'
    'text-transform:uppercase;opacity:.7;">Part II</div>\n'
)


def load_toc() -> list[dict]:
    data = tomllib.loads((ROOT / "docs" / "toc.toml").read_text(encoding="utf-8"))
    chapters = []
    for part in data.get("part", []):
        for chapter in part.get("experiment", []):
            chapter["part"] = part["name"]
            chapters.append(chapter)
    return chapters


def exporter() -> HTMLExporter:
    cfg = Config()
    cfg.HTMLExporter.embed_images = False          # keep PNGs as files
    cfg.HTMLExporter.include_input = False if False else True
    return HTMLExporter(config=cfg)


def convert(path: Path, exp: HTMLExporter) -> str:
    body, _ = exp.from_filename(str(path), resources={"metadata": {"path": str(path.parent)}})
    return body


def externalize_css(html: str, out_dir: Path) -> str:
    """Every page inlines the same ~250 KB of notebook CSS; share it instead."""
    blocks = [b for b in re.findall(r"<style[^>]*>(.*?)</style>", html, re.S) if b.strip()]
    if not blocks:
        return html
    sheet = out_dir / "notebook.css"
    if not sheet.exists():
        sheet.write_text("\n".join(blocks), encoding="utf-8")
    first = {"done": False}

    def repl(match: re.Match) -> str:
        if not match.group(1).strip():
            return ""
        if not first["done"]:
            first["done"] = True
            return '<link rel="stylesheet" href="notebook.css">'
        return ""

    return re.sub(r"<style[^>]*>(.*?)</style>", repl, html, flags=re.S)


def externalize_images(html: str, out_dir: Path, stem: str) -> str:
    """Turn `src="data:image/png;base64,..."` into files the browser can cache."""
    folder = out_dir / f"{stem}_files"
    counter = {"n": 0}

    def repl(match: re.Match) -> str:
        mime, payload = match.group(1), match.group(2)
        ext = {"image/png": "png", "image/jpeg": "jpg", "image/gif": "gif",
               "image/svg+xml": "svg"}.get(mime, "bin")
        counter["n"] += 1
        folder.mkdir(exist_ok=True)
        name = f"img_{counter['n']:03d}.{ext}"
        try:
            (folder / name).write_bytes(base64.b64decode(payload))
        except Exception:
            return match.group(0)
        return f'src="{stem}_files/{name}"'

    return re.sub(r'src="data:(image/[a-z+.\-]+);base64,([^"]+)"', repl, html)


def body_inner(html: str) -> str:
    match = re.search(r"<body[^>]*>(.*)</body>", html, re.S)
    return match.group(1) if match else html


def main() -> int:
    CHAPTER_DIR.mkdir(parents=True, exist_ok=True)
    exp = exporter()
    chapters = load_toc()
    for chapter in chapters:
        sources = [ROOT / src for src in chapter["sources"]]
        missing = [s for s in sources if not s.exists()]
        if missing:
            print(f"  SKIP {chapter['out']}: missing {missing[0]}")
            continue
        html = convert(sources[0], exp)
        for extra in sources[1:]:
            more = convert(extra, exp)
            html = html.replace("</body>", DIVIDER + body_inner(more) + "\n</body>", 1)
        stem = Path(chapter["out"]).stem
        html = externalize_css(html, CHAPTER_DIR)
        html = externalize_images(html, CHAPTER_DIR, stem)
        (CHAPTER_DIR / chapter["out"]).write_text(html, encoding="utf-8")
        print(f"  {chapter['out']}  ({len(sources)} source(s), {len(html) // 1024} KB)")
    keep = {c["out"] for c in chapters}
    for stale in CHAPTER_DIR.glob("*.html"):
        if stale.name not in keep:
            stale.unlink()
            print(f"  removed stale {stale.name}")
    for folder in CHAPTER_DIR.glob("*_files"):
        if not (CHAPTER_DIR / (folder.name[:-6] + ".html")).exists():
            for f in folder.iterdir():
                f.unlink()
            folder.rmdir()
    print(f"built {len(chapters)} chapters")
    from sync_cover_table import sync_cover

    print("  " + sync_cover())
    return 0


if __name__ == "__main__":
    sys.exit(main())
