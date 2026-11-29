#!/usr/bin/env python3
"""Rewrite absolute Vulkan loader paths in a macOS dylib to a bare soname.

The wheel then loads libvulkan from the user's Vulkan SDK / MoltenVK install
instead of the CI machine's absolute path.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def otool(path: Path, *args: str) -> str:
    return subprocess.check_output(["otool", *args, str(path)], text=True)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: fix_macos_vulkan_link.py <dylib>...", file=sys.stderr)
        return 2
    for raw in argv[1:]:
        path = Path(raw)
        if not path.is_file():
            print(f"missing {path}", file=sys.stderr)
            return 1
        listing = otool(path, "-L")
        for line in listing.splitlines()[1:]:
            dep = line.strip().split()[0]
            base = Path(dep).name
            if not (base.startswith("libvulkan") or "MoltenVK" in base):
                continue
            if dep == base or dep.startswith("@rpath/") or dep.startswith("@loader_path/"):
                continue
            subprocess.check_call(["install_name_tool", "-change", dep, base, str(path)])
            print(f"{path.name}: {dep} -> {base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
