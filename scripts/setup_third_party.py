#!/usr/bin/env python3
"""Clone llama.cpp and Vulkan-Headers, then patch ggml-vulkan.

Cross-platform replacement for the bash body of `pixi run setup`.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
THIRD = ROOT / "third_party"
LLAMA = THIRD / "llama.cpp"
VK_INCLUDE = THIRD / "vulkan-include"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def main() -> int:
    THIRD.mkdir(parents=True, exist_ok=True)
    if not LLAMA.exists():
        run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/ggml-org/llama.cpp.git",
                str(LLAMA),
            ]
        )
    if not VK_INCLUDE.exists():
        tmp = THIRD / "_vk-headers"
        if tmp.exists():
            shutil.rmtree(tmp)
        run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/KhronosGroup/Vulkan-Headers.git",
                str(tmp),
            ]
        )
        shutil.copytree(tmp / "include", VK_INCLUDE)
        shutil.rmtree(tmp)
    patch = ROOT / "scripts" / "patch_ggml_vulkan.py"
    run([sys.executable, str(patch)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
