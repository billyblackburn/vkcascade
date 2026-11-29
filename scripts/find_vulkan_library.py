#!/usr/bin/env python3
"""Print the Vulkan loader library inside $VULKAN_SDK. Used by CI."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    sdk = Path(os.environ.get("VULKAN_SDK", ""))
    if not sdk.is_dir():
        print("VULKAN_SDK is not set to a directory", file=sys.stderr)
        return 1
    preferred = [
        sdk / "Lib" / "vulkan-1.lib",
        sdk / "lib" / "vulkan-1.lib",
        sdk / "lib" / "libvulkan.dylib",
        sdk / "lib" / "libvulkan.1.dylib",
        sdk / "lib" / "libvulkan.so",
        sdk / "lib" / "libvulkan.so.1",
    ]
    for path in preferred:
        if path.is_file():
            print(path)
            return 0
    patterns = ("vulkan-1.lib", "libvulkan*.dylib", "libvulkan.so*")
    found: list[Path] = []
    for pattern in patterns:
        found.extend(p for p in sdk.rglob(pattern) if p.is_file())
    if not found:
        print(f"no Vulkan loader library under {sdk}", file=sys.stderr)
        return 1
    found.sort(key=lambda p: (len(p.parts), str(p)))
    print(found[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
