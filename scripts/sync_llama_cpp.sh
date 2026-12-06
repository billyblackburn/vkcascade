#!/usr/bin/env bash
# Sync third_party/llama.cpp to the pinned, tested commit and apply the Path B ggml-vulkan patch.
# To bump llama.cpp: update LLAMA_CPP_REF, then run `pixi run update-deps` (rebuilds + tests).
set -euo pipefail

LLAMA_CPP_REF="${LLAMA_CPP_REF:-7258196bf3df9cd7d78e8a00111f5412cf8c55da}"
LLAMA_CPP_URL="https://github.com/ggml-org/llama.cpp.git"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="$ROOT/third_party/llama.cpp"

if [ ! -d "$DIR/.git" ]; then
    mkdir -p "$DIR"
    git -C "$DIR" init -q
    git -C "$DIR" remote add origin "$LLAMA_CPP_URL"
fi

if [ "$(git -C "$DIR" rev-parse HEAD 2>/dev/null || true)" != "$LLAMA_CPP_REF" ]; then
    # Drop any previous Path B patch so the checkout is clean, then fetch only the pinned commit.
    git -C "$DIR" checkout -q -- ggml/src/ggml-vulkan 2>/dev/null || true
    git -C "$DIR" fetch -q --depth 1 origin "$LLAMA_CPP_REF"
    git -C "$DIR" checkout -q --detach FETCH_HEAD
fi

echo "third_party/llama.cpp at $(git -C "$DIR" rev-parse --short HEAD) (pinned ${LLAMA_CPP_REF:0:7})"
if [ -z "${PYTHON:-}" ]; then
    if command -v python >/dev/null 2>&1; then
        PYTHON=python
    else
        PYTHON=python3
    fi
fi
"$PYTHON" "$ROOT/scripts/patch_ggml_vulkan.py"
