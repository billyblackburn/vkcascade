"""Shared pytest configuration for the vkdata test suite.

vkdata is a pure-Vulkan toolkit with no CPU fallback: on a machine without a
Vulkan 1.3+ GPU, initialising vknumpy raises

    RuntimeError: No Vulkan GPU available on this machine ...

That behaviour is intentional at runtime, but it should not turn a GPU-less CI
runner (or a laptop without a supported GPU) into ~140 test failures.  When no
Vulkan GPU is present the whole suite is skipped with a clear reason, so build
and wheel jobs can still succeed.

Set ``VKDATA_REQUIRE_GPU=1`` (e.g. on a self-hosted GPU runner) to turn those
skips into a hard failure, guaranteeing the suite actually exercised the GPU.
"""

from __future__ import annotations

import contextlib
import io
import os

import pytest

_SKIP_REASON = (
    "No Vulkan 1.3+ GPU detected (vkdata has no CPU fallback); "
    "GPU tests require real Vulkan hardware"
)


def _vulkan_gpu_available() -> bool:
    try:
        import vknumpy as vnp

        # Probe quietly: a missing GPU prints the RuntimeError message to stderr.
        with contextlib.redirect_stderr(io.StringIO()):
            return bool(vnp.is_vulkan_available())
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    if _vulkan_gpu_available():
        return

    if os.environ.get("VKDATA_REQUIRE_GPU") == "1":
        pytest.exit(
            "VKDATA_REQUIRE_GPU=1 but no Vulkan 1.3+ GPU was detected. "
            "vkdata has no CPU fallback.",
            returncode=1,
        )

    skip = pytest.mark.skip(reason=_SKIP_REASON)
    for item in items:
        item.add_marker(skip)
