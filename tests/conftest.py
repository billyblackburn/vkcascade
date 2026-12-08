"""Shared pytest configuration for the vkcascade test suite.

vkcascade is a pure-Vulkan toolkit with no CPU fallback: on a machine without a
Vulkan 1.3+ GPU, initialising vknumbers raises

    RuntimeError: No Vulkan GPU available on this machine ...

That behaviour is intentional at runtime, but it should not turn a GPU-less CI
runner (or a laptop without a supported GPU) into ~140 test failures.  When no
Vulkan GPU is present the whole suite is skipped with a clear reason, so build
and wheel jobs can still succeed.

Set ``VKCASCADE_REQUIRE_GPU=1`` (or legacy ``VKDATA_REQUIRE_GPU=1``) to turn
those skips into a hard failure, guaranteeing the suite actually exercised the GPU.

In CI with Mesa Lavapipe, this module also verifies that ``llvmpipe`` is active
and fails tests if ``VK_LAYER_KHRONOS_validation`` reports any errors on stderr.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import subprocess

import pytest

_SKIP_REASON = (
    "No Vulkan 1.3+ GPU detected (vkcascade has no CPU fallback); "
    "GPU tests require real Vulkan hardware"
)

# Patterns emitted by VK_LAYER_KHRONOS_validation on stderr
VALIDATION_ERROR_PATTERNS = [
    re.compile(r"Validation Error:", re.IGNORECASE),
    re.compile(r"VUID-[A-Za-z0-9_-]+"),
]

# Optional: add substrings for known benign warnings you want to ignore
IGNORED_WARNINGS: list[str] = [
    # "loader_get_json: Failed to open JSON file",
]


def _vulkan_gpu_available() -> bool:
    try:
        import vknumbers as vnp

        # Probe quietly: a missing GPU prints the RuntimeError message to stderr.
        with contextlib.redirect_stderr(io.StringIO()):
            return bool(vnp.is_vulkan_available())
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    if _vulkan_gpu_available():
        return

    if os.environ.get("VKCASCADE_REQUIRE_GPU") == "1" or os.environ.get("VKDATA_REQUIRE_GPU") == "1":
        pytest.exit(
            "VKCASCADE_REQUIRE_GPU=1 but no Vulkan 1.3+ GPU was detected. "
            "vkcascade has no CPU fallback.",
            returncode=1,
        )

    skip = pytest.mark.skip(reason=_SKIP_REASON)
    for item in items:
        item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def verify_lavapipe_in_ci() -> None:
    """Ensure Mesa Lavapipe (llvmpipe) is the active Vulkan device in CI."""
    require_lavapipe = (
        os.environ.get("CI", "").lower() == "true"
        or os.environ.get("VK_REQUIRE_LAVAPIPE") == "1"
    )
    if not require_lavapipe:
        return

    try:
        result = subprocess.run(
            ["vulkaninfo", "--summary"],
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError:
        pytest.fail("`vulkaninfo` not found. Install `vulkan-tools` in CI.")
    except subprocess.CalledProcessError as exc:
        pytest.fail(f"`vulkaninfo --summary` failed:\n{exc.stderr}")

    output = result.stdout.lower()
    if "llvmpipe" not in output:
        pytest.fail(
            "Expected Mesa Lavapipe (llvmpipe) to be active in CI, "
            f"but `vulkaninfo --summary` reported:\n{result.stdout}"
        )


@pytest.fixture(autouse=True)
def fail_on_vulkan_validation_error(capfd: pytest.CaptureFixture[str]):
    """
    Capture OS-level stderr during every test and fail if Vulkan validation
    layers report any errors.
    """
    yield

    captured = capfd.readouterr()
    stderr_lines = captured.err.splitlines()

    errors = []
    for line in stderr_lines:
        if any(ignored in line for ignored in IGNORED_WARNINGS):
            continue
        if any(pattern.search(line) for pattern in VALIDATION_ERROR_PATTERNS):
            errors.append(line)

    if errors:
        formatted = "\n".join(errors)
        pytest.fail(
            f"Vulkan validation layer reported {len(errors)} error(s):\n{formatted}"
        )
