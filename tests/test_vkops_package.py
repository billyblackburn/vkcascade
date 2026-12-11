"""The `vkops` distribution package: version and lazy subpackage access."""

from __future__ import annotations

import re

import pytest


def test_version_is_available():
    import vkops

    assert isinstance(vkops.__version__, str)
    assert re.match(r"\d+\.\d+", vkops.__version__), vkops.__version__


def test_short_name_returns_the_real_module():
    import vkops
    import vknumbers

    assert vkops.numbers is vknumbers


def test_full_name_also_works():
    import vkops
    import vknumbers

    assert vkops.vknumbers is vknumbers


def test_unknown_attribute_is_a_normal_attribute_error():
    import vkops

    with pytest.raises(AttributeError, match="Available subpackages"):
        vkops.does_not_exist


def test_dunder_lookups_are_not_intercepted():
    import vkops

    with pytest.raises(AttributeError):
        vkops.__nonexistent_dunder__


def test_every_shipped_package_has_an_alias():
    """Guard against adding a package and forgetting the vkops entry point."""
    import re
    from pathlib import Path

    import vkops

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    text = pyproject.read_text()
    block = text.split("wheel.packages = [", 1)[1].split("]", 1)[0]
    modules = {re.search(r"packages/(\w+)", line).group(1)
               for line in block.splitlines() if "packages/" in line}
    modules.discard("vkops")  # the distribution package itself

    aliased = set(vkops._ALIASES.values())
    assert modules <= aliased, f"no vkops alias for: {sorted(modules - aliased)}"


def _shipped_packages():
    import re
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text()
    block = text.split("wheel.packages = [", 1)[1].split("]", 1)[0]
    names = {re.search(r"packages/(\w+)", line).group(1)
             for line in block.splitlines() if "packages/" in line}
    names.discard("vkops")
    return sorted(names)


def test_every_package_reports_the_distribution_version():
    import importlib

    import vkops

    mismatched = {}
    for name in _shipped_packages():
        module = importlib.import_module(name)
        got = getattr(module, "__version__", None)
        if got != vkops.__version__:
            mismatched[name] = got
    assert not mismatched, f"packages not reporting {vkops.__version__}: {mismatched}"


def test_vknumbers_exports_the_public_surface():
    import vknumbers

    assert hasattr(vknumbers, "__all__")
    # NumPy's __all__ includes submodules, and so does ours.
    for submodule in ("linalg", "random", "cub"):
        assert submodule in vknumbers.__all__
    assert not [n for n in vknumbers.__all__ if n.startswith("_")]
    for name in ("array", "zeros", "sum", "matmul", "amax", "kron"):
        assert name in vknumbers.__all__
