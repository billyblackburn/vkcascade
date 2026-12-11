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
