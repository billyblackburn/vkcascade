"""vkops: the distribution name; the functionality lives in ``vk*`` subpackages.

``pip install vkops`` installs a family of packages that are each imported by
their own name::

    import vknumbers as vnp
    import vkgfx

This module exists so ``import vkops`` works, reports the installed version, and
can hand you a subpackage without making you remember which one you want::

    import vkops
    vkops.__version__      # "0.1.0a4"
    vkops.numbers          # same module as `import vknumbers`
    vkops.vkgfx            # full names work too

Subpackages are imported on first access, so ``import vkops`` stays instant and
never pulls in optional dependencies (pyarrow, pillow, ipywidgets, ...).
"""

from __future__ import annotations

import importlib
from importlib import metadata
from typing import Any

try:
    __version__ = metadata.version("vkops")
except metadata.PackageNotFoundError:  # running from a source checkout
    __version__ = "0.0.0+source"

#: Short name -> importable module name.
_ALIASES = {
    "numbers": "vknumbers",
    "tensors": "vktensors",
    "dataframes": "vkdataframes",
    "sparse": "vksparse",
    "math": "vkmath",
    "gfx": "vkgfx",
    "charts": "vkcharts",
    "plot": "vkplot",
    "maps": "vkmaps",
    "models": "vkmodels",
    "dashboards": "vkdashboards",
    "astro": "vkastro",
    "bio": "vkbio",
    "colormaps": "vkcolormaps",
    "embed": "vkembed",
    "graph": "vkgraph",
    "quantum": "vkquantum",
    "shader": "vkshader",
    "spatial": "vkspatial",
    "time": "vktime",
    "vectors": "vkvectors",
}

__all__ = ["__version__", *sorted(_ALIASES)]


def __getattr__(name: str) -> Any:
    if name.startswith("__"):
        raise AttributeError(name)
    module_name = _ALIASES.get(name)
    if module_name is None and name.startswith("vk") and name[2:] in _ALIASES:
        module_name = name
    if module_name is None:
        options = ", ".join(sorted(_ALIASES))
        raise AttributeError(
            f"module 'vkops' has no attribute {name!r}. "
            f"Available subpackages: {options}."
        )
    module = importlib.import_module(module_name)
    globals()[name] = module  # cache so later lookups skip __getattr__
    return module


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *(_ALIASES.values())})
