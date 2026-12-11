"""vkcharts: Declarative HoloViews-style composable GPU visualization for the Vulkan HoloViz stack."""

from .core import Element, Layout, Overlay, Viewable
from .elements import Bars, Curve, Histogram, Path, Points, Tiles
from .operation import DatashadedPaths, DatashadedPoints, datashade, rasterize

__all__ = [
    "Bars",
    "Curve",
    "DatashadedPaths",
    "DatashadedPoints",
    "Element",
    "Histogram",
    "Layout",
    "Overlay",
    "Path",
    "Points",
    "Tiles",
    "Viewable",
    "datashade",
    "rasterize",
]

from vkops import __version__  # noqa: F401  (the distribution owns the version)
