"""vkmaps: GeoViews-style CRS-aware geographic visualization on Vulkan GPU."""

from vkcharts import Layout, Overlay, Tiles, datashade, rasterize

from . import tile_sources
from .elements import Path, Points, Polygons

__all__ = [
    "Layout",
    "Overlay",
    "Path",
    "Points",
    "Polygons",
    "Tiles",
    "datashade",
    "rasterize",
    "tile_sources",
]

from vkops import __version__  # noqa: F401  (the distribution owns the version)
