"""vkgfx: GPU raster primitives (rectangles, polylines, heatmaps)."""

from __future__ import annotations

from .canvas import Canvas, parse_color

__all__ = ["Canvas", "parse_color"]

from vkops import __version__  # noqa: F401  (the distribution owns the version)
