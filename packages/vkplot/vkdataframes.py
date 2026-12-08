"""hvPlot-style submodule (`import vkplot.vkdataframes`) to register the `.vkplot` accessor."""

from . import register, vkPlot

register()

__all__ = ["vkPlot", "register"]
