"""vkdataframes: Vulkan GPU DataFrame library built on top of vknumbers."""

from . import accel
from .dataframe import DataFrame, GroupBy
from .io import concat, read_csv, read_parquet
from .series import Rolling, Series
from .streaming import StreamFrame, StreamGroupBy, recommended_vram_budget_mb, scan_csv

__all__ = [
    "DataFrame",
    "GroupBy",
    "Rolling",
    "Series",
    "StreamFrame",
    "StreamGroupBy",
    "accel",
    "concat",
    "read_csv",
    "read_parquet",
    "recommended_vram_budget_mb",
    "scan_csv",
]

from vkops import __version__  # noqa: F401  (the distribution owns the version)
