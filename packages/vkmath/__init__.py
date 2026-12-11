"""vkmath: SciPy-compatible scientific computing on Vulkan GPU."""

from . import ndimage, optimize, signal, sparse, spatial, special, stats

__all__ = [
    "ndimage",
    "optimize",
    "signal",
    "sparse",
    "spatial",
    "special",
    "stats",
]

from vkops import __version__  # noqa: F401  (the distribution owns the version)
