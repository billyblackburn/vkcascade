"""vkshader: Zero-copy Vulkan GPU Datashader-style visualization on vknumbers."""

from ._backend import download_rgba_gpu, hdr_bloom, image_io_info, upload_rgba_gpu
from .basemap import get_esri_mosaic_gpu
from .canvas import AggResult, Canvas, ShadedImage, SpatialPoints, encode_jpeg, shade
from .viewer import interact
from .viewer3d import interact_3d, render_3d

__all__ = [
    "AggResult",
    "Canvas",
    "ShadedImage",
    "SpatialPoints",
    "download_rgba_gpu",
    "encode_jpeg",
    "get_esri_mosaic_gpu",
    "hdr_bloom",
    "image_io_info",
    "interact",
    "interact_3d",
    "render_3d",
    "shade",
    "upload_rgba_gpu",
]

from vkops import __version__  # noqa: F401  (the distribution owns the version)
