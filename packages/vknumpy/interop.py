"""Host-visible interop helpers: memory Vulkan and Arrow can both address.

On UMA iGPUs and ReBAR systems ``vnp.ndarray.numpy_view()`` already returns a
zero-copy view of GPU memory. This module covers the other direction: allocating
host memory with the alignment ``VK_EXT_external_memory_host`` requires, so Arrow
and Vulkan can share the exact same bytes.
"""

from __future__ import annotations

import ctypes
import mmap
from typing import Any, Optional, Tuple

import numpy as _np

from ._backend import host_import_alignment

__all__ = ["HostBuffer", "host_import_alignment"]


class HostBuffer:
    """Page-aligned host memory that Vulkan can import without copying.

    Args:
        nbytes: Minimum usable size in bytes. The allocation is rounded up to a
            multiple of the device's import alignment.
        alignment: Override the alignment reported by the driver (rarely needed).

    The buffer is zero-initialised and stays alive for as long as the object
    exists. Build Arrow arrays over it with :meth:`arrow`, or NumPy views with
    :meth:`numpy`.
    """

    __slots__ = ("address", "nbytes", "alignment", "_mm")

    def __init__(self, nbytes: int, *, alignment: Optional[int] = None) -> None:
        align = int(alignment or host_import_alignment() or 4096)
        if align <= 0:
            raise ValueError("alignment must be positive")
        size = ((int(nbytes) + align - 1) // align) * align
        if size == 0:
            size = align
        self.alignment = align
        self.nbytes = size
        # MAP_PRIVATE matters: RADV rejects VK_EXT_external_memory_host imports of
        # MAP_SHARED anonymous pages ("No suitable memory type found").
        flags = getattr(mmap, "MAP_PRIVATE", 0) | getattr(mmap, "MAP_ANONYMOUS", 0)
        try:
            self._mm = mmap.mmap(-1, size + align, flags=flags) if flags else mmap.mmap(-1, size + align)
        except (ValueError, OSError):
            self._mm = mmap.mmap(-1, size + align)
        base = ctypes.addressof(ctypes.c_char.from_buffer(self._mm))
        self.address = base + ((-base) % align)

    def memoryview(self) -> memoryview:
        """Writable buffer protocol view over the allocation."""
        return memoryview((ctypes.c_char * self.nbytes).from_address(self.address))

    def numpy(
        self,
        shape: Optional[Tuple[int, ...]] = None,
        dtype: Any = _np.float32,
    ) -> _np.ndarray:
        """NumPy view of the allocation (no copy)."""
        dt = _np.dtype(dtype)
        count = self.nbytes // dt.itemsize
        view = _np.frombuffer(self.memoryview(), dtype=dt, count=count)
        return view if shape is None else view[: int(_np.prod(shape))].reshape(shape)

    def arrow(self, arrow_type: Any, length: int) -> Any:
        """Arrow array aliasing this memory (no copy)."""
        try:
            import pyarrow as pa
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "pyarrow is required for HostBuffer.arrow(); install it via `pip install pyarrow`"
            ) from exc
        buf = pa.foreign_buffer(self.address, self.nbytes, base=self)
        return pa.Array.from_buffers(arrow_type, int(length), [None, buf])
