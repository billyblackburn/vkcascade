"""vkscipy.sparse: cuSPARSE / cuDSS-style sparse matrices & solvers on pure Vulkan.

Thin compatibility facade re-exporting ``vksparse``'s zero-copy SPIR-V sparse
matrix primitives (``csr_matrix``, ``csc_matrix``, subgroup SpMV, SpMM, ESC
SpGEMM, GraphBLAS semirings) alongside :mod:`vkscipy.sparse.linalg` solvers.
"""

from __future__ import annotations

from vksparse import (
    coo_to_csc,
    coo_to_csr,
    csc_matrix,
    csr_matrix,
    diags,
    eye,
    from_vkdataframes,
    identity,
    issparse,
    isspmatrix_csc,
    isspmatrix_csr,
    random,
    semiring_spmv,
    spmm,
    spmv,
)

__all__ = [
    "csr_matrix",
    "csc_matrix",
    "coo_to_csr",
    "coo_to_csc",
    "from_vkdataframes",
    "spmv",
    "spmm",
    "semiring_spmv",
    "issparse",
    "isspmatrix_csr",
    "isspmatrix_csc",
    "diags",
    "eye",
    "identity",
    "random",
    "linalg",
]

from . import linalg  # noqa: E402  (re-exported submodule)
