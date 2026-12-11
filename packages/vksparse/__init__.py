"""vksparse: Zero-copy Vulkan GPU sparse matrices & GraphBLAS semiring kernels.

A CSR matrix is a thin zero-copy view over three 1D ``vknumbers`` GPU arrays
(``indptr`` / ``rowptr``, ``indices`` / ``col``, ``data`` / ``val``) backed by
VkBuffers in VRAM and executed with pure SPIR-V compute shaders (Vulkan 1.1
subgroup-accelerated SpMV, coalesced SpMM, ESC SpGEMM, and GraphBLAS semirings).
"""

from __future__ import annotations

import struct
from typing import Any, Optional, Sequence, Tuple

import numpy as _np

import vknumbers as vnp
from vknumbers import cub as _cub
from vknumbers.cub import _launch
from vknumbers.ndarray import ndarray

from ._kernels import (
    _GLSL_DIVMOD,
    _GLSL_DIAG,
    _GLSL_ESC_COUNT,
    _GLSL_ESC_EXPAND,
    _GLSL_TO_DENSE,
    _as_float_vec,
    _as_index_vec,
    _dispatch_shader,
    _groups,
    _subgroup_groups,
    coo_to_csc,
    coo_to_csr,
    expand_rows,
    fill_f32,
    fill_i32,
    fill_u32_into,
    gather,
    indptr_from_rows,
    non_equal_flags_i32,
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
]


_SEMIRING_F32 = {
    "plus_times": (0, 0x00000000),
    "(*, +)": (0, 0x00000000),
    "standard": (0, 0x00000000),
    "min_plus": (1, 0x7F800000),
    "tropical": (1, 0x7F800000),
    "(+, min)": (1, 0x7F800000),
    "max_plus": (2, 0xFF800000),
    "(+, max)": (2, 0xFF800000),
    "min_times": (3, 0x7F800000),
    "(*, min)": (3, 0x7F800000),
    "max_times": (4, 0xFF800000),
    "(*, max)": (4, 0xFF800000),
}

_SEMIRING_I32 = {
    "and_or": (0, 0x00000000),
    "boolean": (0, 0x00000000),
    "(and, or)": (0, 0x00000000),
    "min_first": (1, 0x7FFFFFFF),
    "min_second": (1, 0x7FFFFFFF),
    "first_min": (1, 0x7FFFFFFF),
    "(first, min)": (1, 0x7FFFFFFF),
    "max_first": (2, 0x80000000),
    "max_second": (2, 0x80000000),
    "first_max": (2, 0x80000000),
    "(first, max)": (2, 0x80000000),
    "min_idx": (3, 0x7FFFFFFF),
}


def _is_vktensors_tensor(x: Any) -> bool:
    return (
        hasattr(x, "_accum_grad")
        and hasattr(x, "requires_grad")
        and hasattr(x, "data")
        and isinstance(x.data, ndarray)
    )


def _norm_semiring(name: str) -> str:
    return " ".join(str(name).strip().lower().split()).replace(", ", ",")


class csr_matrix:
    """Compressed Sparse Row matrix stored in Vulkan VRAM (zero-copy over 3 VkBuffers).

    Constructors::

        csr_matrix(dense)                                   # vnp / numpy 2D array
        csr_matrix((data, (row, col)), shape=(m, n))        # COO triplets
        csr_matrix((data, indices, indptr), shape=(m, n))   # raw CSR (zero-copy for VkBuffers)
        csr_matrix.from_vkdataframes(df, ...)                   # zero-copy vkdataframes edge table
    """

    format = "csr"
    __array_priority__ = 20.0

    def __init__(
        self,
        arg1: Any,
        shape: Optional[Tuple[int, int]] = None,
        dtype: Any = None,
        copy: bool = False,
    ) -> None:
        self._cached_T: Optional["csr_matrix"] = None
        if isinstance(arg1, csr_matrix):
            self.data, self.indices, self.indptr = arg1.data, arg1.indices, arg1.indptr
            self.shape = arg1.shape
            if copy:
                self.data, self.indices, self.indptr = (
                    self.data.copy(),
                    self.indices.copy(),
                    self.indptr.copy(),
                )
            return
        if isinstance(arg1, csc_matrix):
            conv = arg1.tocsr()
            self.data, self.indices, self.indptr = conv.data, conv.indices, conv.indptr
            self.shape = conv.shape
            if copy:
                self.data, self.indices, self.indptr = (
                    self.data.copy(),
                    self.indices.copy(),
                    self.indptr.copy(),
                )
            return
        if isinstance(arg1, tuple) and len(arg1) == 2 and isinstance(arg1[1], tuple):
            data, (row, col) = arg1
            rn = _as_index_vec(row)
            cn = _as_index_vec(col)
            if shape is None:
                m = int(vnp.max(rn).item()) + 1 if rn.size else 0
                n = int(vnp.max(cn).item()) + 1 if cn.size else 0
                shape = (m, n)
            self.shape = (int(shape[0]), int(shape[1]))
            self.data, self.indices, self.indptr = coo_to_csr(rn, cn, data, self.shape)
            return
        if isinstance(arg1, tuple) and len(arg1) == 3:
            data, indices, indptr = arg1
            self.data = _as_float_vec(data)
            self.indices = _as_index_vec(indices)
            self.indptr = _as_index_vec(indptr)
            if copy:
                self.data, self.indices, self.indptr = (
                    self.data.copy(),
                    self.indices.copy(),
                    self.indptr.copy(),
                )
            if shape is None:
                ncols = int(vnp.max(self.indices).item()) + 1 if self.indices.size else 0
                shape = (max(0, self.indptr.size - 1), ncols)
            self.shape = (int(shape[0]), int(shape[1]))
            return

        # Dense input
        D = vnp.asarray(arg1, dtype=_np.float32)
        if D.ndim != 2:
            raise ValueError("csr_matrix expects a 2D dense array")
        m, n = D.shape
        if m == 0 or n == 0:
            self.data = ndarray._empty_uninit((0,), _np.float32)
            self.indices = ndarray._empty_uninit((0,), _np.int32)
            self.indptr = fill_i32(m + 1, 0)
            self.shape = (int(m), int(n))
            return
        flat = D.ravel().contiguous()
        idx = _cub.flagged_indices(flat)
        nnz = idx.size
        rows = ndarray._empty_uninit((nnz,), _np.int32)
        cols = ndarray._empty_uninit((nnz,), _np.int32)
        if nnz:
            _launch("sp_divmod", _GLSL_DIVMOD, [idx, rows, cols], struct.pack("<Ii", nnz, n), _groups(nnz))
        self.data = gather(flat, idx)
        self.indices = cols
        self.indptr = indptr_from_rows(rows, m)
        self.shape = (int(m), int(n))

    # ---------------- aliases & properties ----------------
    @property
    def rowptr(self) -> ndarray:
        return self.indptr

    @property
    def col(self) -> ndarray:
        return self.indices

    @property
    def val(self) -> ndarray:
        return self.data

    @property
    def vk_buffers(self) -> Tuple[ndarray, ndarray, ndarray]:
        """Return the underlying 3 GPU buffers ``(rowptr, col, val)``."""
        return (self.indptr, self.indices, self.data)

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    @property
    def dtype(self) -> _np.dtype:
        return _np.dtype(_np.float32)

    @property
    def ndim(self) -> int:
        return 2

    @property
    def T(self) -> "csr_matrix":
        return self.transpose()

    def __repr__(self) -> str:
        return (
            f"<{self.shape[0]}x{self.shape[1]} vksparse.csr_matrix (Vulkan VRAM) "
            f"with {self.nnz} stored elements>"
        )

    # ---------------- constructors ----------------
    @classmethod
    def from_vkdataframes(
        cls,
        df: Any,
        *,
        src: str = "src",
        dst: str = "dst",
        weight: Optional[str] = None,
        shape: Optional[Tuple[int, int]] = None,
        num_nodes: Optional[int] = None,
        directed: bool = True,
        already_sorted: bool = False,
        sum_duplicates: bool = False,
    ) -> "csr_matrix":
        """Build a CSR matrix zero-copy from a numeric ``vkdataframes.DataFrame`` edge table."""
        src_col = df[src]
        dst_col = df[dst]
        if getattr(src_col, "is_string", False) or getattr(dst_col, "is_string", False):
            raise TypeError(
                "vksparse.from_vkdataframes requires integer node index columns; "
                "use vkgraph.Graph.from_vkdataframes for string node labels"
            )
        src_arr = _as_index_vec(src_col._data)
        dst_arr = _as_index_vec(dst_col._data)
        nnz = src_arr.size
        if weight is not None:
            val_arr = _as_float_vec(df[weight]._data)
        else:
            val_arr = fill_f32(nnz, 1.0) if nnz > 0 else ndarray._empty_uninit((0,), _np.float32)

        if shape is not None:
            resolved_shape = (int(shape[0]), int(shape[1]))
        elif num_nodes is not None:
            n = int(num_nodes)
            resolved_shape = (n, n)
        elif nnz == 0:
            resolved_shape = (0, 0)
        else:
            n = max(int(vnp.max(src_arr).item()), int(vnp.max(dst_arr).item())) + 1
            resolved_shape = (n, n)

        if not directed and nnz > 0:
            flags = non_equal_flags_i32(src_arr, dst_arr)
            rev_src = _cub.select_flagged(dst_arr, flags)
            if rev_src.size > 0:
                rev_dst = _cub.select_flagged(src_arr, flags)
                rev_val = _cub.select_flagged(val_arr, flags)
                src_arr = vnp.concatenate([src_arr, rev_src])
                dst_arr = vnp.concatenate([dst_arr, rev_dst])
                val_arr = vnp.concatenate([val_arr, rev_val])
                already_sorted = False

        data_s, ind_s, ptr_s = coo_to_csr(
            src_arr,
            dst_arr,
            val_arr,
            resolved_shape,
            sum_duplicates=sum_duplicates,
            already_sorted=already_sorted,
        )
        out = cls.__new__(cls)
        out._cached_T = None
        out.shape = resolved_shape
        out.data, out.indices, out.indptr = data_s, ind_s, ptr_s
        return out

    # ---------------- conversions ----------------
    def copy(self) -> "csr_matrix":
        return csr_matrix(self, copy=True)

    def tocsr(self) -> "csr_matrix":
        return self

    def tocsc(self) -> "csc_matrix":
        if self.nnz == 0:
            out = csc_matrix.__new__(csc_matrix)
            out.shape = self.shape
            out.data = ndarray._empty_uninit((0,), _np.float32)
            out.indices = ndarray._empty_uninit((0,), _np.int32)
            out.indptr = fill_i32(self.shape[1] + 1, 0)
            return out
        r, c, v = self.tocoo()
        d_s, r_s, ptr_s = coo_to_csc(r, c, v, self.shape, sum_duplicates=False)
        out = csc_matrix.__new__(csc_matrix)
        out.shape = self.shape
        out.data, out.indices, out.indptr = d_s, r_s, ptr_s
        return out

    def as_csc_transpose(self) -> "csc_matrix":
        """O(1) zero-copy CSC view representing ``self.T`` over the exact same VkBuffers."""
        out = csc_matrix.__new__(csc_matrix)
        out.shape = (self.shape[1], self.shape[0])
        out.data = self.data
        out.indices = self.indices
        out.indptr = self.indptr
        return out

    def tocoo(self) -> Tuple[ndarray, ndarray, ndarray]:
        """Return ``(row, col, data)`` GPU arrays."""
        return expand_rows(self.indptr, self.shape[0], self.nnz), self.indices, self.data

    def toarray(self) -> ndarray:
        m, n = self.shape
        D = vnp.zeros((m, n), dtype=_np.float32).contiguous()
        if self.nnz and m and n:
            _launch(
                "sp_todense",
                _GLSL_TO_DENSE,
                [self.indptr, self.indices, self.data, D],
                struct.pack("<II", m, n),
                _groups(m),
            )
        return D

    todense = toarray

    def transpose(self) -> "csr_matrix":
        out_shape = (self.shape[1], self.shape[0])
        if self.nnz == 0:
            out = csr_matrix.__new__(csr_matrix)
            out._cached_T = None
            out.shape = out_shape
            out.data = ndarray._empty_uninit((0,), _np.float32)
            out.indices = ndarray._empty_uninit((0,), _np.int32)
            out.indptr = fill_i32(out_shape[0] + 1, 0)
            return out
        r, c, v = self.tocoo()
        out = csr_matrix.__new__(csr_matrix)
        out._cached_T = None
        out.shape = out_shape
        out.data, out.indices, out.indptr = coo_to_csr(c, r, v, out_shape, sum_duplicates=False)
        return out

    def diagonal(self) -> ndarray:
        n = min(self.shape)
        if n == 0:
            return ndarray._empty_uninit((0,), _np.float32)
        if self.nnz == 0:
            return fill_f32(n, 0.0)
        out = ndarray._empty_uninit((n,), _np.float32)
        _launch("sp_diag", _GLSL_DIAG, [self.indptr, self.indices, self.data, out], struct.pack("<I", n), _groups(n))
        return out

    def sum(self, axis: Optional[int] = None):
        if axis is None:
            return vnp.sum(self.data) if self.nnz else vnp.zeros((), dtype=_np.float32)
        if axis in (1, -1):
            m = self.shape[0]
            if m == 0:
                return ndarray._empty_uninit((0,), _np.float32)
            if self.nnz == 0:
                return fill_f32(m, 0.0)
            return _cub.segmented_reduce(self.data, self.indptr, "sum")
        if axis == 0:
            return self.transpose().sum(axis=1)
        raise ValueError("axis must be None, 0 or 1")

    def sum_duplicates(self) -> None:
        self._cached_T = None
        if self.nnz == 0:
            return
        r, c, v = self.tocoo()
        self.data, self.indices, self.indptr = coo_to_csr(r, c, v, self.shape, sum_duplicates=True)

    def eliminate_zeros(self) -> None:
        self._cached_T = None
        if self.nnz == 0:
            return
        r, c, v = self.tocoo()
        keep = _cub._to_flags(v)
        r = _cub.select_flagged(r, keep)
        c = _cub.select_flagged(c, keep)
        v = _cub.select_flagged(v, keep)
        self.indices, self.data = c, v
        self.indptr = indptr_from_rows(r, self.shape[0])

    # ---------------- products & semirings ----------------
    def _spmv(self, x: ndarray, out: Optional[ndarray] = None) -> ndarray:
        m = self.shape[0]
        if out is not None:
            if out.shape != (m,) or out.dtype != _np.dtype(_np.float32):
                raise ValueError(f"out must have shape {(m,)} and dtype float32, got {out.shape}/{out.dtype}")
            y = out
        else:
            y = ndarray._empty_uninit((m,), _np.float32)
        if m == 0:
            return y
        if self.nnz == 0:
            return fill_u32_into(y, 0x00000000)
        _dispatch_shader(
            "spmv.comp",
            [self.indptr, self.indices, self.data, x, y],
            struct.pack("<I", m),
            _subgroup_groups(m, 64),
        )
        return y

    def _spmm(self, X: ndarray, out: Optional[ndarray] = None) -> ndarray:
        m = self.shape[0]
        k = int(X.shape[1])
        if out is not None:
            if out.shape != (m, k) or out.dtype != _np.dtype(_np.float32):
                raise ValueError(f"out must have shape {(m, k)} and dtype float32, got {out.shape}/{out.dtype}")
            Y = out
        else:
            Y = ndarray._empty_uninit((m, k), _np.float32)
        if m == 0 or k == 0:
            return Y
        if self.nnz == 0:
            return fill_u32_into(Y, 0x00000000)
        _dispatch_shader(
            "spmm.comp",
            [self.indptr, self.indices, self.data, X, Y],
            struct.pack("<II", m, k),
            _groups(m * k),
        )
        return Y

    def semiring_spmv(self, x: Any, semiring: str = "plus_times", out: Optional[ndarray] = None) -> ndarray:
        """Execute ``y = A (+) . (*) x`` over a GraphBLAS semiring in pure SPIR-V."""
        key = _norm_semiring(semiring).replace(" ", "")
        # Normalize whitespace cleanly while keeping lookup exact
        raw_key = " ".join(str(semiring).strip().lower().split())
        if key in _SEMIRING_F32:
            mode, ident_bits = _SEMIRING_F32[key]
            is_f32 = True
        elif raw_key in _SEMIRING_F32:
            mode, ident_bits = _SEMIRING_F32[raw_key]
            is_f32 = True
        elif key in _SEMIRING_I32:
            mode, ident_bits = _SEMIRING_I32[key]
            is_f32 = False
        elif raw_key in _SEMIRING_I32:
            mode, ident_bits = _SEMIRING_I32[raw_key]
            is_f32 = False
        else:
            supported = sorted(set(list(_SEMIRING_F32) + list(_SEMIRING_I32)))
            raise ValueError(f"Unknown semiring {semiring!r}; supported: {supported}")

        out_dt = _np.dtype(_np.float32 if is_f32 else _np.int32)
        x_vec = _as_float_vec(x) if is_f32 else _as_index_vec(x)
        if x_vec.size != self.shape[1]:
            raise ValueError(f"dimension mismatch {self.shape} @ ({x_vec.size},)")

        m = self.shape[0]
        if out is not None:
            if out.shape != (m,) or out.dtype != out_dt:
                raise ValueError(f"out must have shape {(m,)} and dtype {out_dt}, got {out.shape}/{out.dtype}")
            y = out
        else:
            y = ndarray._empty_uninit((m,), out_dt)

        if m == 0:
            return y
        if self.nnz == 0:
            return fill_u32_into(y, ident_bits)

        shader = "semiring_spmv_f32.comp" if is_f32 else "semiring_spmv_i32.comp"
        _dispatch_shader(
            shader,
            [self.indptr, self.indices, self.data, x_vec, y],
            struct.pack("<II", m, mode),
            _subgroup_groups(m, 64),
        )
        return y

    def _spgemm(self, B: "csr_matrix") -> "csr_matrix":
        if self.shape[1] != B.shape[0]:
            raise ValueError(f"dimension mismatch {self.shape} @ {B.shape}")
        out = csr_matrix.__new__(csr_matrix)
        out._cached_T = None
        out.shape = (self.shape[0], B.shape[1])
        nnz = self.nnz
        if nnz == 0 or B.nnz == 0:
            out.data = ndarray._empty_uninit((0,), _np.float32)
            out.indices = ndarray._empty_uninit((0,), _np.int32)
            out.indptr = fill_i32(out.shape[0] + 1, 0)
            return out
        cnt = ndarray._empty_uninit((nnz,), _np.int32)
        _launch("sp_esc_cnt", _GLSL_ESC_COUNT, [self.indices, B.indptr, cnt], struct.pack("<I", nnz), _groups(nnz))
        pos = _cub.exclusive_scan(cnt)
        total = _cub._read_i32(pos, nnz - 1) + _cub._read_i32(cnt, nnz - 1)
        a_rows = expand_rows(self.indptr, self.shape[0], nnz)
        o_r = ndarray._empty_uninit((max(total, 1),), _np.int32)
        o_c = ndarray._empty_uninit((max(total, 1),), _np.int32)
        o_v = ndarray._empty_uninit((max(total, 1),), _np.float32)
        if total:
            _launch(
                "sp_esc_exp",
                _GLSL_ESC_EXPAND,
                [a_rows, self.indices, self.data, B.indptr, B.indices, B.data, pos, o_r, o_c, o_v],
                struct.pack("<I", nnz),
                _groups(nnz),
            )
        o_r, o_c, o_v = o_r[:total], o_c[:total], o_v[:total]
        out.data, out.indices, out.indptr = coo_to_csr(o_r, o_c, o_v, out.shape)
        return out

    def dot(self, other: Any):
        if isinstance(other, csr_matrix):
            return self._spgemm(other)
        if isinstance(other, csc_matrix):
            return self._spgemm(other.tocsr())
        if _is_vktensors_tensor(other):
            from vktensors.tensor import Tensor, is_grad_enabled

            x_d = other.data
            if x_d.dtype != _np.dtype(_np.float32):
                x_d = x_d.astype(_np.float32)
            x_d = x_d.contiguous()
            if x_d.ndim == 1:
                if x_d.size != self.shape[1]:
                    raise ValueError(f"dimension mismatch {self.shape} @ ({x_d.size},)")
                out_data = self._spmv(x_d)
            elif x_d.ndim == 2:
                if x_d.shape[0] != self.shape[1]:
                    raise ValueError(f"dimension mismatch {self.shape} @ {x_d.shape}")
                out_data = self._spmm(x_d)
            else:
                raise ValueError("operand must be 1D or 2D")
            req = is_grad_enabled() and bool(other.requires_grad)

            def _bw(g: ndarray) -> None:
                if self._cached_T is None:
                    self._cached_T = self.transpose()
                gc = g.contiguous()
                dx = self._cached_T._spmv(gc) if gc.ndim == 1 else self._cached_T._spmm(gc)
                other._accum_grad(dx)

            return Tensor(
                out_data,
                requires_grad=req,
                dtype=None,
                _parents=(other,) if req else (),
                _backward=_bw if req else None,
            )

        X = vnp.asarray(other, dtype=_np.float32)
        if X.ndim == 1:
            if X.size != self.shape[1]:
                raise ValueError(f"dimension mismatch {self.shape} @ ({X.size},)")
            return self._spmv(X.contiguous())
        if X.ndim == 2:
            if X.shape[0] != self.shape[1]:
                raise ValueError(f"dimension mismatch {self.shape} @ {X.shape}")
            return self._spmm(X.contiguous())
        raise ValueError("operand must be 1D or 2D")

    __matmul__ = dot

    def __rmatmul__(self, other: Any):
        if _is_vktensors_tensor(other):
            from vktensors.tensor import Tensor, is_grad_enabled

            x_d = other.data
            if x_d.dtype != _np.dtype(_np.float32):
                x_d = x_d.astype(_np.float32)
            if self._cached_T is None:
                self._cached_T = self.transpose()
            AT = self._cached_T
            if x_d.ndim == 1:
                if x_d.size != self.shape[0]:
                    raise ValueError(f"dimension mismatch ({x_d.size},) @ {self.shape}")
                out_data = AT._spmv(x_d.contiguous())
            elif x_d.ndim == 2:
                if x_d.shape[1] != self.shape[0]:
                    raise ValueError(f"dimension mismatch {x_d.shape} @ {self.shape}")
                out_data = AT._spmm(x_d.T.contiguous()).T.contiguous()
            else:
                raise ValueError("operand must be 1D or 2D")
            req = is_grad_enabled() and bool(other.requires_grad)

            def _bw(g: ndarray) -> None:
                gc = g.contiguous()
                dx = self._spmv(gc) if gc.ndim == 1 else self._spmm(gc.T.contiguous()).T.contiguous()
                other._accum_grad(dx)

            return Tensor(
                out_data,
                requires_grad=req,
                dtype=None,
                _parents=(other,) if req else (),
                _backward=_bw if req else None,
            )

        X = vnp.asarray(other, dtype=_np.float32)
        if X.ndim == 1:
            if X.size != self.shape[0]:
                raise ValueError(f"dimension mismatch ({X.size},) @ {self.shape}")
            return self.transpose()._spmv(X.contiguous())
        if X.ndim == 2:
            if X.shape[1] != self.shape[0]:
                raise ValueError(f"dimension mismatch {X.shape} @ {self.shape}")
            return self.transpose()._spmm(X.T.contiguous()).T.contiguous()
        raise ValueError("operand must be 1D or 2D")

    # ---------------- arithmetic ----------------
    def _scaled(self, s: float) -> "csr_matrix":
        out = csr_matrix.__new__(csr_matrix)
        out._cached_T = None
        out.shape = self.shape
        out.data = vnp.multiply(self.data, float(s)) if self.nnz else self.data.copy()
        out.indices, out.indptr = self.indices, self.indptr
        return out

    def __mul__(self, other: Any):
        if _np.isscalar(other):
            return self._scaled(other)
        return self.dot(other)

    def __rmul__(self, other: Any):
        if _np.isscalar(other):
            return self._scaled(other)
        return NotImplemented

    def __truediv__(self, other: Any):
        if _np.isscalar(other):
            return self._scaled(1.0 / float(other))
        return NotImplemented

    def __neg__(self) -> "csr_matrix":
        return self._scaled(-1.0)

    def __add__(self, other: Any):
        if isinstance(other, csc_matrix):
            other = other.tocsr()
        if isinstance(other, csr_matrix):
            if other.shape != self.shape:
                raise ValueError("inconsistent shapes")
            if self.nnz == 0:
                return other.copy()
            if other.nnz == 0:
                return self.copy()
            r1, c1, v1 = self.tocoo()
            r2, c2, v2 = other.tocoo()
            out = csr_matrix.__new__(csr_matrix)
            out._cached_T = None
            out.shape = self.shape
            out.data, out.indices, out.indptr = coo_to_csr(
                vnp.concatenate([r1, r2]),
                vnp.concatenate([c1, c2]),
                vnp.concatenate([v1, v2]),
                self.shape,
            )
            return out
        return vnp.add(self.toarray(), vnp.asarray(other, dtype=_np.float32))

    __radd__ = __add__

    def __sub__(self, other: Any):
        if isinstance(other, (csr_matrix, csc_matrix)):
            return self + (-other)
        return vnp.subtract(self.toarray(), vnp.asarray(other, dtype=_np.float32))

    def __rsub__(self, other: Any):
        return vnp.subtract(vnp.asarray(other, dtype=_np.float32), self.toarray())


class csc_matrix:
    """Compressed Sparse Column matrix stored in Vulkan VRAM (zero-copy over 3 VkBuffers)."""

    format = "csc"
    __array_priority__ = 20.0

    def __init__(
        self,
        arg1: Any,
        shape: Optional[Tuple[int, int]] = None,
        dtype: Any = None,
        copy: bool = False,
    ) -> None:
        if isinstance(arg1, csc_matrix):
            self.data, self.indices, self.indptr = arg1.data, arg1.indices, arg1.indptr
            self.shape = arg1.shape
            if copy:
                self.data, self.indices, self.indptr = (
                    self.data.copy(),
                    self.indices.copy(),
                    self.indptr.copy(),
                )
            return
        if isinstance(arg1, csr_matrix):
            conv = arg1.tocsc()
            self.data, self.indices, self.indptr = conv.data, conv.indices, conv.indptr
            self.shape = conv.shape
            if copy:
                self.data, self.indices, self.indptr = (
                    self.data.copy(),
                    self.indices.copy(),
                    self.indptr.copy(),
                )
            return
        if isinstance(arg1, tuple) and len(arg1) == 2 and isinstance(arg1[1], tuple):
            data, (row, col) = arg1
            rn = _as_index_vec(row)
            cn = _as_index_vec(col)
            if shape is None:
                m = int(vnp.max(rn).item()) + 1 if rn.size else 0
                n = int(vnp.max(cn).item()) + 1 if cn.size else 0
                shape = (m, n)
            self.shape = (int(shape[0]), int(shape[1]))
            self.data, self.indices, self.indptr = coo_to_csc(rn, cn, data, self.shape)
            return
        if isinstance(arg1, tuple) and len(arg1) == 3:
            data, indices, indptr = arg1
            self.data = _as_float_vec(data)
            self.indices = _as_index_vec(indices)
            self.indptr = _as_index_vec(indptr)
            if copy:
                self.data, self.indices, self.indptr = (
                    self.data.copy(),
                    self.indices.copy(),
                    self.indptr.copy(),
                )
            if shape is None:
                nrows = int(vnp.max(self.indices).item()) + 1 if self.indices.size else 0
                shape = (nrows, max(0, self.indptr.size - 1))
            self.shape = (int(shape[0]), int(shape[1]))
            return

        # Dense input -> convert via CSR then to CSC on GPU
        csr = csr_matrix(arg1, shape=shape, dtype=dtype)
        csc = csr.tocsc()
        self.data, self.indices, self.indptr = csc.data, csc.indices, csc.indptr
        self.shape = csc.shape

    # ---------------- aliases & properties ----------------
    @property
    def colptr(self) -> ndarray:
        return self.indptr

    @property
    def row(self) -> ndarray:
        return self.indices

    @property
    def val(self) -> ndarray:
        return self.data

    @property
    def vk_buffers(self) -> Tuple[ndarray, ndarray, ndarray]:
        """Return the underlying 3 GPU buffers ``(colptr, row, val)``."""
        return (self.indptr, self.indices, self.data)

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    @property
    def dtype(self) -> _np.dtype:
        return _np.dtype(_np.float32)

    @property
    def ndim(self) -> int:
        return 2

    @property
    def T(self) -> "csc_matrix":
        return self.transpose()

    def __repr__(self) -> str:
        return (
            f"<{self.shape[0]}x{self.shape[1]} vksparse.csc_matrix (Vulkan VRAM) "
            f"with {self.nnz} stored elements>"
        )

    # ---------------- conversions ----------------
    def copy(self) -> "csc_matrix":
        return csc_matrix(self, copy=True)

    def tocsc(self) -> "csc_matrix":
        return self

    def as_csr_transpose(self) -> csr_matrix:
        """O(1) zero-copy CSR view representing ``self.T`` over the exact same VkBuffers."""
        out = csr_matrix.__new__(csr_matrix)
        out._cached_T = None
        out.shape = (self.shape[1], self.shape[0])
        out.data = self.data
        out.indices = self.indices
        out.indptr = self.indptr
        return out

    def tocsr(self) -> csr_matrix:
        out_shape = self.shape
        if self.nnz == 0:
            out = csr_matrix.__new__(csr_matrix)
            out._cached_T = None
            out.shape = out_shape
            out.data = ndarray._empty_uninit((0,), _np.float32)
            out.indices = ndarray._empty_uninit((0,), _np.int32)
            out.indptr = fill_i32(out_shape[0] + 1, 0)
            return out
        r, c, v = self.tocoo()
        out = csr_matrix.__new__(csr_matrix)
        out._cached_T = None
        out.shape = out_shape
        out.data, out.indices, out.indptr = coo_to_csr(r, c, v, out_shape, sum_duplicates=False)
        return out

    def tocoo(self) -> Tuple[ndarray, ndarray, ndarray]:
        """Return ``(row, col, data)`` GPU arrays."""
        cols = expand_rows(self.indptr, self.shape[1], self.nnz)
        return self.indices, cols, self.data

    def toarray(self) -> ndarray:
        return self.as_csr_transpose().toarray().T.contiguous()

    todense = toarray

    def transpose(self) -> "csc_matrix":
        return self.tocsr().as_csc_transpose()

    def diagonal(self) -> ndarray:
        return self.as_csr_transpose().diagonal()

    def sum(self, axis: Optional[int] = None):
        if axis is None:
            return vnp.sum(self.data) if self.nnz else vnp.zeros((), dtype=_np.float32)
        if axis == 0:
            n = self.shape[1]
            if n == 0:
                return ndarray._empty_uninit((0,), _np.float32)
            if self.nnz == 0:
                return fill_f32(n, 0.0)
            return _cub.segmented_reduce(self.data, self.indptr, "sum")
        if axis in (1, -1):
            return self.tocsr().sum(axis=1)
        raise ValueError("axis must be None, 0 or 1")

    def sum_duplicates(self) -> None:
        if self.nnz == 0:
            return
        r, c, v = self.tocoo()
        self.data, self.indices, self.indptr = coo_to_csc(r, c, v, self.shape, sum_duplicates=True)

    def eliminate_zeros(self) -> None:
        if self.nnz == 0:
            return
        r, c, v = self.tocoo()
        keep = _cub._to_flags(v)
        r = _cub.select_flagged(r, keep)
        c = _cub.select_flagged(c, keep)
        v = _cub.select_flagged(v, keep)
        self.indices, self.data = r, v
        self.indptr = indptr_from_rows(c, self.shape[1])

    # ---------------- products ----------------
    def dot(self, other: Any):
        if isinstance(other, csc_matrix):
            return self.tocsr()._spgemm(other.tocsr()).tocsc()
        if isinstance(other, csr_matrix):
            return self.tocsr()._spgemm(other)
        return self.tocsr().dot(other)

    __matmul__ = dot

    def __rmatmul__(self, other: Any):
        # x @ CSC == (CSC.T @ x.T).T using zero-copy CSR view of CSC.T
        csr_t = self.as_csr_transpose()
        if _is_vktensors_tensor(other):
            res = csr_t.dot(other.T if other.ndim == 2 else other)
            return res.T if other.ndim == 2 else res
        X = vnp.asarray(other, dtype=_np.float32)
        if X.ndim == 1:
            if X.size != self.shape[0]:
                raise ValueError(f"dimension mismatch ({X.size},) @ {self.shape}")
            return csr_t._spmv(X.contiguous())
        if X.ndim == 2:
            if X.shape[1] != self.shape[0]:
                raise ValueError(f"dimension mismatch {X.shape} @ {self.shape}")
            return csr_t._spmm(X.T.contiguous()).T.contiguous()
        raise ValueError("operand must be 1D or 2D")

    # ---------------- arithmetic ----------------
    def _scaled(self, s: float) -> "csc_matrix":
        out = csc_matrix.__new__(csc_matrix)
        out.shape = self.shape
        out.data = vnp.multiply(self.data, float(s)) if self.nnz else self.data.copy()
        out.indices, out.indptr = self.indices, self.indptr
        return out

    def __mul__(self, other: Any):
        if _np.isscalar(other):
            return self._scaled(other)
        return self.dot(other)

    def __rmul__(self, other: Any):
        if _np.isscalar(other):
            return self._scaled(other)
        return NotImplemented

    def __truediv__(self, other: Any):
        if _np.isscalar(other):
            return self._scaled(1.0 / float(other))
        return NotImplemented

    def __neg__(self) -> "csc_matrix":
        return self._scaled(-1.0)

    def __add__(self, other: Any):
        if isinstance(other, csc_matrix):
            if other.shape != self.shape:
                raise ValueError("inconsistent shapes")
            if self.nnz == 0:
                return other.copy()
            if other.nnz == 0:
                return self.copy()
            r1, c1, v1 = self.tocoo()
            r2, c2, v2 = other.tocoo()
            out = csc_matrix.__new__(csc_matrix)
            out.shape = self.shape
            out.data, out.indices, out.indptr = coo_to_csc(
                vnp.concatenate([r1, r2]),
                vnp.concatenate([c1, c2]),
                vnp.concatenate([v1, v2]),
                self.shape,
            )
            return out
        if isinstance(other, csr_matrix):
            return self.tocsr() + other
        return vnp.add(self.toarray(), vnp.asarray(other, dtype=_np.float32))

    __radd__ = __add__

    def __sub__(self, other: Any):
        if isinstance(other, (csr_matrix, csc_matrix)):
            return self + (-other)
        return vnp.subtract(self.toarray(), vnp.asarray(other, dtype=_np.float32))

    def __rsub__(self, other: Any):
        return vnp.subtract(vnp.asarray(other, dtype=_np.float32), self.toarray())


# ----------------------------------------------------------------------
# Functional API & Constructors
# ----------------------------------------------------------------------

def from_vkdataframes(
    df: Any,
    *,
    src: str = "src",
    dst: str = "dst",
    weight: Optional[str] = None,
    shape: Optional[Tuple[int, int]] = None,
    num_nodes: Optional[int] = None,
    directed: bool = True,
    already_sorted: bool = False,
    sum_duplicates: bool = False,
) -> csr_matrix:
    """Build a GPU ``csr_matrix`` zero-copy from a ``vkdataframes.DataFrame`` edge table."""
    return csr_matrix.from_vkdataframes(
        df,
        src=src,
        dst=dst,
        weight=weight,
        shape=shape,
        num_nodes=num_nodes,
        directed=directed,
        already_sorted=already_sorted,
        sum_duplicates=sum_duplicates,
    )


def spmv(A: Any, x: Any, out: Optional[ndarray] = None) -> ndarray:
    """Sparse matrix-vector product ``y = A @ x`` on GPU."""
    mat = A if isinstance(A, csr_matrix) else (A.tocsr() if isinstance(A, csc_matrix) else csr_matrix(A))
    xv = _as_float_vec(x)
    if xv.size != mat.shape[1]:
        raise ValueError(f"dimension mismatch {mat.shape} @ ({xv.size},)")
    return mat._spmv(xv, out=out)


def spmm(A: Any, X: Any, out: Optional[ndarray] = None) -> ndarray:
    """Sparse matrix-dense matrix product ``Y = A @ X`` on GPU."""
    mat = A if isinstance(A, csr_matrix) else (A.tocsr() if isinstance(A, csc_matrix) else csr_matrix(A))
    Xm = vnp.asarray(X, dtype=_np.float32).contiguous()
    if Xm.ndim != 2 or Xm.shape[0] != mat.shape[1]:
        raise ValueError(f"dimension mismatch {mat.shape} @ {Xm.shape}")
    return mat._spmm(Xm, out=out)


def semiring_spmv(A: Any, x: Any, semiring: str = "plus_times", out: Optional[ndarray] = None) -> ndarray:
    """GraphBLAS semiring SpMV ``y = A (+).(*) x`` on GPU."""
    mat = A if isinstance(A, csr_matrix) else (A.tocsr() if isinstance(A, csc_matrix) else csr_matrix(A))
    return mat.semiring_spmv(x, semiring=semiring, out=out)


def issparse(x: Any) -> bool:
    return isinstance(x, (csr_matrix, csc_matrix))


def isspmatrix_csr(x: Any) -> bool:
    return isinstance(x, csr_matrix)


def isspmatrix_csc(x: Any) -> bool:
    return isinstance(x, csc_matrix)


def diags(
    diagonals: Sequence[Any],
    offsets: Sequence[int] = (0,),
    shape: Optional[Tuple[int, int]] = None,
    format: str = "csr",
    dtype: Any = None,
):
    """Construct a sparse matrix from diagonals (``scipy.sparse.diags``)."""
    if _np.isscalar(offsets):
        offsets = [int(offsets)]
        diagonals = [diagonals]
    offsets = [int(o) for o in offsets]
    if shape is None:
        lens = [(_np.size(d) if not _np.isscalar(d) else 1) + abs(o) for d, o in zip(diagonals, offsets)]
        m = max(lens)
        shape = (m, m)
    m, n = int(shape[0]), int(shape[1])
    rows, cols, vals = [], [], []
    for d, k in zip(diagonals, offsets):
        length = max(0, min(m + min(k, 0), n - max(k, 0)))
        i = _np.arange(length, dtype=_np.int64)
        r = i - min(k, 0)
        c = i + max(k, 0)
        if isinstance(d, ndarray):
            d = d.to_numpy()
        dv = _np.broadcast_to(
            _np.asarray(d, dtype=_np.float32).ravel()[:length]
            if _np.size(d) > 1
            else _np.float32(_np.asarray(d).ravel()[0]),
            (length,),
        )
        rows.append(r)
        cols.append(c)
        vals.append(dv)
    r = _np.concatenate(rows).astype(_np.int32)
    c = _np.concatenate(cols).astype(_np.int32)
    v = _np.concatenate(vals).astype(_np.float32)
    cls = csc_matrix if format == "csc" else csr_matrix
    return cls((v, (r, c)), shape=(m, n))


def eye(m: int, n: Optional[int] = None, k: int = 0, format: str = "csr", dtype: Any = None):
    n = m if n is None else n
    return diags([1.0], [k], shape=(m, n), format=format)


def identity(n: int, format: str = "csr", dtype: Any = None):
    return eye(n, format=format)


def random(
    m: int,
    n: int,
    density: float = 0.01,
    format: str = "csr",
    dtype: Any = None,
    random_state: Optional[int] = None,
):
    """Uniform-random sparse matrix with ``density * m * n`` nonzeros in [0, 1)."""
    rng = _np.random.default_rng(random_state)
    k = int(round(density * m * n))
    flat = rng.choice(m * n, size=k, replace=False) if k else _np.zeros(0, _np.int64)
    r = (flat // n).astype(_np.int32)
    c = (flat % n).astype(_np.int32)
    v = rng.random(k).astype(_np.float32)
    cls = csc_matrix if format == "csc" else csr_matrix
    return cls((v, (r, c)), shape=(m, n))

from vkops import __version__  # noqa: F401  (the distribution owns the version)
