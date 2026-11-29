"""vkscipy.sparse: cuSPARSE / cuDSS-style sparse matrices & solvers on pure Vulkan.

``csr_matrix`` keeps ``data`` (float32), ``indices`` (int32) and ``indptr`` (int32)
100% in GPU VRAM. All construction (COO -> CSR sort + duplicate summation),
transposition, SpMV, SpMM and SpGEMM run as SPIR-V compute shaders built on the
``vknumpy.cub`` parallel primitives (radix sort, scan, stream compaction,
segmented reduce).

    - SpMV: adaptive "CSR-vector" kernel (1-32 cooperating lanes per row chosen
      from the average row length, like cuSPARSE's ``csrmv`` heuristics).
    - SpMM: CSR x dense (row-major) with one thread per output element.
    - SpGEMM: Expand-Sort-Compress (ESC), the classic GPU sparse-sparse product.

Iterative / direct solvers live in :mod:`vkscipy.sparse.linalg`.
"""

from __future__ import annotations

import struct
from typing import Any, Optional, Sequence, Tuple

import numpy as _np

import vknumpy as vnp
from vknumpy import cub as _cub
from vknumpy.cub import _WG, _fill_i32, _launch, _read_i32
from vknumpy.ndarray import ndarray


__all__ = [
    "csr_matrix",
    "coo_to_csr",
    "issparse",
    "isspmatrix_csr",
    "diags",
    "eye",
    "identity",
    "random",
    "linalg",
]

_BID = "uint blk = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;"


def _groups(n: int) -> int:
    return (max(int(n), 1) + _WG - 1) // _WG


# ----------------------------------------------------------------------
# SPIR-V kernels
# ----------------------------------------------------------------------

_GLSL_GATHER = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Src {{ uint src[]; }};
layout(set = 0, binding = 1) readonly buffer Idx {{ int idx[]; }};
layout(set = 0, binding = 2) writeonly buffer Dst {{ uint dst[]; }};
layout(push_constant) uniform PC {{ uint n; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.n) dst[i] = src[idx[i]];
}}
"""

_GLSL_ROW_COUNT = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Rows {{ int rows[]; }};
layout(set = 0, binding = 1) buffer Cnt {{ int cnt[]; }};
layout(push_constant) uniform PC {{ uint n; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.n) atomicAdd(cnt[rows[i]], 1);
}}
"""

_GLSL_EXPAND_ROWS = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Ptr {{ int indptr[]; }};
layout(set = 0, binding = 1) writeonly buffer Rows {{ int rows[]; }};
layout(push_constant) uniform PC {{ uint nrows; }} pc;
void main() {{
    {_BID}
    uint r = blk * 256u + gl_LocalInvocationID.x;
    if (r >= pc.nrows) return;
    for (int j = indptr[r]; j < indptr[r + 1u]; ++j) rows[j] = int(r);
}}
"""

_GLSL_PAIR_HEADS = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer R {{ int r[]; }};
layout(set = 0, binding = 1) readonly buffer C {{ int c[]; }};
layout(set = 0, binding = 2) writeonly buffer H {{ int h[]; }};
layout(push_constant) uniform PC {{ uint n; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i >= pc.n) return;
    h[i] = (i == 0u || r[i] != r[i - 1u] || c[i] != c[i - 1u]) ? 1 : 0;
}}
"""

_GLSL_DIVMOD = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Flat {{ int flat_idx[]; }};
layout(set = 0, binding = 1) writeonly buffer R {{ int r[]; }};
layout(set = 0, binding = 2) writeonly buffer C {{ int c[]; }};
layout(push_constant) uniform PC {{ uint n; int ncols; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i >= pc.n) return;
    int f = flat_idx[i];
    r[i] = f / pc.ncols;
    c[i] = f - (f / pc.ncols) * pc.ncols;
}}
"""


def _spmv_src(lanes: int) -> str:
    return f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Ptr {{ int indptr[]; }};
layout(set = 0, binding = 1) readonly buffer Ind {{ int indices[]; }};
layout(set = 0, binding = 2) readonly buffer Dat {{ float data[]; }};
layout(set = 0, binding = 3) readonly buffer X {{ float x[]; }};
layout(set = 0, binding = 4) writeonly buffer Y {{ float y[]; }};
layout(push_constant) uniform PC {{ uint nrows; }} pc;
const uint LANES = {lanes}u;
shared float red[256];
void main() {{
    {_BID}
    uint lid = gl_LocalInvocationID.x;
    uint lane = lid % LANES;
    uint row = blk * (256u / LANES) + lid / LANES;
    float acc = 0.0;
    if (row < pc.nrows) {{
        int end = indptr[row + 1u];
        for (int j = indptr[row] + int(lane); j < end; j += int(LANES)) acc += data[j] * x[indices[j]];
    }}
    if (LANES == 1u) {{
        if (row < pc.nrows) y[row] = acc;
        return;
    }}
    red[lid] = acc;
    barrier();
    for (uint s = LANES / 2u; s > 0u; s >>= 1u) {{
        if (lane < s) red[lid] += red[lid + s];
        barrier();
    }}
    if (lane == 0u && row < pc.nrows) y[row] = red[lid];
}}
"""


_GLSL_SPMM = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Ptr {{ int indptr[]; }};
layout(set = 0, binding = 1) readonly buffer Ind {{ int indices[]; }};
layout(set = 0, binding = 2) readonly buffer Dat {{ float data[]; }};
layout(set = 0, binding = 3) readonly buffer XB {{ float X[]; }};
layout(set = 0, binding = 4) writeonly buffer YB {{ float Y[]; }};
layout(push_constant) uniform PC {{ uint nrows; uint k; }} pc;
void main() {{
    {_BID}
    uint t = blk * 256u + gl_LocalInvocationID.x;
    if (t >= pc.nrows * pc.k) return;
    uint row = t / pc.k;
    uint col = t - row * pc.k;
    float acc = 0.0;
    for (int j = indptr[row]; j < indptr[row + 1u]; ++j) acc += data[j] * X[uint(indices[j]) * pc.k + col];
    Y[t] = acc;
}}
"""

_GLSL_TO_DENSE = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Ptr {{ int indptr[]; }};
layout(set = 0, binding = 1) readonly buffer Ind {{ int indices[]; }};
layout(set = 0, binding = 2) readonly buffer Dat {{ float data[]; }};
layout(set = 0, binding = 3) buffer Dense {{ float D[]; }};
layout(push_constant) uniform PC {{ uint nrows; uint ncols; }} pc;
void main() {{
    {_BID}
    uint r = blk * 256u + gl_LocalInvocationID.x;
    if (r >= pc.nrows) return;
    for (int j = indptr[r]; j < indptr[r + 1u]; ++j) D[r * pc.ncols + uint(indices[j])] += data[j];
}}
"""

_GLSL_DIAG = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Ptr {{ int indptr[]; }};
layout(set = 0, binding = 1) readonly buffer Ind {{ int indices[]; }};
layout(set = 0, binding = 2) readonly buffer Dat {{ float data[]; }};
layout(set = 0, binding = 3) writeonly buffer O {{ float o[]; }};
layout(push_constant) uniform PC {{ uint n; }} pc;
void main() {{
    {_BID}
    uint r = blk * 256u + gl_LocalInvocationID.x;
    if (r >= pc.n) return;
    float acc = 0.0;
    for (int j = indptr[r]; j < indptr[r + 1u]; ++j) if (indices[j] == int(r)) acc += data[j];
    o[r] = acc;
}}
"""

# SpGEMM (ESC): per-A-nonzero product counts, then expansion
_GLSL_ESC_COUNT = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer AInd {{ int a_ind[]; }};
layout(set = 0, binding = 1) readonly buffer BPtr {{ int b_ptr[]; }};
layout(set = 0, binding = 2) writeonly buffer Cnt {{ int cnt[]; }};
layout(push_constant) uniform PC {{ uint nnz; }} pc;
void main() {{
    {_BID}
    uint e = blk * 256u + gl_LocalInvocationID.x;
    if (e >= pc.nnz) return;
    int k = a_ind[e];
    cnt[e] = b_ptr[k + 1] - b_ptr[k];
}}
"""

_GLSL_ESC_EXPAND = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer ARow {{ int a_row[]; }};
layout(set = 0, binding = 1) readonly buffer AInd {{ int a_ind[]; }};
layout(set = 0, binding = 2) readonly buffer ADat {{ float a_dat[]; }};
layout(set = 0, binding = 3) readonly buffer BPtr {{ int b_ptr[]; }};
layout(set = 0, binding = 4) readonly buffer BInd {{ int b_ind[]; }};
layout(set = 0, binding = 5) readonly buffer BDat {{ float b_dat[]; }};
layout(set = 0, binding = 6) readonly buffer Pos {{ int pos[]; }};
layout(set = 0, binding = 7) writeonly buffer ORow {{ int o_row[]; }};
layout(set = 0, binding = 8) writeonly buffer OCol {{ int o_col[]; }};
layout(set = 0, binding = 9) writeonly buffer OVal {{ float o_val[]; }};
layout(push_constant) uniform PC {{ uint nnz; }} pc;
void main() {{
    {_BID}
    uint e = blk * 256u + gl_LocalInvocationID.x;
    if (e >= pc.nnz) return;
    int k = a_ind[e];
    int r = a_row[e];
    float a = a_dat[e];
    int p = pos[e];
    for (int j = b_ptr[k]; j < b_ptr[k + 1]; ++j) {{
        o_row[p] = r;
        o_col[p] = b_ind[j];
        o_val[p] = a * b_dat[j];
        ++p;
    }}
}}
"""


# ----------------------------------------------------------------------
# Low-level helpers
# ----------------------------------------------------------------------

def _vec(a: Any, dtype) -> ndarray:
    return vnp.asarray(a, dtype=dtype).ravel().contiguous()


def _gather(src: ndarray, idx: ndarray) -> ndarray:
    out = ndarray._empty_uninit((idx.size,), src.dtype)
    if idx.size:
        _launch("sp_gather", _GLSL_GATHER, [src, idx, out], struct.pack("<I", idx.size), _groups(idx.size))
    return out


def _indptr_from_rows(rows_sorted: ndarray, nrows: int) -> ndarray:
    cnt = _fill_i32(nrows + 1, 0)
    if rows_sorted.size:
        _launch("sp_rowcnt", _GLSL_ROW_COUNT, [rows_sorted, cnt],
                struct.pack("<I", rows_sorted.size), _groups(rows_sorted.size))
    return _cub.exclusive_scan(cnt)


def _expand_rows(indptr: ndarray, nrows: int, nnz: int) -> ndarray:
    rows = ndarray._empty_uninit((nnz,), _np.int32)
    if nnz:
        _launch("sp_expand", _GLSL_EXPAND_ROWS, [indptr, rows], struct.pack("<I", nrows), _groups(nrows))
    return rows


def coo_to_csr(row, col, data, shape: Tuple[int, int], sum_duplicates: bool = True):
    """Build canonical CSR arrays ``(data, indices, indptr)`` from COO entirely on GPU.

    Two stable radix-sort passes (by column, then by row) give (row, col) order;
    duplicates are merged with a segmented reduce.
    """
    r = _vec(row, _np.int32)
    c = _vec(col, _np.int32)
    v = _vec(data, _np.float32)
    nrows = int(shape[0])
    nnz = v.size
    if nnz == 0:
        return v, c, _fill_i32(nrows + 1, 0)
    perm = _cub.argsort(c)
    r1 = _gather(r, perm)
    r_s, perm = _cub.sort_pairs(r1, perm)
    c_s = _gather(c, perm)
    v_s = _gather(v, perm)
    if sum_duplicates:
        heads = ndarray._empty_uninit((nnz,), _np.int32)
        _launch("sp_pairheads", _GLSL_PAIR_HEADS, [r_s, c_s, heads], struct.pack("<I", nnz), _groups(nnz))
        starts = _cub.flagged_indices(heads)
        if starts.size < nnz:
            g = starts.size
            offs = vnp.concatenate([starts, vnp.asarray(_np.array([nnz], _np.int32))]).contiguous()
            v_s = _cub.segmented_reduce(v_s, offs, "sum")
            r_s = _gather(r_s, starts)
            c_s = _gather(c_s, starts)
            assert v_s.size == g
    indptr = _indptr_from_rows(r_s, nrows)
    return v_s, c_s, indptr


# ----------------------------------------------------------------------
# csr_matrix
# ----------------------------------------------------------------------

class csr_matrix:
    """Compressed Sparse Row matrix stored in Vulkan VRAM (SciPy-compatible API subset).

    Constructors::

        csr_matrix(dense)                                   # vnp / numpy 2D array
        csr_matrix((data, (row, col)), shape=(m, n))        # COO triplets
        csr_matrix((data, indices, indptr), shape=(m, n))   # raw CSR
    """

    format = "csr"
    __array_priority__ = 20.0

    def __init__(self, arg1: Any, shape: Optional[Tuple[int, int]] = None, dtype: Any = None,
                 copy: bool = False) -> None:
        if isinstance(arg1, csr_matrix):
            self.data, self.indices, self.indptr = arg1.data, arg1.indices, arg1.indptr
            self.shape = arg1.shape
            if copy:
                self.data, self.indices, self.indptr = self.data.copy(), self.indices.copy(), self.indptr.copy()
            return
        if isinstance(arg1, tuple) and len(arg1) == 2 and isinstance(arg1[1], tuple):
            data, (row, col) = arg1
            if shape is None:
                rn = vnp.asarray(row, dtype=_np.int32)
                cn = vnp.asarray(col, dtype=_np.int32)
                shape = (int(vnp.max(rn).item()) + 1, int(vnp.max(cn).item()) + 1)
            self.shape = (int(shape[0]), int(shape[1]))
            self.data, self.indices, self.indptr = coo_to_csr(row, col, data, self.shape)
            return
        if isinstance(arg1, tuple) and len(arg1) == 3:
            data, indices, indptr = arg1
            self.data = _vec(data, _np.float32)
            self.indices = _vec(indices, _np.int32)
            self.indptr = _vec(indptr, _np.int32)
            if shape is None:
                ncols = int(vnp.max(self.indices).item()) + 1 if self.indices.size else 0
                shape = (self.indptr.size - 1, ncols)
            self.shape = (int(shape[0]), int(shape[1]))
            return
        # dense input
        D = vnp.asarray(arg1, dtype=_np.float32)
        if D.ndim != 2:
            raise ValueError("csr_matrix expects a 2D dense array")
        m, n = D.shape
        flat = D.ravel().contiguous()
        idx = _cub.flagged_indices(flat)
        nnz = idx.size
        rows = ndarray._empty_uninit((nnz,), _np.int32)
        cols = ndarray._empty_uninit((nnz,), _np.int32)
        if nnz:
            _launch("sp_divmod", _GLSL_DIVMOD, [idx, rows, cols], struct.pack("<Ii", nnz, n), _groups(nnz))
        self.data = _gather(flat, idx)
        self.indices = cols
        self.indptr = _indptr_from_rows(rows, m)
        self.shape = (int(m), int(n))

    # ---------------- properties ----------------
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
        return (f"<{self.shape[0]}x{self.shape[1]} vkscipy.sparse.csr_matrix (Vulkan VRAM) "
                f"with {self.nnz} stored elements>")

    # ---------------- conversions ----------------
    def copy(self) -> "csr_matrix":
        return csr_matrix(self, copy=True)

    def tocsr(self) -> "csr_matrix":
        return self

    def tocoo(self) -> Tuple[ndarray, ndarray, ndarray]:
        """Return ``(row, col, data)`` GPU arrays."""
        return _expand_rows(self.indptr, self.shape[0], self.nnz), self.indices, self.data

    def toarray(self) -> ndarray:
        m, n = self.shape
        D = vnp.zeros((m, n), dtype=_np.float32).contiguous()
        if self.nnz:
            _launch("sp_todense", _GLSL_TO_DENSE, [self.indptr, self.indices, self.data, D],
                    struct.pack("<II", m, n), _groups(m))
        return D

    todense = toarray

    def transpose(self) -> "csr_matrix":
        r, c, v = self.tocoo()
        out = csr_matrix.__new__(csr_matrix)
        out.shape = (self.shape[1], self.shape[0])
        out.data, out.indices, out.indptr = coo_to_csr(c, r, v, out.shape, sum_duplicates=False)
        return out

    def diagonal(self) -> ndarray:
        n = min(self.shape)
        out = ndarray._empty_uninit((n,), _np.float32)
        _launch("sp_diag", _GLSL_DIAG, [self.indptr, self.indices, self.data, out], struct.pack("<I", n), _groups(n))
        return out

    def sum(self, axis: Optional[int] = None):
        if axis is None:
            return vnp.sum(self.data)
        if axis in (1, -1):
            return _cub.segmented_reduce(self.data, self.indptr, "sum")
        if axis == 0:
            return self.transpose().sum(axis=1)
        raise ValueError("axis must be None, 0 or 1")

    def sum_duplicates(self) -> None:
        r, c, v = self.tocoo()
        self.data, self.indices, self.indptr = coo_to_csr(r, c, v, self.shape)

    def eliminate_zeros(self) -> None:
        r, c, v = self.tocoo()
        keep = _cub._to_flags(v)
        r, c, v = (_cub.select_flagged(x, keep) for x in (r, c, v))
        self.indices, self.data = c, v
        self.indptr = _indptr_from_rows(r, self.shape[0])

    # ---------------- products ----------------
    def _spmv(self, x: ndarray) -> ndarray:
        m = self.shape[0]
        y = ndarray._empty_uninit((m,), _np.float32)
        if m == 0:
            return y
        lanes = _cub._pick_lanes(self.nnz / max(m, 1))
        per_wg = 256 // lanes
        _launch(f"sp_spmv_{lanes}", _spmv_src(lanes), [self.indptr, self.indices, self.data, x, y],
                struct.pack("<I", m), (m + per_wg - 1) // per_wg)
        return y

    def _spmm(self, X: ndarray) -> ndarray:
        m = self.shape[0]
        k = X.shape[1]
        Y = ndarray._empty_uninit((m, k), _np.float32)
        if m * k:
            _launch("sp_spmm", _GLSL_SPMM, [self.indptr, self.indices, self.data, X, Y],
                    struct.pack("<II", m, k), _groups(m * k))
        return Y

    def _spgemm(self, B: "csr_matrix") -> "csr_matrix":
        if self.shape[1] != B.shape[0]:
            raise ValueError(f"dimension mismatch {self.shape} @ {B.shape}")
        out = csr_matrix.__new__(csr_matrix)
        out.shape = (self.shape[0], B.shape[1])
        nnz = self.nnz
        if nnz == 0 or B.nnz == 0:
            out.data = ndarray._empty_uninit((0,), _np.float32)
            out.indices = ndarray._empty_uninit((0,), _np.int32)
            out.indptr = _fill_i32(out.shape[0] + 1, 0)
            return out
        cnt = ndarray._empty_uninit((nnz,), _np.int32)
        _launch("sp_esc_cnt", _GLSL_ESC_COUNT, [self.indices, B.indptr, cnt], struct.pack("<I", nnz), _groups(nnz))
        pos = _cub.exclusive_scan(cnt)
        total = _read_i32(pos, nnz - 1) + _read_i32(cnt, nnz - 1)
        a_rows = _expand_rows(self.indptr, self.shape[0], nnz)
        o_r = ndarray._empty_uninit((max(total, 1),), _np.int32)
        o_c = ndarray._empty_uninit((max(total, 1),), _np.int32)
        o_v = ndarray._empty_uninit((max(total, 1),), _np.float32)
        if total:
            _launch("sp_esc_exp", _GLSL_ESC_EXPAND,
                    [a_rows, self.indices, self.data, B.indptr, B.indices, B.data, pos, o_r, o_c, o_v],
                    struct.pack("<I", nnz), _groups(nnz))
        o_r, o_c, o_v = o_r[:total], o_c[:total], o_v[:total]
        out.data, out.indices, out.indptr = coo_to_csr(o_r, o_c, o_v, out.shape)
        return out

    def dot(self, other: Any):
        if isinstance(other, csr_matrix):
            return self._spgemm(other)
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
        X = vnp.asarray(other, dtype=_np.float32)
        if X.ndim == 1:
            return self.transpose()._spmv(X.contiguous())
        return self.transpose()._spmm(X.T.contiguous()).T.contiguous()

    # ---------------- arithmetic ----------------
    def _scaled(self, s: float) -> "csr_matrix":
        out = csr_matrix.__new__(csr_matrix)
        out.shape = self.shape
        out.data = vnp.multiply(self.data, float(s))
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
        if isinstance(other, csr_matrix):
            if other.shape != self.shape:
                raise ValueError("inconsistent shapes")
            r1, c1, v1 = self.tocoo()
            r2, c2, v2 = other.tocoo()
            out = csr_matrix.__new__(csr_matrix)
            out.shape = self.shape
            out.data, out.indices, out.indptr = coo_to_csr(
                vnp.concatenate([r1, r2]), vnp.concatenate([c1, c2]), vnp.concatenate([v1, v2]), self.shape)
            return out
        return vnp.add(self.toarray(), vnp.asarray(other, dtype=_np.float32))

    __radd__ = __add__

    def __sub__(self, other: Any):
        if isinstance(other, csr_matrix):
            return self + (-other)
        return vnp.subtract(self.toarray(), vnp.asarray(other, dtype=_np.float32))

    def __rsub__(self, other: Any):
        return vnp.subtract(vnp.asarray(other, dtype=_np.float32), self.toarray())


def issparse(x: Any) -> bool:
    return isinstance(x, csr_matrix)


isspmatrix_csr = issparse


# ----------------------------------------------------------------------
# Constructors
# ----------------------------------------------------------------------

def diags(diagonals: Sequence[Any], offsets: Sequence[int] = (0,), shape: Optional[Tuple[int, int]] = None,
          format: str = "csr", dtype: Any = None) -> csr_matrix:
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
        dv = _np.broadcast_to(_np.asarray(d, dtype=_np.float32).ravel()[:length] if _np.size(d) > 1
                              else _np.float32(_np.asarray(d).ravel()[0]), (length,))
        rows.append(r)
        cols.append(c)
        vals.append(dv)
    r = _np.concatenate(rows).astype(_np.int32)
    c = _np.concatenate(cols).astype(_np.int32)
    v = _np.concatenate(vals).astype(_np.float32)
    return csr_matrix((v, (r, c)), shape=(m, n))


def eye(m: int, n: Optional[int] = None, k: int = 0, format: str = "csr", dtype: Any = None) -> csr_matrix:
    n = m if n is None else n
    return diags([1.0], [k], shape=(m, n))


def identity(n: int, format: str = "csr", dtype: Any = None) -> csr_matrix:
    return eye(n)


def random(m: int, n: int, density: float = 0.01, format: str = "csr", dtype: Any = None,
           random_state: Optional[int] = None) -> csr_matrix:
    """Uniform-random sparse matrix with ``density * m * n`` nonzeros in [0, 1)."""
    rng = _np.random.default_rng(random_state)
    k = int(round(density * m * n))
    flat = rng.choice(m * n, size=k, replace=False) if k else _np.zeros(0, _np.int64)
    r = (flat // n).astype(_np.int32)
    c = (flat % n).astype(_np.int32)
    v = rng.random(k).astype(_np.float32)
    return csr_matrix((v, (r, c)), shape=(m, n))


from . import linalg  # noqa: E402  (re-exported submodule)
