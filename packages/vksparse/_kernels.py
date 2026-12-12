"""Low-level SPIR-V compute kernels and GPU buffer helpers for vksparse."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as _np

import vknumbers as vnp
from vknumbers import cub as _cub
from vknumbers._backend import dispatch_spv_gpu
from vknumbers.cub import _WG, _fill_i32, _grid, _launch
from vknumbers.kernel import _compile_glsl_to_spirv
from vknumbers.ndarray import ndarray

_SHADER_DIR = Path(__file__).resolve().parent / "shaders"
_FILE_SPV_CACHE: Dict[str, bytes] = {}
_MIN_SG_PER_WG_CACHE: Optional[int] = None

_BID = "uint blk = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;"


def _groups(n: int) -> int:
    return (max(int(n), 1) + _WG - 1) // _WG


def _load_shader(filename: str) -> bytes:
    """Compile and cache a .comp shader from vksparse/shaders/."""
    cached = _FILE_SPV_CACHE.get(filename)
    if cached is not None:
        return cached
    src = (_SHADER_DIR / filename).read_text(encoding="utf-8")
    spv = _compile_glsl_to_spirv(src)
    _FILE_SPV_CACHE[filename] = spv
    return spv


def _min_subgroups_per_wg(wg_size: int = 64) -> int:
    """Conservative subgroups-per-workgroup bound across NVIDIA/AMD/Intel/Lavapipe."""
    global _MIN_SG_PER_WG_CACHE
    if _MIN_SG_PER_WG_CACHE is None or wg_size != 64:
        info = vnp.device_info()
        max_sg = int(info.get("max_subgroup_size") or info.get("subgroup_size") or 64)
        max_sg = max(1, min(max_sg, int(wg_size)))
        res = max(1, int(wg_size) // max_sg)
        if wg_size == 64:
            _MIN_SG_PER_WG_CACHE = res
        return res
    return _MIN_SG_PER_WG_CACHE


def _subgroup_groups(num_rows: int, wg_size: int = 64) -> int:
    min_sg = _min_subgroups_per_wg(wg_size)
    return (max(int(num_rows), 1) + min_sg - 1) // min_sg


def _dispatch_shader(filename: str, arrays, pc: bytes, groups: int) -> None:
    import os

    from vknumbers.advisor import record_op

    arrs = list(arrays)
    name = os.path.splitext(os.path.basename(filename))[0]
    with record_op(name, int(arrs[0].size) if arrs else 0):
        dispatch_spv_gpu(
            _load_shader(filename),
            arrs,
            pc,
            _grid(groups),
            offsets=[a._offset for a in arrs],
        )


def _as_index_vec(a: Any) -> ndarray:
    """Zero-copy view when already a contiguous 1D int32/uint32 GPU buffer."""
    if isinstance(a, ndarray) and a.ndim == 1 and a.dtype in (_np.dtype(_np.int32), _np.dtype(_np.uint32)):
        return a.contiguous()
    return vnp.asarray(a, dtype=_np.int32).ravel().contiguous()


def _as_float_vec(a: Any) -> ndarray:
    """Zero-copy view when already a contiguous 1D float32 GPU buffer."""
    if isinstance(a, ndarray) and a.ndim == 1 and a.dtype == _np.dtype(_np.float32):
        return a.contiguous()
    return vnp.asarray(a, dtype=_np.float32).ravel().contiguous()


# ----------------------------------------------------------------------
# Utility GLSL compute kernels (0-byte H2D construction & conversions)
# ----------------------------------------------------------------------

_GLSL_FILL_U32 = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) writeonly buffer Out {{ uint outp[]; }};
layout(push_constant) uniform PC {{ uint n; uint val; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.n) outp[i] = pc.val;
}}
"""

_GLSL_FILL_ONE_HOT_U32 = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) writeonly buffer Out {{ uint outp[]; }};
layout(push_constant) uniform PC {{ uint n; uint idx; uint bg; uint fg; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.n) outp[i] = (i == pc.idx) ? pc.fg : pc.bg;
}}
"""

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

_GLSL_NEQ_I32 = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer A {{ int a[]; }};
layout(set = 0, binding = 1) readonly buffer B {{ int b[]; }};
layout(set = 0, binding = 2) writeonly buffer H {{ int h[]; }};
layout(push_constant) uniform PC {{ uint n; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.n) h[i] = (a[i] != b[i]) ? 1 : 0;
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


def fill_u32_into(dst: ndarray, val_bits: int) -> ndarray:
    if dst.size:
        _launch("sp_fill_u32", _GLSL_FILL_U32, [dst], struct.pack("<II", dst.size, val_bits & 0xFFFFFFFF), _groups(dst.size))
    return dst


def fill_f32(n: int, value: float = 0.0) -> ndarray:
    out = ndarray._empty_uninit((int(n),), _np.float32)
    if n > 0:
        bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
        fill_u32_into(out, bits)
    return out


def fill_i32(n: int, value: int = 0) -> ndarray:
    return _fill_i32(int(n), int(value))


def fill_one_hot(n: int, idx: int, bg_bits: int, fg_bits: int, dtype: Any) -> ndarray:
    out = ndarray._empty_uninit((int(n),), dtype)
    if n > 0:
        _launch(
            "sp_fill_one_hot",
            _GLSL_FILL_ONE_HOT_U32,
            [out],
            struct.pack("<IIII", int(n), int(idx), bg_bits & 0xFFFFFFFF, fg_bits & 0xFFFFFFFF),
            _groups(int(n)),
        )
    return out


def gather(src: ndarray, idx: ndarray) -> ndarray:
    out = ndarray._empty_uninit((idx.size,), src.dtype)
    if idx.size:
        _launch("sp_gather", _GLSL_GATHER, [src, idx, out], struct.pack("<I", idx.size), _groups(idx.size))
    return out


def non_equal_flags_i32(a: ndarray, b: ndarray) -> ndarray:
    out = ndarray._empty_uninit((a.size,), _np.int32)
    if a.size:
        _launch("sp_neq_i32", _GLSL_NEQ_I32, [a, b, out], struct.pack("<I", a.size), _groups(a.size))
    return out


def indptr_from_rows(rows_sorted: ndarray, nrows: int) -> ndarray:
    cnt = _fill_i32(nrows + 1, 0)
    if rows_sorted.size:
        _launch(
            "sp_rowcnt",
            _GLSL_ROW_COUNT,
            [rows_sorted, cnt],
            struct.pack("<I", rows_sorted.size),
            _groups(rows_sorted.size),
        )
    return _cub.exclusive_scan(cnt)


def expand_rows(indptr: ndarray, nrows: int, nnz: int) -> ndarray:
    rows = ndarray._empty_uninit((nnz,), _np.int32)
    if nnz and nrows:
        _launch("sp_expand", _GLSL_EXPAND_ROWS, [indptr, rows], struct.pack("<I", nrows), _groups(nrows))
    return rows


def coo_to_csr(
    row: Any,
    col: Any,
    data: Any,
    shape: Tuple[int, int],
    sum_duplicates: bool = True,
    already_sorted: bool = False,
) -> Tuple[ndarray, ndarray, ndarray]:
    """Build canonical CSR arrays ``(data, indices, indptr)`` from COO entirely on GPU."""
    r = _as_index_vec(row)
    c = _as_index_vec(col)
    v = _as_float_vec(data)
    nrows = int(shape[0])
    nnz = v.size
    if nnz == 0:
        return v, c, fill_i32(nrows + 1, 0)
    if already_sorted and not sum_duplicates:
        indptr = indptr_from_rows(r, nrows)
        return v, c, indptr

    if already_sorted:
        r_s, c_s, v_s = r, c, v
    else:
        perm = _cub.argsort(c)
        r1 = gather(r, perm)
        r_s, perm = _cub.sort_pairs(r1, perm)
        c_s = gather(c, perm)
        v_s = gather(v, perm)

    if sum_duplicates:
        heads = ndarray._empty_uninit((nnz,), _np.int32)
        _launch("sp_pairheads", _GLSL_PAIR_HEADS, [r_s, c_s, heads], struct.pack("<I", nnz), _groups(nnz))
        starts = _cub.flagged_indices(heads)
        if starts.size < nnz:
            g = starts.size
            offs = ndarray._empty_uninit((g + 1,), _np.int32)
            _cub._launch("run_ends", _cub._GLSL_RUN_ENDS, [starts, offs], struct.pack("<II", g, nnz), _groups(g + 1))
            v_s = _cub.segmented_reduce(v_s, offs, "sum")
            r_s = gather(r_s, starts)
            c_s = gather(c_s, starts)
            assert v_s.size == g

    indptr = indptr_from_rows(r_s, nrows)
    return v_s, c_s, indptr


def coo_to_csc(
    row: Any,
    col: Any,
    data: Any,
    shape: Tuple[int, int],
    sum_duplicates: bool = True,
    already_sorted: bool = False,
) -> Tuple[ndarray, ndarray, ndarray]:
    """Build canonical CSC arrays ``(data, row_indices, colptr)`` from COO entirely on GPU."""
    return coo_to_csr(
        col,
        row,
        data,
        (int(shape[1]), int(shape[0])),
        sum_duplicates=sum_duplicates,
        already_sorted=already_sorted,
    )
