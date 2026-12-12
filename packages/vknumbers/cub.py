"""vknumbers.cub: CUB / Thrust-style parallel primitives in pure Vulkan SPIR-V.

Every primitive runs 100% in GPU VRAM with portable GLSL 450 compute shaders
(no subgroup extensions, no CUDA). Exact 32-bit integer arithmetic throughout.

Block-level building blocks
    - ``inclusive_scan`` / ``exclusive_scan``  (add / max / min, float32 / int32)
      Reduce-then-scan: 1024-element tiles (256 threads x 4 items) with a
      shared-memory Hillis-Steele tile scan, recursive scan of tile totals,
      and a uniform-add pass.

Device-wide algorithms
    - ``radix_sort`` / ``sort_pairs`` / ``argsort``  LSD radix sort (8 x 4-bit
      passes): per-tile digit histograms -> exact exclusive scan -> stable
      in-tile 1-bit split ranking + scatter. Stable, exact for int32 and
      IEEE-754 float32 (incl. negatives, -0.0, +-inf), ascending/descending.
    - ``select_flagged`` / ``copy_if`` / ``flagged_indices``  stream compaction
    - ``run_length_encode``, ``unique_consecutive``
    - ``reduce_by_key``  (Thrust: consecutive equal keys -> one segment)
    - ``segmented_reduce``  (CUB DeviceSegmentedReduce with CSR-style offsets)
    - ``sort_by_key``, ``histogram_even``

All primitives only ever download 4-byte scalars to the host when an output
*length* is data dependent (exactly like ``cub::DeviceSelect`` returning
``num_selected_out``).
"""

from __future__ import annotations

import struct
from typing import Dict, Optional, Tuple

import numpy as _np

from ._backend import dispatch_spv_gpu, register_device_reset_hook
from .kernel import _compile_glsl_to_spirv, resolve_spirv_target_env
from .ndarray import ndarray


_record_op = None


def _record(name: str, n: int = 0):
    """Attribute a public primitive to its caller; nested calls collapse."""
    global _record_op
    if _record_op is None:
        from .advisor import record_op as _op
        _record_op = _op
    return _record_op(name, n)

__all__ = [
    "inclusive_scan",
    "exclusive_scan",
    "uses_subgroup_rotate",
    "radix_sort",
    "sort_pairs",
    "sort_by_key",
    "sort_rows",
    "argsort",
    "select_flagged",
    "copy_if",
    "flagged_indices",
    "run_length_encode",
    "unique_consecutive",
    "reduce_by_key",
    "segmented_reduce",
    "histogram_even",
]

_TILE = 1024          # elements per scan tile (256 threads x 4 items)
_WG = 256             # workgroup size
_MAX_GX = 65535       # max dispatch groups along X

_SPV: Dict[Tuple[str, str], bytes] = {}


def _reset_cub_cache() -> None:
    _SPV.clear()


register_device_reset_hook(_reset_cub_cache)


def _spv(name: str, src: str) -> bytes:
    env = resolve_spirv_target_env()
    key = (name, env)
    s = _SPV.get(key)
    if s is None:
        s = _compile_glsl_to_spirv(src, target_env=env)
        _SPV[key] = s
    return s


def uses_subgroup_rotate() -> bool:
    """Return True when Vulkan 1.4 ``VK_KHR_shader_subgroup_rotate`` is active for cub scans."""
    try:
        from ._backend import spv_runtime_info
        from .device import is_vulkan_available

        if not is_vulkan_available():
            return False
        rt = spv_runtime_info()
        min_sg = int(rt.get("min_subgroup_size", 0))
        return (
            bool(rt.get("subgroup_rotate_active", False))
            and 4 <= min_sg <= 64
            and (min_sg & (min_sg - 1)) == 0
        )
    except Exception:
        return False


def _grid(groups: int) -> Tuple[int, int, int]:
    groups = max(int(groups), 1)
    if groups <= _MAX_GX:
        return (groups, 1, 1)
    return (_MAX_GX, (groups + _MAX_GX - 1) // _MAX_GX, 1)


def _launch(name: str, src: str, arrays, pc: bytes, groups: int) -> None:
    dispatch_spv_gpu(
        _spv(name, src),
        list(arrays),
        pc,
        _grid(groups),
        offsets=[a._offset for a in arrays],
    )


def _prep(a, dtype=None) -> ndarray:
    from .creation import asarray
    x = asarray(a) if dtype is None else asarray(a, dtype=dtype)
    return x.ravel().contiguous()


def _read_i32(a: ndarray, index: int) -> int:
    """Download a single int32 scalar (4 bytes) from VRAM."""
    v = a._buf.download((1,), _np.dtype(_np.int32), offset=a._offset + index * 4)
    return int(v[0])


_BLOCK_ID = "uint blk = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;"

# ----------------------------------------------------------------------
# 1. Device-wide scan (reduce-then-scan)
# ----------------------------------------------------------------------

_OPS = {
    # name: (float_expr, int_expr, float_ident, int_ident)
    "add": ("(a + b)", "(a + b)", "0.0", "0"),
    "max": ("max(a, b)", "max(a, b)", "uintBitsToFloat(0xff800000u)", "int(0x80000000u)"),
    "min": ("min(a, b)", "min(a, b)", "uintBitsToFloat(0x7f800000u)", "0x7fffffff"),
}


def _type_info(dtype: _np.dtype, op: str) -> Tuple[str, str, str, str]:
    fe, ie, fid, iid = _OPS[op]
    if dtype == _np.dtype(_np.float32):
        return "float", fe, fid, "f32"
    if dtype == _np.dtype(_np.int32):
        return "int", ie, iid, "i32"
    raise TypeError(f"cub scan supports float32/int32, got {dtype}")


def _scan_tile_src(T: str, expr: str, ident: str) -> str:
    return f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In {{ {T} inp[]; }};
layout(set = 0, binding = 1) writeonly buffer Out {{ {T} outp[]; }};
layout(set = 0, binding = 2) writeonly buffer Sums {{ {T} sums[]; }};
layout(push_constant) uniform PC {{ uint n; uint exclusive; uint write_sums; }} pc;
shared {T} sh[256];
{T} OP({T} a, {T} b) {{ return {expr}; }}
void main() {{
    {_BLOCK_ID}
    uint lid = gl_LocalInvocationID.x;
    uint base = blk * 1024u + lid * 4u;
    {T} v[4];
    {T} acc = {ident};
    for (uint i = 0u; i < 4u; ++i) {{
        uint idx = base + i;
        {T} x = (idx < pc.n) ? inp[idx] : {ident};
        acc = OP(acc, x);
        v[i] = acc;
    }}
    sh[lid] = acc;
    barrier();
    for (uint off = 1u; off < 256u; off <<= 1u) {{
        {T} t = (lid >= off) ? sh[lid - off] : {ident};
        barrier();
        sh[lid] = OP(sh[lid], t);
        barrier();
    }}
    {T} prefix = (lid > 0u) ? sh[lid - 1u] : {ident};
    for (uint i = 0u; i < 4u; ++i) {{
        uint idx = base + i;
        if (idx < pc.n) {{
            {T} prev = (i > 0u) ? v[i - 1u] : {ident};
            outp[idx] = (pc.exclusive == 1u) ? OP(prefix, prev) : OP(prefix, v[i]);
        }}
    }}
    if (pc.write_sums == 1u && lid == 255u) sums[blk] = sh[255];
}}
"""


def _scan_tile_rotate_src(T: str, expr: str, ident: str) -> str:
    return f"""#version 450
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_rotate : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In {{ {T} inp[]; }};
layout(set = 0, binding = 1) writeonly buffer Out {{ {T} outp[]; }};
layout(set = 0, binding = 2) writeonly buffer Sums {{ {T} sums[]; }};
layout(push_constant) uniform PC {{ uint n; uint exclusive; uint write_sums; }} pc;
shared {T} sg_totals[64];
shared {T} sg_tile_total;
{T} OP({T} a, {T} b) {{ return {expr}; }}
void main() {{
    {_BLOCK_ID}
    uint lid = gl_LocalInvocationID.x;
    uint sg_sz = gl_SubgroupSize;
    uint lane = gl_SubgroupInvocationID;
    uint sg_id = gl_SubgroupID;
    uint num_sg = gl_NumSubgroups;
    uint base = blk * 1024u + lid * 4u;
    {T} v[4];
    {T} acc = {ident};
    for (uint i = 0u; i < 4u; ++i) {{
        uint idx = base + i;
        {T} x = (idx < pc.n) ? inp[idx] : {ident};
        acc = OP(acc, x);
        v[i] = acc;
    }}
    {T} sg_val = acc;
    for (uint off = 1u; off < sg_sz; off <<= 1u) {{
        {T} rot = subgroupRotate(sg_val, sg_sz - off);
        if (lane >= off) {{
            sg_val = OP(rot, sg_val);
        }}
    }}
    if (lane == sg_sz - 1u) {{
        sg_totals[sg_id] = sg_val;
    }}
    barrier();
    if (lid == 0u) {{
        {T} run = {ident};
        for (uint s = 0u; s < num_sg; ++s) {{
            {T} cur = sg_totals[s];
            sg_totals[s] = run;
            run = OP(run, cur);
        }}
        sg_tile_total = run;
    }}
    barrier();
    {T} sg_base = sg_totals[sg_id];
    {T} rot_prev = subgroupRotate(sg_val, sg_sz - 1u);
    {T} sg_excl = (lane > 0u) ? rot_prev : {ident};
    {T} prefix = OP(sg_base, sg_excl);
    for (uint i = 0u; i < 4u; ++i) {{
        uint idx = base + i;
        if (idx < pc.n) {{
            {T} prev = (i > 0u) ? v[i - 1u] : {ident};
            outp[idx] = (pc.exclusive == 1u) ? OP(prefix, prev) : OP(prefix, v[i]);
        }}
    }}
    if (pc.write_sums == 1u && lid == 0u) sums[blk] = sg_tile_total;
}}
"""


def _scan_add_src(T: str, expr: str) -> str:
    return f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer Out {{ {T} outp[]; }};
layout(set = 0, binding = 1) readonly buffer Sums {{ {T} sums[]; }};
layout(push_constant) uniform PC {{ uint n; }} pc;
{T} OP({T} a, {T} b) {{ return {expr}; }}
void main() {{
    {_BLOCK_ID}
    uint tile = blk / 4u;
    if (tile == 0u) return;
    uint idx = blk * 256u + gl_LocalInvocationID.x;
    if (idx < pc.n) outp[idx] = OP(sums[tile - 1u], outp[idx]);
}}
"""


def _scan_into(x: ndarray, out: ndarray, op: str, exclusive: bool) -> None:
    n = x.size
    T, expr, ident, tag = _type_info(x.dtype, op)
    use_rot = uses_subgroup_rotate()
    tile_name = f"scan_tile_rot_{tag}_{op}" if use_rot else f"scan_tile_{tag}_{op}"
    tile_src = _scan_tile_rotate_src(T, expr, ident) if use_rot else _scan_tile_src(T, expr, ident)
    tiles = (n + _TILE - 1) // _TILE
    if tiles == 1:
        dummy = out
        pc = struct.pack("<III", n, 1 if exclusive else 0, 0)
        _launch(tile_name, tile_src, [x, out, dummy], pc, 1)
        return
    sums = ndarray._empty_uninit((tiles,), x.dtype)
    pc = struct.pack("<III", n, 1 if exclusive else 0, 1)
    _launch(tile_name, tile_src, [x, out, sums], pc, tiles)
    sums_scan = ndarray._empty_uninit((tiles,), x.dtype)
    _scan_into(sums, sums_scan, op, exclusive=False)
    _launch(
        f"scan_add_{tag}_{op}", _scan_add_src(T, expr), [out, sums_scan],
        struct.pack("<I", n), (n + _WG - 1) // _WG,
    )


def inclusive_scan(a, op: str = "add") -> ndarray:
    """Device-wide inclusive prefix scan (``cub::DeviceScan::InclusiveScan``).

    ``op`` in {"add", "max", "min"}; float32 and exact int32 supported.
    """
    x = _prep(a)
    if x.dtype not in (_np.dtype(_np.float32), _np.dtype(_np.int32)):
        x = x.astype(_np.float32)
    out = ndarray._empty_uninit((x.size,), x.dtype)
    if x.size:
        with _record("scan", int(x.size)):
            _scan_into(x, out, op, exclusive=False)
    return out


def exclusive_scan(a, op: str = "add") -> ndarray:
    """Device-wide exclusive prefix scan (``cub::DeviceScan::ExclusiveSum``)."""
    x = _prep(a)
    if x.dtype not in (_np.dtype(_np.float32), _np.dtype(_np.int32)):
        x = x.astype(_np.float32)
    out = ndarray._empty_uninit((x.size,), x.dtype)
    if x.size:
        with _record("scan", int(x.size)):
            _scan_into(x, out, op, exclusive=True)
    return out


# ----------------------------------------------------------------------
# 2. LSD Radix Sort (keys / key-value pairs)
# ----------------------------------------------------------------------

_GLSL_KEY_XFORM = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In {{ uint inp[]; }};
layout(set = 0, binding = 1) writeonly buffer Out {{ uint outp[]; }};
layout(push_constant) uniform PC {{ uint n; uint mode; uint descending; uint inverse; }} pc;
// mode: 0 = float32, 1 = int32, 2 = uint32
void main() {{
    {_BLOCK_ID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i >= pc.n) return;
    uint u = inp[i];
    if (pc.inverse == 0u) {{
        if (pc.mode == 0u) {{
            u = ((u & 0x80000000u) != 0u) ? ~u : (u | 0x80000000u);
        }} else if (pc.mode == 1u) {{
            u = u ^ 0x80000000u;
        }}
        if (pc.descending == 1u) u = ~u;
    }} else {{
        if (pc.descending == 1u) u = ~u;
        if (pc.mode == 0u) {{
            u = ((u & 0x80000000u) != 0u) ? (u & 0x7fffffffu) : ~u;
        }} else if (pc.mode == 1u) {{
            u = u ^ 0x80000000u;
        }}
    }}
    outp[i] = u;
}}
"""

_GLSL_RADIX_HIST = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Keys {{ uint keys[]; }};
layout(set = 0, binding = 1) writeonly buffer Hist {{ int hist[]; }};
layout(push_constant) uniform PC {{ uint n; uint shift; uint nblocks; }} pc;
shared uint cnt[16];
void main() {{
    {_BLOCK_ID}
    uint lid = gl_LocalInvocationID.x;
    if (lid < 16u) cnt[lid] = 0u;
    barrier();
    uint i = blk * 256u + lid;
    if (i < pc.n) atomicAdd(cnt[(keys[i] >> pc.shift) & 15u], 1u);
    barrier();
    if (lid < 16u) hist[lid * pc.nblocks + blk] = int(cnt[lid]);
}}
"""

_GLSL_RADIX_SCATTER = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer KIn {{ uint kin[]; }};
layout(set = 0, binding = 1) readonly buffer VIn {{ uint vin[]; }};
layout(set = 0, binding = 2) readonly buffer Offs {{ int offs[]; }};
layout(set = 0, binding = 3) writeonly buffer KOut {{ uint kout[]; }};
layout(set = 0, binding = 4) writeonly buffer VOut {{ uint vout[]; }};
layout(push_constant) uniform PC {{ uint n; uint shift; uint nblocks; uint has_vals; }} pc;
shared uint sk[256];
shared uint sv[256];
shared uint sf[256];
shared uint st[16];
void main() {{
    {_BLOCK_ID}
    uint lid = gl_LocalInvocationID.x;
    uint i = blk * 256u + lid;
    bool valid = i < pc.n;
    sk[lid] = valid ? kin[i] : 0xffffffffu;
    sv[lid] = (valid && pc.has_vals == 1u) ? vin[i] : 0u;
    barrier();
    // Stable in-tile ranking: 4 rounds of 1-bit split
    for (uint r = 0u; r < 4u; ++r) {{
        uint bit = pc.shift + r;
        uint k = sk[lid];
        uint v = sv[lid];
        uint f = (((k >> bit) & 1u) == 0u) ? 1u : 0u;
        sf[lid] = f;
        barrier();
        for (uint off = 1u; off < 256u; off <<= 1u) {{
            uint t = (lid >= off) ? sf[lid - off] : 0u;
            barrier();
            sf[lid] += t;
            barrier();
        }}
        uint excl = sf[lid] - f;
        uint total0 = sf[255];
        barrier();
        uint dest = (f == 1u) ? excl : (total0 + lid - excl);
        sk[dest] = k;
        sv[dest] = v;
        barrier();
    }}
    uint k = sk[lid];
    uint d = (k >> pc.shift) & 15u;
    if (lid == 0u || ((sk[lid - 1u] >> pc.shift) & 15u) != d) st[d] = lid;
    barrier();
    uint real_cnt = min(256u, pc.n - blk * 256u);
    if (lid < real_cnt) {{
        uint dst = uint(offs[d * pc.nblocks + blk]) + (lid - st[d]);
        kout[dst] = k;
        if (pc.has_vals == 1u) vout[dst] = sv[lid];
    }}
}}
"""

_GLSL_IOTA = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) writeonly buffer Out {{ int outp[]; }};
layout(push_constant) uniform PC {{ uint n; }} pc;
void main() {{
    {_BLOCK_ID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.n) outp[i] = int(i);
}}
"""


def _iota(n: int) -> ndarray:
    out = ndarray._empty_uninit((n,), _np.int32)
    if n:
        _launch("iota", _GLSL_IOTA, [out], struct.pack("<I", n), (n + _WG - 1) // _WG)
    return out


def _key_mode(dtype: _np.dtype) -> int:
    if dtype == _np.dtype(_np.float32):
        return 0
    if dtype == _np.dtype(_np.int32):
        return 1
    if dtype == _np.dtype(_np.uint32):
        return 2
    raise TypeError(f"radix_sort supports float32/int32/uint32 keys, got {dtype}")


def _radix_core(keys_u: ndarray, vals: Optional[ndarray], begin_bit: int = 0, end_bit: int = 32):
    n = keys_u.size
    nblocks = (n + _WG - 1) // _WG
    hist = ndarray._empty_uninit((16 * nblocks,), _np.int32)
    offs = ndarray._empty_uninit((16 * nblocks,), _np.int32)
    k_a, k_b = keys_u, ndarray._empty_uninit((n,), _np.int32)
    has_vals = vals is not None
    v_a = vals if has_vals else k_a
    v_b = ndarray._empty_uninit((n,), _np.int32) if has_vals else k_b
    for shift in range(begin_bit, end_bit, 4):
        _launch("radix_hist", _GLSL_RADIX_HIST, [k_a, hist],
                struct.pack("<III", n, shift, nblocks), nblocks)
        _scan_into(hist, offs, "add", exclusive=True)
        _launch("radix_scatter", _GLSL_RADIX_SCATTER, [k_a, v_a, offs, k_b, v_b],
                struct.pack("<IIII", n, shift, nblocks, 1 if has_vals else 0), nblocks)
        k_a, k_b = k_b, k_a
        if has_vals:
            v_a, v_b = v_b, v_a
    return k_a, (v_a if has_vals else None)


def sort_pairs(keys, values=None, descending: bool = False) -> Tuple[ndarray, Optional[ndarray]]:
    """Stable LSD radix sort of (keys, values) (``cub::DeviceRadixSort::SortPairs``).

    Keys: float32 / int32 / uint32. Values: any 32-bit dtype (float32 / int32), optional.
    Returns ``(sorted_keys, sorted_values_or_None)``.
    """
    k = _prep(keys)
    if k.dtype not in (_np.dtype(_np.float32), _np.dtype(_np.int32), _np.dtype(_np.uint32)):
        k = k.astype(_np.float32)
    n = k.size
    v = None
    if values is not None:
        v = _prep(values)
        if v.size != n:
            raise ValueError("keys and values must have the same length")
        if v.dtype.itemsize != 4:
            v = v.astype(_np.float32)
    if n == 0:
        return k.copy(), (v.copy() if v is not None else None)
    mode = _key_mode(k.dtype)
    groups = (n + _WG - 1) // _WG
    with _record("sort_pairs", n):
        ku = ndarray._empty_uninit((n,), _np.int32)
        _launch("key_xform", _GLSL_KEY_XFORM, [k, ku],
                struct.pack("<IIII", n, mode, 1 if descending else 0, 0), groups)
        v_in = None
        if v is not None:
            v_in = ndarray._empty_uninit((n,), _np.int32)
            _copy_bits(v, v_in)
        sk, sv = _radix_core(ku, v_in)
        out_k = ndarray._empty_uninit((n,), k.dtype)
        _launch("key_xform", _GLSL_KEY_XFORM, [sk, out_k],
                struct.pack("<IIII", n, mode, 1 if descending else 0, 1), groups)
        out_v = None
        if sv is not None:
            out_v = ndarray._empty_uninit((n,), v.dtype)
            _copy_bits(sv, out_v)
    return out_k, out_v


_GLSL_COPY_BITS = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In {{ uint inp[]; }};
layout(set = 0, binding = 1) writeonly buffer Out {{ uint outp[]; }};
layout(push_constant) uniform PC {{ uint n; }} pc;
void main() {{
    {_BLOCK_ID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.n) outp[i] = inp[i];
}}
"""


def _copy_bits(src: ndarray, dst: ndarray) -> None:
    n = src.size
    if n:
        _launch("copy_bits", _GLSL_COPY_BITS, [src, dst], struct.pack("<I", n), (n + _WG - 1) // _WG)


def radix_sort(keys, descending: bool = False) -> ndarray:
    """Stable LSD radix sort of keys (``cub::DeviceRadixSort::SortKeys``)."""
    with _record("sort", int(getattr(keys, "size", 0))):
        return sort_pairs(keys, None, descending=descending)[0]


def argsort(keys, descending: bool = False) -> ndarray:
    """Exact, stable GPU argsort via radix sort of (keys, iota) pairs (int32 indices)."""
    k = _prep(keys)
    with _record("argsort", int(k.size)):
        return sort_pairs(k, _iota(k.size), descending=descending)[1]


def sort_by_key(keys, values, descending: bool = False) -> Tuple[ndarray, ndarray]:
    """``thrust::sort_by_key`` — stable sort of values by keys (values of any 32-bit dtype)."""
    with _record("sort_by_key", int(len(keys))):
        sk, sv = sort_pairs(keys, values, descending=descending)
    assert sv is not None
    return sk, sv


# ----------------------------------------------------------------------
# 3. Stream compaction (select_flagged / copy_if) & run-length encoding
# ----------------------------------------------------------------------

_GLSL_FLAGS_NONZERO = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In {{ uint inp[]; }};
layout(set = 0, binding = 1) writeonly buffer Out {{ int outp[]; }};
layout(push_constant) uniform PC {{ uint n; uint is_float; }} pc;
void main() {{
    {_BLOCK_ID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i >= pc.n) return;
    uint u = inp[i];
    if (pc.is_float == 1u) u &= 0x7fffffffu;  // +-0.0 -> 0
    outp[i] = (u != 0u) ? 1 : 0;
}}
"""

_GLSL_SCATTER_FLAGGED = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Flags {{ int flags[]; }};
layout(set = 0, binding = 1) readonly buffer Pos {{ int pos[]; }};
layout(set = 0, binding = 2) readonly buffer Src {{ uint src[]; }};
layout(set = 0, binding = 3) writeonly buffer Dst {{ uint dst[]; }};
layout(push_constant) uniform PC {{ uint n; uint use_index; }} pc;
void main() {{
    {_BLOCK_ID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i >= pc.n) return;
    if (flags[i] != 0) dst[pos[i]] = (pc.use_index == 1u) ? i : src[i];
}}
"""


def _to_flags(flags) -> ndarray:
    f = _prep(flags)
    if f.dtype == _np.dtype(_np.bool_):
        f = f.astype(_np.int32)
    if f.dtype.itemsize != 4:
        f = f.astype(_np.float32)
    out = ndarray._empty_uninit((f.size,), _np.int32)
    if f.size:
        _launch("flags_nz", _GLSL_FLAGS_NONZERO, [f, out],
                struct.pack("<II", f.size, 1 if f.dtype == _np.dtype(_np.float32) else 0),
                (f.size + _WG - 1) // _WG)
    return out


def _compact(flags_i32: ndarray, src: Optional[ndarray], out_dtype) -> ndarray:
    n = flags_i32.size
    if n == 0:
        return ndarray._empty_uninit((0,), out_dtype)
    pos = exclusive_scan(flags_i32)
    k = _read_i32(pos, n - 1) + _read_i32(flags_i32, n - 1)
    out = ndarray._empty_uninit((k,), out_dtype)
    if k:
        s = src if src is not None else flags_i32
        _launch("scatter_flagged", _GLSL_SCATTER_FLAGGED, [flags_i32, pos, s, out],
                struct.pack("<II", n, 0 if src is not None else 1), (n + _WG - 1) // _WG)
    return out


def select_flagged(values, flags) -> ndarray:
    """``cub::DeviceSelect::Flagged`` — keep ``values[i]`` where ``flags[i] != 0`` (order preserved)."""
    v = _prep(values)
    if v.dtype.itemsize != 4:
        v = v.astype(_np.float32)
    f = _to_flags(flags)
    if f.size != v.size:
        raise ValueError("values and flags must have the same length")
    with _record("select", int(v.size)):
        return _compact(f, v, v.dtype)


copy_if = select_flagged


def flagged_indices(flags) -> ndarray:
    """Exact int32 indices where ``flags != 0`` (``thrust::copy_if`` over a counting iterator)."""
    n = int(getattr(flags, "size", 0))
    with _record("nonzero", n):
        return _compact(_to_flags(flags), None, _np.int32)


_GLSL_HEAD_FLAGS = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Keys {{ uint keys[]; }};
layout(set = 0, binding = 1) writeonly buffer Out {{ int outp[]; }};
layout(push_constant) uniform PC {{ uint n; }} pc;
void main() {{
    {_BLOCK_ID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i >= pc.n) return;
    outp[i] = (i == 0u || keys[i] != keys[i - 1u]) ? 1 : 0;
}}
"""

_GLSL_RUN_ENDS = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Starts {{ int starts[]; }};
layout(set = 0, binding = 1) writeonly buffer Offs {{ int offs[]; }};
layout(push_constant) uniform PC {{ uint g; uint n; }} pc;
void main() {{
    {_BLOCK_ID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i > pc.g) return;
    offs[i] = (i < pc.g) ? starts[i] : int(pc.n);
}}
"""

_GLSL_DIFF_I32 = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Offs {{ int offs[]; }};
layout(set = 0, binding = 1) writeonly buffer Out {{ int outp[]; }};
layout(push_constant) uniform PC {{ uint g; }} pc;
void main() {{
    {_BLOCK_ID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.g) outp[i] = offs[i + 1u] - offs[i];
}}
"""


def _segment_offsets(keys: ndarray) -> ndarray:
    """CSR-style run offsets (length G+1) of consecutive equal 32-bit keys."""
    n = keys.size
    heads = ndarray._empty_uninit((n,), _np.int32)
    _launch("head_flags", _GLSL_HEAD_FLAGS, [keys, heads], struct.pack("<I", n), (n + _WG - 1) // _WG)
    starts = _compact(heads, None, _np.int32)
    g = starts.size
    offs = ndarray._empty_uninit((g + 1,), _np.int32)
    _launch("run_ends", _GLSL_RUN_ENDS, [starts, offs], struct.pack("<II", g, n), (g + 1 + _WG - 1) // _WG)
    return offs


def _gather_starts(keys: ndarray, offs: ndarray) -> ndarray:
    from .ops import take
    return take(keys, offs[:-1].contiguous())


def segment_offsets(keys) -> ndarray:
    """CSR-style run offsets (length G+1) of consecutive equal 32-bit keys."""
    k = _prep(keys)
    with _record("boundaries", int(k.size)):
        return _segment_offsets(k)


def segment_counts(offsets) -> ndarray:
    """Run lengths from CSR-style offsets (length G+1)."""
    o = _prep(offsets, dtype=_np.int32)
    g = int(o.size) - 1
    out = ndarray._empty_uninit((max(g, 0),), _np.int32)
    if g > 0:
        with _record("counts", g):
            _launch("diff_i32", _GLSL_DIFF_I32, [o, out],
                    struct.pack("<I", g), (g + _WG - 1) // _WG)
    return out


def run_length_encode(a) -> Tuple[ndarray, ndarray]:
    """``cub::DeviceRunLengthEncode::Encode`` — (unique_run_values, run_lengths int32)."""
    x = _prep(a)
    if x.size == 0:
        return x.copy(), ndarray._empty_uninit((0,), _np.int32)
    with _record("rle", int(x.size)):
        offs = segment_offsets(x)
        return _gather_starts(x, offs), segment_counts(offs)


def unique_consecutive(a) -> ndarray:
    """``thrust::unique`` — collapse runs of consecutive equal values."""
    with _record("unique", int(getattr(a, "size", 0))):
        return run_length_encode(a)[0]


# ----------------------------------------------------------------------
# 4. Segmented reduce (CSR offsets) & reduce_by_key
# ----------------------------------------------------------------------

def _seg_reduce_src(op: str, lanes: int) -> str:
    value = "vals[j]"
    if op in ("sum", "mean", "sumsq"):
        ident, comb = "0.0", "a + b"
        if op == "sumsq":
            value = "vals[j] * vals[j]"
    elif op == "max":
        ident, comb = "uintBitsToFloat(0xff800000u)", "max(a, b)"
    elif op == "min":
        ident, comb = "uintBitsToFloat(0x7f800000u)", "min(a, b)"
    else:
        raise ValueError(f"Unsupported segmented op '{op}'")
    finalize = "acc = (cnt > 0) ? acc / float(cnt) : 0.0;" if op == "mean" else ""
    return f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Offs {{ int offs[]; }};
layout(set = 0, binding = 1) readonly buffer Vals {{ float vals[]; }};
layout(set = 0, binding = 2) writeonly buffer Out {{ float outp[]; }};
layout(push_constant) uniform PC {{ uint nseg; }} pc;
const uint LANES = {lanes}u;
shared float red[256];
float COMB(float a, float b) {{ return {comb}; }}
void main() {{
    {_BLOCK_ID}
    uint lid = gl_LocalInvocationID.x;
    uint lane = lid % LANES;
    uint seg = blk * (256u / LANES) + lid / LANES;
    float acc = {ident};
    int beg = 0; int end = 0;
    if (seg < pc.nseg) {{
        beg = offs[seg]; end = offs[seg + 1u];
        for (int j = beg + int(lane); j < end; j += int(LANES)) acc = COMB(acc, {value});
    }}
    red[lid] = acc;
    barrier();
    for (uint s = LANES / 2u; s > 0u; s >>= 1u) {{
        if (lane < s) red[lid] = COMB(red[lid], red[lid + s]);
        barrier();
    }}
    if (lane == 0u && seg < pc.nseg) {{
        acc = red[lid];
        int cnt = end - beg;
        {finalize}
        outp[seg] = acc;
    }}
}}
"""


def _pick_lanes(avg: float) -> int:
    lanes = 1
    while lanes < 32 and lanes < avg:
        lanes *= 2
    return lanes


def segmented_reduce(values, offsets, op: str = "sum") -> ndarray:
    """``cub::DeviceSegmentedReduce`` over CSR-style ``offsets`` (len = nseg + 1).

    Adaptive "CSR-vector" schedule: 1-32 cooperating lanes per segment depending
    on the average segment length. ``op`` in {sum, mean, max, min}. Deterministic.
    """
    v = _prep(values, dtype=_np.float32)
    o = _prep(offsets, dtype=_np.int32)
    nseg = o.size - 1
    out = ndarray._empty_uninit((max(nseg, 0),), _np.float32)
    if nseg <= 0:
        return out
    lanes = _pick_lanes(v.size / max(nseg, 1))
    per_wg = 256 // lanes
    with _record("segmented_reduce", int(v.size)):
        _launch(f"segred_{op}_{lanes}", _seg_reduce_src(op, lanes), [o, v, out],
                struct.pack("<I", nseg), (nseg + per_wg - 1) // per_wg)
    return out


def reduce_by_key(keys, values, op: str = "sum") -> Tuple[ndarray, ndarray]:
    """``thrust::reduce_by_key`` — reduce runs of *consecutive* equal keys.

    ``op`` in {sum, mean, max, min, count}. Returns ``(unique_keys, reduced)``.
    Sort first (``sort_by_key``) for a full group-by.
    """
    k = _prep(keys)
    if k.dtype.itemsize != 4:
        k = k.astype(_np.float32)
    v = _prep(values, dtype=_np.float32)
    if k.size != v.size:
        raise ValueError("keys and values must have the same length")
    if k.size == 0:
        return k.copy(), ndarray._empty_uninit((0,), _np.float32 if op != "count" else _np.int32)
    with _record("reduce_by_key", int(k.size)):
        offs = segment_offsets(k)
        ukeys = _gather_starts(k, offs)
        if op == "count":
            return ukeys, segment_counts(offs)
        return ukeys, segmented_reduce(v, offs, op=op)


# ----------------------------------------------------------------------
# 5. Histogram (cub::DeviceHistogram::HistogramEven)
# ----------------------------------------------------------------------

_GLSL_HIST_EVEN = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In {{ float inp[]; }};
layout(set = 0, binding = 1) buffer Out {{ int outp[]; }};
layout(push_constant) uniform PC {{ uint n; uint bins; float lo; float hi; }} pc;
shared uint loc[256];
void main() {{
    {_BLOCK_ID}
    uint lid = gl_LocalInvocationID.x;
    if (lid < pc.bins) loc[lid] = 0u;
    barrier();
    uint i = blk * 256u + lid;
    if (i < pc.n) {{
        float x = inp[i];
        if (x >= pc.lo && x < pc.hi) {{
            uint b = min(uint((x - pc.lo) / (pc.hi - pc.lo) * float(pc.bins)), pc.bins - 1u);
            atomicAdd(loc[b], 1u);
        }}
    }}
    barrier();
    if (lid < pc.bins && loc[lid] != 0u) atomicAdd(outp[lid], int(loc[lid]));
}}
"""

_GLSL_FILL_I32 = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) writeonly buffer Out {{ int outp[]; }};
layout(push_constant) uniform PC {{ uint n; int v; }} pc;
void main() {{
    {_BLOCK_ID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.n) outp[i] = pc.v;
}}
"""


def _fill_i32(n: int, val: int = 0) -> ndarray:
    out = ndarray._empty_uninit((n,), _np.int32)
    if n:
        _launch("fill_i32", _GLSL_FILL_I32, [out], struct.pack("<Ii", n, val), (n + _WG - 1) // _WG)
    return out


def histogram_even(a, bins: int, lower: float, upper: float) -> ndarray:
    """``cub::DeviceHistogram::HistogramEven`` — ``bins`` (<=256) equal-width bins in [lower, upper).

    Privatized shared-memory atomics per workgroup, then one global atomic per bin.
    """
    if not 1 <= bins <= 256:
        raise ValueError("histogram_even supports 1..256 bins")
    x = _prep(a, dtype=_np.float32)
    with _record("histogram", int(x.size)):
        out = _fill_i32(bins, 0)
        if x.size:
            _launch("hist_even", _GLSL_HIST_EVEN, [x, out],
                    struct.pack("<IIff", x.size, bins, float(lower), float(upper)), (x.size + _WG - 1) // _WG)
    return out


# ----------------------------------------------------------------------
# Segmented sort: one workgroup per row, bitonic in shared memory
# ----------------------------------------------------------------------

# Bitonic sort in shared memory is one workgroup per row, so a row has to fit in
# shared memory. Devices report how much they have; 16384 floats (64 KB) is as far
# as this algorithm goes before the pass count stops paying for itself.
_SEG_SORT_CAP_MAX = 16384
_seg_sort_cap_cache = None


def seg_sort_cap() -> int:
    """Largest row this device can sort in shared memory (power of two, floats)."""
    global _seg_sort_cap_cache
    if _seg_sort_cap_cache is None:
        try:
            from .device import device_info
            shared = int(device_info().get("shared_memory_bytes") or 0)
        except Exception:
            shared = 0
        floats = shared // 4 if shared else 8192
        cap = 1
        while cap * 2 <= min(floats, _SEG_SORT_CAP_MAX):
            cap *= 2
        _seg_sort_cap_cache = max(1024, cap)
    return _seg_sort_cap_cache

def _seg_sort_src(cap: int) -> str:
    return _GLSL_SORT_ROWS_TEMPLATE.replace("@CAP@", str(cap))


_GLSL_SORT_ROWS_TEMPLATE = r"""
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer IN { float keys[]; };
layout(set = 0, binding = 1) writeonly buffer OUT { float outp[]; };
layout(push_constant) uniform PC { uint cols; uint n; uint desc; } pc;

shared float sh[@CAP@];

void main() {
    uint row = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    uint base = row * pc.cols;
    bool descending = (pc.desc != 0u);
    float pad = descending ? -3.402823466e+38 : 3.402823466e+38;

    for (uint i = tid; i < pc.n; i += 256u) {
        sh[i] = (i < pc.cols) ? keys[base + i] : pad;
    }
    barrier();

    for (uint k = 2u; k <= pc.n; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint i = tid; i < pc.n; i += 256u) {
                uint other = i ^ j;
                if (other > i) {
                    bool up = ((i & k) == 0u) != descending;
                    bool swap = up ? (sh[i] > sh[other]) : (sh[i] < sh[other]);
                    if (swap) {
                        float t = sh[i];
                        sh[i] = sh[other];
                        sh[other] = t;
                    }
                }
            }
            barrier();
        }
    }

    for (uint i = tid; i < pc.cols; i += 256u) {
        outp[base + i] = sh[i];
    }
}
"""


def sort_rows(a, descending: bool = False) -> ndarray:
    """Sort each row of a 2-D float32 array in a single dispatch.

    One workgroup per row, bitonic sort in shared memory. Rows are padded to a
    power of two with +-FLT_MAX, so the result is truncated back to ``cols``.
    """
    from .creation import asarray

    x = asarray(a, dtype=_np.float32)
    if x.ndim != 2:
        raise ValueError("sort_rows expects a 2-D array")
    rows, cols = int(x.shape[0]), int(x.shape[1])
    if cols == 0 or rows == 0:
        return x.copy()
    cap = seg_sort_cap()
    if cols > cap:
        raise ValueError(f"sort_rows supports rows of up to {cap} elements, got {cols}")
    x = x.contiguous()
    n = 1
    while n < cols:
        n <<= 1
    out = ndarray._empty_uninit((rows, cols), _np.float32)
    with _record("sort_rows", int(x.size)):
        _launch(
            f"sort_rows_{cap}",
            _seg_sort_src(cap),
            [x, out],
            struct.pack("<III", cols, n, 1 if descending else 0),
            rows,
        )
    return out
