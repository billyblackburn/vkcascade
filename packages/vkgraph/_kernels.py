"""Low-level SPIR-V shader dispatcher for vkgraph."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from vknumbers import atomic_add, global_id_x, kernel, subgroup_add, subgroup_lane_id
from vknumbers._backend import dispatch_spv_gpu
from vknumbers.cub import _WG, _grid
from vknumbers.kernel import _compile_glsl_to_spirv
from vknumbers.ndarray import ndarray

_SHADER_DIR = Path(__file__).resolve().parent / "shaders"
_FILE_SPV_CACHE: Dict[str, bytes] = {}


def _groups(n: int) -> int:
    return (max(int(n), 1) + _WG - 1) // _WG


def _load_shader(filename: str) -> bytes:
    cached = _FILE_SPV_CACHE.get(filename)
    if cached is not None:
        return cached
    src = (_SHADER_DIR / filename).read_text(encoding="utf-8")
    spv = _compile_glsl_to_spirv(src)
    _FILE_SPV_CACHE[filename] = spv
    return spv


def _dispatch_shader(filename: str, arrays, pc: bytes, groups: int) -> None:
    arrs = list(arrays)
    dispatch_spv_gpu(
        _load_shader(filename),
        arrs,
        pc,
        _grid(groups),
        offsets=[a._offset for a in arrs],
    )


_GLSL_SCATTER_IOTA = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Keys { int keys[]; };
layout(set = 0, binding = 1) writeonly buffer Inv { int inv[]; };
layout(push_constant) uniform PC { uint k; } pc;
void main() {
    uint blk = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.k) inv[keys[i]] = int(i);
}
"""


def scatter_iota_i32(keys: ndarray, out_len: int) -> ndarray:
    """Build dense lookup table ``inv[keys[i]] = i`` on GPU."""
    import struct
    import numpy as np
    from vknumbers.cub import _launch

    inv = ndarray._empty_uninit((int(out_len),), np.int32)
    if keys.size > 0 and out_len > 0:
        _launch(
            "vg_scatter_iota",
            _GLSL_SCATTER_IOTA,
            [keys, inv],
            struct.pack("<I", keys.size),
            _groups(keys.size),
        )
    return inv


@kernel(local_size=64)
def pagerank_step(
    rowptr: "i32",
    col: "i32",
    val: "f32",
    r: "f32",
    inv_out: "f32",
    out: "f32",
    diff: "f32",
    n: int,
    damping: float,
    base: float,
):
    """One power iteration: SpMV, damping, base term and |delta| reduction."""
    i = global_id_x()
    v = 0.0
    dv = 0.0
    if i < n:
        s = 0.0
        k = rowptr[i]
        end = rowptr[i + 1]
        while k < end:
            j = col[k]
            s = s + val[k] * r[j] * inv_out[j]
            k = k + 1
        v = damping * s + base
        out[i] = v
        dv = abs(v - r[i])
    # Uniform subgroup op: inactive lanes contribute zero instead of diverging.
    total = subgroup_add(dv)
    if subgroup_lane_id() == 0:
        atomic_add(diff[0], total)


@kernel(local_size=64)
def zero_scalar(x: "f32"):
    if global_id_x() == 0:
        x[0] = 0.0
