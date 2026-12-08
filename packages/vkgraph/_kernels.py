"""Low-level SPIR-V shader dispatcher for vkgraph."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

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
