"""vkquantum.state: cuQuantum / cuStateVec-style pure-Vulkan SPIR-V statevector simulator.

Stores a complex64 quantum statevector of ``n_qubits`` as an interleaved
``float32`` Vulkan buffer of shape ``(2**n_qubits, 2)`` (``re, im``) 100% in VRAM.

All single-qubit gates, controlled 2-qubit gates, diagonal RZZ gates, SWAPs,
Born probabilities (``|alpha|^2``), and Pauli expectation values execute as
portable GLSL 450 SPIR-V compute shaders with zero host transfers.
"""

from __future__ import annotations

import math
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as _np

import vknumbers as vnp
from vknumbers._backend import spv_runtime_info
from vknumbers.cub import _WG, _launch
from vknumbers.ndarray import ndarray

__all__ = ["StateVector", "fp64_supported"]


def fp64_supported() -> bool:
    """Return True when the active Vulkan device supports IEEE-754 ``shaderFloat64``."""
    try:
        return bool(vnp.is_vulkan_available() and spv_runtime_info().get("fp64_active", False))
    except Exception:
        return False

_BID = "uint blk = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;"


def _groups(n: int) -> int:
    return (max(int(n), 1) + _WG - 1) // _WG


# Initialize |0...0> in VRAM: amp[0] = (1, 0), all others = (0, 0)
_GLSL_INIT_ZERO = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) writeonly buffer SV {{ vec2 sv[]; }};
layout(push_constant) uniform PC {{ uint N; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.N) sv[i] = (i == 0u) ? vec2(1.0, 0.0) : vec2(0.0, 0.0);
}}
"""

# 1-qubit unitary U = [[u00, u01], [u10, u11]] applied in-place to target qubit t.
# One thread handles one amplitude pair (i0, i1) -> N/2 threads total!
_GLSL_GATE_1Q = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer SV {{ vec2 sv[]; }};
layout(push_constant) uniform PC {{
    uint half_n;
    uint bit;
    float u00r; float u00i;
    float u01r; float u01i;
    float u10r; float u10i;
    float u11r; float u11i;
}} pc;
vec2 cmul(vec2 a, vec2 b) {{ return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }}
void main() {{
    {_BID}
    uint tid = blk * 256u + gl_LocalInvocationID.x;
    if (tid >= pc.half_n) return;
    uint mask = (1u << pc.bit) - 1u;
    uint i0 = ((tid & ~mask) << 1u) | (tid & mask);
    uint i1 = i0 | (1u << pc.bit);
    vec2 a0 = sv[i0];
    vec2 a1 = sv[i1];
    sv[i0] = cmul(vec2(pc.u00r, pc.u00i), a0) + cmul(vec2(pc.u01r, pc.u01i), a1);
    sv[i1] = cmul(vec2(pc.u10r, pc.u10i), a0) + cmul(vec2(pc.u11r, pc.u11i), a1);
}}
"""

# Controlled 1-qubit unitary: applies U to target bit t ONLY when control bit c == 1.
_GLSL_GATE_C1Q = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer SV {{ vec2 sv[]; }};
layout(push_constant) uniform PC {{
    uint half_n;
    uint ctrl_bit;
    uint targ_bit;
    float u00r; float u00i;
    float u01r; float u01i;
    float u10r; float u10i;
    float u11r; float u11i;
}} pc;
vec2 cmul(vec2 a, vec2 b) {{ return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }}
void main() {{
    {_BID}
    uint tid = blk * 256u + gl_LocalInvocationID.x;
    if (tid >= pc.half_n) return;
    uint mask = (1u << pc.targ_bit) - 1u;
    uint i0 = ((tid & ~mask) << 1u) | (tid & mask);
    if (((i0 >> pc.ctrl_bit) & 1u) == 0u) return;
    uint i1 = i0 | (1u << pc.targ_bit);
    vec2 a0 = sv[i0];
    vec2 a1 = sv[i1];
    sv[i0] = cmul(vec2(pc.u00r, pc.u00i), a0) + cmul(vec2(pc.u01r, pc.u01i), a1);
    sv[i1] = cmul(vec2(pc.u10r, pc.u10i), a0) + cmul(vec2(pc.u11r, pc.u11i), a1);
}}
"""

# Diagonal 2-qubit RZZ(theta) = exp(-i * theta/2 * Z_a Z_b)
_GLSL_GATE_RZZ = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer SV {{ vec2 sv[]; }};
layout(push_constant) uniform PC {{
    uint N;
    uint bit_a;
    uint bit_b;
    float cos_h;
    float sin_h;
}} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i >= pc.N) return;
    uint parity = ((i >> pc.bit_a) ^ (i >> pc.bit_b)) & 1u;
    // parity 0 -> exp(-i*theta/2) = (cos, -sin); parity 1 -> exp(+i*theta/2) = (cos, +sin)
    float s = (parity == 0u) ? -pc.sin_h : pc.sin_h;
    vec2 a = sv[i];
    sv[i] = vec2(a.x * pc.cos_h - a.y * s, a.x * s + a.y * pc.cos_h);
}}
"""

# 2-qubit SWAP(a, b)
_GLSL_GATE_SWAP = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer SV {{ vec2 sv[]; }};
layout(push_constant) uniform PC {{ uint N; uint bit_a; uint bit_b; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i >= pc.N) return;
    uint ba = (i >> pc.bit_a) & 1u;
    uint bb = (i >> pc.bit_b) & 1u;
    if (ba == 0u && bb == 1u) {{
        uint j = (i | (1u << pc.bit_a)) & ~(1u << pc.bit_b);
        vec2 tmp = sv[i];
        sv[i] = sv[j];
        sv[j] = tmp;
    }}
}}
"""

# Exact Born probabilities: p[i] = re[i]^2 + im[i]^2
_GLSL_PROBS = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer SV {{ vec2 sv[]; }};
layout(set = 0, binding = 1) writeonly buffer P {{ float probs[]; }};
layout(push_constant) uniform PC {{ uint N; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.N) {{
        vec2 a = sv[i];
        probs[i] = a.x * a.x + a.y * a.y;
    }}
}}
"""

# Single-basis-state phase flip (Grover oracle): sv[target] *= -1
_GLSL_ORACLE_FLIP = """#version 450
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) buffer SV { vec2 sv[]; };
layout(push_constant) uniform PC { uint target; } pc;
void main() {
    sv[pc.target] = -sv[pc.target];
}
"""

# Grover diffuser: reflection about |s> = H^{otimes n} |0>, i.e. sv[i] = 2*mean - sv[i]
# Done in 2 passes using existing GPU mean or directly via H -> X -> MCZ -> X -> H,
# OR directly in-place: sv[i] = 2*mean - sv[i] (O(N), zero extra gates!)
_GLSL_DIFFUSER_STEP = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer SV {{ vec2 sv[]; }};
layout(push_constant) uniform PC {{ uint N; float mean_r; float mean_i; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.N) {{
        sv[i] = vec2(2.0 * pc.mean_r, 2.0 * pc.mean_i) - sv[i];
    }}
}}
"""

# Diagonal Pauli-Z expectation <psi| Z_{mask} |psi> = sum_i (-1)^{popcount(i & z_mask)} |sv[i]|^2
_GLSL_EXPECT_Z = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer SV {{ vec2 sv[]; }};
layout(set = 0, binding = 1) writeonly buffer Out {{ float terms[]; }};
layout(push_constant) uniform PC {{ uint N; uint z_mask; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.N) {{
        vec2 a = sv[i];
        float p = a.x * a.x + a.y * a.y;
        uint par = uint(bitCount(i & pc.z_mask)) & 1u;
        terms[i] = (par == 0u) ? p : -p;
    }}
}}
"""

# ----------------------------------------------------------------------
# Native Vulkan shaderFloat64 (dvec2 / complex128) SPIR-V kernels
# ----------------------------------------------------------------------

_GLSL_INIT_ZERO_F64 = f"""#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) writeonly buffer SV {{ dvec2 sv[]; }};
layout(push_constant) uniform PC {{ uint N; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.N) sv[i] = (i == 0u) ? dvec2(1.0lf, 0.0lf) : dvec2(0.0lf, 0.0lf);
}}
"""

_GLSL_GATE_1Q_F64 = f"""#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer SV {{ dvec2 sv[]; }};
layout(std430, push_constant) uniform PC {{
    double u00r; double u00i;
    double u01r; double u01i;
    double u10r; double u10i;
    double u11r; double u11i;
    uint half_n;
    uint bit;
}} pc;
dvec2 cmul(dvec2 a, dvec2 b) {{ return dvec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }}
void main() {{
    {_BID}
    uint tid = blk * 256u + gl_LocalInvocationID.x;
    if (tid >= pc.half_n) return;
    uint mask = (1u << pc.bit) - 1u;
    uint i0 = ((tid & ~mask) << 1u) | (tid & mask);
    uint i1 = i0 | (1u << pc.bit);
    dvec2 a0 = sv[i0];
    dvec2 a1 = sv[i1];
    sv[i0] = cmul(dvec2(pc.u00r, pc.u00i), a0) + cmul(dvec2(pc.u01r, pc.u01i), a1);
    sv[i1] = cmul(dvec2(pc.u10r, pc.u10i), a0) + cmul(dvec2(pc.u11r, pc.u11i), a1);
}}
"""

_GLSL_GATE_C1Q_F64 = f"""#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer SV {{ dvec2 sv[]; }};
layout(std430, push_constant) uniform PC {{
    double u00r; double u00i;
    double u01r; double u01i;
    double u10r; double u10i;
    double u11r; double u11i;
    uint half_n;
    uint ctrl_bit;
    uint targ_bit;
}} pc;
dvec2 cmul(dvec2 a, dvec2 b) {{ return dvec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }}
void main() {{
    {_BID}
    uint tid = blk * 256u + gl_LocalInvocationID.x;
    if (tid >= pc.half_n) return;
    uint mask = (1u << pc.targ_bit) - 1u;
    uint i0 = ((tid & ~mask) << 1u) | (tid & mask);
    if (((i0 >> pc.ctrl_bit) & 1u) == 0u) return;
    uint i1 = i0 | (1u << pc.targ_bit);
    dvec2 a0 = sv[i0];
    dvec2 a1 = sv[i1];
    sv[i0] = cmul(dvec2(pc.u00r, pc.u00i), a0) + cmul(dvec2(pc.u01r, pc.u01i), a1);
    sv[i1] = cmul(dvec2(pc.u10r, pc.u10i), a0) + cmul(dvec2(pc.u11r, pc.u11i), a1);
}}
"""

_GLSL_GATE_RZZ_F64 = f"""#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer SV {{ dvec2 sv[]; }};
layout(std430, push_constant) uniform PC {{
    double cos_h;
    double sin_h;
    uint N;
    uint bit_a;
    uint bit_b;
}} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i >= pc.N) return;
    uint parity = ((i >> pc.bit_a) ^ (i >> pc.bit_b)) & 1u;
    double s = (parity == 0u) ? -pc.sin_h : pc.sin_h;
    dvec2 a = sv[i];
    sv[i] = dvec2(a.x * pc.cos_h - a.y * s, a.x * s + a.y * pc.cos_h);
}}
"""

_GLSL_GATE_SWAP_F64 = f"""#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer SV {{ dvec2 sv[]; }};
layout(push_constant) uniform PC {{ uint N; uint bit_a; uint bit_b; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i >= pc.N) return;
    uint ba = (i >> pc.bit_a) & 1u;
    uint bb = (i >> pc.bit_b) & 1u;
    if (ba == 0u && bb == 1u) {{
        uint j = (i | (1u << pc.bit_a)) & ~(1u << pc.bit_b);
        dvec2 tmp = sv[i];
        sv[i] = sv[j];
        sv[j] = tmp;
    }}
}}
"""

_GLSL_PROBS_F64 = f"""#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer SV {{ dvec2 sv[]; }};
layout(set = 0, binding = 1) writeonly buffer P {{ double probs[]; }};
layout(push_constant) uniform PC {{ uint N; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.N) {{
        dvec2 a = sv[i];
        probs[i] = a.x * a.x + a.y * a.y;
    }}
}}
"""

_GLSL_ORACLE_FLIP_F64 = """#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) buffer SV { dvec2 sv[]; };
layout(push_constant) uniform PC { uint target; } pc;
void main() {
    sv[pc.target] = -sv[pc.target];
}
"""

_GLSL_DIFFUSER_STEP_F64 = f"""#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer SV {{ dvec2 sv[]; }};
layout(std430, push_constant) uniform PC {{
    double mean_r;
    double mean_i;
    uint N;
}} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.N) {{
        sv[i] = dvec2(2.0lf * pc.mean_r, 2.0lf * pc.mean_i) - sv[i];
    }}
}}
"""

_GLSL_EXPECT_Z_F64 = f"""#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer SV {{ dvec2 sv[]; }};
layout(set = 0, binding = 1) writeonly buffer Out {{ double terms[]; }};
layout(push_constant) uniform PC {{ uint N; uint z_mask; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.N) {{
        dvec2 a = sv[i];
        double p = a.x * a.x + a.y * a.y;
        uint par = uint(bitCount(i & pc.z_mask)) & 1u;
        terms[i] = (par == 0u) ? p : -p;
    }}
}}
"""

_GLSL_REDUCE_SUM_F64 = """#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In { double src[]; };
layout(set = 0, binding = 1) writeonly buffer Out { double dst[]; };
layout(push_constant) uniform PC { uint n; } pc;
shared double sdata[256];
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint gid = gl_GlobalInvocationID.x;
    uint stride = gl_NumWorkGroups.x * 256u;
    double acc = 0.0lf;
    for (uint i = gid; i < pc.n; i += stride) {
        acc += src[i];
    }
    sdata[tid] = acc;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        barrier();
    }
    if (tid == 0u) dst[gl_WorkGroupID.x] = sdata[0];
}
"""

_GLSL_REDUCE_SUM_DVEC2 = """#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In { dvec2 src[]; };
layout(set = 0, binding = 1) writeonly buffer Out { dvec2 dst[]; };
layout(push_constant) uniform PC { uint n; } pc;
shared double srx[256];
shared double sry[256];
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint gid = gl_GlobalInvocationID.x;
    uint stride = gl_NumWorkGroups.x * 256u;
    dvec2 acc = dvec2(0.0lf, 0.0lf);
    for (uint i = gid; i < pc.n; i += stride) {
        acc += src[i];
    }
    srx[tid] = acc.x;
    sry[tid] = acc.y;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            srx[tid] += srx[tid + s];
            sry[tid] += sry[tid + s];
        }
        barrier();
    }
    if (tid == 0u) dst[gl_WorkGroupID.x] = dvec2(srx[0], sry[0]);
}
"""


def _sum_f64_gpu(arr: ndarray) -> float:
    n = int(arr.size)
    if n == 0:
        return 0.0
    groups = min(256, max(1, (n + 255) // 256))
    part = ndarray._empty_uninit((groups,), _np.float64)
    _launch("vq_red_f64", _GLSL_REDUCE_SUM_F64, [arr, part], struct.pack("<I", n), groups)
    if groups > 1:
        out = ndarray._empty_uninit((1,), _np.float64)
        _launch("vq_red_f64", _GLSL_REDUCE_SUM_F64, [part, out], struct.pack("<I", groups), 1)
        return float(out.item())
    return float(part.item())


def _mean_ri_f64_gpu(arr: ndarray, dim: int) -> Tuple[float, float]:
    groups = min(256, max(1, (dim + 255) // 256))
    part = ndarray._empty_uninit((groups, 2), _np.float64)
    _launch("vq_red_dv2", _GLSL_REDUCE_SUM_DVEC2, [arr, part], struct.pack("<I", dim), groups)
    if groups > 1:
        out = ndarray._empty_uninit((1, 2), _np.float64)
        _launch("vq_red_dv2", _GLSL_REDUCE_SUM_DVEC2, [part, out], struct.pack("<I", groups), 1)
        tot = out.to_numpy()[0]
    else:
        tot = part.to_numpy()[0]
    return float(tot[0]) / float(dim), float(tot[1]) / float(dim)

_INV_SQRT2 = 1.0 / math.sqrt(2.0)

# Standard 2x2 unitary gate matrices (flattened: u00r, u00i, u01r, u01i, u10r, u10i, u11r, u11i)
GATE_X = (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0)
GATE_Y = (0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0)
GATE_Z = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0)
GATE_H = (_INV_SQRT2, 0.0, _INV_SQRT2, 0.0, _INV_SQRT2, 0.0, -_INV_SQRT2, 0.0)
GATE_S = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
GATE_SDG = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)
GATE_T = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, _INV_SQRT2, _INV_SQRT2)


def gate_rx(theta: float) -> Tuple[float, ...]:
    c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
    return (c, 0.0, 0.0, -s, 0.0, -s, c, 0.0)


def gate_ry(theta: float) -> Tuple[float, ...]:
    c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
    return (c, 0.0, -s, 0.0, s, 0.0, c, 0.0)


def gate_rz(theta: float) -> Tuple[float, ...]:
    c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
    return (c, -s, 0.0, 0.0, 0.0, 0.0, c, s)


def gate_phase(phi: float) -> Tuple[float, ...]:
    return (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, math.cos(phi), math.sin(phi))


def _resolve_sv_dtype(dtype: Any) -> Tuple[_np.dtype, _np.dtype]:
    if dtype is None:
        return _np.dtype(_np.float32), _np.dtype(_np.complex64)
    dt = _np.dtype(dtype)
    if dt in (_np.dtype(_np.float32), _np.dtype(_np.complex64)):
        return _np.dtype(_np.float32), _np.dtype(_np.complex64)
    if dt in (_np.dtype(_np.float64), _np.dtype(_np.complex128)):
        return _np.dtype(_np.float64), _np.dtype(_np.complex128)
    raise ValueError(
        f"Unsupported StateVector dtype={dtype!r}; expected float32/complex64 or float64/complex128"
    )


class StateVector:
    """Pure-Vulkan GPU Quantum Statevector (``cuStateVec`` style).

    Bit ordering: qubit ``0`` is the **most-significant bit** in printed ket
    strings ``|q0 q1 ... q_{n-1}>`` (matching textbook & Qiskit/PennyLane
    reading order: ``|01>`` means ``q0=0, q1=1``). Internally qubit ``q`` maps
    to bit position ``(n_qubits - 1 - q)``.
    """

    def __init__(
        self,
        n_qubits: int,
        data: Optional[ndarray] = None,
        dtype: Any = _np.float32,
    ) -> None:
        if not 1 <= int(n_qubits) <= 24:
            raise ValueError(f"n_qubits must be in 1..24, got {n_qubits}")
        self.dtype, self.complex_dtype = _resolve_sv_dtype(dtype)
        self._is_f64 = self.dtype == _np.dtype(_np.float64)
        if self._is_f64 and not fp64_supported():
            raise RuntimeError("float64 StateVector requires Vulkan shaderFloat64 capability")

        self.n_qubits = int(n_qubits)
        self.dim = 1 << self.n_qubits
        if data is not None:
            arr = vnp.asarray(data, dtype=self.dtype).contiguous()
            if arr.shape != (self.dim, 2):
                raise ValueError(f"Expected statevector shape {(self.dim, 2)}, got {arr.shape}")
            self.data = arr
        else:
            self.data = ndarray._empty_uninit((self.dim, 2), self.dtype)
            shader = _GLSL_INIT_ZERO_F64 if self._is_f64 else _GLSL_INIT_ZERO
            name = "vq_init0_f64" if self._is_f64 else "vq_init0"
            _launch(name, shader, [self.data], struct.pack("<I", self.dim), _groups(self.dim))

    def _bit(self, q: int) -> int:
        qi = int(q)
        if not 0 <= qi < self.n_qubits:
            raise IndexError(f"Qubit index {qi} out of range for {self.n_qubits} qubits")
        return self.n_qubits - 1 - qi

    def copy(self) -> "StateVector":
        return StateVector(self.n_qubits, data=self.data.copy(), dtype=self.dtype)

    def apply_1q(self, u8: Tuple[float, ...], target: int) -> "StateVector":
        bit = self._bit(target)
        half_n = self.dim >> 1
        if self._is_f64:
            pc = struct.pack("<8dII", *u8, half_n, bit)
            _launch("vq_1q_f64", _GLSL_GATE_1Q_F64, [self.data], pc, _groups(half_n))
        else:
            pc = struct.pack("<II8f", half_n, bit, *u8)
            _launch("vq_1q", _GLSL_GATE_1Q, [self.data], pc, _groups(half_n))
        return self

    def apply_c1q(self, u8: Tuple[float, ...], control: int, target: int) -> "StateVector":
        if int(control) == int(target):
            raise ValueError("control and target qubits must be distinct")
        cbit = self._bit(control)
        tbit = self._bit(target)
        half_n = self.dim >> 1
        if self._is_f64:
            pc = struct.pack("<8dIII", *u8, half_n, cbit, tbit)
            _launch("vq_c1q_f64", _GLSL_GATE_C1Q_F64, [self.data], pc, _groups(half_n))
        else:
            pc = struct.pack("<III8f", half_n, cbit, tbit, *u8)
            _launch("vq_c1q", _GLSL_GATE_C1Q, [self.data], pc, _groups(half_n))
        return self

    # Standard 1-qubit gates
    def x(self, q: int) -> "StateVector": return self.apply_1q(GATE_X, q)
    def y(self, q: int) -> "StateVector": return self.apply_1q(GATE_Y, q)
    def z(self, q: int) -> "StateVector": return self.apply_1q(GATE_Z, q)
    def h(self, q: int) -> "StateVector": return self.apply_1q(GATE_H, q)
    def s(self, q: int) -> "StateVector": return self.apply_1q(GATE_S, q)
    def sdg(self, q: int) -> "StateVector": return self.apply_1q(GATE_SDG, q)
    def t(self, q: int) -> "StateVector": return self.apply_1q(GATE_T, q)
    def rx(self, theta: float, q: int) -> "StateVector": return self.apply_1q(gate_rx(theta), q)
    def ry(self, theta: float, q: int) -> "StateVector": return self.apply_1q(gate_ry(theta), q)
    def rz(self, theta: float, q: int) -> "StateVector": return self.apply_1q(gate_rz(theta), q)
    def p(self, phi: float, q: int) -> "StateVector": return self.apply_1q(gate_phase(phi), q)

    # Standard 2-qubit gates
    def cx(self, control: int, target: int) -> "StateVector": return self.apply_c1q(GATE_X, control, target)
    cnot = cx
    def cy(self, control: int, target: int) -> "StateVector": return self.apply_c1q(GATE_Y, control, target)
    def cz(self, control: int, target: int) -> "StateVector": return self.apply_c1q(GATE_Z, control, target)
    def cp(self, phi: float, control: int, target: int) -> "StateVector":
        return self.apply_c1q(gate_phase(phi), control, target)

    def rzz(self, theta: float, qa: int, qb: int) -> "StateVector":
        ba, bb = self._bit(qa), self._bit(qb)
        c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
        if self._is_f64:
            pc = struct.pack("<2dIII", c, s, self.dim, ba, bb)
            _launch("vq_rzz_f64", _GLSL_GATE_RZZ_F64, [self.data], pc, _groups(self.dim))
        else:
            pc = struct.pack("<IIIff", self.dim, ba, bb, c, s)
            _launch("vq_rzz", _GLSL_GATE_RZZ, [self.data], pc, _groups(self.dim))
        return self

    def swap(self, qa: int, qb: int) -> "StateVector":
        if int(qa) == int(qb):
            return self
        ba, bb = self._bit(qa), self._bit(qb)
        shader = _GLSL_GATE_SWAP_F64 if self._is_f64 else _GLSL_GATE_SWAP
        name = "vq_swap_f64" if self._is_f64 else "vq_swap"
        _launch(name, shader, [self.data], struct.pack("<III", self.dim, ba, bb), _groups(self.dim))
        return self

    def oracle_phase_flip(self, target_index: int) -> "StateVector":
        """Flip the sign of basis state ``|target_index>`` in O(1) GPU work (Grover oracle)."""
        shader = _GLSL_ORACLE_FLIP_F64 if self._is_f64 else _GLSL_ORACLE_FLIP
        name = "vq_oracle_f64" if self._is_f64 else "vq_oracle"
        _launch(name, shader, [self.data], struct.pack("<I", int(target_index)), 1)
        return self

    def grover_diffuser(self) -> "StateVector":
        """Apply Grover's inversion-about-the-mean diffuser on GPU."""
        if self._is_f64:
            mr, mi = _mean_ri_f64_gpu(self.data, self.dim)
            pc = struct.pack("<2dI", mr, mi, self.dim)
            _launch("vq_diff_f64", _GLSL_DIFFUSER_STEP_F64, [self.data], pc, _groups(self.dim))
        else:
            mean_ri = vnp.mean(self.data, axis=0).to_numpy()
            pc = struct.pack("<Iff", self.dim, float(mean_ri[0]), float(mean_ri[1]))
            _launch("vq_diff", _GLSL_DIFFUSER_STEP, [self.data], pc, _groups(self.dim))
        return self

    # Measurements, probabilities, and Pauli expectations
    def probabilities(self) -> ndarray:
        """Return exact Born measurement probabilities ``|alpha_i|^2`` as a 1D GPU array."""
        out = ndarray._empty_uninit((self.dim,), self.dtype)
        shader = _GLSL_PROBS_F64 if self._is_f64 else _GLSL_PROBS
        name = "vq_probs_f64" if self._is_f64 else "vq_probs"
        _launch(name, shader, [self.data, out], struct.pack("<I", self.dim), _groups(self.dim))
        return out

    def qubit_prob_one(self, q: int) -> float:
        """Exact probability ``P(qubit q == 1)`` computed on GPU (returns percentage in ``[0, 1]``)."""
        exp_z = self.expectation_pauli("I" * q + "Z" + "I" * (self.n_qubits - 1 - q))
        return 0.5 * (1.0 - exp_z)

    def probs_dict(self, min_prob: float = 1e-4) -> Dict[str, float]:
        """Return ``{'00': 0.5, '11': 0.5, ...}`` for basis states with probability >= ``min_prob``."""
        p_np = self.probabilities().to_numpy()
        fmt = f"0{self.n_qubits}b"
        return {format(i, fmt): float(p) for i, p in enumerate(p_np) if float(p) >= min_prob}

    def sample(self, shots: int = 1024, seed: Optional[int] = None) -> Dict[str, int]:
        """Draw ``shots`` Born-rule measurement samples from the GPU statevector."""
        p_np = self.probabilities().to_numpy().astype(_np.float64)
        p_np = _np.maximum(p_np, 0.0)
        p_np /= p_np.sum()
        rng = _np.random.default_rng(seed)
        draws = rng.choice(self.dim, size=int(shots), p=p_np)
        uniq, cnts = _np.unique(draws, return_counts=True)
        fmt = f"0{self.n_qubits}b"
        return {format(int(u), fmt): int(c) for u, c in zip(uniq, cnts)}

    def expectation_pauli(self, pauli_str: str) -> float:
        """Exact expectation value ``<psi| P |psi>`` for a Pauli string like ``'Z0 X1'`` or ``'ZXII'``."""
        if len(pauli_str) != self.n_qubits:
            raise ValueError(f"Pauli string '{pauli_str}' must have length {self.n_qubits}")
        if all(c == "I" for c in pauli_str):
            return 1.0
        # Rotate X -> Z via H, Y -> Z via Sdg + H on a lightweight GPU copy if needed
        needs_rot = any(c in ("X", "Y") for c in pauli_str)
        sv = self.copy() if needs_rot else self
        z_mask = 0
        for q, ch in enumerate(pauli_str):
            if ch == "I":
                continue
            elif ch == "Z":
                z_mask |= 1 << self._bit(q)
            elif ch == "X":
                sv.h(q)
                z_mask |= 1 << self._bit(q)
            elif ch == "Y":
                sv.sdg(q).h(q)
                z_mask |= 1 << self._bit(q)
            else:
                raise ValueError(f"Invalid Pauli character '{ch}' (expected I/X/Y/Z)")
        terms = ndarray._empty_uninit((self.dim,), self.dtype)
        if self._is_f64:
            _launch("vq_expz_f64", _GLSL_EXPECT_Z_F64, [sv.data, terms], struct.pack("<II", self.dim, z_mask), _groups(self.dim))
            return _sum_f64_gpu(terms)
        _launch("vq_expz", _GLSL_EXPECT_Z, [sv.data, terms], struct.pack("<II", self.dim, z_mask), _groups(self.dim))
        return float(vnp.sum(terms).item())

    def to_complex_numpy(self) -> _np.ndarray:
        """Download statevector to CPU as a 1D ``complex64`` or ``complex128`` NumPy array."""
        ri = self.data.to_numpy()
        return (ri[:, 0] + 1j * ri[:, 1]).astype(self.complex_dtype)
