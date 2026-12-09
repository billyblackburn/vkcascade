"""vktensors._kernels: Fused Vulkan SPIR-V GPU kernels for optimizers, activations, norms, softmax, and cross-entropy."""

from __future__ import annotations

import struct
from typing import Dict, Optional, Tuple

import numpy as _np
import vknumbers as vnp
from vknumbers.kernel import _compile_glsl_to_spirv, resolve_spirv_target_env
from vknumbers._backend import dispatch_spv_gpu, register_device_reset_hook, spv_runtime_info

_SPV_CACHE: Dict[Tuple[str, str], bytes] = {}
_DUMMY_F32: Optional[vnp.ndarray] = None
_ATOMIC_FLOAT_ADD_CACHE: Optional[bool] = None
_WAVE32_CACHE: Optional[bool] = None


def _reset_vktensors_kernels_cache() -> None:
    global _ATOMIC_FLOAT_ADD_CACHE, _WAVE32_CACHE
    _ATOMIC_FLOAT_ADD_CACHE = None
    _WAVE32_CACHE = None
    _SPV_CACHE.clear()


register_device_reset_hook(_reset_vktensors_kernels_cache)


def _supports_wave32() -> bool:
    """Return True when every subgroup is guaranteed to have >= 32 lanes (single-subgroup Wave32 kernels)."""
    global _WAVE32_CACHE
    if _WAVE32_CACHE is None:
        try:
            rt = spv_runtime_info()
            min_sg = int(rt.get("min_subgroup_size", 0))
            if min_sg >= 32:
                _WAVE32_CACHE = True
            elif min_sg > 0:
                _WAVE32_CACHE = False
            else:
                _WAVE32_CACHE = int(vnp.device_info().get("subgroup_size", 0)) >= 32
        except Exception:
            _WAVE32_CACHE = False
    return _WAVE32_CACHE


def _dummy_f32() -> vnp.ndarray:
    global _DUMMY_F32
    if _DUMMY_F32 is None:
        _DUMMY_F32 = vnp.zeros((1,), dtype=_np.float32)
    return _DUMMY_F32


# =====================================================================
# 1. Optimizers: Fused Adam / AdamW & SGD
# =====================================================================

_GLSL_ADAMW = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) buffer ParamBuf { float param[]; };
layout(set = 0, binding = 1) readonly buffer GradBuf { float grad[]; };
layout(set = 0, binding = 2) buffer MBuf { float m[]; };
layout(set = 0, binding = 3) buffer VBuf { float v[]; };

layout(push_constant) uniform PC {
    int   n;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    float inv_bc1;
    float inv_sqrt_bc2;
    int   decoupled;
} pc;

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.n) return;

    float p = param[i];
    float g = grad[i];
    if (pc.decoupled != 0) {
        p *= (1.0 - pc.lr * pc.weight_decay);
    } else if (pc.weight_decay != 0.0) {
        g += p * pc.weight_decay;
    }

    float mi = pc.beta1 * m[i] + (1.0 - pc.beta1) * g;
    float vi = pc.beta2 * v[i] + (1.0 - pc.beta2) * (g * g);
    m[i] = mi;
    v[i] = vi;

    float step = (mi * pc.inv_bc1) / (sqrt(vi) * pc.inv_sqrt_bc2 + pc.eps);
    param[i] = p - pc.lr * step;
}
"""

_GLSL_SGD = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) buffer ParamBuf { float param[]; };
layout(set = 0, binding = 1) readonly buffer GradBuf { float grad[]; };
layout(set = 0, binding = 2) buffer VelBuf { float vel[]; };

layout(push_constant) uniform PC {
    int   n;
    float lr;
    float momentum;
    float weight_decay;
} pc;

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.n) return;

    float p = param[i];
    float g = grad[i];
    if (pc.weight_decay != 0.0) g += p * pc.weight_decay;
    if (pc.momentum != 0.0) {
        float v = pc.momentum * vel[i] + g;
        vel[i] = v;
        g = v;
    }
    param[i] = p - pc.lr * g;
}
"""

# =====================================================================
# 2. Activations: Fused GELU, SiLU, and SwiGLU (silu(gate) * up)
# =====================================================================

_GLSL_GELU_FWD = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer InBuf  { float x_in[]; };
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y_out[]; };

layout(push_constant) uniform PC { int n; } pc;

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.n) return;
    float x = x_in[i];
    float c = 0.7978845608; // sqrt(2 / pi)
    float inner = c * (x + 0.044715 * x * x * x);
    y_out[i] = 0.5 * x * (1.0 + tanh(inner));
}
"""

_GLSL_GELU_BWD = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer InBuf   { float x_in[]; };
layout(set = 0, binding = 1) readonly buffer GOutBuf { float g_out[]; };
layout(set = 0, binding = 2) writeonly buffer GInBuf { float g_in[]; };

layout(push_constant) uniform PC { int n; } pc;

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.n) return;
    float x = x_in[i];
    float c = 0.7978845608;
    float inner = c * (x + 0.044715 * x * x * x);
    float th = tanh(inner);
    float sech2 = 1.0 - th * th;
    float d_inner = c * (1.0 + 3.0 * 0.044715 * x * x);
    float d = 0.5 * (1.0 + th) + 0.5 * x * sech2 * d_inner;
    g_in[i] = g_out[i] * d;
}
"""

_GLSL_SILU_FWD = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer InBuf   { float x_in[]; };
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y_out[]; };

layout(push_constant) uniform PC { int n; } pc;

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.n) return;
    float x = x_in[i];
    float sig = 1.0 / (1.0 + exp(-clamp(x, -30.0, 30.0)));
    y_out[i] = x * sig;
}
"""

_GLSL_SILU_BWD = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer InBuf   { float x_in[]; };
layout(set = 0, binding = 1) readonly buffer GOutBuf { float g_out[]; };
layout(set = 0, binding = 2) writeonly buffer GInBuf { float g_in[]; };

layout(push_constant) uniform PC { int n; } pc;

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.n) return;
    float x = x_in[i];
    float sig = 1.0 / (1.0 + exp(-clamp(x, -30.0, 30.0)));
    float d = sig * (1.0 + x * (1.0 - sig));
    g_in[i] = g_out[i] * d;
}
"""

_GLSL_SWIGLU_FWD = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer GateBuf { float gate[]; };
layout(set = 0, binding = 1) readonly buffer UpBuf   { float up[]; };
layout(set = 0, binding = 2) writeonly buffer OutBuf { float y_out[]; };

layout(push_constant) uniform PC { int n; } pc;

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.n) return;
    float g = gate[i];
    float sig = 1.0 / (1.0 + exp(-clamp(g, -30.0, 30.0)));
    y_out[i] = (g * sig) * up[i];
}
"""

_GLSL_SWIGLU_BWD = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer GateBuf  { float gate[]; };
layout(set = 0, binding = 1) readonly buffer UpBuf    { float up[]; };
layout(set = 0, binding = 2) readonly buffer GOutBuf  { float g_out[]; };
layout(set = 0, binding = 3) writeonly buffer DGateBuf { float d_gate[]; };
layout(set = 0, binding = 4) writeonly buffer DUpBuf   { float d_up[]; };

layout(push_constant) uniform PC { int n; } pc;

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= pc.n) return;
    float g = gate[i];
    float u = up[i];
    float go = g_out[i];
    float sig = 1.0 / (1.0 + exp(-clamp(g, -30.0, 30.0)));
    float silu_g = g * sig;
    float d_silu = sig * (1.0 + g * (1.0 - sig));
    d_up[i] = go * silu_g;
    d_gate[i] = go * u * d_silu;
}
"""

# =====================================================================
# 3. RMSNorm: Workgroup-reduced forward + exact analytical backward
# =====================================================================

_GLSL_RMSNORM_FWD = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf      { float x[]; };
layout(set = 0, binding = 1) readonly buffer WBuf      { float w[]; };
layout(set = 0, binding = 2) writeonly buffer YBuf     { float y[]; };
layout(set = 0, binding = 3) writeonly buffer InvRmsBuf { float inv_rms[]; };

layout(push_constant) uniform PC {
    int   n_rows;
    int   d;
    float eps;
} pc;

shared float sdata[256];

void main() {
    int row = int(gl_WorkGroupID.x);
    if (row >= pc.n_rows) return;
    int tid = int(gl_LocalInvocationID.x);
    int base = row * pc.d;

    float acc = 0.0;
    for (int c = tid; c < pc.d; c += 256) {
        float v = x[base + c];
        acc += v * v;
    }
    sdata[tid] = acc;
    barrier();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        barrier();
    }

    float ir = inversesqrt(sdata[0] / float(pc.d) + pc.eps);
    if (tid == 0) inv_rms[row] = ir;

    for (int c = tid; c < pc.d; c += 256) {
        y[base + c] = x[base + c] * ir * w[c];
    }
}
"""

_GLSL_RMSNORM_BWD_DX = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf      { float x[]; };
layout(set = 0, binding = 1) readonly buffer WBuf      { float w[]; };
layout(set = 0, binding = 2) readonly buffer InvRmsBuf { float inv_rms[]; };
layout(set = 0, binding = 3) readonly buffer GOutBuf   { float g_out[]; };
layout(set = 0, binding = 4) writeonly buffer DXBuf    { float dx[]; };

layout(push_constant) uniform PC {
    int n_rows;
    int d;
} pc;

shared float sdata[256];

void main() {
    int row = int(gl_WorkGroupID.x);
    if (row >= pc.n_rows) return;
    int tid = int(gl_LocalInvocationID.x);
    int base = row * pc.d;
    float ir = inv_rms[row];

    float acc = 0.0;
    for (int c = tid; c < pc.d; c += 256) {
        acc += g_out[base + c] * w[c] * x[base + c];
    }
    sdata[tid] = acc;
    barrier();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        barrier();
    }

    float coeff = (ir * ir / float(pc.d)) * sdata[0];
    for (int c = tid; c < pc.d; c += 256) {
        dx[base + c] = ir * (g_out[base + c] * w[c] - x[base + c] * coeff);
    }
}
"""

_GLSL_RMSNORM_BWD_DW = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf      { float x[]; };
layout(set = 0, binding = 1) readonly buffer InvRmsBuf { float inv_rms[]; };
layout(set = 0, binding = 2) readonly buffer GOutBuf   { float g_out[]; };
layout(set = 0, binding = 3) writeonly buffer DWBuf    { float dw[]; };

layout(push_constant) uniform PC {
    int n_rows;
    int d;
} pc;

shared float sdata[256];

void main() {
    int col = int(gl_WorkGroupID.x);
    if (col >= pc.d) return;
    int tid = int(gl_LocalInvocationID.x);

    float acc = 0.0;
    for (int r = tid; r < pc.n_rows; r += 256) {
        int idx = r * pc.d + col;
        acc += g_out[idx] * x[idx] * inv_rms[r];
    }
    sdata[tid] = acc;
    barrier();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        barrier();
    }

    if (tid == 0) dw[col] = sdata[0];
}
"""

# =====================================================================
# 4. LayerNorm: Workgroup-reduced forward + exact analytical backward
# =====================================================================

_GLSL_LAYERNORM_FWD = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf      { float x[]; };
layout(set = 0, binding = 1) readonly buffer WBuf      { float w[]; };
layout(set = 0, binding = 2) readonly buffer BBuf      { float b[]; };
layout(set = 0, binding = 3) writeonly buffer YBuf     { float y[]; };
layout(set = 0, binding = 4) writeonly buffer MeanBuf  { float mean_out[]; };
layout(set = 0, binding = 5) writeonly buffer InvStdBuf { float inv_std_out[]; };

layout(push_constant) uniform PC {
    int   n_rows;
    int   d;
    float eps;
    int   has_w;
    int   has_b;
} pc;

shared float sdata[256];

void main() {
    int row = int(gl_WorkGroupID.x);
    if (row >= pc.n_rows) return;
    int tid = int(gl_LocalInvocationID.x);
    int base = row * pc.d;

    float sum_x = 0.0;
    for (int c = tid; c < pc.d; c += 256) {
        sum_x += x[base + c];
    }
    sdata[tid] = sum_x;
    barrier();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        barrier();
    }
    float mu = sdata[0] / float(pc.d);
    barrier();

    float sum_sq = 0.0;
    for (int c = tid; c < pc.d; c += 256) {
        float diff = x[base + c] - mu;
        sum_sq += diff * diff;
    }
    sdata[tid] = sum_sq;
    barrier();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        barrier();
    }
    float inv_std = inversesqrt(sdata[0] / float(pc.d) + pc.eps);

    if (tid == 0) {
        mean_out[row] = mu;
        inv_std_out[row] = inv_std;
    }

    for (int c = tid; c < pc.d; c += 256) {
        float val = (x[base + c] - mu) * inv_std;
        if (pc.has_w != 0) val *= w[c];
        if (pc.has_b != 0) val += b[c];
        y[base + c] = val;
    }
}
"""

_GLSL_LAYERNORM_BWD_DX = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf      { float x[]; };
layout(set = 0, binding = 1) readonly buffer WBuf      { float w[]; };
layout(set = 0, binding = 2) readonly buffer MeanBuf   { float mean_in[]; };
layout(set = 0, binding = 3) readonly buffer InvStdBuf { float inv_std_in[]; };
layout(set = 0, binding = 4) readonly buffer GOutBuf   { float g_out[]; };
layout(set = 0, binding = 5) writeonly buffer DXBuf    { float dx[]; };

layout(push_constant) uniform PC {
    int n_rows;
    int d;
    int has_w;
} pc;

shared float s1[256];
shared float s2[256];

void main() {
    int row = int(gl_WorkGroupID.x);
    if (row >= pc.n_rows) return;
    int tid = int(gl_LocalInvocationID.x);
    int base = row * pc.d;
    float mu = mean_in[row];
    float istd = inv_std_in[row];

    float acc_dy = 0.0;
    float acc_dy_xh = 0.0;
    for (int c = tid; c < pc.d; c += 256) {
        float dy = g_out[base + c] * (pc.has_w != 0 ? w[c] : 1.0);
        float xh = (x[base + c] - mu) * istd;
        acc_dy += dy;
        acc_dy_xh += dy * xh;
    }
    s1[tid] = acc_dy;
    s2[tid] = acc_dy_xh;
    barrier();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s1[tid] += s1[tid + s];
            s2[tid] += s2[tid + s];
        }
        barrier();
    }

    float inv_d = 1.0 / float(pc.d);
    float mean_dy = s1[0] * inv_d;
    float mean_dy_xh = s2[0] * inv_d;

    for (int c = tid; c < pc.d; c += 256) {
        float dy = g_out[base + c] * (pc.has_w != 0 ? w[c] : 1.0);
        float xh = (x[base + c] - mu) * istd;
        dx[base + c] = istd * (dy - mean_dy - xh * mean_dy_xh);
    }
}
"""

_GLSL_LAYERNORM_BWD_DW_DB = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf      { float x[]; };
layout(set = 0, binding = 1) readonly buffer MeanBuf   { float mean_in[]; };
layout(set = 0, binding = 2) readonly buffer InvStdBuf { float inv_std_in[]; };
layout(set = 0, binding = 3) readonly buffer GOutBuf   { float g_out[]; };
layout(set = 0, binding = 4) writeonly buffer DWBuf    { float dw[]; };
layout(set = 0, binding = 5) writeonly buffer DBBuf    { float db[]; };

layout(push_constant) uniform PC {
    int n_rows;
    int d;
    int need_dw;
    int need_db;
} pc;

shared float s_dw[256];
shared float s_db[256];

void main() {
    int col = int(gl_WorkGroupID.x);
    if (col >= pc.d) return;
    int tid = int(gl_LocalInvocationID.x);

    float acc_w = 0.0;
    float acc_b = 0.0;
    for (int r = tid; r < pc.n_rows; r += 256) {
        int idx = r * pc.d + col;
        float go = g_out[idx];
        if (pc.need_dw != 0) {
            float xh = (x[idx] - mean_in[r]) * inv_std_in[r];
            acc_w += go * xh;
        }
        if (pc.need_db != 0) {
            acc_b += go;
        }
    }
    s_dw[tid] = acc_w;
    s_db[tid] = acc_b;
    barrier();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_dw[tid] += s_dw[tid + s];
            s_db[tid] += s_db[tid + s];
        }
        barrier();
    }

    if (tid == 0) {
        if (pc.need_dw != 0) dw[col] = s_dw[0];
        if (pc.need_db != 0) db[col] = s_db[0];
    }
}
"""

# =====================================================================
# 5. Softmax (last axis): Workgroup-reduced forward & backward
# =====================================================================

_GLSL_SOFTMAX_FWD = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf  { float x[]; };
layout(set = 0, binding = 1) writeonly buffer YBuf { float y[]; };

layout(push_constant) uniform PC {
    int n_rows;
    int d;
} pc;

shared float sdata[256];

void main() {
    int row = int(gl_WorkGroupID.x);
    if (row >= pc.n_rows) return;
    int tid = int(gl_LocalInvocationID.x);
    int base = row * pc.d;

    float local_max = -3.402823466e38;
    for (int c = tid; c < pc.d; c += 256) {
        local_max = max(local_max, x[base + c]);
    }
    sdata[tid] = local_max;
    barrier();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]);
        barrier();
    }
    float row_max = sdata[0];
    barrier();

    float local_sum = 0.0;
    for (int c = tid; c < pc.d; c += 256) {
        local_sum += exp(x[base + c] - row_max);
    }
    sdata[tid] = local_sum;
    barrier();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        barrier();
    }
    float inv_sum = 1.0 / sdata[0];

    for (int c = tid; c < pc.d; c += 256) {
        y[base + c] = exp(x[base + c] - row_max) * inv_sum;
    }
}
"""

_GLSL_SOFTMAX_BWD = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer SmBuf   { float sm[]; };
layout(set = 0, binding = 1) readonly buffer GOutBuf { float g_out[]; };
layout(set = 0, binding = 2) writeonly buffer DXBuf  { float dx[]; };

layout(push_constant) uniform PC {
    int n_rows;
    int d;
} pc;

shared float sdata[256];

void main() {
    int row = int(gl_WorkGroupID.x);
    if (row >= pc.n_rows) return;
    int tid = int(gl_LocalInvocationID.x);
    int base = row * pc.d;

    float dot_acc = 0.0;
    for (int c = tid; c < pc.d; c += 256) {
        dot_acc += g_out[base + c] * sm[base + c];
    }
    sdata[tid] = dot_acc;
    barrier();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        barrier();
    }
    float dot_val = sdata[0];

    for (int c = tid; c < pc.d; c += 256) {
        dx[base + c] = sm[base + c] * (g_out[base + c] - dot_val);
    }
}
"""

# =====================================================================
# 6. Cross-Entropy: Single-pass fused loss + optional exact dlogits
# =====================================================================

_GLSL_CROSS_ENTROPY = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer LogitsBuf  { float logits[]; };
layout(set = 0, binding = 1) readonly buffer TargetsBuf { int targets[]; };
layout(set = 0, binding = 2) writeonly buffer LossesBuf { float losses[]; };
layout(set = 0, binding = 3) writeonly buffer DLogitsBuf { float dlogits[]; };

layout(push_constant) uniform PC {
    int n_rows;
    int c_dim;
    int write_grad;
} pc;

shared float sdata[256];

void main() {
    int row = int(gl_WorkGroupID.x);
    if (row >= pc.n_rows) return;
    int tid = int(gl_LocalInvocationID.x);
    int base = row * pc.c_dim;
    int tgt = targets[row];
    if (tgt < 0) tgt += pc.c_dim;

    float local_max = -3.402823466e38;
    for (int c = tid; c < pc.c_dim; c += 256) {
        local_max = max(local_max, logits[base + c]);
    }
    sdata[tid] = local_max;
    barrier();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]);
        barrier();
    }
    float row_max = sdata[0];
    barrier();

    float local_sum = 0.0;
    for (int c = tid; c < pc.c_dim; c += 256) {
        local_sum += exp(logits[base + c] - row_max);
    }
    sdata[tid] = local_sum;
    barrier();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        barrier();
    }
    float sum_ex = max(sdata[0], 1e-30);
    float log_sum_ex = log(sum_ex);

    if (tid == 0) {
        float tval = (tgt >= 0 && tgt < pc.c_dim) ? logits[base + tgt] : row_max;
        losses[row] = (row_max + log_sum_ex) - tval;
    }

    if (pc.write_grad != 0) {
        float inv_n = 1.0 / float(pc.n_rows);
        float inv_sum = 1.0 / sum_ex;
        for (int c = tid; c < pc.c_dim; c += 256) {
            float p = exp(logits[base + c] - row_max) * inv_sum;
            if (c == tgt) p -= 1.0;
            dlogits[base + c] = p * inv_n;
        }
    }
}
"""


def _get_spv(key: str, glsl: str) -> bytes:
    env = resolve_spirv_target_env()
    ckey = (key, env)
    spv = _SPV_CACHE.get(ckey)
    if spv is None:
        spv = _compile_glsl_to_spirv(glsl, target_env=env)
        _SPV_CACHE[ckey] = spv
    return spv


# =====================================================================
# Python dispatch wrappers
# =====================================================================

def fused_adam_step(
    param: vnp.ndarray,
    grad: vnp.ndarray,
    m: vnp.ndarray,
    v: vnp.ndarray,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    inv_bc1: float,
    inv_sqrt_bc2: float,
    decoupled: bool = True,
) -> None:
    """In-place single-pass Vulkan SPIR-V Adam / AdamW update on VRAM buffers."""
    n = int(param.size)
    if n == 0:
        return
    spv = _get_spv("adamw", _GLSL_ADAMW)
    pc = struct.pack(
        "<ifffffffi",
        n, float(lr), float(beta1), float(beta2), float(eps),
        float(weight_decay), float(inv_bc1), float(inv_sqrt_bc2),
        1 if decoupled else 0,
    )
    dispatch_spv_gpu(spv, [param, grad, m, v], pc, ((n + 255) // 256, 1, 1))


def fused_sgd_step(
    param: vnp.ndarray,
    grad: vnp.ndarray,
    vel: vnp.ndarray,
    *,
    lr: float,
    momentum: float,
    weight_decay: float,
) -> None:
    """In-place single-pass Vulkan SPIR-V SGD + momentum + weight decay update."""
    n = int(param.size)
    if n == 0:
        return
    spv = _get_spv("sgd", _GLSL_SGD)
    pc = struct.pack("<ifff", n, float(lr), float(momentum), float(weight_decay))
    dispatch_spv_gpu(spv, [param, grad, vel], pc, ((n + 255) // 256, 1, 1))


def fused_gelu_fwd(x: vnp.ndarray) -> vnp.ndarray:
    xc = x.contiguous()
    out = vnp.ndarray._empty_uninit(xc.shape, _np.float32)
    n = int(xc.size)
    if n > 0:
        spv = _get_spv("gelu_fwd", _GLSL_GELU_FWD)
        dispatch_spv_gpu(spv, [xc, out], struct.pack("<i", n), ((n + 255) // 256, 1, 1))
    return out


def fused_gelu_bwd(x: vnp.ndarray, g_out: vnp.ndarray) -> vnp.ndarray:
    xc = x.contiguous()
    gc = g_out.contiguous()
    g_in = vnp.ndarray._empty_uninit(xc.shape, _np.float32)
    n = int(xc.size)
    if n > 0:
        spv = _get_spv("gelu_bwd", _GLSL_GELU_BWD)
        dispatch_spv_gpu(spv, [xc, gc, g_in], struct.pack("<i", n), ((n + 255) // 256, 1, 1))
    return g_in


def fused_silu_fwd(x: vnp.ndarray) -> vnp.ndarray:
    xc = x.contiguous()
    out = vnp.ndarray._empty_uninit(xc.shape, _np.float32)
    n = int(xc.size)
    if n > 0:
        spv = _get_spv("silu_fwd", _GLSL_SILU_FWD)
        dispatch_spv_gpu(spv, [xc, out], struct.pack("<i", n), ((n + 255) // 256, 1, 1))
    return out


def fused_silu_bwd(x: vnp.ndarray, g_out: vnp.ndarray) -> vnp.ndarray:
    xc = x.contiguous()
    gc = g_out.contiguous()
    g_in = vnp.ndarray._empty_uninit(xc.shape, _np.float32)
    n = int(xc.size)
    if n > 0:
        spv = _get_spv("silu_bwd", _GLSL_SILU_BWD)
        dispatch_spv_gpu(spv, [xc, gc, g_in], struct.pack("<i", n), ((n + 255) // 256, 1, 1))
    return g_in


def fused_swiglu_fwd(gate: vnp.ndarray, up: vnp.ndarray) -> vnp.ndarray:
    gc = gate.contiguous()
    uc = up.contiguous()
    out = vnp.ndarray._empty_uninit(gc.shape, _np.float32)
    n = int(gc.size)
    if n > 0:
        spv = _get_spv("swiglu_fwd", _GLSL_SWIGLU_FWD)
        dispatch_spv_gpu(spv, [gc, uc, out], struct.pack("<i", n), ((n + 255) // 256, 1, 1))
    return out


def fused_swiglu_bwd(
    gate: vnp.ndarray, up: vnp.ndarray, g_out: vnp.ndarray
) -> Tuple[vnp.ndarray, vnp.ndarray]:
    gc = gate.contiguous()
    uc = up.contiguous()
    goc = g_out.contiguous()
    d_gate = vnp.ndarray._empty_uninit(gc.shape, _np.float32)
    d_up = vnp.ndarray._empty_uninit(uc.shape, _np.float32)
    n = int(gc.size)
    if n > 0:
        spv = _get_spv("swiglu_bwd", _GLSL_SWIGLU_BWD)
        dispatch_spv_gpu(spv, [gc, uc, goc, d_gate, d_up], struct.pack("<i", n), ((n + 255) // 256, 1, 1))
    return d_gate, d_up


def fused_rmsnorm_fwd(
    x: vnp.ndarray, weight: vnp.ndarray, eps: float = 1e-6
) -> Tuple[vnp.ndarray, vnp.ndarray]:
    xc = x.contiguous()
    wc = weight.contiguous()
    d = int(xc.shape[-1])
    n_rows = int(xc.size) // d if d > 0 else 0
    y = vnp.ndarray._empty_uninit(xc.shape, _np.float32)
    inv_rms = vnp.ndarray._empty_uninit((n_rows,), _np.float32)
    if n_rows > 0 and d > 0:
        spv = (
            _get_spv("rmsnorm_fwd_w32", _GLSL_RMSNORM_FWD_W32)
            if _supports_wave32()
            else _get_spv("rmsnorm_fwd", _GLSL_RMSNORM_FWD)
        )
        pc = struct.pack("<iif", n_rows, d, float(eps))
        dispatch_spv_gpu(spv, [xc, wc, y, inv_rms], pc, (n_rows, 1, 1))
    return y, inv_rms


def fused_rmsnorm_bwd(
    x: vnp.ndarray,
    weight: vnp.ndarray,
    inv_rms: vnp.ndarray,
    g_out: vnp.ndarray,
    *,
    need_dx: bool = True,
    need_dw: bool = True,
) -> Tuple[Optional[vnp.ndarray], Optional[vnp.ndarray]]:
    xc = x.contiguous()
    wc = weight.contiguous()
    gc = g_out.contiguous()
    d = int(xc.shape[-1])
    n_rows = int(xc.size) // d if d > 0 else 0
    dx: Optional[vnp.ndarray] = None
    dw: Optional[vnp.ndarray] = None
    if n_rows > 0 and d > 0:
        pc = struct.pack("<ii", n_rows, d)
        if need_dx:
            dx = vnp.ndarray._empty_uninit(xc.shape, _np.float32)
            spv_dx = (
                _get_spv("rmsnorm_bwd_dx_w32", _GLSL_RMSNORM_BWD_DX_W32)
                if _supports_wave32()
                else _get_spv("rmsnorm_bwd_dx", _GLSL_RMSNORM_BWD_DX)
            )
            dispatch_spv_gpu(spv_dx, [xc, wc, inv_rms, gc, dx], pc, (n_rows, 1, 1))
        if need_dw:
            dw = vnp.ndarray._empty_uninit((d,), _np.float32)
            spv_dw = _get_spv("rmsnorm_bwd_dw", _GLSL_RMSNORM_BWD_DW)
            dispatch_spv_gpu(spv_dw, [xc, inv_rms, gc, dw], pc, (d, 1, 1))
    return dx, dw


def fused_layernorm_fwd(
    x: vnp.ndarray,
    weight: Optional[vnp.ndarray] = None,
    bias: Optional[vnp.ndarray] = None,
    eps: float = 1e-5,
) -> Tuple[vnp.ndarray, vnp.ndarray, vnp.ndarray]:
    xc = x.contiguous()
    wc = weight.contiguous() if weight is not None else _dummy_f32()
    bc = bias.contiguous() if bias is not None else _dummy_f32()
    d = int(xc.shape[-1])
    n_rows = int(xc.size) // d if d > 0 else 0
    y = vnp.ndarray._empty_uninit(xc.shape, _np.float32)
    mean = vnp.ndarray._empty_uninit((n_rows,), _np.float32)
    inv_std = vnp.ndarray._empty_uninit((n_rows,), _np.float32)
    if n_rows > 0 and d > 0:
        spv = _get_spv("layernorm_fwd", _GLSL_LAYERNORM_FWD)
        pc = struct.pack(
            "<iifii", n_rows, d, float(eps),
            1 if weight is not None else 0,
            1 if bias is not None else 0,
        )
        dispatch_spv_gpu(spv, [xc, wc, bc, y, mean, inv_std], pc, (n_rows, 1, 1))
    return y, mean, inv_std


def fused_layernorm_bwd(
    x: vnp.ndarray,
    weight: Optional[vnp.ndarray],
    mean: vnp.ndarray,
    inv_std: vnp.ndarray,
    g_out: vnp.ndarray,
    *,
    need_dx: bool = True,
    need_dw: bool = True,
    need_db: bool = True,
) -> Tuple[Optional[vnp.ndarray], Optional[vnp.ndarray], Optional[vnp.ndarray]]:
    xc = x.contiguous()
    wc = weight.contiguous() if weight is not None else _dummy_f32()
    gc = g_out.contiguous()
    d = int(xc.shape[-1])
    n_rows = int(xc.size) // d if d > 0 else 0
    dx: Optional[vnp.ndarray] = None
    dw: Optional[vnp.ndarray] = None
    db: Optional[vnp.ndarray] = None
    if n_rows > 0 and d > 0:
        if need_dx:
            dx = vnp.ndarray._empty_uninit(xc.shape, _np.float32)
            spv_dx = _get_spv("layernorm_bwd_dx", _GLSL_LAYERNORM_BWD_DX)
            pc_dx = struct.pack("<iii", n_rows, d, 1 if weight is not None else 0)
            dispatch_spv_gpu(spv_dx, [xc, wc, mean, inv_std, gc, dx], pc_dx, (n_rows, 1, 1))
        if need_dw or need_db:
            dw_buf = vnp.ndarray._empty_uninit((d,), _np.float32) if need_dw else _dummy_f32()
            db_buf = vnp.ndarray._empty_uninit((d,), _np.float32) if need_db else _dummy_f32()
            spv_dw = _get_spv("layernorm_bwd_dw_db", _GLSL_LAYERNORM_BWD_DW_DB)
            pc_dw = struct.pack("<iiii", n_rows, d, 1 if need_dw else 0, 1 if need_db else 0)
            dispatch_spv_gpu(spv_dw, [xc, mean, inv_std, gc, dw_buf, db_buf], pc_dw, (d, 1, 1))
            if need_dw:
                dw = dw_buf
            if need_db:
                db = db_buf
    return dx, dw, db


def fused_softmax_fwd(x: vnp.ndarray) -> vnp.ndarray:
    xc = x.contiguous()
    d = int(xc.shape[-1])
    n_rows = int(xc.size) // d if d > 0 else 0
    y = vnp.ndarray._empty_uninit(xc.shape, _np.float32)
    if n_rows > 0 and d > 0:
        spv = _get_spv("softmax_fwd", _GLSL_SOFTMAX_FWD)
        dispatch_spv_gpu(spv, [xc, y], struct.pack("<ii", n_rows, d), (n_rows, 1, 1))
    return y


def fused_softmax_bwd(sm: vnp.ndarray, g_out: vnp.ndarray) -> vnp.ndarray:
    smc = sm.contiguous()
    gc = g_out.contiguous()
    d = int(smc.shape[-1])
    n_rows = int(smc.size) // d if d > 0 else 0
    dx = vnp.ndarray._empty_uninit(smc.shape, _np.float32)
    if n_rows > 0 and d > 0:
        spv = _get_spv("softmax_bwd", _GLSL_SOFTMAX_BWD)
        dispatch_spv_gpu(spv, [smc, gc, dx], struct.pack("<ii", n_rows, d), (n_rows, 1, 1))
    return dx


def fused_cross_entropy(
    logits: vnp.ndarray, targets_i32: vnp.ndarray, *, compute_grad: bool = True
) -> Tuple[vnp.ndarray, Optional[vnp.ndarray]]:
    """Single-pass Vulkan SPIR-V CrossEntropy: returns ``(mean_loss_scalar, dlogits_or_none)``."""
    lc = logits.contiguous()
    tc = targets_i32.contiguous()
    c_dim = int(lc.shape[-1])
    n_rows = int(lc.size) // c_dim if c_dim > 0 else 0
    losses = vnp.ndarray._empty_uninit((n_rows,), _np.float32)
    dlogits = vnp.ndarray._empty_uninit(lc.shape, _np.float32) if compute_grad else _dummy_f32()
    if n_rows > 0 and c_dim > 0:
        spv = (
            _get_spv("cross_entropy_w32", _GLSL_CROSS_ENTROPY_W32)
            if _supports_wave32()
            else _get_spv("cross_entropy", _GLSL_CROSS_ENTROPY)
        )
        pc = struct.pack("<iii", n_rows, c_dim, 1 if compute_grad else 0)
        dispatch_spv_gpu(spv, [lc, tc, losses, dlogits], pc, (n_rows, 1, 1))
        loss_val = fused_mean_scalar_f32(losses)
    else:
        loss_val = vnp.zeros((), dtype=_np.float32)
    return loss_val, (dlogits if compute_grad else None)


# =====================================================================
# 7. Vision: Fused SPIR-V im2col, col2im, & MaxPool2d (zero CPU copies)
# =====================================================================

_GLSL_IM2COL = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf    { float x[]; };
layout(set = 0, binding = 1) writeonly buffer ColBuf { float cols[]; };

layout(push_constant) uniform PC {
    int n;
    int c;
    int h;
    int w;
    int kh;
    int kw;
    int stride;
    int padding;
    int oh;
    int ow;
} pc;

void main() {
    int k_dim = pc.c * pc.kh * pc.kw;
    int total = pc.n * pc.oh * pc.ow * k_dim;
    int idx = int(gl_GlobalInvocationID.x);
    if (idx >= total) return;

    int row = idx / k_dim;
    int col = idx - row * k_dim;

    int ow_i = row % pc.ow;
    int tmp = row / pc.ow;
    int oh_i = tmp % pc.oh;
    int n_i  = tmp / pc.oh;

    int kw_i = col % pc.kw;
    int tmp2 = col / pc.kw;
    int kh_i = tmp2 % pc.kh;
    int c_i  = tmp2 / pc.kh;

    int ih = oh_i * pc.stride - pc.padding + kh_i;
    int iw = ow_i * pc.stride - pc.padding + kw_i;

    if (ih >= 0 && ih < pc.h && iw >= 0 && iw < pc.w) {
        cols[idx] = x[((n_i * pc.c + c_i) * pc.h + ih) * pc.w + iw];
    } else {
        cols[idx] = 0.0;
    }
}
"""

_GLSL_COL2IM = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer DColBuf { float dcols[]; };
layout(set = 0, binding = 1) writeonly buffer DXBuf  { float dx[]; };

layout(push_constant) uniform PC {
    int n;
    int c;
    int h;
    int w;
    int kh;
    int kw;
    int stride;
    int padding;
    int oh;
    int ow;
} pc;

void main() {
    int total = pc.n * pc.c * pc.h * pc.w;
    int idx = int(gl_GlobalInvocationID.x);
    if (idx >= total) return;

    int iw = idx % pc.w;
    int tmp = idx / pc.w;
    int ih = tmp % pc.h;
    tmp = tmp / pc.h;
    int c_i = tmp % pc.c;
    int n_i = tmp / pc.c;

    int k_dim = pc.c * pc.kh * pc.kw;
    float acc = 0.0;
    for (int kh_i = 0; kh_i < pc.kh; ++kh_i) {
        int h_off = ih + pc.padding - kh_i;
        if (h_off < 0 || (h_off % pc.stride) != 0) continue;
        int oh_i = h_off / pc.stride;
        if (oh_i >= pc.oh) continue;

        for (int kw_i = 0; kw_i < pc.kw; ++kw_i) {
            int w_off = iw + pc.padding - kw_i;
            if (w_off < 0 || (w_off % pc.stride) != 0) continue;
            int ow_i = w_off / pc.stride;
            if (ow_i >= pc.ow) continue;

            int row = (n_i * pc.oh + oh_i) * pc.ow + ow_i;
            int col = (c_i * pc.kh + kh_i) * pc.kw + kw_i;
            acc += dcols[row * k_dim + col];
        }
    }
    dx[idx] = acc;
}
"""

_GLSL_MAXPOOL2D_FWD = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf      { float x[]; };
layout(set = 0, binding = 1) writeonly buffer OutBuf   { float y[]; };
layout(set = 0, binding = 2) writeonly buffer ArgBuf   { int argmax[]; };

layout(push_constant) uniform PC {
    int n;
    int c;
    int h;
    int w;
    int k;
    int stride;
    int oh;
    int ow;
} pc;

void main() {
    int total = pc.n * pc.c * pc.oh * pc.ow;
    int idx = int(gl_GlobalInvocationID.x);
    if (idx >= total) return;

    int ow_i = idx % pc.ow;
    int tmp  = idx / pc.ow;
    int oh_i = tmp % pc.oh;
    tmp      = tmp / pc.oh;
    int c_i  = tmp % pc.c;
    int n_i  = tmp / pc.c;

    int plane = (n_i * pc.c + c_i) * pc.h * pc.w;
    int h0 = oh_i * pc.stride;
    int w0 = ow_i * pc.stride;

    float best = -3.402823466e38;
    int best_pos = h0 * pc.w + w0;
    for (int kh = 0; kh < pc.k; ++kh) {
        int ih = h0 + kh;
        for (int kw = 0; kw < pc.k; ++kw) {
            int iw = w0 + kw;
            int pos = ih * pc.w + iw;
            float v = x[plane + pos];
            if (v > best) {
                best = v;
                best_pos = pos;
            }
        }
    }
    y[idx] = best;
    argmax[idx] = best_pos;
}
"""

_GLSL_MAXPOOL2D_BWD = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer GOutBuf { float g_out[]; };
layout(set = 0, binding = 1) readonly buffer ArgBuf  { int argmax[]; };
layout(set = 0, binding = 2) writeonly buffer DXBuf  { float dx[]; };

layout(push_constant) uniform PC {
    int n;
    int c;
    int h;
    int w;
    int k;
    int stride;
    int oh;
    int ow;
} pc;

void main() {
    int total = pc.n * pc.c * pc.h * pc.w;
    int idx = int(gl_GlobalInvocationID.x);
    if (idx >= total) return;

    int iw  = idx % pc.w;
    int tmp = idx / pc.w;
    int ih  = tmp % pc.h;
    tmp     = tmp / pc.h;
    int c_i = tmp % pc.c;
    int n_i = tmp / pc.c;

    int pos = ih * pc.w + iw;
    int out_plane = (n_i * pc.c + c_i) * pc.oh * pc.ow;

    int oh_start = (ih < pc.k) ? 0 : ((ih - pc.k) / pc.stride + 1);
    int oh_end   = min(pc.oh - 1, ih / pc.stride);
    int ow_start = (iw < pc.k) ? 0 : ((iw - pc.k) / pc.stride + 1);
    int ow_end   = min(pc.ow - 1, iw / pc.stride);

    float acc = 0.0;
    for (int oh_i = oh_start; oh_i <= oh_end; ++oh_i) {
        for (int ow_i = ow_start; ow_i <= ow_end; ++ow_i) {
            int oidx = out_plane + oh_i * pc.ow + ow_i;
            if (argmax[oidx] == pos) {
                acc += g_out[oidx];
            }
        }
    }
    dx[idx] = acc;
}
"""


def fused_im2col(
    x: vnp.ndarray, kh: int, kw: int, stride: int, padding: int
) -> Tuple[vnp.ndarray, int, int]:
    xc = x.contiguous()
    n, c, h, w = xc.shape
    oh = (h + 2 * padding - kh) // stride + 1
    ow = (w + 2 * padding - kw) // stride + 1
    k_dim = c * kh * kw
    rows = n * oh * ow
    cols = vnp.ndarray._empty_uninit((rows, k_dim), _np.float32)
    total = rows * k_dim
    if total > 0:
        spv = _get_spv("im2col", _GLSL_IM2COL)
        pc = struct.pack("<10i", n, c, h, w, kh, kw, stride, padding, oh, ow)
        dispatch_spv_gpu(spv, [xc, cols], pc, ((total + 255) // 256, 1, 1), offsets=[xc._offset, 0])
    return cols, oh, ow


def fused_col2im(
    dcols: vnp.ndarray,
    x_shape: Tuple[int, int, int, int],
    kh: int,
    kw: int,
    stride: int,
    padding: int,
    oh: int,
    ow: int,
) -> vnp.ndarray:
    dc = dcols.contiguous()
    n, c, h, w = x_shape
    dx = vnp.ndarray._empty_uninit((n, c, h, w), _np.float32)
    total = n * c * h * w
    if total > 0:
        spv = _get_spv("col2im", _GLSL_COL2IM)
        pc = struct.pack("<10i", n, c, h, w, kh, kw, stride, padding, oh, ow)
        dispatch_spv_gpu(spv, [dc, dx], pc, ((total + 255) // 256, 1, 1))
    return dx


def fused_max_pool2d_fwd(
    x: vnp.ndarray, kernel_size: int = 2, stride: Optional[int] = None
) -> Tuple[vnp.ndarray, vnp.ndarray, int, int]:
    xc = x.contiguous()
    n, c, h, w = xc.shape
    k = int(kernel_size)
    st = int(stride) if stride is not None else k
    oh = (h - k) // st + 1
    ow = (w - k) // st + 1
    out = vnp.ndarray._empty_uninit((n, c, oh, ow), _np.float32)
    argmax = vnp.ndarray._empty_uninit((n, c, oh, ow), _np.int32)
    total = n * c * oh * ow
    if total > 0:
        spv = _get_spv("maxpool2d_fwd", _GLSL_MAXPOOL2D_FWD)
        pc = struct.pack("<8i", n, c, h, w, k, st, oh, ow)
        dispatch_spv_gpu(spv, [xc, out, argmax], pc, ((total + 255) // 256, 1, 1))
    return out, argmax, oh, ow


def fused_max_pool2d_bwd(
    g_out: vnp.ndarray,
    argmax: vnp.ndarray,
    x_shape: Tuple[int, int, int, int],
    kernel_size: int,
    stride: int,
    oh: int,
    ow: int,
) -> vnp.ndarray:
    gc = g_out.contiguous()
    n, c, h, w = x_shape
    dx = vnp.ndarray._empty_uninit((n, c, h, w), _np.float32)
    total = n * c * h * w
    if total > 0:
        spv = _get_spv("maxpool2d_bwd", _GLSL_MAXPOOL2D_BWD)
        pc = struct.pack("<8i", n, c, h, w, int(kernel_size), int(stride), oh, ow)
        dispatch_spv_gpu(spv, [gc, argmax, dx], pc, ((total + 255) // 256, 1, 1))
    return dx


# =====================================================================
# 8. RoPE: Single-pass SPIR-V Rotary Positional Embeddings (fwd & bwd)
# =====================================================================

_GLSL_ROPE = """#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer InBuf   { float x[]; };
layout(set = 0, binding = 1) writeonly buffer OutBuf { float y[]; };

layout(push_constant) uniform PC {
    int   bh;
    int   t_len;
    int   d;
    int   start_pos;
    float theta;
    int   inverse;
} pc;

void main() {
    int half_d = pc.d / 2;
    int total_pairs = pc.bh * pc.t_len * half_d;
    int pidx = int(gl_GlobalInvocationID.x);
    if (pidx >= total_pairs) return;

    int pair = pidx % half_d;
    int tmp  = pidx / half_d;
    int t    = tmp % pc.t_len;
    int bh_i = tmp / pc.t_len;

    float pos = float(pc.start_pos + t);
    float freq = pow(pc.theta, -float(2 * pair) / float(pc.d));
    float angle = pos * freq;
    float c = cos(angle);
    float s = sin(angle);
    if (pc.inverse != 0) s = -s;

    int base = (bh_i * pc.t_len + t) * pc.d + 2 * pair;
    float x0 = x[base];
    float x1 = x[base + 1];
    y[base]     = x0 * c - x1 * s;
    y[base + 1] = x0 * s + x1 * c;
}
"""


def fused_rope(
    x: vnp.ndarray, *, start_pos: int = 0, theta: float = 10000.0, inverse: bool = False
) -> vnp.ndarray:
    """Apply (or invert, for backward) Rotary Positional Embeddings on ``(..., T, D)`` in VRAM."""
    xc = x.contiguous()
    d = int(xc.shape[-1])
    if d % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {d}")
    t_len = int(xc.shape[-2])
    bh = int(xc.size) // (t_len * d) if (t_len * d) > 0 else 0
    out = vnp.ndarray._empty_uninit(xc.shape, _np.float32)
    total_pairs = bh * t_len * (d // 2)
    if total_pairs > 0:
        spv = _get_spv("rope", _GLSL_ROPE)
        pc = struct.pack("<iiiifi", bh, t_len, d, int(start_pos), float(theta), 1 if inverse else 0)
        dispatch_spv_gpu(spv, [xc, out], pc, ((total_pairs + 255) // 256, 1, 1))
    return out


_GLSL_EMBEDDING_BW = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer InGrad { float g_out[]; };
layout(set = 0, binding = 1) readonly buffer InIdx  { int   idx[];   };
layout(set = 0, binding = 2) buffer OutDW           { uint  dw_u[];  };
layout(push_constant) uniform PC {
    int n_tokens;
    int dim;
    int vocab_size;
} pc;
void main() {
    int tid = int(gl_GlobalInvocationID.x);
    int total = pc.n_tokens * pc.dim;
    if (tid >= total) return;
    int row = tid / pc.dim;
    int col = tid - row * pc.dim;
    int tok = idx[row];
    if (tok < 0 || tok >= pc.vocab_size) return;
    float add_v = g_out[tid];
    if (add_v == 0.0) return;
    int dst = tok * pc.dim + col;
    uint old_u = dw_u[dst];
    for (;;) {
        uint new_u = floatBitsToUint(uintBitsToFloat(old_u) + add_v);
        uint prev = atomicCompSwap(dw_u[dst], old_u, new_u);
        if (prev == old_u) break;
        old_u = prev;
    }
}
"""


_GLSL_EMBEDDING_BW_ATOMIC = """#version 450
#extension GL_EXT_shader_atomic_float : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer InGrad { float g_out[]; };
layout(set = 0, binding = 1) readonly buffer InIdx  { int   idx[];   };
layout(set = 0, binding = 2) buffer OutDW           { float dw[];    };
layout(push_constant) uniform PC {
    int n_tokens;
    int dim;
    int vocab_size;
} pc;
void main() {
    int tid = int(gl_GlobalInvocationID.x);
    int total = pc.n_tokens * pc.dim;
    if (tid >= total) return;
    int row = tid / pc.dim;
    int col = tid - row * pc.dim;
    int tok = idx[row];
    if (tok < 0 || tok >= pc.vocab_size) return;
    float add_v = g_out[tid];
    if (add_v == 0.0) return;
    atomicAdd(dw[tok * pc.dim + col], add_v);
}
"""


def embedding_backward_uses_atomic_float() -> bool:
    """Return True when native storage-buffer float32 atomicAdd is active for ``fused_embedding_backward``."""
    global _ATOMIC_FLOAT_ADD_CACHE
    if _ATOMIC_FLOAT_ADD_CACHE is None:
        try:
            _ATOMIC_FLOAT_ADD_CACHE = bool(
                vnp.is_vulkan_available() and spv_runtime_info().get("atomic_float32_add_active", False)
            )
        except Exception:
            _ATOMIC_FLOAT_ADD_CACHE = False
    return _ATOMIC_FLOAT_ADD_CACHE


_GLSL_ZERO_F32 = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) writeonly buffer Out { float y[]; };
layout(push_constant) uniform PC { int n; };
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i < n) y[i] = 0.0;
}
"""


def fused_embedding_backward(
    grad_out: vnp.ndarray,
    idx_i32: vnp.ndarray,
    vocab_size: int,
    dim: int,
) -> vnp.ndarray:
    """Zero-copy Vulkan SPIR-V scatter-add backward pass for ``nn.Embedding`` (native atomic float or CAS)."""
    gc = grad_out.contiguous()
    ic = idx_i32.contiguous()
    dw = vnp.ndarray._empty_uninit((vocab_size, dim), _np.float32)
    dw_n = int(vocab_size) * int(dim)
    if dw_n > 0:
        spv_z = _get_spv("zero_f32", _GLSL_ZERO_F32)
        dispatch_spv_gpu(spv_z, [dw], struct.pack("<i", dw_n), ((dw_n + 255) // 256, 1, 1))
    n_tokens = int(ic.size)
    total = n_tokens * dim
    if total > 0:
        if embedding_backward_uses_atomic_float():
            spv = _get_spv("embedding_bw_atomic", _GLSL_EMBEDDING_BW_ATOMIC)
        else:
            spv = _get_spv("embedding_bw", _GLSL_EMBEDDING_BW)
        pc = struct.pack("<iii", n_tokens, int(dim), int(vocab_size))
        dispatch_spv_gpu(spv, [gc, ic, dw], pc, ((total + 255) // 256, 1, 1))
    return dw


# ---------------------------------------------------------------------------
# Fused ReLU (fwd/bwd), In-Place Bias Add, and Row-Sum Reduction (Linear bwd)
# ---------------------------------------------------------------------------
_GLSL_RELU_FWD = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In  { float x[]; };
layout(set = 0, binding = 1) writeonly buffer Out { float y[]; };
layout(push_constant) uniform PC { int n; };
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i < n) {
        float v = x[i];
        y[i] = v > 0.0 ? v : 0.0;
    }
}
"""

_GLSL_RELU_BWD = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer InX  { float x[]; };
layout(set = 0, binding = 1) readonly buffer InG  { float g[]; };
layout(set = 0, binding = 2) writeonly buffer Out { float gi[]; };
layout(push_constant) uniform PC { int n; };
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i < n) {
        gi[i] = x[i] > 0.0 ? g[i] : 0.0;
    }
}
"""

_GLSL_BIAS_ADD_INPLACE = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer InOut { float y[]; };
layout(set = 0, binding = 1) readonly buffer Bias { float b[]; };
layout(push_constant) uniform PC { int total; int cols; };
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i < total) {
        y[i] += b[i % cols];
    }
}
"""

_GLSL_SUM_ROWS = """#version 450
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer InG  { float g[]; };
layout(set = 0, binding = 1) writeonly buffer Out { float db[]; };
layout(push_constant) uniform PC { int rows; int cols; };
shared float sdata[128];
void main() {
    int c = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    if (c >= cols) return;
    float acc = 0.0;
    for (int r = tid; r < rows; r += 128) {
        acc += g[r * cols + c];
    }
    sdata[tid] = acc;
    barrier();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        barrier();
    }
    if (tid == 0) db[c] = sdata[0];
}
"""


def fused_relu_fwd(x: vnp.ndarray) -> vnp.ndarray:
    """Single-dispatch Vulkan SPIR-V ReLU forward."""
    xc = x.contiguous()
    out = vnp.ndarray._empty_uninit(xc.shape, _np.float32)
    n = int(xc.size)
    if n > 0:
        spv = _get_spv("relu_fwd", _GLSL_RELU_FWD)
        dispatch_spv_gpu(spv, [xc, out], struct.pack("<i", n), ((n + 255) // 256, 1, 1))
    return out


def fused_relu_bwd(x: vnp.ndarray, g_out: vnp.ndarray) -> vnp.ndarray:
    """Single-dispatch Vulkan SPIR-V ReLU backward: ``g_in = (x > 0) ? g_out : 0``."""
    xc = x.contiguous()
    gc = g_out.contiguous()
    g_in = vnp.ndarray._empty_uninit(xc.shape, _np.float32)
    n = int(xc.size)
    if n > 0:
        spv = _get_spv("relu_bwd", _GLSL_RELU_BWD)
        dispatch_spv_gpu(spv, [xc, gc, g_in], struct.pack("<i", n), ((n + 255) // 256, 1, 1))
    return g_in


def fused_bias_add_inplace(y: vnp.ndarray, bias: vnp.ndarray) -> vnp.ndarray:
    """In-place Vulkan SPIR-V bias broadcast add along the last dimension."""
    yc = y.contiguous()
    bc = bias.contiguous()
    total = int(yc.size)
    cols = int(bc.size)
    if total > 0 and cols > 0:
        spv = _get_spv("bias_add_inplace", _GLSL_BIAS_ADD_INPLACE)
        dispatch_spv_gpu(spv, [yc, bc], struct.pack("<ii", total, cols), ((total + 255) // 256, 1, 1))
    return yc


def fused_sum_rows(g: vnp.ndarray) -> vnp.ndarray:
    """Single-dispatch Vulkan SPIR-V reduction summing a 2D ``(rows, cols)`` tensor along axis 0."""
    gc = g.contiguous()
    rows, cols = int(gc.shape[0]), int(gc.shape[1])
    out = vnp.ndarray._empty_uninit((cols,), _np.float32)
    if rows > 0 and cols > 0:
        spv = _get_spv("sum_rows", _GLSL_SUM_ROWS)
        dispatch_spv_gpu(spv, [gc, out], struct.pack("<ii", rows, cols), (cols, 1, 1))
    elif cols > 0:
        out = vnp.zeros((cols,), dtype=_np.float32)
    return out


# ---------------------------------------------------------------------------
# Direct SPIR-V 64x64 Register-Tiled FP32 GEMM (zero-copy transA/transB + bias)
# Runs on the same spv_cmd_buf as ReLU/CrossEntropy/Adam -> zero ggml flushes!
# ---------------------------------------------------------------------------
_GLSL_GEMM_64X64 = """#version 450
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0) readonly buffer BufA { float A[]; };
layout(set = 0, binding = 1) readonly buffer BufB { float B[]; };
layout(set = 0, binding = 2) readonly buffer BufBias { float bias[]; };
layout(set = 0, binding = 3) writeonly buffer BufC { float C[]; };
layout(push_constant) uniform PC {
    int M;
    int N;
    int K;
    int transA;
    int transB;
    int hasBias;
};

shared float As[16][65];
shared float Bs[16][65];

void main() {
    int tx = int(gl_LocalInvocationID.x);
    int ty = int(gl_LocalInvocationID.y);
    int bx = int(gl_WorkGroupID.x);
    int by = int(gl_WorkGroupID.y);
    int tid = ty * 16 + tx;

    float acc[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0;
        }
    }

    int rowBlock = by * 64;
    int colBlock = bx * 64;

    for (int k0 = 0; k0 < K; k0 += 16) {
        if (transA == 0) {
            for (int p = 0; p < 4; ++p) {
                int idx = tid + p * 256;
                int lk = idx & 15;
                int lm = idx >> 4;
                int gm = rowBlock + lm;
                int gk = k0 + lk;
                As[lk][lm] = (gm < M && gk < K) ? A[gm * K + gk] : 0.0;
            }
        } else {
            for (int p = 0; p < 4; ++p) {
                int idx = tid + p * 256;
                int lm = idx & 63;
                int lk = idx >> 6;
                int gm = rowBlock + lm;
                int gk = k0 + lk;
                As[lk][lm] = (gm < M && gk < K) ? A[gk * M + gm] : 0.0;
            }
        }
        if (transB == 0) {
            for (int p = 0; p < 4; ++p) {
                int idx = tid + p * 256;
                int ln = idx & 63;
                int lk = idx >> 6;
                int gn = colBlock + ln;
                int gk = k0 + lk;
                Bs[lk][ln] = (gk < K && gn < N) ? B[gk * N + gn] : 0.0;
            }
        } else {
            for (int p = 0; p < 4; ++p) {
                int idx = tid + p * 256;
                int lk = idx & 15;
                int ln = idx >> 4;
                int gn = colBlock + ln;
                int gk = k0 + lk;
                Bs[lk][ln] = (gk < K && gn < N) ? B[gn * K + gk] : 0.0;
            }
        }
        barrier();

        int rOff = ty * 4;
        int cOff = tx * 4;
        for (int k = 0; k < 16; ++k) {
            float a0 = As[k][rOff + 0];
            float a1 = As[k][rOff + 1];
            float a2 = As[k][rOff + 2];
            float a3 = As[k][rOff + 3];
            float b0 = Bs[k][cOff + 0];
            float b1 = Bs[k][cOff + 1];
            float b2 = Bs[k][cOff + 2];
            float b3 = Bs[k][cOff + 3];
            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }
        barrier();
    }

    int rBase = rowBlock + ty * 4;
    int cBase = colBlock + tx * 4;
    for (int i = 0; i < 4; ++i) {
        int r = rBase + i;
        if (r >= M) continue;
        for (int j = 0; j < 4; ++j) {
            int c = cBase + j;
            if (c >= N) continue;
            float v = acc[i][j];
            if (hasBias != 0) v += bias[c];
            C[r * N + c] = v;
        }
    }
}
"""


def fused_gemm_spv(
    a: vnp.ndarray,
    b: vnp.ndarray,
    *,
    trans_a: bool = False,
    trans_b: bool = False,
    bias: Optional[vnp.ndarray] = None,
) -> vnp.ndarray:
    """Direct SPIR-V 64x64 tiled FP32 GEMM with zero-copy transA/transB and optional bias.

    Executes on the direct SPIR-V command buffer so Linear -> ReLU -> Loss -> Backward -> Adam
    can batch into a single Vulkan submission without ggml<->spv fence flushes.
    """
    ac = a.contiguous()
    bc = b.contiguous()
    M = int(ac.shape[1] if trans_a else ac.shape[0])
    K = int(ac.shape[0] if trans_a else ac.shape[1])
    N = int(bc.shape[0] if trans_b else bc.shape[1])
    out = vnp.ndarray._empty_uninit((M, N), _np.float32)
    if M > 0 and N > 0 and K > 0:
        spv = _get_spv("gemm_64x64_f32", _GLSL_GEMM_64X64)
        b_buf = bias.contiguous() if bias is not None else _dummy_f32()
        pc = struct.pack("<iiiiii", M, N, K, 1 if trans_a else 0, 1 if trans_b else 0, 1 if bias is not None else 0)
        dispatch_spv_gpu(spv, [ac, bc, b_buf, out], pc, ((N + 63) // 64, (M + 63) // 64, 1))
    elif M > 0 and N > 0:
        out = vnp.zeros((M, N), dtype=_np.float32)
    return out


# ---------------------------------------------------------------------------
# Direct SPIR-V NHWC <-> NCHW Layout Transforms (keeps Conv2d/Conv1d on spv_cmd_buf)
# ---------------------------------------------------------------------------
_GLSL_NHWC_TO_NCHW = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In  { float src[]; };
layout(set = 0, binding = 1) writeonly buffer Out { float dst[]; };
layout(push_constant) uniform PC { int N; int HW; int C; };
void main() {
    int idx = int(gl_GlobalInvocationID.x);
    int total = N * HW * C;
    if (idx >= total) return;
    int c = idx % C;
    int t = idx / C;
    int hw = t % HW;
    int n = t / HW;
    dst[(n * C + c) * HW + hw] = src[idx];
}
"""

_GLSL_NCHW_TO_NHWC = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In  { float src[]; };
layout(set = 0, binding = 1) writeonly buffer Out { float dst[]; };
layout(push_constant) uniform PC { int N; int HW; int C; };
void main() {
    int idx = int(gl_GlobalInvocationID.x);
    int total = N * HW * C;
    if (idx >= total) return;
    int hw = idx % HW;
    int t = idx / HW;
    int c = t % C;
    int n = t / C;
    dst[(n * HW + hw) * C + c] = src[idx];
}
"""


def fused_nhwc_to_nchw(x_2d: vnp.ndarray, n: int, c: int, h: int, w: int) -> vnp.ndarray:
    """Convert ``(N*H*W, C)`` -> ``(N, C, H, W)`` in a single SPIR-V dispatch."""
    xc = x_2d.contiguous()
    hw = h * w
    out = vnp.ndarray._empty_uninit((n, c, h, w), _np.float32)
    total = n * hw * c
    if total > 0:
        spv = _get_spv("nhwc_to_nchw", _GLSL_NHWC_TO_NCHW)
        dispatch_spv_gpu(spv, [xc, out], struct.pack("<iii", n, hw, c), ((total + 255) // 256, 1, 1))
    return out


def fused_nchw_to_nhwc(x_4d: vnp.ndarray, n: int, c: int, h: int, w: int) -> vnp.ndarray:
    """Convert ``(N, C, H, W)`` -> ``(N*H*W, C)`` in a single SPIR-V dispatch."""
    xc = x_4d.contiguous()
    hw = h * w
    out = vnp.ndarray._empty_uninit((n * hw, c), _np.float32)
    total = n * hw * c
    if total > 0:
        spv = _get_spv("nchw_to_nhwc", _GLSL_NCHW_TO_NHWC)
        dispatch_spv_gpu(spv, [xc, out], struct.pack("<iii", n, hw, c), ((total + 255) // 256, 1, 1))
    return out


# ---------------------------------------------------------------------------
# Direct SPIR-V FlashAttention (O(1) attention VRAM), Head Transpose & Add
# Keeps entire LlamaBlock forward + backward on spv_cmd_buf (zero ggml flush!)
# ---------------------------------------------------------------------------
_GLSL_ADD_F32 = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer InA { float a[]; };
layout(set = 0, binding = 1) readonly buffer InB { float b[]; };
layout(set = 0, binding = 2) writeonly buffer Out { float y[]; };
layout(push_constant) uniform PC { int n; };
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i < n) y[i] = a[i] + b[i];
}
"""

_GLSL_BTHD_TO_BHTD = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In  { float src[]; };
layout(set = 0, binding = 1) writeonly buffer Out { float dst[]; };
layout(push_constant) uniform PC { int B; int T; int H; int D; };
void main() {
    int idx = int(gl_GlobalInvocationID.x);
    int total = B * T * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int r = idx / D;
    int h = r % H;
    r /= H;
    int t = r % T;
    int b = r / T;
    dst[((b * H + h) * T + t) * D + d] = src[idx];
}
"""

_GLSL_BHTD_TO_BTHD = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In  { float src[]; };
layout(set = 0, binding = 1) writeonly buffer Out { float dst[]; };
layout(push_constant) uniform PC { int B; int T; int H; int D; };
void main() {
    int idx = int(gl_GlobalInvocationID.x);
    int total = B * T * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int r = idx / D;
    int t = r % T;
    r /= T;
    int h = r % H;
    int b = r / H;
    dst[((b * T + t) * H + h) * D + d] = src[idx];
}
"""

_GLSL_SDPA_FWD = """#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer BufQ   { float Q[]; };
layout(set = 0, binding = 1) readonly buffer BufK   { float K[]; };
layout(set = 0, binding = 2) readonly buffer BufV   { float V[]; };
layout(set = 0, binding = 3) writeonly buffer BufO  { float O[]; };
layout(set = 0, binding = 4) writeonly buffer BufL  { float LSE[]; };
layout(push_constant) uniform PC {
    int BH;
    int Tq;
    int Tk;
    int D;
    float scale;
    int isCausal;
};

shared float red[64];

void main() {
    int i = int(gl_WorkGroupID.x);
    int bh = int(gl_WorkGroupID.y);
    int tid = int(gl_LocalInvocationID.x);
    if (i >= Tq || bh >= BH) return;

    int qBase = (bh * Tq + i) * D;
    int kvHeadBase = bh * Tk * D;

    float q0 = (tid < D) ? Q[qBase + tid] : 0.0;
    float q1 = (tid + 64 < D) ? Q[qBase + tid + 64] : 0.0;
    float acc0 = 0.0;
    float acc1 = 0.0;

    float m = -1e30;
    float l = 0.0;
    int jMax = (isCausal != 0) ? min(Tk - 1, i + (Tk - Tq)) : (Tk - 1);

    for (int j = 0; j <= jMax; ++j) {
        int kBase = kvHeadBase + j * D;
        float prod = 0.0;
        if (tid < D) prod += q0 * K[kBase + tid];
        if (tid + 64 < D) prod += q1 * K[kBase + tid + 64];
        red[tid] = prod;
        barrier();
        for (int s = 32; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            barrier();
        }
        float score = red[0] * scale;
        float mNew = max(m, score);
        float alpha = exp(m - mNew);
        float p = exp(score - mNew);
        l = l * alpha + p;
        m = mNew;
        if (tid < D) acc0 = acc0 * alpha + p * V[kBase + tid];
        if (tid + 64 < D) acc1 = acc1 * alpha + p * V[kBase + tid + 64];
        barrier();
    }

    float invL = (l > 0.0) ? (1.0 / l) : 0.0;
    if (tid < D) O[qBase + tid] = acc0 * invL;
    if (tid + 64 < D) O[qBase + tid + 64] = acc1 * invL;
    if (tid == 0) LSE[bh * Tq + i] = m + log(max(l, 1e-30));
}
"""

_GLSL_SDPA_BWD_DQ = """#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer BufQ   { float Q[]; };
layout(set = 0, binding = 1) readonly buffer BufK   { float K[]; };
layout(set = 0, binding = 2) readonly buffer BufV   { float V[]; };
layout(set = 0, binding = 3) readonly buffer BufO   { float O[]; };
layout(set = 0, binding = 4) readonly buffer BufL   { float LSE[]; };
layout(set = 0, binding = 5) readonly buffer BufDO  { float DO[]; };
layout(set = 0, binding = 6) writeonly buffer BufDQ { float DQ[]; };
layout(set = 0, binding = 7) writeonly buffer BufDi { float Di[]; };
layout(push_constant) uniform PC {
    int BH;
    int Tq;
    int Tk;
    int D;
    float scale;
    int isCausal;
};

shared float red1[64];
shared float red2[64];

void main() {
    int i = int(gl_WorkGroupID.x);
    int bh = int(gl_WorkGroupID.y);
    int tid = int(gl_LocalInvocationID.x);
    if (i >= Tq || bh >= BH) return;

    int qBase = (bh * Tq + i) * D;
    int kvHeadBase = bh * Tk * D;

    float q0 = (tid < D) ? Q[qBase + tid] : 0.0;
    float q1 = (tid + 64 < D) ? Q[qBase + tid + 64] : 0.0;
    float do0 = (tid < D) ? DO[qBase + tid] : 0.0;
    float do1 = (tid + 64 < D) ? DO[qBase + tid + 64] : 0.0;
    float o0 = (tid < D) ? O[qBase + tid] : 0.0;
    float o1 = (tid + 64 < D) ? O[qBase + tid + 64] : 0.0;

    red1[tid] = do0 * o0 + do1 * o1;
    barrier();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) red1[tid] += red1[tid + s];
        barrier();
    }
    float diVal = red1[0];
    if (tid == 0) Di[bh * Tq + i] = diVal;
    float lseVal = LSE[bh * Tq + i];

    float dq0 = 0.0;
    float dq1 = 0.0;
    int jMax = (isCausal != 0) ? min(Tk - 1, i + (Tk - Tq)) : (Tk - 1);

    for (int j = 0; j <= jMax; ++j) {
        int kBase = kvHeadBase + j * D;
        float k0 = (tid < D) ? K[kBase + tid] : 0.0;
        float k1 = (tid + 64 < D) ? K[kBase + tid + 64] : 0.0;
        float v0 = (tid < D) ? V[kBase + tid] : 0.0;
        float v1 = (tid + 64 < D) ? V[kBase + tid + 64] : 0.0;
        red1[tid] = q0 * k0 + q1 * k1;
        red2[tid] = do0 * v0 + do1 * v1;
        barrier();
        for (int s = 32; s > 0; s >>= 1) {
            if (tid < s) {
                red1[tid] += red1[tid + s];
                red2[tid] += red2[tid + s];
            }
            barrier();
        }
        float p = exp(red1[0] * scale - lseVal);
        float ds = p * (red2[0] - diVal) * scale;
        dq0 += ds * k0;
        dq1 += ds * k1;
        barrier();
    }

    if (tid < D) DQ[qBase + tid] = dq0;
    if (tid + 64 < D) DQ[qBase + tid + 64] = dq1;
}
"""

_GLSL_SDPA_BWD_DKV = """#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer BufQ   { float Q[]; };
layout(set = 0, binding = 1) readonly buffer BufK   { float K[]; };
layout(set = 0, binding = 2) readonly buffer BufV   { float V[]; };
layout(set = 0, binding = 3) readonly buffer BufL   { float LSE[]; };
layout(set = 0, binding = 4) readonly buffer BufDi  { float Di[]; };
layout(set = 0, binding = 5) readonly buffer BufDO  { float DO[]; };
layout(set = 0, binding = 6) writeonly buffer BufDK { float DK[]; };
layout(set = 0, binding = 7) writeonly buffer BufDV { float DV[]; };
layout(push_constant) uniform PC {
    int BH;
    int Tq;
    int Tk;
    int D;
    float scale;
    int isCausal;
};

shared float red1[64];
shared float red2[64];

void main() {
    int j = int(gl_WorkGroupID.x);
    int bh = int(gl_WorkGroupID.y);
    int tid = int(gl_LocalInvocationID.x);
    if (j >= Tk || bh >= BH) return;

    int kBase = (bh * Tk + j) * D;
    int qHeadBase = bh * Tq * D;

    float k0 = (tid < D) ? K[kBase + tid] : 0.0;
    float k1 = (tid + 64 < D) ? K[kBase + tid + 64] : 0.0;
    float v0 = (tid < D) ? V[kBase + tid] : 0.0;
    float v1 = (tid + 64 < D) ? V[kBase + tid + 64] : 0.0;

    float dk0 = 0.0, dk1 = 0.0;
    float dv0 = 0.0, dv1 = 0.0;
    int iStart = (isCausal != 0) ? max(0, j - (Tk - Tq)) : 0;

    for (int i = iStart; i < Tq; ++i) {
        int qBase = qHeadBase + i * D;
        float q0 = (tid < D) ? Q[qBase + tid] : 0.0;
        float q1 = (tid + 64 < D) ? Q[qBase + tid + 64] : 0.0;
        float do0 = (tid < D) ? DO[qBase + tid] : 0.0;
        float do1 = (tid + 64 < D) ? DO[qBase + tid + 64] : 0.0;
        red1[tid] = q0 * k0 + q1 * k1;
        red2[tid] = do0 * v0 + do1 * v1;
        barrier();
        for (int s = 32; s > 0; s >>= 1) {
            if (tid < s) {
                red1[tid] += red1[tid + s];
                red2[tid] += red2[tid + s];
            }
            barrier();
        }
        float lseVal = LSE[bh * Tq + i];
        float diVal = Di[bh * Tq + i];
        float p = exp(red1[0] * scale - lseVal);
        float ds = p * (red2[0] - diVal) * scale;
        dv0 += p * do0;
        dv1 += p * do1;
        dk0 += ds * q0;
        dk1 += ds * q1;
        barrier();
    }

    if (tid < D) { DK[kBase + tid] = dk0; DV[kBase + tid] = dv0; }
    if (tid + 64 < D) { DK[kBase + tid + 64] = dk1; DV[kBase + tid + 64] = dv1; }
}
"""


def fused_add_f32(a: vnp.ndarray, b: vnp.ndarray) -> vnp.ndarray:
    """Single-dispatch SPIR-V elementwise add for same-shape float32 tensors."""
    ac = a.contiguous()
    bc = b.contiguous()
    out = vnp.ndarray._empty_uninit(ac.shape, _np.float32)
    n = int(ac.size)
    if n > 0:
        spv = _get_spv("add_f32", _GLSL_ADD_F32)
        dispatch_spv_gpu(spv, [ac, bc, out], struct.pack("<i", n), ((n + 255) // 256, 1, 1))
    return out


def fused_bthd_to_bhtd(x: vnp.ndarray, b: int, t: int, h: int, d: int) -> vnp.ndarray:
    """SPIR-V transpose ``(B, T, H, D) -> (B, H, T, D)`` without ggml flush."""
    xc = x.contiguous()
    out = vnp.ndarray._empty_uninit((b, h, t, d), _np.float32)
    total = b * t * h * d
    if total > 0:
        spv = _get_spv("bthd_to_bhtd", _GLSL_BTHD_TO_BHTD)
        dispatch_spv_gpu(spv, [xc, out], struct.pack("<iiii", b, t, h, d), ((total + 255) // 256, 1, 1))
    return out


def fused_bhtd_to_bthd(x: vnp.ndarray, b: int, t: int, h: int, d: int) -> vnp.ndarray:
    """SPIR-V transpose ``(B, H, T, D) -> (B, T, H, D)`` without ggml flush."""
    xc = x.contiguous()
    out = vnp.ndarray._empty_uninit((b, t, h, d), _np.float32)
    total = b * t * h * d
    if total > 0:
        spv = _get_spv("bhtd_to_bthd", _GLSL_BHTD_TO_BTHD)
        dispatch_spv_gpu(spv, [xc, out], struct.pack("<iiii", b, t, h, d), ((total + 255) // 256, 1, 1))
    return out


def fused_sdpa_fwd(
    q: vnp.ndarray,
    k: vnp.ndarray,
    v: vnp.ndarray,
    *,
    is_causal: bool = False,
) -> Tuple[vnp.ndarray, vnp.ndarray]:
    """Online-softmax FlashAttention forward in SPIR-V for ``(B, H, Tq, D)``, ``D <= 128``."""
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    B, H, Tq, D = (int(s) for s in qc.shape)
    Tk = int(kc.shape[2])
    BH = B * H
    scale = float(D) ** -0.5
    out = vnp.ndarray._empty_uninit((B, H, Tq, D), _np.float32)
    lse = vnp.ndarray._empty_uninit((BH, Tq), _np.float32)
    if BH > 0 and Tq > 0 and Tk > 0 and D > 0:
        pc = struct.pack("<iiiifi", BH, Tq, Tk, D, scale, 1 if is_causal else 0)
        if D <= 64 and _supports_wave32():
            spv = _get_spv("sdpa_fwd_w32", _GLSL_SDPA_FWD_W32)
        else:
            spv = _get_spv("sdpa_fwd", _GLSL_SDPA_FWD)
        dispatch_spv_gpu(spv, [qc, kc, vc, out, lse], pc, (Tq, BH, 1))
    return out, lse


def fused_sdpa_bwd(
    q: vnp.ndarray,
    k: vnp.ndarray,
    v: vnp.ndarray,
    out: vnp.ndarray,
    lse: vnp.ndarray,
    d_out: vnp.ndarray,
    *,
    is_causal: bool = False,
) -> Tuple[vnp.ndarray, vnp.ndarray, vnp.ndarray]:
    """FlashAttention backward in SPIR-V (zero O(T^2) VRAM, zero atomics)."""
    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    oc, doc = out.contiguous(), d_out.contiguous()
    B, H, Tq, D = (int(s) for s in qc.shape)
    Tk = int(kc.shape[2])
    BH = B * H
    scale = float(D) ** -0.5
    dq = vnp.ndarray._empty_uninit((B, H, Tq, D), _np.float32)
    dk = vnp.ndarray._empty_uninit((B, H, Tk, D), _np.float32)
    dv = vnp.ndarray._empty_uninit((B, H, Tk, D), _np.float32)
    di = vnp.ndarray._empty_uninit((BH, Tq), _np.float32)
    if BH > 0 and Tq > 0 and Tk > 0 and D > 0:
        pc = struct.pack("<iiiifi", BH, Tq, Tk, D, scale, 1 if is_causal else 0)
        if D <= 64 and _supports_wave32():
            spv_dq = _get_spv("sdpa_bwd_dq_w32", _GLSL_SDPA_BWD_DQ_W32)
            spv_dkv = _get_spv("sdpa_bwd_dkv_w32", _GLSL_SDPA_BWD_DKV_W32)
        else:
            spv_dq = _get_spv("sdpa_bwd_dq", _GLSL_SDPA_BWD_DQ)
            spv_dkv = _get_spv("sdpa_bwd_dkv", _GLSL_SDPA_BWD_DKV)
        dispatch_spv_gpu(spv_dq, [qc, kc, vc, oc, lse, doc, dq, di], pc, (Tq, BH, 1))
        dispatch_spv_gpu(spv_dkv, [qc, kc, vc, lse, di, doc, dk, dv], pc, (Tk, BH, 1))
    return dq, dk, dv


# ---------------------------------------------------------------------------
# Direct SPIR-V Mean Scalar, Embedding Forward, and Wave32 Subgroup FlashAttention
# ---------------------------------------------------------------------------
_GLSL_MEAN_SCALAR = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In  { float x[]; };
layout(set = 0, binding = 1) writeonly buffer Out { float y[]; };
layout(push_constant) uniform PC { int n; };
shared float sdata[256];
void main() {
    int tid = int(gl_LocalInvocationID.x);
    float acc = 0.0;
    for (int i = tid; i < n; i += 256) acc += x[i];
    sdata[tid] = acc;
    barrier();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        barrier();
    }
    if (tid == 0) y[0] = (n > 0) ? (sdata[0] / float(n)) : 0.0;
}
"""

_GLSL_EMBEDDING_FW = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer W   { float w[]; };
layout(set = 0, binding = 1) readonly buffer Idx { int idx[]; };
layout(set = 0, binding = 2) writeonly buffer Out { float out_buf[]; };
layout(push_constant) uniform PC { int n_tokens; int dim; int vocab; };
void main() {
    int i = int(gl_GlobalInvocationID.x);
    int total = n_tokens * dim;
    if (i >= total) return;
    int tok = i / dim;
    int col = i - tok * dim;
    int row = idx[tok];
    if (row < 0) row += vocab;
    out_buf[i] = (row >= 0 && row < vocab) ? w[row * dim + col] : 0.0;
}
"""

# Wave32 Subgroup FlashAttention (zero barrier() inside inner loop! For D <= 64)
_GLSL_SDPA_FWD_W32 = """#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 32) in;
layout(set = 0, binding = 0) readonly buffer BufQ   { float Q[]; };
layout(set = 0, binding = 1) readonly buffer BufK   { float K[]; };
layout(set = 0, binding = 2) readonly buffer BufV   { float V[]; };
layout(set = 0, binding = 3) writeonly buffer BufO  { float O[]; };
layout(set = 0, binding = 4) writeonly buffer BufL  { float LSE[]; };
layout(push_constant) uniform PC {
    int BH;
    int Tq;
    int Tk;
    int D;
    float scale;
    int isCausal;
};

void main() {
    int i = int(gl_WorkGroupID.x);
    int bh = int(gl_WorkGroupID.y);
    int tid = int(gl_LocalInvocationID.x);
    if (i >= Tq || bh >= BH) return;

    int qBase = (bh * Tq + i) * D;
    int kvHeadBase = bh * Tk * D;

    float q0 = (tid < D) ? Q[qBase + tid] : 0.0;
    float q1 = (tid + 32 < D) ? Q[qBase + tid + 32] : 0.0;
    float acc0 = 0.0;
    float acc1 = 0.0;

    float m = -1e30;
    float l = 0.0;
    int jMax = (isCausal != 0) ? min(Tk - 1, i + (Tk - Tq)) : (Tk - 1);

    for (int j = 0; j <= jMax; ++j) {
        int kBase = kvHeadBase + j * D;
        float prod = 0.0;
        if (tid < D) prod += q0 * K[kBase + tid];
        if (tid + 32 < D) prod += q1 * K[kBase + tid + 32];
        float score = subgroupAdd(prod) * scale;
        float mNew = max(m, score);
        float alpha = exp(m - mNew);
        float p = exp(score - mNew);
        l = l * alpha + p;
        m = mNew;
        if (tid < D) acc0 = acc0 * alpha + p * V[kBase + tid];
        if (tid + 32 < D) acc1 = acc1 * alpha + p * V[kBase + tid + 32];
    }

    float invL = (l > 0.0) ? (1.0 / l) : 0.0;
    if (tid < D) O[qBase + tid] = acc0 * invL;
    if (tid + 32 < D) O[qBase + tid + 32] = acc1 * invL;
    if (tid == 0) LSE[bh * Tq + i] = m + log(max(l, 1e-30));
}
"""

_GLSL_SDPA_BWD_DQ_W32 = """#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 32) in;
layout(set = 0, binding = 0) readonly buffer BufQ   { float Q[]; };
layout(set = 0, binding = 1) readonly buffer BufK   { float K[]; };
layout(set = 0, binding = 2) readonly buffer BufV   { float V[]; };
layout(set = 0, binding = 3) readonly buffer BufO   { float O[]; };
layout(set = 0, binding = 4) readonly buffer BufL   { float LSE[]; };
layout(set = 0, binding = 5) readonly buffer BufDO  { float DO[]; };
layout(set = 0, binding = 6) writeonly buffer BufDQ { float DQ[]; };
layout(set = 0, binding = 7) writeonly buffer BufDi { float Di[]; };
layout(push_constant) uniform PC {
    int BH;
    int Tq;
    int Tk;
    int D;
    float scale;
    int isCausal;
};

void main() {
    int i = int(gl_WorkGroupID.x);
    int bh = int(gl_WorkGroupID.y);
    int tid = int(gl_LocalInvocationID.x);
    if (i >= Tq || bh >= BH) return;

    int qBase = (bh * Tq + i) * D;
    int kvHeadBase = bh * Tk * D;

    float q0 = (tid < D) ? Q[qBase + tid] : 0.0;
    float q1 = (tid + 32 < D) ? Q[qBase + tid + 32] : 0.0;
    float do0 = (tid < D) ? DO[qBase + tid] : 0.0;
    float do1 = (tid + 32 < D) ? DO[qBase + tid + 32] : 0.0;
    float o0 = (tid < D) ? O[qBase + tid] : 0.0;
    float o1 = (tid + 32 < D) ? O[qBase + tid + 32] : 0.0;

    float diVal = subgroupAdd(do0 * o0 + do1 * o1);
    if (tid == 0) Di[bh * Tq + i] = diVal;
    float lseVal = LSE[bh * Tq + i];

    float dq0 = 0.0, dq1 = 0.0;
    int jMax = (isCausal != 0) ? min(Tk - 1, i + (Tk - Tq)) : (Tk - 1);

    for (int j = 0; j <= jMax; ++j) {
        int kBase = kvHeadBase + j * D;
        float k0 = (tid < D) ? K[kBase + tid] : 0.0;
        float k1 = (tid + 32 < D) ? K[kBase + tid + 32] : 0.0;
        float v0 = (tid < D) ? V[kBase + tid] : 0.0;
        float v1 = (tid + 32 < D) ? V[kBase + tid + 32] : 0.0;
        float dotQK = subgroupAdd(q0 * k0 + q1 * k1);
        float dotDOV = subgroupAdd(do0 * v0 + do1 * v1);
        float p = exp(dotQK * scale - lseVal);
        float ds = p * (dotDOV - diVal) * scale;
        dq0 += ds * k0;
        dq1 += ds * k1;
    }

    if (tid < D) DQ[qBase + tid] = dq0;
    if (tid + 32 < D) DQ[qBase + tid + 32] = dq1;
}
"""

_GLSL_SDPA_BWD_DKV_W32 = """#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 32) in;
layout(set = 0, binding = 0) readonly buffer BufQ   { float Q[]; };
layout(set = 0, binding = 1) readonly buffer BufK   { float K[]; };
layout(set = 0, binding = 2) readonly buffer BufV   { float V[]; };
layout(set = 0, binding = 3) readonly buffer BufL   { float LSE[]; };
layout(set = 0, binding = 4) readonly buffer BufDi  { float Di[]; };
layout(set = 0, binding = 5) readonly buffer BufDO  { float DO[]; };
layout(set = 0, binding = 6) writeonly buffer BufDK { float DK[]; };
layout(set = 0, binding = 7) writeonly buffer BufDV { float DV[]; };
layout(push_constant) uniform PC {
    int BH;
    int Tq;
    int Tk;
    int D;
    float scale;
    int isCausal;
};

void main() {
    int j = int(gl_WorkGroupID.x);
    int bh = int(gl_WorkGroupID.y);
    int tid = int(gl_LocalInvocationID.x);
    if (j >= Tk || bh >= BH) return;

    int kBase = (bh * Tk + j) * D;
    int qHeadBase = bh * Tq * D;

    float k0 = (tid < D) ? K[kBase + tid] : 0.0;
    float k1 = (tid + 32 < D) ? K[kBase + tid + 32] : 0.0;
    float v0 = (tid < D) ? V[kBase + tid] : 0.0;
    float v1 = (tid + 32 < D) ? V[kBase + tid + 32] : 0.0;

    float dk0 = 0.0, dk1 = 0.0;
    float dv0 = 0.0, dv1 = 0.0;
    int iStart = (isCausal != 0) ? max(0, j - (Tk - Tq)) : 0;

    for (int i = iStart; i < Tq; ++i) {
        int qBase = qHeadBase + i * D;
        float q0 = (tid < D) ? Q[qBase + tid] : 0.0;
        float q1 = (tid + 32 < D) ? Q[qBase + tid + 32] : 0.0;
        float do0 = (tid < D) ? DO[qBase + tid] : 0.0;
        float do1 = (tid + 32 < D) ? DO[qBase + tid + 32] : 0.0;
        float dotQK = subgroupAdd(q0 * k0 + q1 * k1);
        float dotDOV = subgroupAdd(do0 * v0 + do1 * v1);
        float lseVal = LSE[bh * Tq + i];
        float diVal = Di[bh * Tq + i];
        float p = exp(dotQK * scale - lseVal);
        float ds = p * (dotDOV - diVal) * scale;
        dv0 += p * do0;
        dv1 += p * do1;
        dk0 += ds * q0;
        dk1 += ds * q1;
    }

    if (tid < D) { DK[kBase + tid] = dk0; DV[kBase + tid] = dv0; }
    if (tid + 32 < D) { DK[kBase + tid + 32] = dk1; DV[kBase + tid + 32] = dv1; }
}
"""


def fused_mean_scalar_f32(x: vnp.ndarray) -> vnp.ndarray:
    """Single-dispatch SPIR-V mean reduction returning a 0D float32 scalar in VRAM."""
    xc = x.contiguous()
    out = vnp.ndarray._empty_uninit((), _np.float32)
    n = int(xc.size)
    if n > 0:
        spv = _get_spv("mean_scalar_f32", _GLSL_MEAN_SCALAR)
        dispatch_spv_gpu(spv, [xc, out], struct.pack("<i", n), (1, 1, 1))
    else:
        out = vnp.zeros((), dtype=_np.float32)
    return out


def fused_embedding_forward(weight: vnp.ndarray, idx_i32: vnp.ndarray, out_shape: Tuple[int, ...]) -> vnp.ndarray:
    """Single-dispatch SPIR-V embedding gather (zero ggml flush)."""
    wc = weight.contiguous()
    ic = idx_i32.contiguous()
    vocab, dim = int(wc.shape[0]), int(wc.shape[1])
    n_tokens = int(ic.size)
    out = vnp.ndarray._empty_uninit(out_shape, _np.float32)
    total = n_tokens * dim
    if total > 0:
        spv = _get_spv("embedding_fw", _GLSL_EMBEDDING_FW)
        dispatch_spv_gpu(spv, [wc, ic, out], struct.pack("<iii", n_tokens, dim, vocab), ((total + 255) // 256, 1, 1))
    return out


# ---------------------------------------------------------------------------
# Wave32 Subgroup CrossEntropy & RMSNorm (zero barrier() reductions!)
# ---------------------------------------------------------------------------
_GLSL_CROSS_ENTROPY_W32 = """#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 32) in;
layout(set = 0, binding = 0) readonly buffer Logits   { float logits[]; };
layout(set = 0, binding = 1) readonly buffer Targets  { int targets[]; };
layout(set = 0, binding = 2) writeonly buffer Losses  { float losses[]; };
layout(set = 0, binding = 3) writeonly buffer DLogits { float dlogits[]; };
layout(push_constant) uniform PC { int n_rows; int c_dim; int compute_grad; };
void main() {
    int r = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    if (r >= n_rows) return;
    int base = r * c_dim;
    int tgt = targets[r];
    if (tgt < 0) tgt += c_dim;

    float mx = -1e30;
    for (int c = tid; c < c_dim; c += 32) {
        mx = max(mx, logits[base + c]);
    }
    mx = subgroupMax(mx);

    float sum_e = 0.0;
    for (int c = tid; c < c_dim; c += 32) {
        sum_e += exp(logits[base + c] - mx);
    }
    sum_e = subgroupAdd(sum_e);

    if (tid == 0) {
        float tval = (tgt >= 0 && tgt < c_dim) ? logits[base + tgt] : mx;
        losses[r] = (mx + log(max(sum_e, 1e-30))) - tval;
    }
    if (compute_grad != 0) {
        float inv_s = 1.0 / max(sum_e, 1e-30);
        float inv_n = 1.0 / float(n_rows);
        for (int c = tid; c < c_dim; c += 32) {
            float p = exp(logits[base + c] - mx) * inv_s;
            if (c == tgt) p -= 1.0;
            dlogits[base + c] = p * inv_n;
        }
    }
}
"""

_GLSL_RMSNORM_FWD_W32 = """#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 32) in;
layout(set = 0, binding = 0) readonly buffer InX    { float x[]; };
layout(set = 0, binding = 1) readonly buffer InW    { float w[]; };
layout(set = 0, binding = 2) writeonly buffer OutY  { float y[]; };
layout(set = 0, binding = 3) writeonly buffer OutR  { float inv_rms[]; };
layout(push_constant) uniform PC { int n_rows; int d; float eps; };
void main() {
    int r = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    if (r >= n_rows) return;
    int base = r * d;
    float ss = 0.0;
    for (int c = tid; c < d; c += 32) {
        float v = x[base + c];
        ss += v * v;
    }
    ss = subgroupAdd(ss);
    float ir = inversesqrt(ss / float(d) + eps);
    if (tid == 0) inv_rms[r] = ir;
    for (int c = tid; c < d; c += 32) {
        y[base + c] = x[base + c] * ir * w[c];
    }
}
"""

_GLSL_RMSNORM_BWD_DX_W32 = """#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 32) in;
layout(set = 0, binding = 0) readonly buffer InX    { float x[]; };
layout(set = 0, binding = 1) readonly buffer InW    { float w[]; };
layout(set = 0, binding = 2) readonly buffer InR    { float inv_rms[]; };
layout(set = 0, binding = 3) readonly buffer InG    { float g[]; };
layout(set = 0, binding = 4) writeonly buffer OutDX { float dx[]; };
layout(push_constant) uniform PC { int n_rows; int d; };
void main() {
    int r = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    if (r >= n_rows) return;
    int base = r * d;
    float ir = inv_rms[r];
    float dot_gwx = 0.0;
    for (int c = tid; c < d; c += 32) {
        dot_gwx += g[base + c] * w[c] * x[base + c];
    }
    dot_gwx = subgroupAdd(dot_gwx);
    float coeff = (dot_gwx * ir * ir) / float(d);
    for (int c = tid; c < d; c += 32) {
        dx[base + c] = (g[base + c] * w[c] - x[base + c] * coeff) * ir;
    }
}
"""
