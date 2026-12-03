"""vklearn._hist_gpu: Pure-Vulkan SPIR-V histogram builder for Histogram GBDT / XGBoost.

Pre-bins features once into an int32 matrix ``B`` of shape ``(N, F)`` on CPU
(mapping valid values via ``side="left"`` so ``bin <= b_i`` is exact for ``x <= thresh``
and mapping ``NaN`` to ``max_bins``), uploads ``B`` once per fit, and computes 2nd-order
gradient (``G``) & Hessian (``H``) histograms per tree node on the Vulkan GPU using
shared-memory float32 CAS (portable across all Vulkan 1.1+ GPUs).
"""

from __future__ import annotations

import struct
from typing import Dict, List, Optional, Tuple

import numpy as np
import vknumpy as vnp
from vknumpy._backend import dispatch_spv_gpu
from vknumpy.kernel import _compile_glsl_to_spirv


_GLSL_GBDT_HIST_CHUNK = """#version 450
layout(local_size_x = 256) in;

layout(set = 0, binding = 0) readonly buffer BinsBuf  { int   B_mat[]; };
layout(set = 0, binding = 1) readonly buffer GradBuf  { float G_arr[]; };
layout(set = 0, binding = 2) readonly buffer HessBuf  { float H_arr[]; };
layout(set = 0, binding = 3) readonly buffer IdxBuf   { int   node_idx[]; };
layout(set = 0, binding = 4) readonly buffer FeatBuf  { int   feat_idx[]; };
layout(set = 0, binding = 5) writeonly buffer PartG   { float partG[]; };
layout(set = 0, binding = 6) writeonly buffer PartH   { float partH[]; };

layout(push_constant) uniform PC {
    int n_node;
    int n_feats;
    int F_tot;
    int stride;
    int n_chunks;
};

shared uint sG_u[257];
shared uint sH_u[257];

void atomicAddSharedG(int b, float v) {
    if (v == 0.0) return;
    uint expected = sG_u[b];
    while (true) {
        uint next = floatBitsToUint(uintBitsToFloat(expected) + v);
        uint prev = atomicCompSwap(sG_u[b], expected, next);
        if (prev == expected) break;
        expected = prev;
    }
}

void atomicAddSharedH(int b, float v) {
    if (v == 0.0) return;
    uint expected = sH_u[b];
    while (true) {
        uint next = floatBitsToUint(uintBitsToFloat(expected) + v);
        uint prev = atomicCompSwap(sH_u[b], expected, next);
        if (prev == expected) break;
        expected = prev;
    }
}

void main() {
    int chunk_id = int(gl_WorkGroupID.x);
    int f_pos = int(gl_WorkGroupID.y);
    int tid = int(gl_LocalInvocationID.x);
    if (f_pos >= n_feats || chunk_id >= n_chunks) return;

    for (int b = tid; b < stride; b += 256) {
        sG_u[b] = 0u;
        sH_u[b] = 0u;
    }
    barrier();

    int feat = feat_idx[f_pos];
    int chunk_size = (n_node + n_chunks - 1) / n_chunks;
    int start = chunk_id * chunk_size;
    int end = min(n_node, start + chunk_size);

    for (int k = start + tid; k < end; k += 256) {
        int row = node_idx[k];
        int b = B_mat[row * F_tot + feat];
        if (b >= 0 && b < stride) {
            atomicAddSharedG(b, G_arr[row]);
            atomicAddSharedH(b, H_arr[row]);
        }
    }
    barrier();

    for (int b = tid; b < stride; b += 256) {
        int out_i = (f_pos * n_chunks + chunk_id) * stride + b;
        partG[out_i] = uintBitsToFloat(sG_u[b]);
        partH[out_i] = uintBitsToFloat(sH_u[b]);
    }
}
"""

_GLSL_GBDT_HIST_REDUCE = """#version 450
layout(local_size_x = 256) in;

layout(set = 0, binding = 0) readonly buffer PartG  { float partG[]; };
layout(set = 0, binding = 1) readonly buffer PartH  { float partH[]; };
layout(set = 0, binding = 2) writeonly buffer OutG  { float outG[]; };
layout(set = 0, binding = 3) writeonly buffer OutH  { float outH[]; };

layout(push_constant) uniform PC {
    int n_feats;
    int n_chunks;
    int stride;
};

void main() {
    int f_pos = int(gl_WorkGroupID.x);
    int tid = int(gl_LocalInvocationID.x);
    if (f_pos >= n_feats) return;

    for (int b = tid; b < stride; b += 256) {
        float sg = 0.0;
        float sh = 0.0;
        for (int c = 0; c < n_chunks; ++c) {
            int idx = (f_pos * n_chunks + c) * stride + b;
            sg += partG[idx];
            sh += partH[idx];
        }
        int o = f_pos * stride + b;
        outG[o] = sg;
        outH[o] = sh;
    }
}
"""

_SPV_CACHE: Dict[str, bytes] = {}


def _get_spv(name: str, glsl: str) -> bytes:
    spv = _SPV_CACHE.get(name)
    if spv is None:
        spv = _compile_glsl_to_spirv(glsl)
        _SPV_CACHE[name] = spv
    return spv


def prebin_features(X_np: np.ndarray, edges: List[np.ndarray], max_bins: int) -> np.ndarray:
    """Bin float32 features ``(N, F)`` once into int32 bin indices with ``NaN -> max_bins``."""
    n, d = X_np.shape
    B = np.empty((n, d), dtype=np.int32)
    nan_bin = int(max_bins)
    for j in range(d):
        th = edges[j]
        col = X_np[:, j]
        is_nan = np.isnan(col)
        if len(th) == 0:
            binned = np.zeros(n, dtype=np.int32)
        else:
            safe_col = np.where(is_nan, np.float32(0.0), col) if np.any(is_nan) else col
            binned = np.searchsorted(th, safe_col, side="left").astype(np.int32)
        if np.any(is_nan):
            binned[is_nan] = nan_bin
        B[:, j] = binned
    return np.ascontiguousarray(B, dtype=np.int32)


def build_node_histograms(
    B_gpu: Optional[vnp.ndarray],
    B_np: np.ndarray,
    g_gpu: Optional[vnp.ndarray],
    h_gpu: Optional[vnp.ndarray],
    g_np: np.ndarray,
    h_np: np.ndarray,
    node_idx_np: np.ndarray,
    feats_np: np.ndarray,
    max_bins: int,
    *,
    use_gpu: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ``(G_hist, H_hist)`` of shape ``(len(feats_np), max_bins + 1)`` in float64.

    Column ``max_bins`` stores the gradient/Hessian sums for missing (``NaN``) entries.
    Uses the SPIR-V shared-memory histogram shader for ``len(node_idx_np) >= 256``
    when Vulkan is available and ``max_bins <= 256``; otherwise uses fast pre-binned CPU ``bincount``.
    """
    n_node = int(len(node_idx_np))
    n_feats = int(len(feats_np))
    f_tot = int(B_np.shape[1])
    stride = int(max_bins) + 1

    if n_node == 0 or n_feats == 0:
        z = np.zeros((n_feats, stride), dtype=np.float64)
        return z, z.copy()

    if (
        use_gpu
        and vnp.is_vulkan_available()
        and B_gpu is not None
        and g_gpu is not None
        and h_gpu is not None
        and n_node >= 256
        and max_bins <= 256
    ):
        idx_i32 = np.ascontiguousarray(node_idx_np, dtype=np.int32)
        feats_i32 = np.ascontiguousarray(feats_np, dtype=np.int32)
        idx_gpu = vnp.array(idx_i32, dtype=np.int32)
        feats_gpu = vnp.array(feats_i32, dtype=np.int32)

        n_chunks = min(16, max(1, (n_node + 2047) // 2048))
        part_g = vnp.ndarray._empty_uninit((n_feats, n_chunks, stride), np.float32)
        part_h = vnp.ndarray._empty_uninit((n_feats, n_chunks, stride), np.float32)

        spv_chunk = _get_spv("gbdt_hist_chunk", _GLSL_GBDT_HIST_CHUNK)
        pc_chunk = struct.pack("<iiiii", n_node, n_feats, f_tot, stride, n_chunks)
        bufs_chunk = [B_gpu, g_gpu, h_gpu, idx_gpu, feats_gpu, part_g, part_h]
        dispatch_spv_gpu(
            spv_chunk,
            bufs_chunk,
            pc_chunk,
            (n_chunks, n_feats, 1),
            offsets=[b._offset for b in bufs_chunk],
        )

        if n_chunks == 1:
            out_g = part_g.reshape((n_feats, stride))
            out_h = part_h.reshape((n_feats, stride))
        else:
            out_g = vnp.ndarray._empty_uninit((n_feats, stride), np.float32)
            out_h = vnp.ndarray._empty_uninit((n_feats, stride), np.float32)
            spv_red = _get_spv("gbdt_hist_reduce", _GLSL_GBDT_HIST_REDUCE)
            pc_red = struct.pack("<iii", n_feats, n_chunks, stride)
            bufs_red = [part_g, part_h, out_g, out_h]
            dispatch_spv_gpu(
                spv_red,
                bufs_red,
                pc_red,
                (n_feats, 1, 1),
                offsets=[b._offset for b in bufs_red],
            )

        return out_g.to_numpy().astype(np.float64), out_h.to_numpy().astype(np.float64)

    # Fast pre-binned CPU path for small leaf nodes (< 256 rows) or use_gpu=False
    gs = g_np[node_idx_np]
    hs = h_np[node_idx_np]
    B_sub = B_np[node_idx_np]
    G_all = np.zeros((n_feats, stride), dtype=np.float64)
    H_all = np.zeros((n_feats, stride), dtype=np.float64)
    for k, feat in enumerate(feats_np):
        col_bins = B_sub[:, int(feat)]
        G_all[k] = np.bincount(col_bins, weights=gs, minlength=stride)
        H_all[k] = np.bincount(col_bins, weights=hs, minlength=stride)
    return G_all, H_all
