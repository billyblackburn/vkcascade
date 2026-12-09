"""vktensors.functional: Differentiable Vulkan GPU activations, losses, conv2d, pooling, & attention."""

from __future__ import annotations

import math
from typing import Optional

import numpy as _np
import vknumbers as vnp

from .tensor import Tensor, _to_vnp, is_grad_enabled


def relu(x: Tensor) -> Tensor:
    return x.relu()


def gelu(x: Tensor) -> Tensor:
    return x.gelu()


def silu(x: Tensor) -> Tensor:
    return x.silu()


def sigmoid(x: Tensor) -> Tensor:
    return x.sigmoid()


def tanh(x: Tensor) -> Tensor:
    return x.tanh()


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    return x.softmax(axis=axis)


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    return x.log_softmax(axis=axis)


def dropout(x: Tensor, p: float = 0.1, training: bool = True, seed: Optional[int] = None) -> Tensor:
    if not training or p <= 0.0:
        return x
    rng = _np.random.default_rng(seed) if seed is not None else _np.random.default_rng()
    keep = (rng.uniform(0.0, 1.0, size=x.shape) >= p).astype(_np.float32) * (1.0 / (1.0 - p))
    return x * Tensor(keep, requires_grad=False)


def swiglu(gate: Tensor, up: Tensor) -> Tensor:
    """Fused single-pass Vulkan SPIR-V SwiGLU activation: ``silu(gate) * up``."""
    from ._kernels import fused_swiglu_bwd, fused_swiglu_fwd

    out_data = fused_swiglu_fwd(gate.data, up.data)
    req = is_grad_enabled() and (gate.requires_grad or up.requires_grad)

    def _bw(g: vnp.ndarray) -> None:
        dg, du = fused_swiglu_bwd(gate.data, up.data, g)
        if gate.requires_grad:
            gate._accum_grad(dg)
        if up.requires_grad:
            up._accum_grad(du)

    return Tensor(out_data, requires_grad=req, dtype=None, _parents=(gate, up) if req else (), _backward=_bw if req else None)


def rms_norm(
    x: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    """Fused Vulkan SPIR-V Root Mean Square Layer Normalization."""
    from ._kernels import fused_rmsnorm_bwd, fused_rmsnorm_fwd

    y_data, inv_rms = fused_rmsnorm_fwd(x.data, weight.data, eps=eps)
    req = is_grad_enabled() and (x.requires_grad or weight.requires_grad)

    def _bw(g: vnp.ndarray) -> None:
        dx, dw = fused_rmsnorm_bwd(
            x.data, weight.data, inv_rms, g,
            need_dx=x.requires_grad,
            need_dw=weight.requires_grad,
        )
        if dx is not None:
            x._accum_grad(dx)
        if dw is not None:
            weight._accum_grad(dw)

    return Tensor(y_data, requires_grad=req, dtype=None, _parents=(x, weight) if req else (), _backward=_bw if req else None)


def layer_norm(
    x: Tensor,
    weight: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    eps: float = 1e-5,
) -> Tensor:
    """Fused Vulkan SPIR-V Layer Normalization over the last dimension."""
    from ._kernels import fused_layernorm_bwd, fused_layernorm_fwd

    w_data = weight.data if weight is not None else None
    b_data = bias.data if bias is not None else None
    y_data, mean, inv_std = fused_layernorm_fwd(x.data, w_data, b_data, eps=eps)

    req_w = weight is not None and weight.requires_grad
    req_b = bias is not None and bias.requires_grad
    req = is_grad_enabled() and (x.requires_grad or req_w or req_b)

    parents = [x]
    if weight is not None:
        parents.append(weight)
    if bias is not None:
        parents.append(bias)

    def _bw(g: vnp.ndarray) -> None:
        dx, dw, db = fused_layernorm_bwd(
            x.data, w_data, mean, inv_std, g,
            need_dx=x.requires_grad,
            need_dw=req_w,
            need_db=req_b,
        )
        if dx is not None:
            x._accum_grad(dx)
        if dw is not None and weight is not None:
            weight._accum_grad(dw)
        if db is not None and bias is not None:
            bias._accum_grad(db)

    return Tensor(y_data, requires_grad=req, dtype=None, _parents=tuple(parents) if req else (), _backward=_bw if req else None)


def embedding(indices, weight: Tensor) -> Tensor:
    """Differentiable embedding lookup ``weight[indices]`` on Vulkan GPU (100% zero-copy SPIR-V backward)."""
    if isinstance(indices, vnp.ndarray) and indices.dtype == _np.int32:
        idx_shape = indices.shape
        idx_gpu = indices.ravel().contiguous()
    elif isinstance(indices, Tensor) and indices.data.dtype == _np.int32:
        idx_shape = indices.shape
        idx_gpu = indices.data.ravel().contiguous()
    else:
        idx_np = _np.asarray(indices.to_numpy() if isinstance(indices, (Tensor, vnp.ndarray)) else indices, dtype=_np.int32)
        idx_shape = idx_np.shape
        idx_gpu = vnp.array(idx_np.ravel(), dtype=_np.int32)

    out_shape = idx_shape + (weight.shape[1],)
    if vnp.is_vulkan_available() and weight.data.dtype == _np.float32:
        from ._kernels import fused_embedding_forward
        out_data = fused_embedding_forward(weight.data, idx_gpu, out_shape)
    else:
        out_data = vnp.take(weight.data, idx_gpu, axis=0).reshape(out_shape)

    req = is_grad_enabled() and weight.requires_grad

    def _bw(g: vnp.ndarray) -> None:
        if vnp.is_vulkan_available():
            from ._kernels import fused_embedding_backward
            dw = fused_embedding_backward(g, idx_gpu, weight.shape[0], weight.shape[1])
            weight._accum_grad(dw)
        else:
            g_np = g.to_numpy().reshape(-1, weight.shape[1])
            dw = _np.zeros(weight.shape, dtype=_np.float32)
            _np.add.at(dw, idx_gpu.to_numpy(), g_np)
            weight._accum_grad(vnp.array(dw, dtype=_np.float32))

    return Tensor(out_data, requires_grad=req, dtype=None, _parents=(weight,) if req else (), _backward=_bw if req else None)


def mse_loss(pred: Tensor, target) -> Tensor:
    t = target if isinstance(target, Tensor) else Tensor(target, requires_grad=False)
    x, y = pred.data, t.data
    with vnp.fuse():
        diff = x - y
        loss_val = vnp.mean(diff * diff)
    req = is_grad_enabled() and (pred.requires_grad or t.requires_grad)

    def _bw(g: vnp.ndarray) -> None:
        scale = 2.0 / float(x.size)
        if pred.requires_grad:
            with vnp.fuse():
                gx = (x - y) * scale * g
            pred._accum_grad(gx)
        if t.requires_grad:
            with vnp.fuse():
                gy = (y - x) * scale * g
            t._accum_grad(gy)

    parents = tuple(p for p in (pred, t) if p.requires_grad) if req else ()
    return Tensor(loss_val, requires_grad=req, dtype=None, _parents=parents, _backward=_bw if req else None)


def binary_cross_entropy_with_logits(logits: Tensor, target) -> Tensor:
    """Numerically stable BCE-with-logits loss on Vulkan GPU (fused single-pass SPIR-V)."""
    t = target if isinstance(target, Tensor) else Tensor(target, requires_grad=False)
    # max(x, 0) - x * y + log(1 + exp(-|x|))
    x = logits.data
    y = t.data
    with vnp.fuse():
        pos = vnp.maximum(x, 0.0)
        abs_x = vnp.abs(x)
        loss_el = pos - x * y + vnp.log(1.0 + vnp.exp(-abs_x))
        loss_val = vnp.mean(loss_el)
    req = is_grad_enabled() and logits.requires_grad

    def _bw(g: vnp.ndarray) -> None:
        inv_n = 1.0 / float(x.size)
        with vnp.fuse():
            sig = 1.0 / (1.0 + vnp.exp(-vnp.clip(x, -30.0, 30.0)))
            grad_x = ((sig - y) * inv_n) * g
        logits._accum_grad(grad_x)

    return Tensor(loss_val, requires_grad=req, dtype=None, _parents=(logits,) if req else (), _backward=_bw if req else None)


def cross_entropy(logits: Tensor, targets) -> Tensor:
    """Single-pass fused Vulkan SPIR-V multi-class cross-entropy loss.

    Parameters
    ----------
    logits : Tensor of shape (N, C) or (..., C)
    targets : int32/int64 class indices of shape (N,) or (...)
    """
    from ._kernels import fused_cross_entropy

    if isinstance(targets, vnp.ndarray) and targets.dtype == _np.int32:
        tgt_gpu = targets.ravel().contiguous()
    elif isinstance(targets, Tensor) and targets.data.dtype == _np.int32:
        tgt_gpu = targets.data.ravel().contiguous()
    else:
        tgt_np = _np.asarray(
            targets.to_numpy() if isinstance(targets, (Tensor, vnp.ndarray)) else targets,
            dtype=_np.int32,
        ).ravel()
        tgt_gpu = vnp.array(tgt_np, dtype=_np.int32)

    req = is_grad_enabled() and logits.requires_grad
    loss_val, dlogits = fused_cross_entropy(logits.data, tgt_gpu, compute_grad=req)

    def _bw(g: vnp.ndarray) -> None:
        assert dlogits is not None
        from .tensor import _UNIT_SCALAR_F32
        if g is _UNIT_SCALAR_F32:
            logits._accum_grad(dlogits)
        else:
            logits._accum_grad(dlogits * g)

    return Tensor(loss_val, requires_grad=req, dtype=None, _parents=(logits,) if req else (), _backward=_bw if req else None)


def apply_rotary_pos_emb(x: Tensor, *, start_pos: int = 0, theta: float = 10000.0) -> Tensor:
    """Single-pass Vulkan SPIR-V Rotary Positional Embeddings (RoPE) on ``(B, H, T, D)``."""
    from ._kernels import fused_rope

    out_data = fused_rope(x.data, start_pos=start_pos, theta=theta, inverse=False)
    req = is_grad_enabled() and x.requires_grad

    def _bw(g: vnp.ndarray) -> None:
        x._accum_grad(fused_rope(g, start_pos=start_pos, theta=theta, inverse=True))

    return Tensor(out_data, requires_grad=req, dtype=None, _parents=(x,) if req else (), _backward=_bw if req else None)


_CAUSAL_MASK_CACHE: dict = {}


def _reset_causal_mask_cache() -> None:
    _CAUSAL_MASK_CACHE.clear()


from vknumbers._backend import register_device_reset_hook as _register_device_reset_hook  # noqa: E402

_register_device_reset_hook(_reset_causal_mask_cache)


def scaled_dot_product_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    is_causal: bool = False,
) -> Tensor:
    """Scaled dot-product attention ``softmax((Q @ K^T) / sqrt(d_k)) @ V`` on Vulkan GPU.

    Uses direct SPIR-V FlashAttention (O(1) attention VRAM, zero ggml flush) for 4D
    float32 ``(B, H, T, D)`` with ``D <= 128``.
    """
    if (
        q.ndim == 4
        and k.ndim == 4
        and v.ndim == 4
        and q.data.dtype == _np.float32
        and k.data.dtype == _np.float32
        and v.data.dtype == _np.float32
        and q.shape[-1] <= 128
    ):
        from ._kernels import fused_sdpa_bwd, fused_sdpa_fwd

        out_data, lse = fused_sdpa_fwd(q.data, k.data, v.data, is_causal=is_causal)
        req = is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
        parents = []
        if req:
            if q.requires_grad:
                parents.append(q)
            if k.requires_grad:
                parents.append(k)
            if v.requires_grad:
                parents.append(v)

        def _bw(g: vnp.ndarray) -> None:
            dq, dk, dv = fused_sdpa_bwd(
                q.data, k.data, v.data, out_data, lse, g, is_causal=is_causal
            )
            if q.requires_grad:
                q._accum_grad(dq)
            if k.requires_grad:
                k._accum_grad(dk)
            if v.requires_grad:
                v._accum_grad(dv)

        return Tensor(out_data, requires_grad=req, dtype=None, _parents=tuple(parents), _backward=_bw if req else None)

    d_k = q.shape[-1]
    scale = 1.0 / math.sqrt(float(d_k))
    scores = (q @ k.transpose(-2, -1)) * scale
    if is_causal:
        t_q = scores.shape[-2]
        t_k = scores.shape[-1]
        if t_q > 1:
            # Diagonal offset (t_k - t_q + 1) supports both full prefill (t_q == t_k) and chunked KV-cache!
            m_key = (int(t_q), int(t_k))
            mask_gpu = _CAUSAL_MASK_CACHE.get(m_key)
            if mask_gpu is None:
                mask_np = _np.triu(_np.full((t_q, t_k), -1e9, dtype=_np.float32), k=(t_k - t_q + 1))
                mask_gpu = vnp.array(mask_np, dtype=_np.float32)
                _CAUSAL_MASK_CACHE[m_key] = mask_gpu
            scores = scores + Tensor(mask_gpu, requires_grad=False)
    attn = scores.softmax(axis=-1)
    return attn @ v


def _im2col(x_np: _np.ndarray, kh: int, kw: int, stride: int, padding: int):
    n, c, h, w = x_np.shape
    if padding > 0:
        xp = _np.pad(x_np, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant")
    else:
        xp = x_np
    oh = (h + 2 * padding - kh) // stride + 1
    ow = (w + 2 * padding - kw) // stride + 1
    # Strided view (zero-copy!) -> contiguous (N*oh*ow, C*kh*kw)
    s0, s1, s2, s3 = xp.strides
    cols = _np.lib.stride_tricks.as_strided(
        xp,
        shape=(n, oh, ow, c, kh, kw),
        strides=(s0, s2 * stride, s3 * stride, s1, s2, s3),
    )
    return _np.ascontiguousarray(cols.reshape(n * oh * ow, c * kh * kw), dtype=_np.float32), oh, ow


def _col2im(dcols_np: _np.ndarray, x_shape, kh: int, kw: int, stride: int, padding: int, oh: int, ow: int) -> _np.ndarray:
    n, c, h, w = x_shape
    hp, wp = h + 2 * padding, w + 2 * padding
    dxp = _np.zeros((n, c, hp, wp), dtype=_np.float32)
    dc = dcols_np.reshape(n, oh, ow, c, kh, kw).transpose(0, 3, 4, 5, 1, 2)  # (N, C, kh, kw, oh, ow)
    for i in range(kh):
        i_max = i + stride * oh
        for j in range(kw):
            j_max = j + stride * ow
            dxp[:, :, i:i_max:stride, j:j_max:stride] += dc[:, :, i, j, :, :]
    if padding > 0:
        return _np.ascontiguousarray(dxp[:, :, padding:-padding, padding:-padding])
    return dxp


def conv2d(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    *,
    stride: int = 1,
    padding: int = 0,
) -> Tensor:
    """2D Convolution via 100% VRAM SPIR-V ``im2col``/``col2im`` + direct SPIR-V GEMM (zero ggml flush)."""
    from ._kernels import (
        fused_col2im,
        fused_gemm_spv,
        fused_im2col,
        fused_nchw_to_nhwc,
        fused_nhwc_to_nchw,
        fused_sum_rows,
    )

    n, c_in, h, w = x.shape
    c_out, c_in_w, kh, kw = weight.shape
    assert c_in == c_in_w, f"Expected {c_in_w} input channels, got {c_in}"

    cols_gpu, oh, ow = fused_im2col(x.data, kh, kw, stride, padding)  # (N*oh*ow, C_in*kh*kw)
    w_mat = weight.data.contiguous().reshape(c_out, c_in * kh * kw)   # (C_out, K)

    out_2d = fused_gemm_spv(cols_gpu, w_mat, trans_a=False, trans_b=True, bias=bias.data if bias is not None else None)
    out_4d = fused_nhwc_to_nchw(out_2d, n, c_out, oh, ow)
    req = is_grad_enabled() and (x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad))

    parents = [x, weight] + ([bias] if bias is not None else [])

    def _bw(g: vnp.ndarray) -> None:
        g2d = fused_nchw_to_nhwc(g, n, c_out, oh, ow)
        if bias is not None and bias.requires_grad:
            bias._accum_grad(fused_sum_rows(g2d))
        if weight.requires_grad:
            dw = fused_gemm_spv(g2d, cols_gpu, trans_a=True, trans_b=False).reshape(c_out, c_in, kh, kw)
            weight._accum_grad(dw)
        if x.requires_grad:
            dcols_gpu = fused_gemm_spv(g2d, w_mat, trans_a=False, trans_b=False)
            dx_gpu = fused_col2im(dcols_gpu, (n, c_in, h, w), kh, kw, stride, padding, oh, ow)
            x._accum_grad(dx_gpu)

    return Tensor(out_4d, requires_grad=req, dtype=None, _parents=tuple(parents) if req else (), _backward=_bw if req else None)


def conv1d(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    *,
    stride: int = 1,
    padding: int = 0,
) -> Tensor:
    """1D Convolution ``(N, C_in, L) -> (N, C_out, L_out)`` in 100% Vulkan SPIR-V (zero ggml flush)."""
    from ._kernels import (
        fused_col2im,
        fused_gemm_spv,
        fused_im2col,
        fused_nchw_to_nhwc,
        fused_nhwc_to_nchw,
        fused_sum_rows,
    )

    n, c_in, length = x.shape
    c_out, c_in_w, k = weight.shape
    assert c_in == c_in_w, f"Expected {c_in_w} input channels, got {c_in}"

    pad = int(padding)
    st = int(stride)
    x_data = vnp.pad(x.data, ((0, 0), (0, 0), (pad, pad))) if pad > 0 else x.data
    l_pad = length + 2 * pad
    x_4d = x_data.contiguous().reshape(n, c_in, 1, l_pad)

    cols_gpu, oh, ow = fused_im2col(x_4d, 1, k, st, 0)  # oh == 1, ow == L_out
    w_mat = weight.data.contiguous().reshape(c_out, c_in * k)

    out_2d = fused_gemm_spv(cols_gpu, w_mat, trans_a=False, trans_b=True, bias=bias.data if bias is not None else None)
    out_3d = fused_nhwc_to_nchw(out_2d, n, c_out, 1, ow).reshape(n, c_out, ow)
    req = is_grad_enabled() and (x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad))
    parents = [x, weight] + ([bias] if bias is not None else [])

    def _bw(g: vnp.ndarray) -> None:
        g2d = fused_nchw_to_nhwc(g.contiguous().reshape(n, c_out, 1, ow), n, c_out, 1, ow)
        if bias is not None and bias.requires_grad:
            bias._accum_grad(fused_sum_rows(g2d))
        if weight.requires_grad:
            dw = fused_gemm_spv(g2d, cols_gpu, trans_a=True, trans_b=False).reshape(c_out, c_in, k)
            weight._accum_grad(dw)
        if x.requires_grad:
            dcols_gpu = fused_gemm_spv(g2d, w_mat, trans_a=False, trans_b=False)
            dx_4d = fused_col2im(dcols_gpu, (n, c_in, 1, l_pad), 1, k, st, 0, oh, ow)
            dx_3d = dx_4d.reshape(n, c_in, l_pad)
            if pad > 0:
                dx_3d = dx_3d[:, :, pad : pad + length].contiguous()
            x._accum_grad(dx_3d)

    return Tensor(out_3d, requires_grad=req, dtype=None, _parents=tuple(parents) if req else (), _backward=_bw if req else None)


def max_pool2d(x: Tensor, kernel_size: int = 2, stride: Optional[int] = None) -> Tensor:
    """2D Max Pooling via 100% VRAM SPIR-V forward + gather-based exact argmax backward."""
    from ._kernels import fused_max_pool2d_bwd, fused_max_pool2d_fwd

    k = int(kernel_size)
    st = int(stride) if stride is not None else k
    x_shape = x.shape
    out_gpu, argmax_gpu, oh, ow = fused_max_pool2d_fwd(x.data, kernel_size=k, stride=st)
    req = is_grad_enabled() and x.requires_grad

    def _bw(g: vnp.ndarray) -> None:
        dx_gpu = fused_max_pool2d_bwd(g, argmax_gpu, x_shape, k, st, oh, ow)
        x._accum_grad(dx_gpu)

    return Tensor(out_gpu, requires_grad=req, dtype=None, _parents=(x,) if req else (), _backward=_bw if req else None)
