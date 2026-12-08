"""vknumbers._cusolver: cuSOLVER-style Pure-VRAM Vulkan GPU Dense Linear Algebra.

Combines zero-copy Vulkan SPIR-V panel kernels with Level-3 BLAS (``matmul`` +
``solve_triangular``) so dense decompositions stay 100% in GPU VRAM:

- Blocked Right-Looking GPU Cholesky (``potrf``) + ``cholesky_solve``
- Blocked Level-3 BLAS GPU QR with 2-pass re-orthogonalization (``geqrf``)
- Blocked GPU LU with partial pivoting (``getrf``) -> ``solve``, ``inv``, ``det``, ``slogdet``
- Zero-copy Vulkan SPIR-V Cyclic/Tournament Jacobi ``eigh``
- GPU ``svd`` and Halko-Martinsson-Tropp randomized GPU ``svd_lowrank``
"""

from __future__ import annotations

import struct
from typing import Dict, Optional, Tuple

import numpy as _np

from ._backend import dispatch_spv_gpu
from .creation import arange, eye, full, tril, triu, zeros
from .kernel import _compile_glsl_to_spirv
from .ndarray import ndarray
from .ops import (
    abs as vk_abs,
    add,
    clip,
    log as vk_log,
    matmul,
    maximum,
    sqrt,
    subtract,
    sum as vk_sum,
    take,
)

_SPV_CACHE: Dict[str, bytes] = {}


def _get_spv(name: str, src: str) -> bytes:
    spv = _SPV_CACHE.get(name)
    if spv is None:
        spv = _compile_glsl_to_spirv(src)
        _SPV_CACHE[name] = spv
    return spv


# ----------------------------------------------------------------------
# Zero-Copy SPIR-V Submatrix Block Helpers (extract / insert / sub-insert)
# ----------------------------------------------------------------------

_GLSL_BLOCK_EXTRACT = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Src { float src[]; };
layout(set = 0, binding = 1) writeonly buffer Dst { float dst[]; };
layout(push_constant) uniform PC {
    int src_cols;
    int r0;
    int c0;
    int rows;
    int cols;
} pc;
void main() {
    int tid = int(gl_GlobalInvocationID.x);
    int total = pc.rows * pc.cols;
    if (tid >= total) return;
    int r = tid / pc.cols;
    int c = tid - r * pc.cols;
    dst[tid] = src[(pc.r0 + r) * pc.src_cols + (pc.c0 + c)];
}
"""

_GLSL_BLOCK_WRITE = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Src { float src[]; };
layout(set = 0, binding = 1) buffer Dst { float dst[]; };
layout(push_constant) uniform PC {
    int dst_cols;
    int r0;
    int c0;
    int rows;
    int cols;
    int mode; // 0 = overwrite, 1 = subtract (dst -= src), 2 = add (dst += src)
} pc;
void main() {
    int tid = int(gl_GlobalInvocationID.x);
    int total = pc.rows * pc.cols;
    if (tid >= total) return;
    int r = tid / pc.cols;
    int c = tid - r * pc.cols;
    int d_idx = (pc.r0 + r) * pc.dst_cols + (pc.c0 + c);
    float v = src[tid];
    if (pc.mode == 0) {
        dst[d_idx] = v;
    } else if (pc.mode == 1) {
        dst[d_idx] -= v;
    } else {
        dst[d_idx] += v;
    }
}
"""


def _extract_block(A: ndarray, r0: int, r1: int, c0: int, c1: int) -> ndarray:
    rows, cols = r1 - r0, c1 - c0
    out = ndarray._empty_uninit((rows, cols), _np.float32)
    total = rows * cols
    if total > 0:
        spv = _get_spv("blk_ext", _GLSL_BLOCK_EXTRACT)
        pc = struct.pack("<iiiii", A.shape[1], r0, c0, rows, cols)
        dispatch_spv_gpu(spv, [A, out], pc, ((total + 255) // 256, 1, 1))
    return out


def _write_block(dst: ndarray, src: ndarray, r0: int, c0: int, mode: int = 0) -> None:
    rows, cols = src.shape[0], src.shape[1]
    total = rows * cols
    if total > 0:
        spv = _get_spv("blk_wr", _GLSL_BLOCK_WRITE)
        pc = struct.pack("<iiiiii", dst.shape[1], r0, c0, rows, cols, mode)
        dispatch_spv_gpu(spv, [src.contiguous(), dst], pc, ((total + 255) // 256, 1, 1))


# ----------------------------------------------------------------------
# 1. Blocked Right-Looking GPU Cholesky (potrf)
# ----------------------------------------------------------------------

_GLSL_PANEL_CHOLESKY = """#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer MatA { float A[]; };
layout(set = 0, binding = 1) buffer Info { int info[]; };
layout(push_constant) uniform PC { int n; } pc;
shared float diag_val;
void main() {
    int lid = int(gl_LocalInvocationID.x);
    int n = pc.n;
    if (lid == 0) info[0] = 0;
    barrier();
    for (int k = 0; k < n; ++k) {
        if (lid == 0) {
            float d = A[k * n + k];
            if (!(d > 0.0)) {
                info[0] = k + 1;
                diag_val = 1.0;
            } else {
                diag_val = sqrt(d);
                A[k * n + k] = diag_val;
            }
        }
        barrier();
        if (info[0] != 0) return;
        float inv_d = 1.0 / diag_val;
        if (lid > k && lid < n) {
            A[lid * n + k] *= inv_d;
        }
        barrier();
        // Trailing rank-1 update for column k on rows i > k
        if (lid > k && lid < n) {
            float lik = A[lid * n + k];
            for (int j = k + 1; j <= lid; ++j) {
                A[lid * n + j] -= lik * A[j * n + k];
            }
        }
        barrier();
    }
    // Zero strict upper triangle
    if (lid < n) {
        for (int j = lid + 1; j < n; ++j) {
            A[lid * n + j] = 0.0;
        }
    }
}
"""


_GLSL_TRSM_SMALL = """#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer MatA { float A[]; }; // (n, n)
layout(set = 0, binding = 1) buffer MatX          { float X[]; }; // (n, nrhs) in-place
layout(push_constant) uniform PC {
    int n;
    int nrhs;
    int lower;
    int unit_diag;
} pc;
void main() {
    int col = int(gl_GlobalInvocationID.x);
    if (col >= pc.nrhs) return;
    int n = pc.n;
    int nrhs = pc.nrhs;
    if (pc.lower != 0) {
        for (int i = 0; i < n; ++i) {
            float s = X[i * nrhs + col];
            for (int j = 0; j < i; ++j) {
                s -= A[i * n + j] * X[j * nrhs + col];
            }
            if (pc.unit_diag == 0) {
                s /= A[i * n + i];
            }
            X[i * nrhs + col] = s;
        }
    } else {
        for (int i = n - 1; i >= 0; --i) {
            float s = X[i * nrhs + col];
            for (int j = i + 1; j < n; ++j) {
                s -= A[i * n + j] * X[j * nrhs + col];
            }
            if (pc.unit_diag == 0) {
                s /= A[i * n + i];
            }
            X[i * nrhs + col] = s;
        }
    }
}
"""


def trsm_small_gpu(A: ndarray, B: ndarray, *, lower: bool = True, unit_diagonal: bool = False) -> ndarray:
    """Zero-copy Vulkan SPIR-V triangular solve A @ X = B (any lower/unit_diag, parallel across RHS cols)."""
    n = A.shape[0]
    squeeze_1d = B.ndim == 1
    X = B.reshape((n, 1)).contiguous().copy() if squeeze_1d else B.contiguous().copy()
    nrhs = X.shape[1]
    if n > 0 and nrhs > 0:
        spv = _get_spv("trsm_small", _GLSL_TRSM_SMALL)
        pc = struct.pack("<iiii", n, nrhs, 1 if lower else 0, 1 if unit_diagonal else 0)
        dispatch_spv_gpu(spv, [A.contiguous(), X], pc, ((nrhs + 63) // 64, 1, 1))
    return X.reshape((n,)) if squeeze_1d else X


def blocked_solve_triangular_gpu(
    A: ndarray,
    B: ndarray,
    solve_tri_small_fn=None,
    *,
    lower: bool = True,
    unit_diagonal: bool = False,
    nb: int = 64,
) -> ndarray:
    """Blocked Level-3 BLAS GPU triangular solve (trsm) for arbitrary N using SPIR-V panel + GEMM."""
    n = A.shape[0]
    if n <= nb:
        return trsm_small_gpu(A, B, lower=lower, unit_diagonal=unit_diagonal)
    squeeze_1d = B.ndim == 1
    X = B.reshape((n, 1)).contiguous().copy() if squeeze_1d else B.contiguous().copy()
    nrhs = X.shape[1]

    if lower:
        for k in range(0, n, nb):
            b = min(nb, n - k)
            A11 = _extract_block(A, k, k + b, k, k + b)
            Xk = _extract_block(X, k, k + b, 0, nrhs)
            Xk = trsm_small_gpu(A11, Xk, lower=True, unit_diagonal=unit_diagonal)
            _write_block(X, Xk, k, 0, mode=0)
            if k + b < n:
                A21 = _extract_block(A, k + b, n, k, k + b)
                upd = matmul(A21, Xk)
                _write_block(X, upd, k + b, 0, mode=1)
    else:
        starts = list(range(0, n, nb))
        for k in reversed(starts):
            b = min(nb, n - k)
            A11 = _extract_block(A, k, k + b, k, k + b)
            Xk = _extract_block(X, k, k + b, 0, nrhs)
            Xk = trsm_small_gpu(A11, Xk, lower=False, unit_diagonal=unit_diagonal)
            _write_block(X, Xk, k, 0, mode=0)
            if k > 0:
                A01 = _extract_block(A, 0, k, k, k + b)
                upd = matmul(A01, Xk)
                _write_block(X, upd, 0, 0, mode=1)

    return X.reshape((n,)) if squeeze_1d else X


def cholesky_gpu(A: ndarray, solve_tri_fn, nb: int = 64) -> ndarray:
    """Blocked right-looking GPU Cholesky factorization A = L @ L.T (100% in Vulkan VRAM)."""
    n = A.shape[0]
    L = A.contiguous().copy()
    info = zeros((1,), dtype=_np.int32)
    spv_chol = _get_spv("panel_chol", _GLSL_PANEL_CHOLESKY)

    for k in range(0, n, nb):
        b = min(nb, n - k)
        # 1. Factor diagonal block L11 in 1 Vulkan workgroup
        L11 = _extract_block(L, k, k + b, k, k + b)
        dispatch_spv_gpu(spv_chol, [L11, info], struct.pack("<i", b), (1, 1, 1))
        if int(info[0].item()) != 0:
            raise _np.linalg.LinAlgError("Matrix is not positive definite")
        _write_block(L, L11, k, k, mode=0)

        # 2. Sub-diagonal panel: L21 = solve_triangular(L11, A21.T, lower=True).T
        if k + b < n:
            A21 = _extract_block(L, k + b, n, k, k + b)
            L21 = solve_tri_fn(L11, A21.T.contiguous(), lower=True).T.contiguous()
            _write_block(L, L21, k + b, k, mode=0)

            # 3. Trailing Schur complement update via Level-3 BLAS GPU GEMM!
            upd = matmul(L21, L21.T)
            _write_block(L, upd, k + b, k + b, mode=1)

    return tril(L)


# ----------------------------------------------------------------------
# 2. Blocked Level-3 BLAS GPU QR (MGS2 panel + GEMM trailing update)
# ----------------------------------------------------------------------

_GLSL_PANEL_QR_MGS2 = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer MatQ { float Q[]; }; // (M, b) in-place
layout(set = 0, binding = 1) buffer MatR { float R[]; }; // (b, b) zero-initialized
layout(push_constant) uniform PC { int M; int b; } pc;
shared float sdata[256];

float dot_cols(int lid, int M, int b, int c1, int c2) {
    float acc = 0.0;
    for (int i = lid; i < M; i += 256) {
        acc += Q[i * b + c1] * Q[i * b + c2];
    }
    sdata[lid] = acc;
    barrier();
    for (int s = 128; s > 0; s >>= 1) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        barrier();
    }
    return sdata[0];
}

void main() {
    int lid = int(gl_LocalInvocationID.x);
    int M = pc.M;
    int b = pc.b;

    for (int j = 0; j < b; ++j) {
        // Two-pass Modified Gram-Schmidt for full float32 orthogonality
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < j; ++i) {
                float rij = dot_cols(lid, M, b, i, j);
                if (lid == 0) R[i * b + j] += rij;
                for (int r = lid; r < M; r += 256) {
                    Q[r * b + j] -= rij * Q[r * b + i];
                }
                barrier();
            }
        }
        float nrm2 = dot_cols(lid, M, b, j, j);
        float nrm = sqrt(max(nrm2, 0.0));
        if (lid == 0) R[j * b + j] = nrm;
        float inv_nrm = (nrm > 1e-12) ? (1.0 / nrm) : 0.0;
        for (int r = lid; r < M; r += 256) {
            Q[r * b + j] *= inv_nrm;
        }
        barrier();
    }
}
"""


def qr_gpu(A: ndarray, nb: int = 64) -> Tuple[ndarray, ndarray]:
    """Blocked Level-3 BLAS GPU reduced QR factorization A = Q @ R (M >= N, 100% in VRAM)."""
    m, n = A.shape
    Q = A.contiguous().copy()
    R = zeros((n, n), dtype=_np.float32)
    spv_qr = _get_spv("panel_qr_mgs2", _GLSL_PANEL_QR_MGS2)

    for k in range(0, n, nb):
        b = min(nb, n - k)
        # 1. Orthonormalize panel Q[:, k:k+b] in 1 Vulkan workgroup
        Q1 = _extract_block(Q, 0, m, k, k + b)
        R11 = zeros((b, b), dtype=_np.float32)
        dispatch_spv_gpu(spv_qr, [Q1, R11], struct.pack("<ii", m, b), (1, 1, 1))
        _write_block(Q, Q1, 0, k, mode=0)
        _write_block(R, R11, k, k, mode=0)

        # 2. Trailing block projection via Level-3 BLAS GEMM (2 passes for machine precision!)
        if k + b < n:
            A2 = _extract_block(Q, 0, m, k + b, n)
            Q1T = Q1.T.contiguous()
            R12 = matmul(Q1T, A2)
            A2 = subtract(A2, matmul(Q1, R12))
            # Re-orthogonalization pass
            dR = matmul(Q1T, A2)
            R12 = add(R12, dR)
            A2 = subtract(A2, matmul(Q1, dR))
            _write_block(R, R12, k, k + b, mode=0)
            _write_block(Q, A2, 0, k + b, mode=0)

    return Q, triu(R)


# ----------------------------------------------------------------------
# 3. Blocked GPU LU with Partial Pivoting (getrf) -> solve, inv, det, slogdet
# ----------------------------------------------------------------------

_GLSL_PANEL_LU = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer MatA { float A[]; };    // (N, N) in-place
layout(set = 0, binding = 1) buffer Piv  { int piv[]; };    // (N,) permutation indices
layout(set = 0, binding = 2) buffer Meta { int meta[]; };   // [0]=swap_count, [1]=singular_col
layout(push_constant) uniform PC { int N; int k0; int b; } pc;
shared float s_val[256];
shared int   s_idx[256];
shared int   piv_row;
shared float piv_val;

void main() {
    int lid = int(gl_LocalInvocationID.x);
    int N = pc.N;
    int k0 = pc.k0;
    int b = pc.b;

    for (int j = 0; j < b; ++j) {
        int col = k0 + j;

        // 1. Parallel argmax |A[r, col]| for r in [col, N)
        float best_v = -1.0;
        int best_r = col;
        for (int r = col + lid; r < N; r += 256) {
            float av = abs(A[r * N + col]);
            if (av > best_v) {
                best_v = av;
                best_r = r;
            }
        }
        s_val[lid] = best_v;
        s_idx[lid] = best_r;
        barrier();
        for (int s = 128; s > 0; s >>= 1) {
            if (lid < s) {
                if (s_val[lid + s] > s_val[lid]) {
                    s_val[lid] = s_val[lid + s];
                    s_idx[lid] = s_idx[lid + s];
                }
            }
            barrier();
        }
        if (lid == 0) {
            piv_row = s_idx[0];
            if (piv_row != col) {
                int tmp = piv[col];
                piv[col] = piv[piv_row];
                piv[piv_row] = tmp;
                meta[0] += 1;
            }
        }
        barrier();

        // 2. Swap entire rows col <-> piv_row across all N columns in parallel
        int pr = piv_row;
        if (pr != col) {
            for (int c = lid; c < N; c += 256) {
                float t = A[col * N + c];
                A[col * N + c] = A[pr * N + c];
                A[pr * N + c] = t;
            }
            barrier();
        }

        if (lid == 0) {
            piv_val = A[col * N + col];
            if (abs(piv_val) < 1e-12) {
                meta[1] = col + 1;
            }
        }
        barrier();
        if (abs(piv_val) < 1e-12) return;

        // 3. Scale multipliers below diagonal in column `col`
        float inv_p = 1.0 / piv_val;
        for (int r = col + 1 + lid; r < N; r += 256) {
            A[r * N + col] *= inv_p;
        }
        barrier();

        // 4. Rank-1 update within remaining panel columns (col+1 .. k0+b-1)
        int col_end = k0 + b;
        for (int r = col + 1 + lid; r < N; r += 256) {
            float l_rc = A[r * N + col];
            for (int c = col + 1; c < col_end; ++c) {
                A[r * N + c] -= l_rc * A[col * N + c];
            }
        }
        barrier();
    }
}
"""


def lu_factor_gpu(A: ndarray, solve_tri_fn, nb: int = 64) -> Tuple[ndarray, ndarray, int, int]:
    """Blocked GPU LU factorization with partial pivoting: P @ A = L @ U (100% in VRAM).

    Returns ``(LU, piv, swap_count, singular_col)`` where ``L = tril(LU, -1) + I`` and ``U = triu(LU)``.
    """
    n = A.shape[0]
    LU = A.contiguous().copy()
    piv = arange(0, n, 1, dtype=_np.int32)
    meta = zeros((2,), dtype=_np.int32)  # [swap_count, singular_col]
    spv_lu = _get_spv("panel_lu", _GLSL_PANEL_LU)

    for k in range(0, n, nb):
        b = min(nb, n - k)
        # 1. Factor panel A[k:, k:k+b] with partial pivoting & full-row swaps in VRAM
        dispatch_spv_gpu(spv_lu, [LU, piv, meta], struct.pack("<iii", n, k, b), (1, 1, 1))

        if k + b < n:
            # 2. Solve U12 = solve_triangular(L11, A12, lower=True, unit_diagonal=True)
            L11 = _extract_block(LU, k, k + b, k, k + b)
            A12 = _extract_block(LU, k, k + b, k + b, n)
            U12 = solve_tri_fn(L11, A12, lower=True, unit_diagonal=True)
            _write_block(LU, U12, k, k + b, mode=0)

            # 3. Trailing Schur complement via Level-3 BLAS GPU GEMM!
            L21 = _extract_block(LU, k + b, n, k, k + b)
            upd = matmul(L21, U12)
            _write_block(LU, upd, k + b, k + b, mode=1)

    m_np = meta.to_numpy()
    return LU, piv, int(m_np[0]), int(m_np[1])


def solve_gpu(A: ndarray, B: ndarray, solve_tri_fn) -> ndarray:
    """Solve general linear system A @ X = B on Vulkan GPU via blocked LU with partial pivoting."""
    LU, piv, _, singular_col = lu_factor_gpu(A, solve_tri_fn)
    if singular_col != 0:
        raise _np.linalg.LinAlgError("Singular matrix")
    squeeze_1d = B.ndim == 1
    B2 = B.reshape((B.shape[0], 1)) if squeeze_1d else B
    PB = take(B2.contiguous(), piv, axis=0)
    Y = solve_tri_fn(LU, PB, lower=True, unit_diagonal=True)
    X = solve_tri_fn(LU, Y, lower=False, unit_diagonal=False)
    return X.reshape((X.shape[0],)) if squeeze_1d else X


def slogdet_gpu(A: ndarray, solve_tri_fn) -> Tuple[ndarray, ndarray]:
    """Compute (sign, logabsdet) on Vulkan GPU via blocked LU factorization."""
    LU, _, swaps, singular_col = lu_factor_gpu(A, solve_tri_fn)
    if singular_col != 0:
        return full((), 0.0, dtype=_np.float32), full((), float("-inf"), dtype=_np.float32)
    # Extract diagonal on GPU via SPIR-V or stride
    diag_u = _extract_diag(LU)
    neg_count = int(vk_sum((diag_u < 0.0).astype(_np.float32)).item())
    sign_val = -1.0 if ((swaps + neg_count) % 2 == 1) else 1.0
    logabs = vk_sum(vk_log(maximum(vk_abs(diag_u), 1e-38)))
    return full((), sign_val, dtype=_np.float32), logabs.reshape(())


_GLSL_EXTRACT_DIAG = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Mat { float A[]; };
layout(set = 0, binding = 1) writeonly buffer Out { float d[]; };
layout(push_constant) uniform PC { int n; } pc;
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i < pc.n) d[i] = A[i * pc.n + i];
}
"""


def _extract_diag(A: ndarray) -> ndarray:
    n = A.shape[0]
    out = ndarray._empty_uninit((n,), _np.float32)
    spv = _get_spv("ext_diag", _GLSL_EXTRACT_DIAG)
    dispatch_spv_gpu(spv, [A.contiguous(), out], struct.pack("<i", n), ((n + 255) // 256, 1, 1))
    return out


# ----------------------------------------------------------------------
# 4. Zero-Copy Vulkan SPIR-V Cyclic Jacobi Eigensolver (eigh) & GPU SVD
# ----------------------------------------------------------------------

_GLSL_JACOBI_EIGH = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer MatA { float A[]; }; // symmetric (N, N) -> diagonalized
layout(set = 0, binding = 1) buffer MatV { float V[]; }; // (N, N) eigenvectors (init to I)
layout(push_constant) uniform PC { int n; int max_sweeps; } pc;
shared float s_c;
shared float s_s;
shared int   s_do_rot;

void main() {
    int lid = int(gl_LocalInvocationID.x);
    int n = pc.n;

    for (int sweep = 0; sweep < pc.max_sweeps; ++sweep) {
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                if (lid == 0) {
                    float apq = A[p * n + q];
                    if (abs(apq) > 1e-7) {
                        float app = A[p * n + p];
                        float aqq = A[q * n + q];
                        float tau = (aqq - app) / (2.0 * apq);
                        float t = (tau >= 0.0)
                            ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                            : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                        float c = 1.0 / sqrt(1.0 + t * t);
                        s_c = c;
                        s_s = t * c;
                        s_do_rot = 1;
                    } else {
                        s_do_rot = 0;
                    }
                }
                barrier();
                int do_rot = s_do_rot;
                float c = s_c;
                float s = s_s;
                barrier();
                if (do_rot == 0) continue;

                // Update rows/cols of symmetric A in parallel
                for (int r = lid; r < n; r += 256) {
                    if (r != p && r != q) {
                        float arp = A[r * n + p];
                        float arq = A[r * n + q];
                        float nrp = c * arp - s * arq;
                        float nrq = s * arp + c * arq;
                        A[r * n + p] = nrp;
                        A[p * n + r] = nrp;
                        A[r * n + q] = nrq;
                        A[q * n + r] = nrq;
                    }
                }
                // Update eigenvector columns p & q in parallel
                for (int r = lid; r < n; r += 256) {
                    float vrp = V[r * n + p];
                    float vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
                memoryBarrierBuffer();
                barrier();
                if (lid == 0) {
                    float app = A[p * n + p];
                    float aqq = A[q * n + q];
                    float apq = A[p * n + q];
                    A[p * n + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                    A[q * n + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                    A[p * n + q] = 0.0;
                    A[q * n + p] = 0.0;
                }
                memoryBarrierBuffer();
                barrier();
            }
        }
    }
}
"""


def eigh_gpu(A: ndarray, UPLO: str = "L") -> Tuple[ndarray, ndarray]:
    """Zero-copy Vulkan SPIR-V Cyclic Jacobi symmetric eigendecomposition (ascending eigenvalues)."""
    n = A.shape[0]
    # Symmetrize according to UPLO in VRAM
    if UPLO.upper() == "L":
        L_part = tril(A)
        S = subtract(add(L_part, L_part.T.contiguous()), _diag_mat(_extract_diag(L_part)))
    else:
        U_part = triu(A)
        S = subtract(add(U_part, U_part.T.contiguous()), _diag_mat(_extract_diag(U_part)))

    V = _diag_mat(full((n,), 1.0, dtype=_np.float32))
    sweeps = 8 if n <= 32 else (10 if n <= 64 else 12)
    spv = _get_spv("jacobi_eigh", _GLSL_JACOBI_EIGH)
    dispatch_spv_gpu(spv, [S, V], struct.pack("<ii", n, sweeps), (1, 1, 1))

    w = _extract_diag(S)
    # Sort eigenvalues & eigenvectors ascending 100% in VRAM via argsort + axis=0 take
    from .ops import argsort
    order = argsort(w)
    w_sorted = take(w, order, axis=0)
    v_sorted = take(V.T.contiguous(), order, axis=0).T.contiguous()
    return w_sorted, v_sorted


_GLSL_DIAG_MAT = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer InD { float d[]; };
layout(set = 0, binding = 1) writeonly buffer OutM { float M[]; };
layout(push_constant) uniform PC { int n; } pc;
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i < pc.n) M[i * pc.n + i] = d[i];
}
"""


def _diag_mat(d: ndarray) -> ndarray:
    n = d.shape[0]
    M = zeros((n, n), dtype=_np.float32)
    spv = _get_spv("diag_mat", _GLSL_DIAG_MAT)
    dispatch_spv_gpu(spv, [d.contiguous(), M], struct.pack("<i", n), ((n + 255) // 256, 1, 1))
    return M


def svd_lowrank_gpu(A: ndarray, q: int = 6, niter: int = 2, seed: int = 42) -> Tuple[ndarray, ndarray, ndarray]:
    """Halko-Martinsson-Tropp GPU Randomized SVD: A ≈ U @ diag(S) @ Vt (100% in VRAM!)."""
    m, n = A.shape
    k = min(int(q), m, n)
    rng = _np.random.default_rng(seed)
    omega = ndarray._from_numpy(rng.standard_normal((n, k)).astype(_np.float32))

    # Power iteration subspace refinement on GPU
    Y = matmul(A, omega)
    Q, _ = qr_gpu(Y)
    AT = A.T.contiguous()
    for _ in range(int(niter)):
        Z, _ = qr_gpu(matmul(AT, Q))
        Q, _ = qr_gpu(matmul(A, Z))

    # Project into tiny (k, n) matrix B = Q.T @ A, compute Gram B @ B.T (k x k) on GPU!
    B = matmul(Q.T.contiguous(), A)
    G = matmul(B, B.T)
    evals, evecs = eigh_gpu(G)
    # Reverse to descending singular values
    order = arange(k - 1, -1, -1, dtype=_np.int32)
    evals_desc = take(evals, order, axis=0)
    U_small = take(evecs, order, axis=1)
    S = sqrt(maximum(evals_desc, 0.0))

    U = matmul(Q, U_small)
    inv_S = (1.0 / maximum(S, 1e-12)).reshape((k, 1))
    Vt = matmul(U_small.T.contiguous(), B) * inv_S
    return U, S, Vt
