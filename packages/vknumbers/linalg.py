"""Linear algebra routines (vknumbers.linalg) accelerated with ggml-vulkan GEMM/BLAS."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple, Union
import numpy as _np

from ._backend import NATIVE_FLOAT_DTYPES, NP_TO_VKN_DTYPE, check_rc, i64_array, lib
from .creation import asarray, eye
from .device import is_vulkan_available
from .ndarray import ndarray
from .ops import abs as vk_abs, exp as vk_exp, matmul, sqrt, square, sum as vk_sum


def norm(x: Any, ord: Any = None, axis: Any = None, keepdims: bool = False) -> ndarray:
    """Matrix or vector norm, using GPU reductions for L2 / Frobenius / L1 norms."""
    xa = asarray(x)
    if xa.dtype in NATIVE_FLOAT_DTYPES and xa.size > 0:
        # L2 / Frobenius norm (most common: ord is None, 'fro', or 2 on vectors/single axis)
        if ord is None or ord == "fro" or (ord == 2 and (xa.ndim == 1 or isinstance(axis, int))):
            if axis is None or isinstance(axis, int):
                return sqrt(vk_sum(square(xa), axis=axis, keepdims=keepdims))
        if ord == 1 and (xa.ndim == 1 or isinstance(axis, int)):
            return vk_sum(vk_abs(xa), axis=axis, keepdims=keepdims)

    res = _np.linalg.norm(xa.to_numpy(), ord=ord, axis=axis, keepdims=keepdims)
    return ndarray._from_numpy(_np.asarray(res))


def multi_dot(arrays: Sequence[Any]) -> ndarray:
    """Compute the dot product of two or more arrays using optimal parenthesization on GPU."""
    arrs = [asarray(a) for a in arrays]
    n = len(arrs)
    if n < 2:
        raise ValueError("Expecting at least two arrays.")
    if n == 2:
        return matmul(arrs[0], arrs[1])

    # Dynamic programming for optimal matrix chain multiplication order
    dims = [arrs[0].shape[0]] + [a.shape[-1] for a in arrs]
    cost = [[0] * n for _ in range(n)]
    split = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            best = float("inf")
            for k in range(i, j):
                c = cost[i][k] + cost[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1]
                if c < best:
                    best = c
                    split[i][j] = k
            cost[i][j] = best

    def _eval(i: int, j: int) -> ndarray:
        if i == j:
            return arrs[i]
        k = split[i][j]
        return matmul(_eval(i, k), _eval(k + 1, j))

    return _eval(0, n - 1)


def matrix_power(a: Any, n: int) -> ndarray:
    """Raise a square matrix to integer power n using repeated squaring on GPU."""
    xa = asarray(a)
    if xa.ndim < 2 or xa.shape[-1] != xa.shape[-2]:
        raise ValueError("input must be a square matrix (or stack of square matrices)")
    if n == 0:
        return eye(xa.shape[-1], dtype=xa.dtype)
    if n < 0:
        xa = inv(xa)
        n = -n
    result: Optional[ndarray] = None
    base = xa
    while n > 0:
        if n & 1:
            result = base if result is None else matmul(result, base)
        n >>= 1
        if n > 0:
            base = matmul(base, base)
    assert result is not None
    return result


def solve_triangular(
    a: Any,
    b: Any,
    lower: bool = True,
    unit_diagonal: bool = False,
    left: bool = True,
) -> ndarray:
    """Solve triangular system A @ X = B on Vulkan GPU via ggml_solve_tri."""
    xa = asarray(a)
    xb = asarray(b)
    squeeze_1d = False
    if xb.ndim == xa.ndim - 1:
        xb = xb.reshape(xb.shape + (1,))
        squeeze_1d = True

    dt = _np.result_type(xa.dtype, xb.dtype)
    if (
        dt in NATIVE_FLOAT_DTYPES
        and 2 <= xa.ndim <= 4
        and xa.ndim == xb.ndim
        and xa.shape[-1] == xa.shape[-2]
        and xa.shape[-1] == xb.shape[-2]
        and xa.shape[:-2] == xb.shape[:-2]
        and xa.size > 0
        and xb.size > 0
    ):
        if xa.dtype != dt:
            xa = xa.astype(dt)
        if xb.dtype != dt:
            xb = xb.astype(dt)
        ca = xa.contiguous()
        cb = xb.contiguous()
        if ca.ndim == 2 and left and dt == _np.dtype(_np.float32) and is_vulkan_available():
            from ._cusolver import blocked_solve_triangular_gpu
            out = blocked_solve_triangular_gpu(
                ca, cb, lower=lower, unit_diagonal=unit_diagonal, nb=64
            )
            return out.reshape(out.shape[:-1]) if squeeze_1d else out
        out = ndarray._empty_uninit(cb.shape, dt)
        rc = lib().vkn_solve_tri(
            ca._buf.ptr, ca._offset, i64_array(ca.shape),
            cb._buf.ptr, cb._offset, i64_array(cb.shape),
            ca.ndim,
            1 if left else 0,
            1 if lower else 0,
            1 if unit_diagonal else 0,
            out._buf.ptr, 0,
            NP_TO_VKN_DTYPE[dt],
        )
        check_rc(rc, "vkn_solve_tri")
        return out.reshape(out.shape[:-1]) if squeeze_1d else out

    # Fallback via numpy.linalg.solve on masked triangular matrix
    a_np = xa.to_numpy()
    a_tri = _np.tril(a_np) if lower else _np.triu(a_np)
    if unit_diagonal:
        idx = _np.arange(a_tri.shape[-1])
        a_tri[..., idx, idx] = 1.0
    res = _np.linalg.solve(a_tri, xb.to_numpy())
    if squeeze_1d:
        res = res[..., 0]
    return ndarray._from_numpy(_np.asarray(res))


def lu_factor(a: Any) -> Tuple[ndarray, ndarray]:
    """Blocked GPU LU factorization with partial pivoting: ``P @ A = L @ U`` (returns ``(LU, piv)``)."""
    xa = asarray(a)
    if (
        is_vulkan_available()
        and xa.ndim == 2
        and xa.shape[0] == xa.shape[1]
        and xa.dtype == _np.dtype(_np.float32)
        and xa.shape[0] > 0
    ):
        from ._cusolver import lu_factor_gpu
        lu, piv, _, _ = lu_factor_gpu(xa, solve_triangular)
        return lu, piv
    raise RuntimeError("lu_factor requires a 2D square float32 GPU matrix with Vulkan available")


def cholesky_solve(L: Any, b: Any) -> ndarray:
    """Solve SPD system ``(L @ L.T) @ X = B`` on Vulkan GPU via two ``solve_triangular`` passes."""
    xL = asarray(L)
    xb = asarray(b)
    y = solve_triangular(xL, xb, lower=True)
    return solve_triangular(xL.T.contiguous(), y, lower=False)


def solve(a: Any, b: Any) -> ndarray:
    """Solve linear system ``A @ X = B`` on Vulkan GPU via blocked LU with partial pivoting."""
    xa = asarray(a)
    xb = asarray(b)
    if (
        is_vulkan_available()
        and xa.ndim == 2
        and xa.shape[0] == xa.shape[1]
        and xa.shape[0] > 0
        and xb.ndim in (1, 2)
        and xb.shape[0] == xa.shape[0]
        and xa.dtype == _np.dtype(_np.float32)
        and xb.dtype == _np.dtype(_np.float32)
    ):
        from ._cusolver import solve_gpu
        return solve_gpu(xa, xb, solve_triangular)
    return ndarray._from_numpy(_np.asarray(_np.linalg.solve(xa.to_numpy(), xb.to_numpy())))


def inv(a: Any) -> ndarray:
    """Matrix inverse ``A^-1`` on Vulkan GPU via blocked LU factorization."""
    xa = asarray(a)
    if (
        is_vulkan_available()
        and xa.ndim == 2
        and xa.shape[0] == xa.shape[1]
        and xa.shape[0] > 0
        and xa.dtype == _np.dtype(_np.float32)
    ):
        from ._cusolver import solve_gpu
        return solve_gpu(xa, eye(xa.shape[0], dtype=_np.float32), solve_triangular)
    return ndarray._from_numpy(_np.asarray(_np.linalg.inv(xa.to_numpy())))


def pinv(a: Any, rcond: float = 1e-15) -> ndarray:
    return ndarray._from_numpy(_np.asarray(_np.linalg.pinv(asarray(a).to_numpy(), rcond=rcond)))


def slogdet(a: Any) -> Tuple[ndarray, ndarray]:
    """Sign and natural log of ``|det(A)|`` on Vulkan GPU via blocked LU."""
    xa = asarray(a)
    if (
        is_vulkan_available()
        and xa.ndim == 2
        and xa.shape[0] == xa.shape[1]
        and xa.shape[0] > 0
        and xa.dtype == _np.dtype(_np.float32)
    ):
        from ._cusolver import slogdet_gpu
        return slogdet_gpu(xa, solve_triangular)
    sign, logdet = _np.linalg.slogdet(xa.to_numpy())
    return ndarray._from_numpy(_np.asarray(sign)), ndarray._from_numpy(_np.asarray(logdet))


def det(a: Any) -> ndarray:
    """Matrix determinant on Vulkan GPU via blocked LU."""
    xa = asarray(a)
    if (
        is_vulkan_available()
        and xa.ndim == 2
        and xa.shape[0] == xa.shape[1]
        and xa.shape[0] > 0
        and xa.dtype == _np.dtype(_np.float32)
    ):
        s, ld = slogdet(xa)
        return (s * vk_exp(ld)).reshape(())
    return ndarray._from_numpy(_np.asarray(_np.linalg.det(xa.to_numpy())))


def cholesky(a: Any) -> ndarray:
    """Blocked right-looking GPU Cholesky decomposition ``A = L @ L.T`` (100% in VRAM)."""
    xa = asarray(a)
    if (
        is_vulkan_available()
        and xa.ndim == 2
        and xa.shape[0] == xa.shape[1]
        and xa.shape[0] > 0
        and xa.dtype == _np.dtype(_np.float32)
    ):
        from ._cusolver import cholesky_gpu
        return cholesky_gpu(xa, solve_triangular)
    return ndarray._from_numpy(_np.asarray(_np.linalg.cholesky(xa.to_numpy())))


def qr(a: Any, mode: str = "reduced") -> Any:
    """Blocked Level-3 BLAS GPU QR decomposition ``A = Q @ R`` (100% in VRAM)."""
    xa = asarray(a)
    if (
        is_vulkan_available()
        and mode in ("reduced", "r")
        and xa.ndim == 2
        and xa.shape[0] >= xa.shape[1]
        and xa.shape[1] > 0
        and xa.dtype == _np.dtype(_np.float32)
    ):
        from ._cusolver import qr_gpu
        q, r = qr_gpu(xa)
        return r if mode == "r" else (q, r)
    res = _np.linalg.qr(xa.to_numpy(), mode=mode)
    if isinstance(res, tuple):
        return tuple(ndarray._from_numpy(_np.asarray(r)) for r in res)
    return ndarray._from_numpy(_np.asarray(res))


def svd_lowrank(a: Any, q: int = 6, niter: int = 2, seed: int = 42) -> Tuple[ndarray, ndarray, ndarray]:
    """Halko-Martinsson-Tropp GPU Randomized SVD ``A ≈ U @ diag(S) @ Vt`` (100% in VRAM)."""
    xa = asarray(a)
    if xa.dtype != _np.dtype(_np.float32):
        xa = xa.astype(_np.float32)
    if is_vulkan_available() and xa.ndim == 2 and xa.size > 0:
        from ._cusolver import svd_lowrank_gpu
        return svd_lowrank_gpu(xa, q=q, niter=niter, seed=seed)
    u, s, vt = _np.linalg.svd(xa.to_numpy(), full_matrices=False)
    k = min(int(q), len(s))
    return ndarray._from_numpy(u[:, :k]), ndarray._from_numpy(s[:k]), ndarray._from_numpy(vt[:k, :])


def svd(a: Any, full_matrices: bool = True, compute_uv: bool = True) -> Any:
    res = _np.linalg.svd(asarray(a).to_numpy(), full_matrices=full_matrices, compute_uv=compute_uv)
    if isinstance(res, tuple):
        return tuple(ndarray._from_numpy(_np.asarray(r)) for r in res)
    return ndarray._from_numpy(_np.asarray(res))


def eig(a: Any) -> Tuple[ndarray, ndarray]:
    w, v = _np.linalg.eig(asarray(a).to_numpy())
    return ndarray._from_numpy(_np.asarray(w)), ndarray._from_numpy(_np.asarray(v))


def eigh(a: Any, UPLO: str = "L") -> Tuple[ndarray, ndarray]:
    """Symmetric eigendecomposition on Vulkan GPU via SPIR-V Cyclic Jacobi (for ``N <= 128``)."""
    xa = asarray(a)
    if (
        is_vulkan_available()
        and xa.ndim == 2
        and xa.shape[0] == xa.shape[1]
        and 0 < xa.shape[0] <= 128
        and xa.dtype == _np.dtype(_np.float32)
    ):
        from ._cusolver import eigh_gpu
        return eigh_gpu(xa, UPLO=UPLO)
    w, v = _np.linalg.eigh(xa.to_numpy(), UPLO=UPLO)
    return ndarray._from_numpy(_np.asarray(w)), ndarray._from_numpy(_np.asarray(v))


def matrix_rank(A: Any, tol: Any = None) -> int:
    return int(_np.linalg.matrix_rank(asarray(A).to_numpy(), tol=tol))


def trace(a: Any, offset: int = 0) -> ndarray:
    """Matrix trace on Vulkan GPU (zero-copy SPIR-V diagonal extract + GPU sum when ``offset == 0``)."""
    xa = asarray(a)
    if (
        is_vulkan_available()
        and offset == 0
        and xa.ndim == 2
        and xa.shape[0] == xa.shape[1]
        and xa.shape[0] > 0
        and xa.dtype == _np.dtype(_np.float32)
    ):
        from ._cusolver import _extract_diag
        return vk_sum(_extract_diag(xa)).reshape(())
    return ndarray._from_numpy(_np.asarray(_np.trace(xa.to_numpy(), offset=offset)))
