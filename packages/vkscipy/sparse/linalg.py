"""vkscipy.sparse.linalg: GPU sparse solvers (cuDSS / cuSPARSE-style) on pure Vulkan.

- ``cg``       : (Preconditioned) Conjugate Gradient for SPD systems
- ``bicgstab`` : BiCGSTAB for general non-symmetric systems
- ``spsolve``  : direct GPU LU (via ``vknumbers.linalg``) for n <= 4096, otherwise
                 Jacobi-preconditioned BiCGSTAB to tight tolerance
- ``norm``     : Frobenius / 1 / inf norms

Every iteration is pure SPIR-V (SpMV + fused AXPBY + 2-stage dot products), and
all solver scalars (alpha, beta, rho, omega) live in a tiny VRAM buffer that the
shaders read directly, so iterations are recorded into a single batched Vulkan
command buffer with no host round-trips. The host only downloads one 4-byte
residual every ``check_every`` iterations to test convergence.
"""

from __future__ import annotations

import math
import struct
import warnings
from typing import Any, Callable, Optional, Tuple, Union

import numpy as _np

import vknumbers as vnp
from vknumbers.cub import _WG, _launch
from vknumbers.ndarray import ndarray

__all__ = ["cg", "bicgstab", "spsolve", "norm", "jacobi_preconditioner"]

_BID = "uint blk = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;"

_GLSL_DOT1 = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer A {{ float a[]; }};
layout(set = 0, binding = 1) readonly buffer B {{ float b[]; }};
layout(set = 0, binding = 2) writeonly buffer P {{ float part[]; }};
layout(push_constant) uniform PC {{ uint n; }} pc;
shared float red[256];
void main() {{
    uint lid = gl_LocalInvocationID.x;
    uint stride = gl_NumWorkGroups.x * 256u;
    float acc = 0.0;
    for (uint i = gl_WorkGroupID.x * 256u + lid; i < pc.n; i += stride) acc += a[i] * b[i];
    red[lid] = acc;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {{
        if (lid < s) red[lid] += red[lid + s];
        barrier();
    }}
    if (lid == 0u) part[gl_WorkGroupID.x] = red[0];
}}
"""

_GLSL_DOT2 = """#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer P { float part[]; };
layout(set = 0, binding = 1) buffer S { float scal[]; };
layout(push_constant) uniform PC { uint np; uint slot; } pc;
shared float red[256];
void main() {
    uint lid = gl_LocalInvocationID.x;
    red[lid] = (lid < pc.np) ? part[lid] : 0.0;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) red[lid] += red[lid + s];
        barrier();
    }
    if (lid == 0u) scal[pc.slot] = red[0];
}
"""

# Y = cx * X + cy * Y   with   c = sign * (slot >= 0 ? scal[slot] : 1)
_GLSL_AXPBY = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer X {{ float x[]; }};
layout(set = 0, binding = 1) buffer Y {{ float y[]; }};
layout(set = 0, binding = 2) readonly buffer S {{ float scal[]; }};
layout(push_constant) uniform PC {{ uint n; int slot_x; float sx; int slot_y; float sy; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i >= pc.n) return;
    float cx = pc.sx * ((pc.slot_x >= 0) ? scal[pc.slot_x] : 1.0);
    float yv = 0.0;
    if (pc.sy != 0.0) yv = pc.sy * ((pc.slot_y >= 0) ? scal[pc.slot_y] : 1.0) * y[i];
    y[i] = cx * x[i] + yv;
}}
"""

_GLSL_MUL = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer D {{ float d[]; }};
layout(set = 0, binding = 1) readonly buffer X {{ float x[]; }};
layout(set = 0, binding = 2) writeonly buffer Z {{ float z[]; }};
layout(push_constant) uniform PC {{ uint n; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.n) z[i] = d[i] * x[i];
}}
"""

# op 0: dst = a / b ; op 1: dst = (a / b) * (c / d) ; op 2: dst = a ; op 3: dst = value
_GLSL_SCALAR = """#version 450
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) buffer S { float scal[]; };
layout(push_constant) uniform PC { int op; int dst; int a; int b; int c; int d; float value; } pc;
float safe_div(float num, float den) {
    return (abs(den) > 1e-30) ? (num / den) : 0.0;
}
void main() {
    float r;
    if (pc.op == 0) r = safe_div(scal[pc.a], scal[pc.b]);
    else if (pc.op == 1) r = safe_div(scal[pc.a], scal[pc.b]) * safe_div(scal[pc.c], scal[pc.d]);
    else if (pc.op == 2) r = scal[pc.a];
    else r = pc.value;
    scal[pc.dst] = r;
}
"""

_GLSL_INV_DIAG = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer D {{ float d[]; }};
layout(set = 0, binding = 1) writeonly buffer O {{ float o[]; }};
layout(push_constant) uniform PC {{ uint n; }} pc;
void main() {{
    {_BID}
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i < pc.n) o[i] = (d[i] != 0.0) ? 1.0 / d[i] : 1.0;
}}
"""


def _groups(n: int) -> int:
    return (max(int(n), 1) + _WG - 1) // _WG


class _Workspace:
    """Scalar slots + dot partials, reused across iterations."""

    def __init__(self, n: int, nslots: int = 16) -> None:
        self.n = n
        self.np = max(1, min(256, (n + 1023) // 1024))
        self.part = ndarray._empty_uninit((self.np,), _np.float32)
        self.scal = vnp.zeros((nslots,), dtype=_np.float32).contiguous()

    def dot(self, a: ndarray, b: ndarray, slot: int) -> None:
        _launch("sl_dot1", _GLSL_DOT1, [a, b, self.part], struct.pack("<I", self.n), self.np)
        _launch("sl_dot2", _GLSL_DOT2, [self.part, self.scal], struct.pack("<II", self.np, slot), 1)

    def axpby(self, x: ndarray, y: ndarray, slot_x: int = -1, sx: float = 1.0,
              slot_y: int = -1, sy: float = 1.0) -> None:
        _launch("sl_axpby", _GLSL_AXPBY, [x, y, self.scal],
                struct.pack("<Iifif", self.n, slot_x, sx, slot_y, sy), _groups(self.n))

    def scalar(self, op: int, dst: int, a: int = 0, b: int = 0, c: int = 0, d: int = 0, value: float = 0.0) -> None:
        _launch("sl_scalar", _GLSL_SCALAR, [self.scal], struct.pack("<iiiiiif", op, dst, a, b, c, d, value), 1)

    def read(self, slot: int) -> float:
        vnp.flush()
        v = self.scal._buf.download((1,), _np.dtype(_np.float32), offset=self.scal._offset + slot * 4)
        return float(v[0])


def _as_op(A: Any) -> Tuple[Callable[[ndarray], ndarray], int]:
    from . import csc_matrix, csr_matrix
    if isinstance(A, csc_matrix):
        A = A.tocsr()
    if isinstance(A, csr_matrix):
        return A._spmv, A.shape[0]
    if callable(A):
        raise TypeError("pass a csr_matrix or dense vnp array")
    D = vnp.asarray(A, dtype=_np.float32)
    return (lambda v: vnp.matmul(D, v)), D.shape[0]


def jacobi_preconditioner(A: Any) -> ndarray:
    """Inverse diagonal ``1 / diag(A)`` on GPU (zeros -> 1)."""
    from . import csr_matrix, issparse
    d = A.diagonal() if issparse(A) else csr_matrix(A).diagonal()
    d = d.contiguous()
    out = ndarray._empty_uninit((d.size,), _np.float32)
    _launch("sl_invdiag", _GLSL_INV_DIAG, [d, out], struct.pack("<I", d.size), _groups(d.size))
    return out


def _resolve_M(M: Any, A: Any, n: int) -> Optional[Callable[[ndarray, ndarray], None]]:
    if M is None:
        return None
    if isinstance(M, str):
        if M.lower() != "jacobi":
            raise ValueError("M must be None, 'jacobi', a 1D inverse-diagonal vector, or a csr_matrix")
        dinv = jacobi_preconditioner(A)
    elif isinstance(M, ndarray) and M.ndim == 1:
        dinv = M.contiguous()
    else:
        from . import csc_matrix, csr_matrix
        if isinstance(M, csc_matrix):
            M = M.tocsr()
        if isinstance(M, csr_matrix):
            def apply(src: ndarray, dst: ndarray, _M=M) -> None:
                z = _M._spmv(src)
                _launch("sl_copy_mul1", _GLSL_AXPBY, [z, dst, _ONE_SCAL()],
                        struct.pack("<Iifif", n, -1, 1.0, -1, 0.0), _groups(n))
            return apply
        raise TypeError("unsupported preconditioner type")

    def apply(src: ndarray, dst: ndarray, _d=dinv) -> None:
        _launch("sl_mul", _GLSL_MUL, [_d, src, dst], struct.pack("<I", n), _groups(n))
    return apply


_ONE = []


def _ONE_SCAL() -> ndarray:
    if not _ONE:
        _ONE.append(vnp.zeros((1,), dtype=_np.float32).contiguous())
    return _ONE[0]


def _prep_system(A: Any, b: Any, x0: Any):
    matvec, n = _as_op(A)
    bb = vnp.asarray(b, dtype=_np.float32).ravel().contiguous()
    if bb.size != n:
        raise ValueError(f"b has length {bb.size}, expected {n}")
    x = (vnp.zeros((n,), dtype=_np.float32) if x0 is None
         else vnp.asarray(x0, dtype=_np.float32).ravel().copy()).contiguous()
    return matvec, n, bb, x


def cg(A: Any, b: Any, x0: Any = None, *, rtol: float = 1e-5, atol: float = 0.0,
       maxiter: Optional[int] = None, M: Any = None, check_every: int = 10,
       max_replacements: int = 3, callback: Optional[Callable[[int, float], None]] = None) -> Tuple[ndarray, int]:
    """(Preconditioned) Conjugate Gradient for symmetric positive-definite ``A``.

    Returns ``(x, info)`` with ``info == 0`` on convergence (``||r|| <= max(rtol*||b||, atol)``),
    ``> 0`` = iterations performed without convergence, ``< 0`` = breakdown.
    """
    matvec, n, bb, x = _prep_system(A, b, x0)
    maxiter = 10 * n if maxiter is None else int(maxiter)
    apply_M = _resolve_M(M, A, n)
    ws = _Workspace(n)
    RZ = [0, 1]
    PAP, ALPHA, BETA, RR, BB = 2, 3, 4, 5, 6

    ws.dot(bb, bb, BB)
    bnorm = math.sqrt(max(ws.read(BB), 0.0))
    tol = max(rtol * bnorm, atol)
    if bnorm == 0.0:
        return vnp.zeros((n,), dtype=_np.float32), 0

    def restart():
        r = matvec(x).contiguous()
        ws.axpby(bb, r, sx=1.0, sy=-1.0)              # r = b - A x  (true residual)
        z = r if apply_M is None else ndarray._empty_uninit((n,), _np.float32)
        if apply_M is not None:
            apply_M(r, z)
        p = ndarray._empty_uninit((n,), _np.float32)
        ws.axpby(z, p, sy=0.0)                         # p = z
        ws.dot(r, z, RZ[0])
        return r, z, p

    r, z, p = restart()
    replacements = 0
    it = 0
    while it < maxiter:
        steps = min(check_every, maxiter - it)
        with vnp.batch():
            for _ in range(steps):
                Ap = matvec(p)
                ws.dot(p, Ap, PAP)
                ws.scalar(0, ALPHA, RZ[0], PAP)            # alpha = rz / pAp
                ws.axpby(p, x, slot_x=ALPHA)               # x += alpha p
                ws.axpby(Ap, r, slot_x=ALPHA, sx=-1.0)     # r -= alpha Ap
                if apply_M is not None:
                    apply_M(r, z)
                ws.dot(r, z, RZ[1])
                ws.scalar(0, BETA, RZ[1], RZ[0])           # beta = rz_new / rz
                ws.axpby(z, p, slot_y=BETA)                # p = z + beta p
                RZ.reverse()
            ws.dot(r, r, RR)
        it += steps
        rr = ws.read(RR)
        rn = math.sqrt(rr) if rr == rr and rr >= 0 else float("nan")
        if callback is not None:
            callback(it, rn)
        if math.isnan(rn):
            return x, -1
        if rn <= tol:
            # float32 residual replacement: verify with the true residual b - A x
            r, z, p = restart()
            ws.dot(r, r, RR)
            true_rn = math.sqrt(max(ws.read(RR), 0.0))
            if true_rn <= tol or replacements >= max_replacements:
                return x, 0 if true_rn <= 2.0 * tol else it
            replacements += 1
    return x, it


def bicgstab(A: Any, b: Any, x0: Any = None, *, rtol: float = 1e-5, atol: float = 0.0,
             maxiter: Optional[int] = None, M: Any = None, check_every: int = 10,
             max_replacements: int = 3, callback: Optional[Callable[[int, float], None]] = None) -> Tuple[ndarray, int]:
    """BiCGSTAB (van der Vorst) for general square ``A`` with optional preconditioner."""
    matvec, n, bb, x = _prep_system(A, b, x0)
    maxiter = 10 * n if maxiter is None else int(maxiter)
    apply_M = _resolve_M(M, A, n)
    ws = _Workspace(n)
    RHO, RHO_P, ALPHA, OMEGA, RV, TS, TT, BETA, RR, BB = range(10)

    ws.dot(bb, bb, BB)
    bnorm = math.sqrt(max(ws.read(BB), 0.0))
    tol = max(rtol * bnorm, atol)
    if bnorm == 0.0:
        return vnp.zeros((n,), dtype=_np.float32), 0

    def restart():
        r = matvec(x).contiguous()
        ws.axpby(bb, r, sx=1.0, sy=-1.0)               # r = b - A x  (true residual)
        rhat = ndarray._empty_uninit((n,), _np.float32)
        ws.axpby(r, rhat, sy=0.0)
        p = ndarray._empty_uninit((n,), _np.float32)
        v = vnp.zeros((n,), dtype=_np.float32).contiguous()
        phat = p if apply_M is None else ndarray._empty_uninit((n,), _np.float32)
        shat = r if apply_M is None else ndarray._empty_uninit((n,), _np.float32)
        for sl, val in ((RHO_P, 1.0), (ALPHA, 1.0), (OMEGA, 1.0)):
            ws.scalar(3, sl, value=val)
        return r, rhat, p, v, phat, shat

    r, rhat, p, v, phat, shat = restart()
    replacements = 0
    it = 0
    first = True
    while it < maxiter:
        steps = min(check_every, maxiter - it)
        with vnp.batch():
            for _ in range(steps):
                ws.dot(rhat, r, RHO)
                if first:
                    ws.axpby(r, p, sy=0.0)                         # p = r
                    first = False
                else:
                    ws.scalar(1, BETA, RHO, RHO_P, ALPHA, OMEGA)   # beta = (rho/rho_p)(alpha/omega)
                    ws.axpby(v, p, slot_x=OMEGA, sx=-1.0)          # p -= omega v
                    ws.axpby(r, p, slot_y=BETA)                    # p = r + beta p
                if apply_M is not None:
                    apply_M(p, phat)
                v = matvec(phat)
                ws.dot(rhat, v, RV)
                ws.scalar(0, ALPHA, RHO, RV)                       # alpha = rho / (rhat.v)
                ws.axpby(v, r, slot_x=ALPHA, sx=-1.0)              # s = r - alpha v  (in r)
                if apply_M is not None:
                    apply_M(r, shat)
                t = matvec(shat)
                ws.dot(t, r, TS)
                ws.dot(t, t, TT)
                ws.scalar(0, OMEGA, TS, TT)                        # omega = (t.s)/(t.t)
                ws.axpby(phat, x, slot_x=ALPHA)                    # x += alpha phat
                ws.axpby(shat, x, slot_x=OMEGA)                    # x += omega shat
                ws.axpby(t, r, slot_x=OMEGA, sx=-1.0)              # r = s - omega t
                ws.scalar(2, RHO_P, RHO)
            ws.dot(r, r, RR)
        it += steps
        rr = ws.read(RR)
        rn = math.sqrt(rr) if rr == rr and rr >= 0 else float("nan")
        if callback is not None:
            callback(it, rn)
        if math.isnan(rn):
            return x, -1
        if rn <= tol:
            r, rhat, p, v, phat, shat = restart()
            first = True
            ws.dot(r, r, RR)
            true_rn = math.sqrt(max(ws.read(RR), 0.0))
            if true_rn <= tol or replacements >= max_replacements:
                return x, 0 if true_rn <= 2.0 * tol else it
            replacements += 1
    return x, it


def spsolve(A: Any, b: Any, *, dense_threshold: int = 4096, rtol: float = 1e-6) -> ndarray:
    """Solve ``A x = b`` on GPU.

    ``n <= dense_threshold``: densify in VRAM and use the blocked GPU LU from
    ``vknumbers.linalg.solve`` (exact direct solve). Larger systems use
    Jacobi-preconditioned BiCGSTAB (falls back to CG if BiCGSTAB breaks down).
    """
    from . import issparse
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        raise ValueError("spsolve requires a square matrix")
    bb = vnp.asarray(b, dtype=_np.float32)
    if n <= dense_threshold:
        D = A.toarray() if issparse(A) else vnp.asarray(A, dtype=_np.float32)
        return vnp.linalg.solve(D, bb)
    x, info = bicgstab(A, bb, rtol=rtol, M="jacobi")
    if info != 0:
        x2, info2 = cg(A, bb, rtol=rtol, M="jacobi")
        if info2 == 0:
            return x2
        warnings.warn(f"spsolve: iterative solve did not converge (bicgstab info={info}, cg info={info2})")
    return x


def norm(A: Any, ord: Union[None, str, int, float] = None) -> float:
    """Sparse matrix norm: Frobenius (default), 1 (max col sum), inf (max row sum)."""
    from . import issparse
    if not issparse(A):
        raise TypeError("norm expects a sparse matrix")
    if ord in (None, "fro"):
        return float(vnp.sqrt(vnp.sum(vnp.square(A.data))).item()) if A.nnz else 0.0
    absA = type(A)((vnp.abs(A.data), A.indices, A.indptr), shape=A.shape)
    if ord in (_np.inf, float("inf")):
        return float(vnp.max(absA.sum(axis=1)).item()) if A.shape[0] else 0.0
    if ord == 1:
        return float(vnp.max(absA.sum(axis=0)).item()) if A.shape[1] else 0.0
    raise ValueError(f"unsupported norm ord={ord}")
