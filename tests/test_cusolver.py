"""Tests for cuSOLVER-style GPU dense linear algebra in vknumbers.linalg."""

import numpy as np
import pytest
import vknumbers as vnp


def test_gpu_blocked_cholesky_and_cholesky_solve():
    rng = np.random.default_rng(7)
    # N = 160 spans 3 blocks (64 + 64 + 32) -> exercises panel SPIR-V + solve_tri + GEMM Schur update!
    M = rng.normal(size=(160, 160)).astype(np.float32)
    A_np = (M @ M.T) / 160.0 + np.eye(160, dtype=np.float32) * 2.0
    B_np = rng.normal(size=(160, 8)).astype(np.float32)

    A, B = vnp.array(A_np), vnp.array(B_np)
    L = vnp.linalg.cholesky(A)
    L_np = L.to_numpy()
    np.testing.assert_allclose(L_np, np.linalg.cholesky(A_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(L_np @ L_np.T, A_np, rtol=1e-4, atol=1e-4)

    X = vnp.linalg.cholesky_solve(L, B)
    np.testing.assert_allclose(X.to_numpy(), np.linalg.solve(A_np, B_np), rtol=1e-4, atol=1e-4)

    # Non-SPD must raise LinAlgError
    bad = vnp.array(np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float32))
    with pytest.raises(np.linalg.LinAlgError):
        vnp.linalg.cholesky(bad)


def test_gpu_blocked_qr_orthogonality_and_zero_host_copies():
    rng = np.random.default_rng(11)
    # Tall matrix 256 x 150 spanning 3 blocks (64 + 64 + 22)
    A_np = rng.normal(size=(256, 150)).astype(np.float32)
    A = vnp.array(A_np)

    # Warm SPIR-V cache
    _ = vnp.linalg.qr(A)

    with vnp.profile_memory("GPU QR") as prof:
        Q, R = vnp.linalg.qr(A)

    assert prof["upload_mb"] == 0.0
    assert prof["download_mb"] == 0.0

    Q_np, R_np = Q.to_numpy(), R.to_numpy()
    assert Q_np.shape == (256, 150) and R_np.shape == (150, 150)
    # Reconstruct A = Q @ R and check Q^T @ Q = I
    np.testing.assert_allclose(Q_np @ R_np, A_np, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(Q_np.T @ Q_np, np.eye(150, dtype=np.float32), rtol=1e-4, atol=1e-4)
    # R must be upper triangular
    assert float(np.max(np.abs(np.tril(R_np, k=-1)))) == 0.0


def test_gpu_blocked_lu_solve_inv_det_slogdet():
    rng = np.random.default_rng(19)
    # General non-symmetric matrix (N = 150 -> 3 blocks, requires partial pivoting!)
    A_np = rng.normal(size=(150, 150)).astype(np.float32) + np.eye(150, dtype=np.float32) * 0.5
    b1_np = rng.normal(size=(150,)).astype(np.float32)
    b2_np = rng.normal(size=(150, 5)).astype(np.float32)

    A, b1, b2 = vnp.array(A_np), vnp.array(b1_np), vnp.array(b2_np)

    x1 = vnp.linalg.solve(A, b1)
    x2 = vnp.linalg.solve(A, b2)
    np.testing.assert_allclose(A_np @ x1.to_numpy(), b1_np, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(A_np @ x2.to_numpy(), b2_np, rtol=1e-3, atol=1e-3)

    A_inv = vnp.linalg.inv(A)
    np.testing.assert_allclose(A_np @ A_inv.to_numpy(), np.eye(150, dtype=np.float32), rtol=1e-3, atol=1e-3)

    # Small well-scaled matrix for exact det & slogdet check
    S_np = np.array([[4.0, 1.0, -2.0], [1.0, 3.0, 0.5], [-2.0, 0.5, 5.0]], dtype=np.float32)
    S = vnp.array(S_np)
    sign_g, ld_g = vnp.linalg.slogdet(S)
    sign_ref, ld_ref = np.linalg.slogdet(S_np)
    assert float(sign_g.item()) == float(sign_ref)
    np.testing.assert_allclose(float(ld_g.item()), float(ld_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(float(vnp.linalg.det(S).item()), float(np.linalg.det(S_np)), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(float(vnp.linalg.trace(S).item()), float(np.trace(S_np)), rtol=1e-5, atol=1e-5)


def test_gpu_jacobi_eigh_and_randomized_svd_lowrank():
    rng = np.random.default_rng(29)
    # 1. Symmetric eigendecomposition via SPIR-V Cyclic Jacobi (zero host copies!)
    M = rng.normal(size=(48, 48)).astype(np.float32)
    S_np = (M + M.T) * 0.5
    S = vnp.array(S_np)

    _ = vnp.linalg.eigh(S)  # warm SPIR-V cache
    with vnp.profile_memory("GPU eigh") as prof:
        w, v = vnp.linalg.eigh(S)
    assert prof["upload_mb"] == 0.0
    assert prof["download_mb"] == 0.0

    w_np, v_np = w.to_numpy(), v.to_numpy()
    w_ref, _ = np.linalg.eigh(S_np)
    np.testing.assert_allclose(w_np, w_ref, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(v_np.T @ v_np, np.eye(48, dtype=np.float32), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(S_np @ v_np, v_np * w_np[None, :], rtol=1e-3, atol=1e-3)

    # 2. GPU Randomized SVD (svd_lowrank) on a rank-8 matrix (300 x 200)
    U_true = rng.normal(size=(300, 8)).astype(np.float32)
    V_true = rng.normal(size=(8, 200)).astype(np.float32)
    X_np = U_true @ V_true
    X = vnp.array(X_np)

    U, s, Vt = vnp.linalg.svd_lowrank(X, q=10, niter=2, seed=0)
    recon = U.to_numpy() @ (s.to_numpy()[:, None] * Vt.to_numpy())
    rel_err = float(np.linalg.norm(recon - X_np) / np.linalg.norm(X_np))
    assert rel_err < 1e-4, f"Expected rank-8 reconstruction error < 1e-4, got {rel_err:.2e}"
