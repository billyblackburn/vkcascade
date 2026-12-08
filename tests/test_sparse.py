"""Tests for vkscipy.sparse — cuSPARSE/cuDSS-style CSR matrices & GPU solvers."""

import numpy as np

import vknumbers as vnp
from vkscipy import sparse
from vkscipy.sparse import linalg as sla


def _poisson2d(g):
    n = g * g
    off = -np.ones(n - 1)
    off[np.arange(1, n) % g == 0] = 0
    far = -np.ones(n - g)
    return sparse.diags([4.0 * np.ones(n), off, off, far, far], [0, 1, -1, g, -g], shape=(n, n))


def test_csr_construction_conversion_and_products():
    rng = np.random.default_rng(0)
    m, n, k = 257, 190, 5000
    r = rng.integers(0, m, k).astype(np.int32)
    c = rng.integers(0, n, k).astype(np.int32)
    v = rng.standard_normal(k).astype(np.float32)
    D = np.zeros((m, n))
    np.add.at(D, (r, c), v)

    A = sparse.csr_matrix((v, (r, c)), shape=(m, n))  # duplicates summed on GPU
    assert sparse.issparse(A) and A.shape == (m, n)
    assert np.allclose(A.toarray().to_numpy(), D, atol=1e-4)
    ip, ind = A.indptr.to_numpy(), A.indices.to_numpy()
    assert ip[0] == 0 and ip[-1] == A.nnz
    assert all(np.all(np.diff(ind[ip[i]:ip[i + 1]]) > 0) for i in range(m))  # canonical

    x = rng.standard_normal(n).astype(np.float32)
    X = rng.standard_normal((n, 9)).astype(np.float32)
    assert np.allclose((A @ vnp.asarray(x)).to_numpy(), D @ x, atol=1e-3)
    assert np.allclose((A @ vnp.asarray(X)).to_numpy(), D @ X, atol=1e-3)
    assert np.allclose(A.T.toarray().to_numpy(), D.T, atol=1e-4)
    assert np.allclose(A.sum(axis=0).to_numpy(), D.sum(0), atol=1e-3)
    assert np.allclose(A.sum(axis=1).to_numpy(), D.sum(1), atol=1e-3)
    assert abs(sla.norm(A) - np.linalg.norm(D)) < 1e-3

    B = sparse.random(n, 140, density=0.05, random_state=3)
    assert np.allclose((A @ B).toarray().to_numpy(), D @ B.toarray().to_numpy(), atol=1e-3)  # ESC SpGEMM
    assert np.allclose((A + 2.0 * A - A).toarray().to_numpy(), 2 * D, atol=1e-3)

    Df = D.astype(np.float32)
    Ad = sparse.csr_matrix(vnp.asarray(Df))
    assert Ad.nnz == np.count_nonzero(Df)
    assert np.allclose(Ad.toarray().to_numpy(), Df)

    # Adaptive CSR-vector SpMV across row lengths (1 .. 32 lanes)
    for dens in (0.001, 0.02, 0.3):
        S = sparse.random(300, 400, density=dens, random_state=7)
        xs = rng.standard_normal(400).astype(np.float32)
        assert np.allclose(S.dot(vnp.asarray(xs)).to_numpy(), S.toarray().to_numpy() @ xs, atol=1e-3)


def test_cg_pcg_bicgstab_poisson_and_spsolve():
    rng = np.random.default_rng(1)
    P = _poisson2d(64)
    b = rng.standard_normal(P.shape[0]).astype(np.float32)
    Pd = P.toarray().to_numpy().astype(np.float64)
    for solver, kw in ((sla.cg, {}), (sla.cg, {"M": "jacobi"}), (sla.bicgstab, {})):
        x, info = solver(P, vnp.asarray(b), rtol=1e-5, **kw)
        assert info == 0
        res = np.linalg.norm(Pd @ x.to_numpy() - b) / np.linalg.norm(b)
        assert res < 2e-5, (solver.__name__, kw, res)

    n = 1500
    N = sparse.random(n, n, density=0.003, random_state=5) + sparse.diags([np.full(n, 4.0)], [0], shape=(n, n))
    bn = rng.standard_normal(n).astype(np.float32)
    Nd = N.toarray().to_numpy().astype(np.float64)
    xd = sla.spsolve(N, vnp.asarray(bn)).to_numpy()  # GPU dense LU path
    assert np.linalg.norm(Nd @ xd - bn) / np.linalg.norm(bn) < 1e-5
    xi = sla.spsolve(N, vnp.asarray(bn), dense_threshold=0).to_numpy()  # iterative path
    assert np.linalg.norm(Nd @ xi - bn) / np.linalg.norm(bn) < 1e-5
