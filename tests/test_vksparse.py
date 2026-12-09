"""Tests for vksparse — zero-copy vkdataframes CSR/CSC, subgroup SpMV, SpMM, semirings & vktensors GNN autograd."""

import numpy as np

import vknumbers as vnp
from vknumbers._backend import _mem_tracker
import vkdataframes as vpd
import vksparse
from vkmath.sparse import linalg as sla
import vktensors


def _cpu_csr_reference_semiring(indptr, indices, data, x, semiring: str):
    m = len(indptr) - 1
    out = []
    for r in range(m):
        s, e = indptr[r], indptr[r + 1]
        if semiring == "plus_times":
            acc = 0.0
            for k in range(s, e):
                acc += float(data[k]) * float(x[indices[k]])
            out.append(acc)
        elif semiring == "min_plus":
            acc = np.inf
            for k in range(s, e):
                xv = float(x[indices[k]])
                if np.isfinite(xv):
                    acc = min(acc, float(data[k]) + xv)
            out.append(acc)
        elif semiring == "max_plus":
            acc = -np.inf
            for k in range(s, e):
                xv = float(x[indices[k]])
                if xv > -np.inf:
                    acc = max(acc, float(data[k]) + xv)
            out.append(acc)
        elif semiring == "min_times":
            acc = np.inf
            for k in range(s, e):
                acc = min(acc, float(data[k]) * float(x[indices[k]]))
            out.append(acc)
        elif semiring == "max_times":
            acc = -np.inf
            for k in range(s, e):
                acc = max(acc, float(data[k]) * float(x[indices[k]]))
            out.append(acc)
        elif semiring == "and_or":
            acc = 0
            for k in range(s, e):
                if data[k] != 0.0 and x[indices[k]] != 0:
                    acc = 1
                    break
            out.append(acc)
        elif semiring == "min_first":
            acc = 0x7FFFFFFF
            for k in range(s, e):
                if data[k] != 0.0:
                    acc = min(acc, int(x[indices[k]]))
            out.append(acc)
        elif semiring == "max_first":
            acc = -0x80000000
            for k in range(s, e):
                if data[k] != 0.0:
                    acc = max(acc, int(x[indices[k]]))
            out.append(acc)
        elif semiring == "min_idx":
            acc = 0x7FFFFFFF
            for k in range(s, e):
                if data[k] != 0.0 and x[indices[k]] != 0:
                    acc = min(acc, int(indices[k]))
            out.append(acc)
    dtype = np.int32 if semiring in ("and_or", "min_first", "max_first", "min_idx") else np.float32
    return np.array(out, dtype=dtype)


def test_zero_copy_vkdataframes_to_csr():
    # Pre-sorted edge table in vkdataframes (0 bytes H2D/D2H expected on GPU handoff)
    src_np = np.array([0, 0, 1, 3, 3, 4, 9], dtype=np.int32)
    dst_np = np.array([1, 2, 2, 0, 4, 1, 8], dtype=np.int32)
    w_np = np.array([1.5, 2.0, 0.5, 3.0, 4.0, 1.0, 2.5], dtype=np.float32)

    df_sorted = vpd.DataFrame(
        {
            "src": vnp.array(src_np, dtype=np.int32),
            "dst": vnp.array(dst_np, dtype=np.int32),
            "weight": vnp.array(w_np, dtype=np.float32),
        }
    )

    snap0 = _mem_tracker.snapshot()
    A_zc = df_sorted.to_csr(src="src", dst="dst", weight="weight", num_nodes=10, already_sorted=True)
    snap1 = _mem_tracker.snapshot()

    assert snap1["upload_bytes"] - snap0["upload_bytes"] == 0
    assert snap1["download_bytes"] - snap0["download_bytes"] == 0
    # Exact same VkBuffers shared zero-copy with vkdataframes columns!
    assert A_zc.col._buf.ptr == df_sorted["dst"]._data._buf.ptr
    assert A_zc.val._buf.ptr == df_sorted["weight"]._data._buf.ptr
    assert A_zc.shape == (10, 10) and A_zc.nnz == len(src_np)

    D_ref = np.zeros((10, 10), dtype=np.float32)
    D_ref[src_np, dst_np] = w_np
    np.testing.assert_allclose(A_zc.toarray().to_numpy(), D_ref, atol=1e-5)

    # Unsorted weighted edge table via vksparse.from_vkdataframes (unweighted default = 1.0)
    rng = np.random.default_rng(11)
    u_src = rng.integers(0, 40, size=180, dtype=np.int32)
    u_dst = rng.integers(0, 40, size=180, dtype=np.int32)
    df_unsorted = vpd.DataFrame(
        {
            "src": vnp.array(u_src, dtype=np.int32),
            "dst": vnp.array(u_dst, dtype=np.int32),
        }
    )
    snap2 = _mem_tracker.snapshot()
    A_unweighted = vksparse.from_vkdataframes(df_unsorted, num_nodes=40, sum_duplicates=True)
    snap3 = _mem_tracker.snapshot()
    # At most the GPU stream compaction scalar read when duplicates are merged, zero H2D!
    assert snap3["upload_bytes"] - snap2["upload_bytes"] == 0

    D_u = np.zeros((40, 40), dtype=np.float32)
    np.add.at(D_u, (u_src, u_dst), 1.0)
    np.testing.assert_allclose(A_unweighted.toarray().to_numpy(), D_u, atol=1e-5)


def test_subgroup_spmv_edge_cases():
    rng = np.random.default_rng(7)

    # Empty matrix (nnz == 0)
    A0 = vksparse.csr_matrix((np.zeros(0, np.float32), np.zeros(0, np.int32), np.zeros(18, np.int32)), shape=(17, 19))
    x0 = vnp.array(rng.standard_normal(19).astype(np.float32), dtype=np.float32)
    y0 = vksparse.spmv(A0, x0)
    assert y0.shape == (17,)
    np.testing.assert_allclose(y0.to_numpy(), 0.0, atol=1e-6)

    # Empty rows + high-degree hub row across various non-multiple row counts
    for m, n in [(1, 10), (7, 15), (33, 64), (63, 70), (64, 70), (65, 320), (129, 320), (513, 320)]:
        D = np.zeros((m, n), dtype=np.float32)
        if m > 0:
            # Make row 0 a hub row when n >= 300
            for c in range(0, n, 1 if n >= 300 and m >= 65 else 2):
                D[0, c] = float(rng.standard_normal())
        for r in range(1, m):
            if r % 3 == 0:
                continue  # leave empty rows intentionally
            cols = rng.choice(n, size=min(n, 5), replace=False)
            D[r, cols] = rng.standard_normal(len(cols)).astype(np.float32)

        A = vksparse.csr_matrix(vnp.asarray(D))
        x_np = rng.standard_normal(n).astype(np.float32)
        x_v = vnp.asarray(x_np)
        y = A @ x_v
        np.testing.assert_allclose(y.to_numpy(), D @ x_np, atol=1e-4)

        # Preallocated out buffer
        out = vnp.zeros((m,), dtype=np.float32)
        y_out = vksparse.spmv(A, x_v, out=out)
        assert y_out is out
        np.testing.assert_allclose(out.to_numpy(), D @ x_np, atol=1e-4)


def test_spmm_and_vktensors_sparse_gnn_autograd():
    rng = np.random.default_rng(19)
    m, n = 48, 36
    A = vksparse.random(m, n, density=0.15, random_state=42)
    A_dense = A.toarray().to_numpy()

    for k in (1, 3, 16, 64):
        X_np = rng.standard_normal((n, k)).astype(np.float32)
        Y = vksparse.spmm(A, vnp.asarray(X_np))
        np.testing.assert_allclose(Y.to_numpy(), A_dense @ X_np, atol=1e-4)

    # Compare sparse vktensors GNN message passing & autograd vs dense reference
    X_np = rng.standard_normal((n, 8)).astype(np.float32)
    W_np = rng.standard_normal((8, 5)).astype(np.float32)

    X_sp = vktensors.Tensor(X_np.copy(), requires_grad=True)
    W_sp = vktensors.Tensor(W_np.copy(), requires_grad=True)
    out_sp = (A @ (X_sp @ W_sp)).relu()
    loss_sp = out_sp.sum()
    loss_sp.backward()

    X_de = vktensors.Tensor(X_np.copy(), requires_grad=True)
    W_de = vktensors.Tensor(W_np.copy(), requires_grad=True)
    out_de = (vktensors.Tensor(A_dense, requires_grad=False) @ (X_de @ W_de)).relu()
    loss_de = out_de.sum()
    loss_de.backward()

    np.testing.assert_allclose(loss_sp.item(), loss_de.item(), atol=1e-3)
    np.testing.assert_allclose(X_sp.grad.to_numpy(), X_de.grad.to_numpy(), atol=1e-3)
    np.testing.assert_allclose(W_sp.grad.to_numpy(), W_de.grad.to_numpy(), atol=1e-3)


def test_semiring_spmv_all_modes():
    # Include an empty row (row 2) to verify identity outputs on empty rows
    row = np.array([0, 0, 1, 1, 3, 4, 4], dtype=np.int32)
    col = np.array([1, 3, 0, 4, 2, 1, 3], dtype=np.int32)
    val = np.array([2.0, 5.5, 1.25, 3.0, 4.0, 0.5, 2.0], dtype=np.float32)
    A = vksparse.csr_matrix((val, (row, col)), shape=(5, 5))
    indptr = A.indptr.to_numpy()
    indices = A.indices.to_numpy()
    data = A.data.to_numpy()

    xf = np.array([1.0, np.inf, 2.0, -3.0, 4.0], dtype=np.float32)
    for semi in ("plus_times", "min_plus", "max_plus"):
        if semi == "plus_times":
            xf_use = np.array([1.0, 2.0, -1.5, 0.5, 3.0], dtype=np.float32)
        elif semi == "max_plus":
            xf_use = np.array([1.0, -np.inf, 2.0, -3.0, 4.0], dtype=np.float32)
        else:
            xf_use = xf
        got = vksparse.semiring_spmv(A, vnp.asarray(xf_use), semiring=semi).to_numpy()
        ref = _cpu_csr_reference_semiring(indptr, indices, data, xf_use, semi)
        np.testing.assert_allclose(got, ref, atol=1e-5, equal_nan=True)

    xf_fin = np.array([1.0, 2.0, -1.5, 0.5, 3.0], dtype=np.float32)
    for semi in ("min_times", "max_times"):
        got = A.semiring_spmv(vnp.asarray(xf_fin), semiring=semi).to_numpy()
        ref = _cpu_csr_reference_semiring(indptr, indices, data, xf_fin, semi)
        np.testing.assert_allclose(got, ref, atol=1e-5)

    xb = np.array([0, 1, 0, 0, 1], dtype=np.int32)
    for semi in ("and_or", "min_idx"):
        got = vksparse.semiring_spmv(A, vnp.asarray(xb), semiring=semi).to_numpy()
        ref = _cpu_csr_reference_semiring(indptr, indices, data, xb, semi)
        np.testing.assert_array_equal(got, ref)

    xlbl = np.array([10, 4, 2, 7, 1], dtype=np.int32)
    for semi in ("min_first", "max_first"):
        got = vksparse.semiring_spmv(A, vnp.asarray(xlbl), semiring=semi).to_numpy()
        ref = _cpu_csr_reference_semiring(indptr, indices, data, xlbl, semi)
        np.testing.assert_array_equal(got, ref)


def test_csc_matrix_and_zero_copy_transpose_views():
    rng = np.random.default_rng(123)
    C_dense = rng.standard_normal((14, 11)).astype(np.float32)
    C_dense[np.abs(C_dense) < 0.7] = 0.0

    C = vksparse.csc_matrix(vnp.asarray(C_dense))
    assert vksparse.issparse(C) and vksparse.isspmatrix_csc(C) and not vksparse.isspmatrix_csr(C)
    np.testing.assert_allclose(C.toarray().to_numpy(), C_dense, atol=1e-5)
    np.testing.assert_allclose(C.sum(axis=0).to_numpy(), C_dense.sum(axis=0), atol=1e-4)
    np.testing.assert_allclose(C.sum(axis=1).to_numpy(), C_dense.sum(axis=1), atol=1e-4)
    np.testing.assert_allclose(C.diagonal().to_numpy(), np.diag(C_dense), atol=1e-5)

    # Zero-copy transpose views share exact same VkBuffer pointers
    csr_view = C.as_csr_transpose()
    assert csr_view.data._buf.ptr == C.data._buf.ptr
    assert csr_view.indices._buf.ptr == C.indices._buf.ptr
    assert csr_view.indptr._buf.ptr == C.indptr._buf.ptr
    np.testing.assert_allclose(csr_view.toarray().to_numpy(), C_dense.T, atol=1e-5)

    csc_round = csr_view.as_csc_transpose()
    assert csc_round.data._buf.ptr == C.data._buf.ptr

    # Products & rmul / rmatmul
    x = rng.standard_normal(11).astype(np.float32)
    xr = rng.standard_normal(14).astype(np.float32)
    X = rng.standard_normal((11, 4)).astype(np.float32)
    Xr = rng.standard_normal((3, 14)).astype(np.float32)
    np.testing.assert_allclose((C @ vnp.asarray(x)).to_numpy(), C_dense @ x, atol=1e-4)
    np.testing.assert_allclose((vnp.asarray(xr) @ C).to_numpy(), xr @ C_dense, atol=1e-4)
    np.testing.assert_allclose((C @ vnp.asarray(X)).to_numpy(), C_dense @ X, atol=1e-4)
    np.testing.assert_allclose((vnp.asarray(Xr) @ C).to_numpy(), Xr @ C_dense, atol=1e-4)

    # linalg solver interop on CSC SPD matrix
    P_csr = vksparse.diags([np.full(16, 4.0), -np.ones(15), -np.ones(15)], [0, 1, -1], format="csr")
    P_csc = P_csr.tocsc()
    b = rng.standard_normal(16).astype(np.float32)
    x_sol, info = sla.cg(P_csc, vnp.asarray(b), rtol=1e-5)
    assert info == 0
    np.testing.assert_allclose(P_csc.toarray().to_numpy() @ x_sol.to_numpy(), b, atol=1e-3)


def test_vktensors_linear_sparse_csr_autograd():
    rng = np.random.default_rng(7)
    X_np = rng.standard_normal((12, 16)).astype(np.float32)
    X_np[np.abs(X_np) < 0.8] = 0.0
    W_target = rng.standard_normal((12, 5)).astype(np.float32)

    X_csr = vksparse.csr_matrix(vnp.asarray(X_np))
    X_t = vktensors.Tensor(X_np, requires_grad=False)

    lin_sp = vktensors.nn.Linear(16, 5, bias=True, seed=42)
    lin_dn = vktensors.nn.Linear(16, 5, bias=True, seed=42)

    out_sp = lin_sp(X_csr)
    out_dn = lin_dn(X_t)
    np.testing.assert_allclose(out_sp.data.to_numpy(), out_dn.data.to_numpy(), rtol=1e-4, atol=1e-4)

    w_t = vktensors.Tensor(W_target, requires_grad=False)
    loss_sp = (out_sp * w_t).sum()
    loss_dn = (out_dn * w_t).sum()
    loss_sp.backward()
    loss_dn.backward()

    np.testing.assert_allclose(lin_sp.weight.grad, lin_dn.weight.grad, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(lin_sp.bias.grad, lin_dn.bias.grad, rtol=1e-4, atol=1e-4)

    # Also test bias=False and CSC input
    lin_nb_sp = vktensors.nn.Linear(16, 5, bias=False, seed=9)
    lin_nb_dn = vktensors.nn.Linear(16, 5, bias=False, seed=9)
    out_csc = lin_nb_sp(X_csr.tocsc())
    out_nb_dn = lin_nb_dn(X_t)
    np.testing.assert_allclose(out_csc.data.to_numpy(), out_nb_dn.data.to_numpy(), rtol=1e-4, atol=1e-4)
    (out_csc * w_t).sum().backward()
    (out_nb_dn * w_t).sum().backward()
    np.testing.assert_allclose(lin_nb_sp.weight.grad, lin_nb_dn.weight.grad, rtol=1e-4, atol=1e-4)

