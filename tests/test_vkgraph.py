"""Unit tests for vkgraph (Zero-copy GraphBLAS Semirings, PageRank, BFS, SSSP, CC, Louvain, Triangles, GCN)."""

import numpy as np
import vknumbers as vnp
from vknumbers._backend import _mem_tracker
import vkdataframes as vpd
import vksparse
import vktensors

import vkgraph


def _cpu_pagerank(n: int, edges, weights=None, directed: bool = True, damping: float = 0.85, max_iter: int = 200):
    A = np.zeros((n, n), dtype=np.float64)
    w_in = weights if weights is not None else [1.0] * len(edges)
    for (u, v), w in zip(edges, w_in):
        A[u, v] += w
        if not directed and u != v:
            A[v, u] += w
    out_deg = A.sum(axis=1)
    dangling = np.where(out_deg <= 0)[0]
    M = np.zeros_like(A)
    nz = out_deg > 0
    M[nz] = A[nz] / out_deg[nz, None]
    r = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(max_iter):
        d_sum = float(r[dangling].sum()) if len(dangling) else 0.0
        r_next = damping * (M.T @ r + d_sum / n) + (1.0 - damping) / n
        if np.abs(r_next - r).sum() < 1e-10:
            r = r_next
            break
        r = r_next
    return r.astype(np.float32)


def _cpu_triangles(n: int, adj_lists):
    per = np.zeros(n, dtype=np.int32)
    nbr_sets = [set(v for v in nbrs if v != u) for u, nbrs in enumerate(adj_lists)]
    total = 0
    for u in range(n):
        for v in nbr_sets[u]:
            if u < v:
                for w in (nbr_sets[u] & nbr_sets[v]):
                    if v < w:
                        total += 1
                        per[u] += 1
                        per[v] += 1
                        per[w] += 1
    return total, per


def _cpu_modularity(n: int, edges, comms, directed: bool = False):
    A = np.zeros((n, n), dtype=np.float64)
    for u, v in edges:
        A[u, v] += 1.0
        if not directed and u != v:
            A[v, u] += 1.0
    two_m = float(A.sum())
    deg = A.sum(axis=1)
    q = 0.0
    for u in range(n):
        for v in range(n):
            if comms[u] == comms[v]:
                q += A[u, v] - (deg[u] * deg[v]) / two_m
    return q / two_m


def test_karate_club_pagerank_bfs_khop_and_label_propagation():
    g, factions = vkgraph.karate_club()
    assert g.num_nodes == 34 and g.num_edges == 78

    # GPU PageRank: top-2 most influential leaders must be node 33 (Officer) and node 0 (Mr. Hi)!
    pr = g.pagerank().to_numpy()
    np.testing.assert_allclose(pr.sum(), 1.0, atol=1e-4)
    top2 = set(np.argsort(pr)[-2:].tolist())
    assert top2 == {0, 33}

    # BFS shortest path & k-hop GraphRAG neighborhood
    path = g.shortest_path(16, 26)
    assert path[0] == 16 and path[-1] == 26 and len(path) >= 4
    hops = g.k_hop_neighbors(0, k=2)
    assert hops[0] == 0 and 1 in hops and hops[1] == 1

    # Semi-supervised GPU Label Propagation from just 2 labeled leaders (0 & 33) recovers >90% of the club!
    seeds = np.full(34, -1, dtype=np.int32)
    seeds[0] = 0
    seeds[33] = 1
    pred = g.label_propagation(seeds, num_classes=2).to_numpy()
    acc = float((pred == factions).mean())
    assert acc >= 0.90

    # Symmetric normalized adjacency (dense & sparse) for GCNs
    A_hat = g.normalized_adjacency(add_self_loops=True).to_numpy()
    A_hat_sp = g.sparse_normalized_adjacency(add_self_loops=True).toarray().to_numpy()
    assert A_hat.shape == (34, 34)
    np.testing.assert_allclose(A_hat, A_hat.T, atol=1e-5)
    np.testing.assert_allclose(A_hat, A_hat_sp, atol=1e-5)

    # Summary HTML + SynthWave graph render
    desc = g.describe()
    assert "34" in str(desc) and "<table" in desc._repr_html_()
    im = vkgraph.render_graph(g, labels=factions, node_sizes=pr, highlight_path=path, class_names=["Mr. Hi", "Officer"])
    assert im.size == (860, 520)


def test_graph_from_dataframes_and_persistence(tmp_path):
    edges_df = vpd.DataFrame({"src": ["A", "B", "C"], "dst": ["B", "C", "A"]})
    g = vkgraph.Graph.from_dataframes(edges_df, src_col="src", dst_col="dst", name="triangle")
    assert g.num_nodes == 3 and g.num_edges == 3
    assert g.shortest_path("A", "C") == [0, 2]

    # Save & load roundtrip
    save_p = tmp_path / "tri.npz"
    g.save(save_p)
    g2 = vkgraph.Graph.load(save_p)
    assert g2.num_nodes == 3 and g2.num_edges == 3 and g2.node_ids == ["A", "B", "C"]


def test_zero_copy_vkdataframes_to_vksparse_to_vkgraph():
    src_np = np.array([0, 0, 1, 2, 3, 4, 7], dtype=np.int32)
    dst_np = np.array([1, 2, 3, 4, 5, 6, 8], dtype=np.int32)
    w_np = np.array([1.0, 2.0, 1.5, 3.0, 0.5, 2.5, 4.0], dtype=np.float32)

    edges_df = vpd.DataFrame(
        {
            "src": vnp.array(src_np, dtype=np.int32),
            "dst": vnp.array(dst_np, dtype=np.int32),
            "weight": vnp.array(w_np, dtype=np.float32),
        }
    )

    snap0 = _mem_tracker.snapshot()
    csr = vksparse.from_vkdataframes(edges_df, weight="weight", num_nodes=10, directed=True, already_sorted=True)
    g = vkgraph.from_csr(csr, directed=True)
    snap1 = _mem_tracker.snapshot()

    assert snap1["upload_bytes"] - snap0["upload_bytes"] == 0
    assert snap1["download_bytes"] - snap0["download_bytes"] == 0
    assert g.rowptr._buf.ptr == csr.rowptr._buf.ptr
    assert g.col._buf.ptr == csr.col._buf.ptr == edges_df["dst"]._data._buf.ptr
    assert g.val._buf.ptr == csr.val._buf.ptr == edges_df["weight"]._data._buf.ptr

    snap2 = _mem_tracker.snapshot()
    g_df = edges_df.to_graph(weight_col="weight", num_nodes=10, directed=True, already_sorted=True)
    snap3 = _mem_tracker.snapshot()
    assert snap3["upload_bytes"] - snap2["upload_bytes"] == 0
    assert snap3["download_bytes"] - snap2["download_bytes"] == 0
    assert g_df.col._buf.ptr == edges_df["dst"]._data._buf.ptr
    assert g_df.val._buf.ptr == edges_df["weight"]._data._buf.ptr


def test_directed_pagerank_with_dangling_node():
    edges = [(0, 1), (0, 2), (1, 2), (2, 0), (2, 3), (4, 0)]  # node 3 is a dangling sink
    weights = [1.0, 2.0, 1.0, 1.0, 0.5, 1.0]
    g = vkgraph.Graph(5, edges, weights=weights, directed=True)
    pr_gpu = g.pagerank(damping=0.85, max_iter=150, tol=1e-7).to_numpy()
    pr_cpu = _cpu_pagerank(5, edges, weights=weights, directed=True, damping=0.85)
    np.testing.assert_allclose(pr_gpu.sum(), 1.0, atol=1e-4)
    np.testing.assert_allclose(pr_gpu, pr_cpu, atol=1e-4)
    # Top-level helper works on csr_matrix directly
    pr_top = vkgraph.pagerank(g.csr, damping=0.85, max_iter=150, tol=1e-7).to_numpy()
    np.testing.assert_allclose(pr_top, pr_cpu, atol=1e-4)


def test_gpu_bfs_directed_parents_and_max_depth():
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (5, 4)]  # 5 unreachable from 0
    g = vkgraph.Graph(6, edges, directed=True)

    d = g.bfs(0).to_numpy()
    np.testing.assert_array_equal(d, np.array([0, 1, 1, 2, 3, -1], dtype=np.int32))

    d_depth1 = vkgraph.bfs(g, 0, max_depth=1).to_numpy()
    np.testing.assert_array_equal(d_depth1, np.array([0, 1, 1, -1, -1, -1], dtype=np.int32))

    d2, parents = g.bfs(0, return_parents=True)
    np.testing.assert_array_equal(d2.to_numpy(), d)
    p = parents.to_numpy()
    assert p[0] == 0 and p[1] == 0 and p[2] == 0 and p[3] in (1, 2) and p[4] == 3 and p[5] == -1


def test_gpu_sssp_tropical_semiring():
    # Direct edge 0->2 has weight 10.0, but multi-hop 0->1->3->2 has total weight 1.0+1.5+2.0=4.5
    edges = [(0, 2), (0, 1), (1, 3), (3, 2), (1, 2)]
    weights = [10.0, 1.0, 1.5, 2.0, 8.0]
    g = vkgraph.Graph(5, edges, weights=weights, directed=True)  # node 4 is isolated/unreachable

    dist = vkgraph.sssp(g, 0).to_numpy()
    np.testing.assert_allclose(dist[:4], np.array([0.0, 1.0, 4.5, 2.5], dtype=np.float32), atol=1e-5)
    assert np.isinf(dist[4]) and dist[4] > 0

    assert g.shortest_path(0, 2, weighted=False) == [0, 2]
    assert g.shortest_path(0, 2, weighted=True) == [0, 1, 3, 2]
    assert g.shortest_path(0, 4, weighted=True) == []


def test_gpu_connected_components():
    # 3 components: {0,1,2}, {3}, and chain {4,5,...,13}
    edges = [(0, 1), (1, 2)] + [(i, i + 1) for i in range(4, 13)]
    g = vkgraph.Graph(14, edges, directed=False)
    labels = g.connected_components().to_numpy()
    assert len(set(labels.tolist())) == 3
    assert labels[0] == labels[1] == labels[2] == 0
    assert labels[3] == 3
    assert len(set(labels[4:].tolist())) == 1 and labels[4] == 4

    # Directed graph weakly connected components
    g_dir = vkgraph.Graph(5, [(0, 1), (2, 1), (3, 4)], directed=True)
    cc_dir = vkgraph.connected_components(g_dir).to_numpy()
    assert cc_dir[0] == cc_dir[1] == cc_dir[2]
    assert cc_dir[3] == cc_dir[4] and cc_dir[0] != cc_dir[3]


def test_gpu_triangle_count():
    # K5: C(5, 3) = 10 triangles total, C(4, 2) = 6 triangles per vertex
    k5_edges = [(u, v) for u in range(5) for v in range(u + 1, 5)]
    g_k5 = vkgraph.Graph(5, k5_edges, directed=False)
    assert g_k5.triangle_count() == 10
    np.testing.assert_array_equal(g_k5.triangle_count(per_node=True).to_numpy(), np.full(5, 6, dtype=np.int32))

    # Bipartite K_{3,3}: 0 triangles
    bip_edges = [(u, 3 + v) for u in range(3) for v in range(3)]
    assert vkgraph.Graph(6, bip_edges, directed=False).triangle_count() == 0

    # Zachary's Karate Club exact match vs CPU enumeration
    g_kc, _ = vkgraph.karate_club()
    adj = [g_kc.neighbors(u) for u in range(g_kc.num_nodes)]
    total_ref, per_ref = _cpu_triangles(g_kc.num_nodes, adj)
    assert total_ref == 45
    assert g_kc.triangle_count() == total_ref
    np.testing.assert_array_equal(g_kc.triangle_count(per_node=True).to_numpy(), per_ref)


def test_gpu_louvain_community_detection():
    # Two K5 cliques connected by single bridge edge (4, 5)
    edges = (
        [(u, v) for u in range(5) for v in range(u + 1, 5)]
        + [(5 + u, 5 + v) for u in range(5) for v in range(u + 1, 5)]
        + [(4, 5)]
    )
    g_barbell = vkgraph.Graph(10, edges, directed=False)
    comms, q = g_barbell.louvain()
    c_np = comms.to_numpy()
    assert len(set(c_np[:5].tolist())) == 1
    assert len(set(c_np[5:].tolist())) == 1
    assert c_np[0] != c_np[5]
    assert q > 0.35
    np.testing.assert_allclose(q, _cpu_modularity(10, edges, c_np), atol=1e-4)

    # Karate club multi-level modularity optimization
    g_kc, _ = vkgraph.karate_club()
    kc_comms, kc_q = vkgraph.louvain(g_kc)
    kc_np = kc_comms.to_numpy()
    assert kc_np.shape == (34,)
    assert kc_np[0] != kc_np[33]  # Mr. Hi vs Officer
    assert kc_q > 0.35
    np.testing.assert_allclose(kc_q, _cpu_modularity(34, list(zip(g_kc.src.tolist(), g_kc.dst.tolist())), kc_np), atol=1e-4)


def test_sparse_gcn_vktensors_training_step():
    g, factions = vkgraph.karate_club()
    A_hat = g.sparse_normalized_adjacency(add_self_loops=True)
    X_in = vktensors.Tensor(np.eye(34, dtype=np.float32), requires_grad=False)
    l1 = vktensors.nn.Linear(34, 8, seed=1)
    l2 = vktensors.nn.Linear(8, 2, seed=2)
    opt = vktensors.optim.Adam(l1.parameters() + l2.parameters(), lr=0.05)

    y_onehot = np.zeros((34, 2), dtype=np.float32)
    y_onehot[0, factions[0]] = 1.0
    y_onehot[33, factions[33]] = 1.0
    mask = vktensors.Tensor(np.array([1.0 if i in (0, 33) else 0.0 for i in range(34)], dtype=np.float32).reshape(-1, 1))
    targets = vktensors.Tensor(y_onehot)

    losses = []
    for _ in range(15):
        opt.zero_grad()
        h = (A_hat @ l1(X_in)).relu()
        logits = A_hat @ l2(h)
        diff = (logits - targets) * mask
        loss = (diff * diff).sum()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]


def test_fused_pagerank_matches_cpu_without_dangling():
    n = 100  # deliberately not a multiple of the workgroup size
    edges = [(i, (i + 1) % n) for i in range(n)] + [(i, (i * 7 + 3) % n) for i in range(n)]
    g = vkgraph.Graph(n, edges, directed=True)

    pr = g.pagerank(damping=0.85, max_iter=30, tol=0.0).to_numpy()
    ref = _cpu_pagerank(n, edges, directed=True, damping=0.85, max_iter=30)

    np.testing.assert_allclose(pr, ref, atol=1e-5, rtol=1e-5)
    assert abs(float(pr.sum()) - 1.0) < 1e-4

    # The convergence-check window must not change the result.
    pr_window = g.pagerank(damping=0.85, max_iter=30, tol=0.0, check_every=1).to_numpy()
    np.testing.assert_allclose(pr, pr_window, atol=1e-6, rtol=1e-6)
