"""vkgraph.graph: Zero-copy Vulkan GPU Graph over vksparse CSR and GraphBLAS semirings."""

from __future__ import annotations

import html as _html
import json
import math
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import vknumbers as vnp
import vksparse
from vknumbers import cub as _cub
from vknumbers.cub import _read_i32
from vknumbers.ndarray import ndarray
from vksparse._kernels import (
    _GLSL_PAIR_HEADS,
    coo_to_csr as _coo_to_csr,
    fill_f32 as _fill_f32,
    fill_i32 as _fill_i32,
    fill_one_hot as _fill_one_hot,
    fill_u32_into as _fill_u32_into,
    gather as _gather,
    indptr_from_rows as _indptr_from_rows,
    non_equal_flags_i32 as _non_equal_flags_i32,
)

from ._kernels import _dispatch_shader, _groups, pagerank_step, scatter_iota_i32, zero_scalar


class _GraphSummary(str):
    def __new__(cls, text: str, html_table: str) -> "_GraphSummary":
        obj = super().__new__(cls, text)
        obj._html = html_table
        return obj

    def _repr_html_(self) -> str:
        return self._html


class Graph:
    """In-VRAM Vulkan GPU Graph backed zero-copy by ``vksparse.csr_matrix``.

    Examples
    --------
    >>> g = Graph.from_edge_list([(0, 1), (1, 2), (2, 0)])
    >>> pr = g.pagerank()
    >>> dist = g.bfs(0)
    >>> path = g.shortest_path(0, 2)
    """

    def __init__(
        self,
        num_nodes: int,
        edges: Sequence[Tuple[int, int]],
        *,
        weights: Optional[Sequence[float]] = None,
        node_features: Optional[Any] = None,
        node_ids: Optional[Sequence[Any]] = None,
        node_metadata: Optional[Sequence[Any]] = None,
        directed: bool = False,
        name: str = "graph",
    ) -> None:
        self.num_nodes = int(num_nodes)
        self.directed = bool(directed)
        self.name = str(name)

        self.node_ids: List[Any] = list(node_ids) if node_ids is not None else list(range(self.num_nodes))
        self.id_to_idx: Dict[Any, int] = {nid: i for i, nid in enumerate(self.node_ids)}
        self.node_metadata: List[Any] = (
            list(node_metadata) if node_metadata is not None else [None] * self.num_nodes
        )

        src_list, dst_list, w_list = [], [], []
        w_in = list(weights) if weights is not None else [1.0] * len(edges)
        csr_src, csr_dst, csr_w = [], [], []
        seen_undir: Dict[Tuple[int, int], int] = {}

        for (u_raw, v_raw), w in zip(edges, w_in):
            u = self.id_to_idx[u_raw] if u_raw in self.id_to_idx else int(u_raw)
            v = self.id_to_idx[v_raw] if v_raw in self.id_to_idx else int(v_raw)
            if not (0 <= u < self.num_nodes and 0 <= v < self.num_nodes):
                continue
            wf = float(w)
            src_list.append(u)
            dst_list.append(v)
            w_list.append(wf)

            if self.directed:
                csr_src.append(u)
                csr_dst.append(v)
                csr_w.append(wf)
            else:
                # Match dense A[u, v] = w; A[v, u] = w without doubling reverse pairs
                if (u, v) in seen_undir:
                    idx0 = seen_undir[(u, v)]
                    csr_w[idx0] = wf
                    if u != v:
                        idx1 = seen_undir[(v, u)]
                        csr_w[idx1] = wf
                else:
                    seen_undir[(u, v)] = len(csr_src)
                    csr_src.append(u)
                    csr_dst.append(v)
                    csr_w.append(wf)
                    if u != v:
                        seen_undir[(v, u)] = len(csr_src)
                        csr_src.append(v)
                        csr_dst.append(u)
                        csr_w.append(wf)

        self._src_cache: Optional[np.ndarray] = np.array(src_list, dtype=np.int32)
        self._dst_cache: Optional[np.ndarray] = np.array(dst_list, dtype=np.int32)
        self._weights_cache: Optional[np.ndarray] = np.array(w_list, dtype=np.float32)
        self._num_edges_input: int = len(src_list)

        if csr_src:
            r_np = np.array(csr_src, dtype=np.int32)
            c_np = np.array(csr_dst, dtype=np.int32)
            v_np = np.array(csr_w, dtype=np.float32)
            d_s, i_s, p_s = _coo_to_csr(
                r_np, c_np, v_np, (self.num_nodes, self.num_nodes), sum_duplicates=self.directed
            )
            self.csr = vksparse.csr_matrix((d_s, i_s, p_s), shape=(self.num_nodes, self.num_nodes))
        else:
            self.csr = vksparse.csr_matrix(
                (
                    ndarray._empty_uninit((0,), np.float32),
                    ndarray._empty_uninit((0,), np.int32),
                    _fill_i32(self.num_nodes + 1, 0),
                ),
                shape=(self.num_nodes, self.num_nodes),
            )

        self._init_features(node_features)
        self._init_caches()

    def _init_features(self, node_features: Optional[Any]) -> None:
        if node_features is not None:
            if isinstance(node_features, vnp.ndarray):
                self.features: Optional[vnp.ndarray] = (
                    node_features if node_features.dtype == np.dtype(np.float32) else node_features.astype(np.float32)
                )
            elif hasattr(node_features, "_columns") and hasattr(node_features, "columns"):
                self.features = vnp.column_stack(
                    [node_features[c]._data for c in node_features.columns]
                ).astype(np.float32)
            else:
                self.features = vnp.array(np.asarray(node_features, dtype=np.float32), dtype=np.float32)
        else:
            self.features = None

    def _init_caches(self) -> None:
        self._adj_gpu: Optional[vnp.ndarray] = None
        self._csr_in: Optional[vksparse.csr_matrix] = None if self.directed else self.csr
        self._simple_csr: Optional[vksparse.csr_matrix] = None
        self._undir_csr: Optional[vksparse.csr_matrix] = None if self.directed else self.csr

    # ---------------- Zero-copy GPU properties ----------------
    @property
    def rowptr(self) -> ndarray:
        return self.csr.indptr

    @property
    def col(self) -> ndarray:
        return self.csr.indices

    @property
    def val(self) -> ndarray:
        return self.csr.data

    @property
    def src(self) -> np.ndarray:
        if self._src_cache is None:
            r, c, w = self.csr.tocoo()
            self._src_cache = r.to_numpy()
            self._dst_cache = c.to_numpy()
            self._weights_cache = w.to_numpy()
        return self._src_cache

    @property
    def dst(self) -> np.ndarray:
        if self._dst_cache is None:
            _ = self.src
        assert self._dst_cache is not None
        return self._dst_cache

    @property
    def weights(self) -> np.ndarray:
        if self._weights_cache is None:
            _ = self.src
        assert self._weights_cache is not None
        return self._weights_cache

    @property
    def num_edges(self) -> int:
        return int(self._num_edges_input)

    def __len__(self) -> int:
        return self.num_nodes

    def _resolve_node(self, node: Any) -> int:
        if node in self.id_to_idx:
            return self.id_to_idx[node]
        idx = int(node)
        if not (0 <= idx < self.num_nodes):
            raise KeyError(f"Node {node!r} not in graph")
        return idx

    # ---------------- Constructors ----------------
    @classmethod
    def from_csr(
        cls,
        csr: vksparse.csr_matrix,
        *,
        directed: bool = False,
        node_features: Optional[Any] = None,
        node_ids: Optional[Sequence[Any]] = None,
        node_metadata: Optional[Sequence[Any]] = None,
        name: str = "graph",
        num_edges: Optional[int] = None,
    ) -> "Graph":
        """Wrap an existing ``vksparse.csr_matrix`` zero-copy as a ``vkgraph.Graph``."""
        if csr.shape[0] != csr.shape[1]:
            raise ValueError(f"Graph adjacency CSR must be square, got {csr.shape}")
        obj = cls.__new__(cls)
        obj.num_nodes = int(csr.shape[0])
        obj.directed = bool(directed)
        obj.name = str(name)
        obj.csr = csr
        obj._num_edges_input = int(num_edges) if num_edges is not None else int(csr.nnz)
        obj._src_cache = None
        obj._dst_cache = None
        obj._weights_cache = None
        obj.node_ids = list(node_ids) if node_ids is not None else list(range(obj.num_nodes))
        obj.id_to_idx = {nid: i for i, nid in enumerate(obj.node_ids)}
        obj.node_metadata = (
            list(node_metadata) if node_metadata is not None else [None] * obj.num_nodes
        )
        obj._init_features(node_features)
        obj._init_caches()
        return obj

    @classmethod
    def from_edge_list(
        cls,
        edges: Sequence[Tuple[Any, Any]],
        *,
        num_nodes: Optional[int] = None,
        weights: Optional[Sequence[float]] = None,
        node_features: Optional[Any] = None,
        node_ids: Optional[Sequence[Any]] = None,
        node_metadata: Optional[Sequence[Any]] = None,
        directed: bool = False,
        name: str = "graph",
    ) -> "Graph":
        """Build a GPU Graph from a list of ``(u, v)`` pairs."""
        if node_ids is None and num_nodes is None:
            seen: Dict[Any, int] = {}
            for u, v in edges:
                seen.setdefault(u, len(seen))
                seen.setdefault(v, len(seen))
            node_ids = list(seen.keys())
            num_nodes = len(node_ids)
        elif num_nodes is None:
            assert node_ids is not None
            num_nodes = len(node_ids)
        return cls(
            num_nodes=num_nodes,
            edges=edges,
            weights=weights,
            node_features=node_features,
            node_ids=node_ids,
            node_metadata=node_metadata,
            directed=directed,
            name=name,
        )

    @classmethod
    def from_vkdataframes(
        cls,
        edges_df: Any,
        *,
        src_col: str = "src",
        dst_col: str = "dst",
        weight_col: Optional[str] = None,
        nodes_df: Optional[Any] = None,
        id_col: str = "id",
        feature_cols: Optional[Sequence[str]] = None,
        num_nodes: Optional[int] = None,
        directed: bool = False,
        already_sorted: bool = False,
        sum_duplicates: bool = False,
        name: str = "graph",
    ) -> "Graph":
        """Build a GPU Graph directly from ``vkdataframes.DataFrame`` tables (zero-copy for integer IDs)."""
        src_s = edges_df[src_col]
        dst_s = edges_df[dst_col]
        src_is_str = getattr(src_s, "is_string", False)
        dst_is_str = getattr(dst_s, "is_string", False)
        nodes_id_is_str = nodes_df is not None and getattr(nodes_df[id_col], "is_string", False)

        node_feats: Optional[Any] = None
        if nodes_df is not None and feature_cols is not None:
            node_feats = vnp.column_stack([nodes_df[c]._data for c in feature_cols]).astype(np.float32)

        if not src_is_str and not dst_is_str and not nodes_id_is_str:
            n_nodes = num_nodes
            node_ids_arg: Optional[Sequence[Any]] = None
            if nodes_df is not None:
                n_nodes = len(nodes_df) if n_nodes is None else n_nodes
                # Check if node IDs are trivial 0..N-1 without forcing unnecessary upload
                ids_col = nodes_df[id_col]
                if id_col in nodes_df._columns:
                    node_ids_arg = ids_col.to_list()
            csr = vksparse.from_vkdataframes(
                edges_df,
                src=src_col,
                dst=dst_col,
                weight=weight_col,
                num_nodes=n_nodes,
                directed=directed,
                already_sorted=already_sorted,
                sum_duplicates=sum_duplicates,
            )
            return cls.from_csr(
                csr,
                directed=directed,
                node_features=node_feats,
                node_ids=node_ids_arg,
                name=name,
                num_edges=len(edges_df),
            )

        # String node identifiers fallback (preserves original label order)
        srcs = src_s.to_list()
        dsts = dst_s.to_list()
        edges = list(zip(srcs, dsts))
        weights = edges_df[weight_col].to_list() if weight_col is not None else None
        node_ids = nodes_df[id_col].to_list() if nodes_df is not None else None
        return cls.from_edge_list(
            edges,
            num_nodes=num_nodes,
            weights=weights,
            node_features=node_feats,
            node_ids=node_ids,
            directed=directed,
            name=name,
        )

    @classmethod
    def from_dataframes(
        cls,
        edges_df: Any,
        *,
        src_col: str = "src",
        dst_col: str = "dst",
        weight_col: Optional[str] = None,
        nodes_df: Optional[Any] = None,
        id_col: str = "id",
        directed: bool = False,
        name: str = "graph",
    ) -> "Graph":
        """Build a GPU Graph directly from ``vkdataframes.DataFrame`` tables (plug-and-play!)."""
        return cls.from_vkdataframes(
            edges_df,
            src_col=src_col,
            dst_col=dst_col,
            weight_col=weight_col,
            nodes_df=nodes_df,
            id_col=id_col,
            directed=directed,
            name=name,
        )

    # ---------------- Internal CSR helpers ----------------
    def _get_in_csr(self) -> vksparse.csr_matrix:
        if not self.directed:
            return self.csr
        if self._csr_in is None:
            self._csr_in = self.csr.transpose()
        return self._csr_in

    def _get_undirected_csr(self, *, dedup_simple: bool = False) -> vksparse.csr_matrix:
        if dedup_simple and self._simple_csr is not None:
            return self._simple_csr
        if not dedup_simple and not self.directed:
            return self.csr
        if not dedup_simple and self._undir_csr is not None:
            return self._undir_csr

        n = self.num_nodes
        if self.csr.nnz == 0:
            if dedup_simple:
                self._simple_csr = self.csr
                return self._simple_csr
            self._undir_csr = self.csr
            return self._undir_csr

        r, c, v = self.csr.tocoo()
        if dedup_simple:
            # Drop self-loops and keep canonical unique symmetric (u, v) pairs with unit weight
            nz = _non_equal_flags_i32(r, c)
            r = _cub.select_flagged(r, nz)
            c = _cub.select_flagged(c, nz)
            if r.size == 0:
                empty = vksparse.csr_matrix(
                    (
                        ndarray._empty_uninit((0,), np.float32),
                        ndarray._empty_uninit((0,), np.int32),
                        _fill_i32(n + 1, 0),
                    ),
                    shape=(n, n),
                )
                self._simple_csr = empty
                return empty
            r_all = vnp.concatenate([r, c])
            c_all = vnp.concatenate([c, r])
            perm = _cub.argsort(c_all)
            r1 = _gather(r_all, perm)
            r_s, perm = _cub.sort_pairs(r1, perm)
            c_s = _gather(c_all, perm)
            heads = ndarray._empty_uninit((r_s.size,), np.int32)
            _cub._launch(
                "sp_pairheads",
                _GLSL_PAIR_HEADS,
                [r_s, c_s, heads],
                struct.pack("<I", r_s.size),
                _groups(r_s.size),
            )
            starts = _cub.flagged_indices(heads)
            if starts.size < r_s.size:
                r_s = _gather(r_s, starts)
                c_s = _gather(c_s, starts)
            w_s = _fill_f32(r_s.size, 1.0)
            p_s = _indptr_from_rows(r_s, n)
            simple = vksparse.csr_matrix((w_s, c_s, p_s), shape=(n, n))
            self._simple_csr = simple
            return simple

        # Weakly undirected weighted adjacency (symmetrize off-diagonal directed edges)
        nz = _non_equal_flags_i32(r, c)
        rr = _cub.select_flagged(c, nz)
        rc = _cub.select_flagged(r, nz)
        rv = _cub.select_flagged(v, nz)
        if rr.size > 0:
            r_all = vnp.concatenate([r, rr])
            c_all = vnp.concatenate([c, rc])
            v_all = vnp.concatenate([v, rv])
        else:
            r_all, c_all, v_all = r, c, v
        d_s, i_s, p_s = _coo_to_csr(r_all, c_all, v_all, (n, n), sum_duplicates=True)
        undir = vksparse.csr_matrix((d_s, i_s, p_s), shape=(n, n))
        self._undir_csr = undir
        return undir

    def _csr_with_unit_diagonal(self) -> vksparse.csr_matrix:
        n = self.num_nodes
        if n == 0:
            return self.csr
        if self.csr.nnz == 0:
            return vksparse.eye(n, format="csr")
        r, c, w = self.csr.tocoo()
        nz = _non_equal_flags_i32(r, c)
        r_off = _cub.select_flagged(r, nz)
        c_off = _cub.select_flagged(c, nz)
        w_off = _cub.select_flagged(w, nz)
        iota = _cub._iota(n)
        ones = _fill_f32(n, 1.0)
        if r_off.size > 0:
            r_all = vnp.concatenate([r_off, iota])
            c_all = vnp.concatenate([c_off, iota])
            w_all = vnp.concatenate([w_off, ones])
        else:
            r_all, c_all, w_all = iota, iota, ones
        d_s, i_s, p_s = _coo_to_csr(r_all, c_all, w_all, (n, n), sum_duplicates=True)
        return vksparse.csr_matrix((d_s, i_s, p_s), shape=(n, n))

    # ---------------- Sparse & Dense Adjacency ----------------
    def sparse_adjacency(self, *, add_self_loops: bool = False) -> vksparse.csr_matrix:
        """Return the ``(N, N)`` adjacency matrix as a ``vksparse.csr_matrix`` in VRAM."""
        if not add_self_loops:
            return self.csr
        return self._csr_with_unit_diagonal()

    def sparse_normalized_adjacency(self, *, add_self_loops: bool = True) -> vksparse.csr_matrix:
        """Return sparse symmetric normalized ``D^(-1/2) A D^(-1/2)`` in VRAM (zero dense O(N^2) matrix)."""
        n = self.num_nodes
        if n == 0:
            return self.csr
        A = self._csr_with_unit_diagonal() if add_self_loops else self.csr
        if A.nnz == 0:
            return A
        deg = A.sum(axis=1)
        inv_sqrt = vnp.where(deg > 0.0, 1.0 / vnp.sqrt(vnp.maximum(deg, 1e-12)), 0.0).astype(np.float32).contiguous()
        val_out = ndarray._empty_uninit((A.nnz,), np.float32)
        _dispatch_shader(
            "scale_csr_sym.comp",
            [A.indptr, A.indices, A.data, inv_sqrt, val_out],
            struct.pack("<I", n),
            _groups(n),
        )
        return vksparse.csr_matrix((val_out, A.indices, A.indptr), shape=(n, n))

    def adjacency_matrix(self, *, add_self_loops: bool = False) -> vnp.ndarray:
        """Return the ``(N, N)`` dense adjacency matrix in Vulkan GPU VRAM."""
        if not add_self_loops and self._adj_gpu is not None:
            return self._adj_gpu
        n = self.num_nodes
        if n == 0:
            return vnp.zeros((0, 0), dtype=np.float32)
        if not add_self_loops:
            self._adj_gpu = self.csr.toarray()
            return self._adj_gpu
        return self._csr_with_unit_diagonal().toarray()

    def normalized_adjacency(self, *, add_self_loops: bool = True) -> vnp.ndarray:
        """Return symmetric normalized adjacency ``D^(-1/2) A_tilde D^(-1/2)`` in GPU VRAM for GCNs."""
        return self.sparse_normalized_adjacency(add_self_loops=add_self_loops).toarray()

    def degree(self) -> vnp.ndarray:
        """Compute every node's degree (weighted row sum) on Vulkan GPU."""
        return self.csr.sum(axis=1)

    def neighbors(self, node: Any) -> List[int]:
        """Return direct 1-hop neighbor indices of ``node`` from GPU CSR."""
        u = self._resolve_node(node)
        if self.csr.nnz == 0:
            return []
        vnp.flush()
        start = _read_i32(self.csr.indptr, u)
        end = _read_i32(self.csr.indptr, u + 1)
        if end <= start:
            return []
        cols = self.csr.indices._buf.download(
            (end - start,),
            np.dtype(np.int32),
            offset=self.csr.indices._offset + start * 4,
        )
        return list(dict.fromkeys(cols.tolist()))

    # ---------------- GraphBLAS Semiring Analytics ----------------
    def pagerank(
        self,
        *,
        damping: float = 0.85,
        max_iter: int = 100,
        tol: float = 1e-6,
        check_every: int = 10,
    ) -> vnp.ndarray:
        """Compute PageRank scores via ``(*, +)`` power iteration on the GPU.

        On graphs without dangling nodes one fused kernel performs the SpMV,
        damping, base term and |delta| reduction per iteration. Convergence is
        checked every ``check_every`` iterations to keep the loop on the device;
        the reported delta is the total change across that window.
        """
        n = self.num_nodes
        if n == 0:
            return vnp.zeros((0,), dtype=np.float32)

        A_in = self._get_in_csr()
        out_deg = self.csr.sum(axis=1)
        inv_out = vnp.where(out_deg > 0.0, 1.0 / vnp.maximum(out_deg, 1e-12), 0.0).contiguous()
        has_dangling = bool(float(vnp.min(out_deg).item()) <= 0.0)

        d_f = float(damping)
        base_tp = float((1.0 - damping) / n)

        if not has_dangling:
            r = _fill_f32(n, 1.0 / n)
            out = ndarray._empty_uninit((n,), np.float32)
            diff = vnp.zeros(1, dtype=np.float32)
            groups = (n + 63) // 64
            every = max(1, int(check_every))
            remaining = int(max_iter)
            while remaining > 0:
                steps = min(every, remaining)
                for _ in range(steps):
                    zero_scalar[1](diff)
                    pagerank_step[groups](
                        A_in.rowptr, A_in.col, A_in.val, r, inv_out, out,
                        diff, n, np.float32(d_f), np.float32(base_tp),
                    )
                    r, out = out, r
                remaining -= steps
                if float(diff.item()) < tol:
                    break
            return r

        # Graphs with dangling nodes keep the reference path: their mass term
        # needs a second device reduction before the update.
        dangling_mask = vnp.where(out_deg <= 0.0, 1.0, 0.0).contiguous()
        r = _fill_f32(n, 1.0 / n)
        for _ in range(int(max_iter)):
            scaled = (r * inv_out).contiguous()
            prop = A_in._spmv(scaled) * np.float32(d_f)
            d_mass = float(vnp.sum(r * dangling_mask).item()) * d_f / n
            r_next = prop + (base_tp + d_mass)
            delta = float(vnp.sum(vnp.abs(r_next - r)).item())
            r = r_next
            if delta < tol:
                break
        return r

    def bfs(
        self,
        source: Any,
        *,
        max_depth: Optional[int] = None,
        return_parents: bool = False,
    ) -> Union[ndarray, Tuple[ndarray, ndarray]]:
        """Breadth-First Search on GPU via GraphBLAS ``(AND, OR)`` semiring SpMV."""
        src = self._resolve_node(source)
        n = self.num_nodes
        if n == 0:
            empty = ndarray._empty_uninit((0,), np.int32)
            return (empty, empty) if return_parents else empty

        visited = _fill_one_hot(n, src, 0, 1, np.int32)
        dist = _fill_one_hot(n, src, -1, 0, np.int32)
        parent = _fill_one_hot(n, src, -1, src, np.int32) if return_parents else ndarray._empty_uninit((1,), np.int32)
        limit = (n - 1) if max_depth is None else max(0, int(max_depth))
        if limit == 0 or self.csr.nnz == 0:
            return (dist, parent) if return_parents else dist

        A_in = self._get_in_csr()
        cur_f = _fill_one_hot(n, src, 0, 1, np.int32)
        nxt_f = _fill_i32(n, 0)
        reached = ndarray._empty_uninit((n,), np.int32)
        changed = ndarray._empty_uninit((1,), np.int32)
        semiring = "min_idx" if return_parents else "and_or"
        has_parent_flag = 1 if return_parents else 0

        for level in range(1, limit + 1):
            _fill_u32_into(changed, 0)
            with vnp.batch():
                A_in.semiring_spmv(cur_f, semiring=semiring, out=reached)
                _dispatch_shader(
                    "bfs_update.comp",
                    [reached, visited, dist, parent, nxt_f, changed],
                    struct.pack("<IiI", n, level, has_parent_flag),
                    _groups(n),
                )
            vnp.flush()
            if _read_i32(changed, 0) == 0:
                break
            cur_f, nxt_f = nxt_f, cur_f

        return (dist, parent) if return_parents else dist

    def k_hop_neighbors(self, node: Any, *, k: int = 2) -> Dict[int, int]:
        """Return ``{node_idx: hop_distance}`` within ``k`` hops using GPU BFS."""
        dist = self.bfs(node, max_depth=int(k)).to_numpy()
        return {int(i): int(d) for i, d in enumerate(dist) if d >= 0}

    def sssp(
        self,
        source: Any,
        *,
        max_iter: Optional[int] = None,
        return_predecessors: bool = False,
    ) -> Union[ndarray, Tuple[ndarray, ndarray]]:
        """Single-Source Shortest Paths (Bellman-Ford) via tropical ``(+, min)`` semiring SpMV."""
        src = self._resolve_node(source)
        n = self.num_nodes
        if n == 0:
            empty_f = ndarray._empty_uninit((0,), np.float32)
            empty_i = ndarray._empty_uninit((0,), np.int32)
            return (empty_f, empty_i) if return_predecessors else empty_f

        dist = _fill_one_hot(n, src, 0x7F800000, 0x00000000, np.float32)
        A_in = self._get_in_csr()
        iters = (n - 1) if max_iter is None else max(0, int(max_iter))

        if iters > 0 and A_in.nnz > 0:
            cand = ndarray._empty_uninit((n,), np.float32)
            changed = ndarray._empty_uninit((1,), np.int32)
            for _ in range(iters):
                _fill_u32_into(changed, 0)
                with vnp.batch():
                    A_in.semiring_spmv(dist, semiring="min_plus", out=cand)
                    _dispatch_shader(
                        "sssp_relax.comp",
                        [cand, dist, changed],
                        struct.pack("<I", n),
                        _groups(n),
                    )
                vnp.flush()
                if _read_i32(changed, 0) == 0:
                    break

        if not return_predecessors:
            return dist
        if A_in.nnz == 0:
            return dist, _fill_one_hot(n, src, -1, src, np.int32)
        pred = ndarray._empty_uninit((n,), np.int32)
        _dispatch_shader(
            "sssp_pred.comp",
            [A_in.indptr, A_in.indices, A_in.data, dist, pred],
            struct.pack("<II", n, src),
            _groups(n),
        )
        return dist, pred

    def shortest_path(self, start: Any, goal: Any, *, weighted: bool = False) -> List[int]:
        """Find the shortest path between ``start`` and ``goal`` on GPU (BFS or tropical SSSP)."""
        s, g = self._resolve_node(start), self._resolve_node(goal)
        if s == g:
            return [s]
        if weighted:
            _, parent_arr = self.sssp(s, return_predecessors=True)
        else:
            _, parent_arr = self.bfs(s, return_parents=True)
        parent = parent_arr.to_numpy().tolist()
        if parent[g] < 0:
            return []
        path = []
        cur = g
        seen = set()
        while True:
            path.append(cur)
            if cur == s:
                break
            if cur in seen or parent[cur] < 0:
                return []
            seen.add(cur)
            cur = parent[cur]
        return path[::-1]

    def connected_components(self) -> ndarray:
        """Connected components on GPU via ``(first, min)`` label propagation + pointer jumping."""
        n = self.num_nodes
        if n == 0:
            return ndarray._empty_uninit((0,), np.int32)
        A_sym = self._get_undirected_csr(dedup_simple=False)
        lbl_a = _cub._iota(n)
        if A_sym.nnz == 0:
            return lbl_a
        lbl_b = ndarray._empty_uninit((n,), np.int32)
        nbr_min = ndarray._empty_uninit((n,), np.int32)
        changed = ndarray._empty_uninit((1,), np.int32)
        cur = lbl_a
        nxt = lbl_b
        for _ in range(max(n, 1)):
            _fill_u32_into(changed, 0)
            with vnp.batch():
                A_sym.semiring_spmv(cur, semiring="min_first", out=nbr_min)
                _dispatch_shader(
                    "cc_update.comp",
                    [nbr_min, cur, nxt, changed],
                    struct.pack("<II", n, 0),
                    _groups(n),
                )
                _dispatch_shader(
                    "cc_update.comp",
                    [nbr_min, nxt, cur, changed],
                    struct.pack("<II", n, 1),
                    _groups(n),
                )
            vnp.flush()
            if _read_i32(changed, 0) == 0:
                break
        for _ in range(int(math.ceil(math.log2(max(n, 2)))) + 1):
            _fill_u32_into(changed, 0)
            with vnp.batch():
                _dispatch_shader(
                    "cc_update.comp",
                    [nbr_min, cur, nxt, changed],
                    struct.pack("<II", n, 1),
                    _groups(n),
                )
            vnp.flush()
            cur, nxt = nxt, cur
            if _read_i32(changed, 0) == 0:
                break
        return cur

    def triangle_count(self, *, per_node: bool = False) -> Union[int, ndarray]:
        """Exact triangle counting on GPU via sorted CSR neighbor set intersection."""
        n = self.num_nodes
        if n == 0:
            return ndarray._empty_uninit((0,), np.int32) if per_node else 0
        A_u = self._get_undirected_csr(dedup_simple=True)
        tri_node = _fill_i32(n, 0)
        tri_total = _fill_i32(1, 0)
        if A_u.nnz > 0:
            _dispatch_shader(
                "triangle_count.comp",
                [A_u.indptr, A_u.indices, tri_node, tri_total],
                struct.pack("<II", n, A_u.nnz),
                _groups(A_u.nnz),
            )
        if per_node:
            return tri_node
        vnp.flush()
        return _read_i32(tri_total, 0)

    def louvain(
        self,
        *,
        resolution: float = 1.0,
        max_iter: int = 20,
        max_levels: int = 10,
        tol: float = 1e-5,
    ) -> Tuple[ndarray, float]:
        """Multi-level Louvain community detection on GPU over CSR.

        Returns ``(communities_int32, modularity)`` where community labels are
        dense integers ``0 .. K - 1``.
        """
        n = self.num_nodes
        if n == 0:
            return ndarray._empty_uninit((0,), np.int32), 0.0

        G = self._get_undirected_csr(dedup_simple=False)
        if G.nnz == 0:
            return _cub._iota(n), 0.0
        two_m = float(vnp.sum(G.data).item())
        if two_m <= 0.0:
            return _cub._iota(n), 0.0

        inv_two_m = 1.0 / two_m
        res_f = float(resolution)
        orig_comm = _cub._iota(n)

        def _modularity(row_c: ndarray, col_c: ndarray, val_c: ndarray, comm_vec: ndarray, deg_vec: ndarray, n_cur: int) -> float:
            cu = _gather(comm_vec, row_c)
            cv = _gather(comm_vec, col_c)
            same_w = float(vnp.sum(vnp.where(cu == cv, val_c, 0.0)).item())
            sig = vnp.bincount(comm_vec, weights=deg_vec, minlength=n_cur)
            sig_sq = float(vnp.sum(sig * sig).item())
            return same_w * inv_two_m - res_f * sig_sq * (inv_two_m * inv_two_m)

        best_global_comm = orig_comm.copy()
        r0, c0, w0 = G.tocoo()
        best_q = _modularity(r0, c0, w0, orig_comm, G.sum(axis=1), n)

        changed_buf = ndarray._empty_uninit((1,), np.int32)

        for _level in range(int(max_levels)):
            m_nodes = G.shape[0]
            if m_nodes <= 1 or G.nnz == 0:
                break
            r_cur, c_cur, w_cur = G.tocoo()
            deg = G.sum(axis=1).astype(np.float32).contiguous()

            off_flags = _non_equal_flags_i32(r_cur, c_cur)
            off_u = _cub.select_flagged(r_cur, off_flags)
            if off_u.size == 0:
                break
            off_v = _cub.select_flagged(c_cur, off_flags)
            off_w = _cub.select_flagged(w_cur, off_flags)

            comm_cur = _cub._iota(m_nodes)
            comm_nxt = ndarray._empty_uninit((m_nodes,), np.int32)
            cur_q = _modularity(r_cur, c_cur, w_cur, comm_cur, deg, m_nodes)
            level_best_comm = comm_cur.copy()
            level_best_q = cur_q
            improved_level = False

            for _it in range(int(max_iter)):
                moved_any = False
                for direction in (0, 1):
                    cand_comm_raw = _gather(comm_cur, off_v)
                    cand_w, cand_c, seg_ptr = _coo_to_csr(
                        off_u,
                        cand_comm_raw,
                        off_w,
                        (m_nodes, m_nodes),
                        sum_duplicates=True,
                    )
                    sigma_tot = vnp.bincount(comm_cur, weights=deg, minlength=m_nodes).astype(np.float32).contiguous()
                    _fill_u32_into(changed_buf, 0)
                    _dispatch_shader(
                        "louvain_select.comp",
                        [seg_ptr, cand_c, cand_w, comm_cur, deg, sigma_tot, comm_nxt, changed_buf],
                        struct.pack("<IffI", m_nodes, inv_two_m, res_f, direction),
                        _groups(m_nodes),
                    )
                    vnp.flush()
                    if _read_i32(changed_buf, 0) != 0:
                        cand_q = _modularity(r_cur, c_cur, w_cur, comm_nxt, deg, m_nodes)
                        if cand_q > cur_q + 1e-7:
                            cur_q = cand_q
                            comm_cur, comm_nxt = comm_nxt, comm_cur
                            moved_any = True
                            if cand_q > level_best_q + 1e-7:
                                level_best_q = cand_q
                                level_best_comm = comm_cur.copy()
                                improved_level = True
                if not moved_any:
                    break

            if not improved_level and level_best_q <= cur_q:
                # Try one unconstrained pass cleanly if strictly alternating missed a single-node gain
                break

            u_comm = vnp.unique(level_best_comm)
            num_new = u_comm.size
            if num_new == m_nodes:
                break

            inv_map = scatter_iota_i32(u_comm, m_nodes)
            relabeled = _gather(inv_map, level_best_comm)
            orig_comm = _gather(relabeled, orig_comm)
            if level_best_q > best_q:
                best_q = level_best_q
                best_global_comm = orig_comm.copy()

            if level_best_q - cur_q < -1e-6 or (num_new <= 1):
                break

            cr = _gather(relabeled, r_cur)
            cc = _gather(relabeled, c_cur)
            d_s, i_s, p_s = _coo_to_csr(cr, cc, w_cur, (num_new, num_new), sum_duplicates=True)
            G = vksparse.csr_matrix((d_s, i_s, p_s), shape=(num_new, num_new))

        # Ensure dense canonical 0..K-1 labeling in ascending first-appearance or sorted ID order
        u_final = vnp.unique(best_global_comm)
        if u_final.size < n and float(vnp.max(best_global_comm).item()) >= u_final.size:
            inv_final = scatter_iota_i32(u_final, int(vnp.max(best_global_comm).item()) + 1)
            best_global_comm = _gather(inv_final, best_global_comm)

        return best_global_comm, float(best_q)

    def label_propagation(
        self,
        seed_labels: Any,
        *,
        num_classes: Optional[int] = None,
        alpha: float = 0.85,
        max_iter: int = 40,
    ) -> vnp.ndarray:
        """GPU Semi-Supervised Label Propagation using sparse normalized adjacency SpMM."""
        labels_np = seed_labels.to_numpy() if hasattr(seed_labels, "to_numpy") else np.asarray(seed_labels)
        labels_np = labels_np.astype(np.int32).ravel()
        known = labels_np >= 0
        k = int(num_classes) if num_classes is not None else (int(labels_np[known].max()) + 1 if known.any() else 1)

        Y0_np = np.zeros((self.num_nodes, k), dtype=np.float32)
        known_idx = np.nonzero(known)[0]
        Y0_np[known_idx, labels_np[known_idx]] = 1.0

        S = self.sparse_normalized_adjacency(add_self_loops=False)
        Y0 = vnp.array(Y0_np, dtype=np.float32)
        Y = Y0
        a_f = np.float32(alpha)
        one_m = Y0 * np.float32(1.0 - alpha)
        for _ in range(int(max_iter)):
            Y = (S @ Y) * a_f + one_m
        return vnp.argmax(Y, axis=1)

    # ---------------- Summary & Persistence ----------------
    def describe(self) -> _GraphSummary:
        """Return a readable summary of nodes, edges, degree, and density (renders as HTML in Jupyter)."""
        deg = self.degree()
        avg_deg = float(vnp.mean(deg)) if self.num_nodes else 0.0
        max_deg = int(float(vnp.max(deg))) if self.num_nodes else 0
        max_possible = self.num_nodes * (self.num_nodes - 1) / (1.0 if self.directed else 2.0)
        density = self.num_edges / max_possible if max_possible > 0 else 0.0
        feat_str = f"{self.features.shape[1]}-D float32" if self.features is not None else "None"
        kind = "Directed" if self.directed else "Undirected"

        txt = (
            f"vkgraph.Graph '{self.name}' ({kind}) | "
            f"nodes={self.num_nodes:,}, edges={self.num_edges:,}, "
            f"avg_deg={avg_deg:.2f}, max_deg={max_deg}, density={density:.4f}, features={feat_str}"
        )
        html_t = (
            f"<div style='overflow-x:auto;'>"
            f"<div style='font-size:12px;opacity:0.8;margin-bottom:4px;'>"
            f"<strong>vkgraph.Graph</strong> &middot; {_html.escape(self.name)} ({kind}, Vulkan GPU)</div>"
            f"<table style='border-collapse:collapse;font-family:ui-monospace,monospace;font-size:12.5px;'>"
            f"<thead><tr style='border-bottom:2px solid #c792ea;'>"
            f"<th style='padding:6px 10px;'>Nodes</th><th style='padding:6px 10px;'>Edges</th>"
            f"<th style='padding:6px 10px;'>Avg Degree</th><th style='padding:6px 10px;'>Max Degree</th>"
            f"<th style='padding:6px 10px;'>Density</th><th style='padding:6px 10px;'>Node Features</th>"
            f"</tr></thead><tbody><tr>"
            f"<td style='padding:6px 10px;text-align:right;'>{self.num_nodes:,}</td>"
            f"<td style='padding:6px 10px;text-align:right;'>{self.num_edges:,}</td>"
            f"<td style='padding:6px 10px;text-align:right;'>{avg_deg:.2f}</td>"
            f"<td style='padding:6px 10px;text-align:right;'>{max_deg:,}</td>"
            f"<td style='padding:6px 10px;text-align:right;'>{density:.4f}</td>"
            f"<td style='padding:6px 10px;text-align:center;'>{feat_str}</td>"
            f"</tr></tbody></table></div>"
        )
        return _GraphSummary(txt, html_t)

    def save(self, path: Union[str, Path]) -> Path:
        """Persist graph edges, weights, features (.npz), and metadata (.meta.json) to disk."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        feat_np = np.zeros((0, 0), dtype=np.float32) if self.features is None else self.features.to_numpy()
        np.savez_compressed(p, src=self.src, dst=self.dst, weights=self.weights, features=feat_np)
        p.with_suffix(".meta.json").write_text(
            json.dumps(
                {
                    "num_nodes": self.num_nodes,
                    "directed": self.directed,
                    "name": self.name,
                    "node_ids": self.node_ids,
                    "node_metadata": self.node_metadata,
                }
            ),
            encoding="utf-8",
        )
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Graph":
        """Reload a saved ``Graph`` directly into Vulkan GPU VRAM."""
        p = Path(path)
        meta = json.loads(p.with_suffix(".meta.json").read_text(encoding="utf-8"))
        data = np.load(p)
        edges = list(zip(data["src"].tolist(), data["dst"].tolist()))
        feats = data["features"] if data["features"].size > 0 else None
        return cls(
            num_nodes=meta["num_nodes"],
            edges=edges,
            weights=data["weights"].tolist(),
            node_features=feats,
            node_ids=meta["node_ids"],
            node_metadata=meta["node_metadata"],
            directed=meta["directed"],
            name=meta["name"],
        )


def _as_graph(g: Union[Graph, vksparse.csr_matrix], *, directed: bool = True) -> Graph:
    if isinstance(g, Graph):
        return g
    if isinstance(g, vksparse.csr_matrix):
        return Graph.from_csr(g, directed=directed)
    raise TypeError(f"Expected vkgraph.Graph or vksparse.csr_matrix, got {type(g)}")


def pagerank(g: Union[Graph, vksparse.csr_matrix], **kwargs: Any) -> vnp.ndarray:
    return _as_graph(g).pagerank(**kwargs)


def bfs(g: Union[Graph, vksparse.csr_matrix], source: Any, **kwargs: Any):
    return _as_graph(g).bfs(source, **kwargs)


def sssp(g: Union[Graph, vksparse.csr_matrix], source: Any, **kwargs: Any):
    return _as_graph(g).sssp(source, **kwargs)


def connected_components(g: Union[Graph, vksparse.csr_matrix]) -> ndarray:
    return _as_graph(g, directed=False).connected_components()


def louvain(g: Union[Graph, vksparse.csr_matrix], **kwargs: Any):
    return _as_graph(g, directed=False).louvain(**kwargs)


def triangle_count(g: Union[Graph, vksparse.csr_matrix], **kwargs: Any):
    return _as_graph(g, directed=False).triangle_count(**kwargs)


from_vkdataframes = Graph.from_vkdataframes
from_csr = Graph.from_csr
