"""vknumbers.graph: Persistent multi-op ggml_cgraph builder & replay engine (llama.cpp / CUDA-Graph style).

Records a multi-layer chain of ``matmul``, ``add``/``sub``/``mul``/``div``, activations
(``relu``, ``gelu``, ``silu``, ``tanh``, ``sigmoid``), ``layer_norm``, ``rms_norm``, and
``softmax`` into **one** ``ggml_context`` and **one** ``ggml_cgraph``, then executes the
entire graph in a single Vulkan ``ggml_backend_graph_compute`` submission — with zero
intermediate Python allocations and O(1) input buffer rebinding for repeated replay.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as _np

from ._backend import (
    NP_TO_VKN_DTYPE,
    VKN_BIN_ADD,
    VKN_BIN_DIV,
    VKN_BIN_MUL,
    VKN_BIN_SUB,
    VKN_UNARY_ABS,
    VKN_UNARY_COS,
    VKN_UNARY_EXP,
    VKN_UNARY_GELU,
    VKN_UNARY_LOG,
    VKN_UNARY_NEG,
    VKN_UNARY_RELU,
    VKN_UNARY_SIGMOID,
    VKN_UNARY_SILU,
    VKN_UNARY_SIN,
    VKN_UNARY_SQR,
    VKN_UNARY_SQRT,
    VKN_UNARY_TANH,
    check_rc,
    i32_array,
    i64_array,
    lib,
)
from .ndarray import ndarray


class GraphNode:
    """Symbolic tensor handle inside a ``vnp.Graph``."""

    __slots__ = ("_graph", "_id", "shape", "dtype", "_transposed")

    def __init__(
        self,
        graph: "Graph",
        node_id: int,
        shape: Tuple[int, ...],
        dtype: _np.dtype,
        transposed: bool = False,
    ) -> None:
        self._graph = graph
        self._id = node_id
        self.shape = tuple(int(d) for d in shape)
        self.dtype = _np.dtype(dtype)
        self._transposed = transposed

    def __matmul__(self, other: "GraphNode") -> "GraphNode":
        return self._graph.matmul(self, other)

    def __add__(self, other: "GraphNode") -> "GraphNode":
        return self._graph.add(self, other)

    def __sub__(self, other: "GraphNode") -> "GraphNode":
        return self._graph.sub(self, other)

    def __mul__(self, other: "GraphNode") -> "GraphNode":
        return self._graph.mul(self, other)

    def __truediv__(self, other: "GraphNode") -> "GraphNode":
        return self._graph.div(self, other)

    def relu(self) -> "GraphNode": return self._graph.unary(VKN_UNARY_RELU, self)
    def gelu(self) -> "GraphNode": return self._graph.unary(VKN_UNARY_GELU, self)
    def silu(self) -> "GraphNode": return self._graph.unary(VKN_UNARY_SILU, self)
    def tanh(self) -> "GraphNode": return self._graph.unary(VKN_UNARY_TANH, self)
    def sigmoid(self) -> "GraphNode": return self._graph.unary(VKN_UNARY_SIGMOID, self)
    def exp(self) -> "GraphNode": return self._graph.unary(VKN_UNARY_EXP, self)
    def log(self) -> "GraphNode": return self._graph.unary(VKN_UNARY_LOG, self)
    def sqrt(self) -> "GraphNode": return self._graph.unary(VKN_UNARY_SQRT, self)
    def square(self) -> "GraphNode": return self._graph.unary(VKN_UNARY_SQR, self)
    def abs(self) -> "GraphNode": return self._graph.unary(VKN_UNARY_ABS, self)
    def neg(self) -> "GraphNode": return self._graph.unary(VKN_UNARY_NEG, self)
    def sin(self) -> "GraphNode": return self._graph.unary(VKN_UNARY_SIN, self)
    def cos(self) -> "GraphNode": return self._graph.unary(VKN_UNARY_COS, self)
    def scale_bias(self, scale: float, bias: float = 0.0) -> "GraphNode": return self._graph.scale_bias(self, scale, bias)
    def rms_norm(self, eps: float = 1e-5) -> "GraphNode": return self._graph.rms_norm(self, eps)
    def layer_norm(self, eps: float = 1e-5) -> "GraphNode": return self._graph.layer_norm(self, eps)
    def softmax(self) -> "GraphNode": return self._graph.softmax(self)


class Graph:
    """Persistent multi-op ``ggml_cgraph`` recorder & single-submission Vulkan executor."""

    def __init__(self) -> None:
        self._lib = lib()
        self._ptr = self._lib.vkn_graph_new()
        if not self._ptr:
            raise RuntimeError("Failed to create VknGraph")
        self._keepalive: List[ndarray] = []
        self._outputs: List[ndarray] = []
        self._compiled = False

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._ptr = None
            try:
                self._lib.vkn_graph_free(ptr)
            except Exception:
                pass

    def input(self, arr: ndarray) -> GraphNode:
        """Bind a GPU ndarray as a graph input (supports zero-copy transposed 2D views)."""
        if arr._lazy is not None:
            arr._realize()
        if arr.dtype != _np.dtype(_np.float32):
            arr = arr.astype(_np.float32)
        self._keepalive.append(arr)
        storage_shape = arr._storage_shape
        nid = self._lib.vkn_graph_input(
            self._ptr,
            arr._buf.ptr,
            arr._offset,
            i64_array(storage_shape),
            len(storage_shape),
            NP_TO_VKN_DTYPE[arr.dtype],
        )
        if nid < 0:
            raise RuntimeError("vkn_graph_input failed")
        return GraphNode(self, nid, arr.shape, arr.dtype, transposed=arr._transposed_last2)

    def rebind(self, node: GraphNode, arr: ndarray) -> None:
        """Swap an input/output node's GPU buffer in O(1) without recompiling the graph."""
        if arr._lazy is not None:
            arr._realize()
        if arr.dtype != _np.dtype(_np.float32):
            arr = arr.astype(_np.float32)
        rc = self._lib.vkn_graph_rebind(self._ptr, node._id, arr._buf.ptr, arr._offset)
        check_rc(rc, "vkn_graph_rebind")

    def matmul(self, a: GraphNode, b: GraphNode) -> GraphNode:
        # a: (..., M, K), b: (..., K, N) -> out: (..., M, N)
        # If b._transposed is True, b's underlying storage is (N, K) which is ggml's native layout!
        out_shape = a.shape[:-1] + (b.shape[-1],)
        nid = self._lib.vkn_graph_matmul(self._ptr, a._id, b._id, 1 if b._transposed else 0)
        if nid < 0:
            raise RuntimeError("vkn_graph_matmul failed")
        return GraphNode(self, nid, out_shape, _np.dtype(_np.float32))

    def _binary(self, op_code: int, a: GraphNode, b: GraphNode) -> GraphNode:
        nid = self._lib.vkn_graph_binary(self._ptr, op_code, a._id, b._id)
        if nid < 0:
            raise RuntimeError("vkn_graph_binary failed")
        out_shape = a.shape if len(a.shape) >= len(b.shape) else b.shape
        return GraphNode(self, nid, out_shape, a.dtype)

    def add(self, a: GraphNode, b: GraphNode) -> GraphNode: return self._binary(VKN_BIN_ADD, a, b)
    def sub(self, a: GraphNode, b: GraphNode) -> GraphNode: return self._binary(VKN_BIN_SUB, a, b)
    def mul(self, a: GraphNode, b: GraphNode) -> GraphNode: return self._binary(VKN_BIN_MUL, a, b)
    def div(self, a: GraphNode, b: GraphNode) -> GraphNode: return self._binary(VKN_BIN_DIV, a, b)

    def unary(self, op_code: int, a: GraphNode) -> GraphNode:
        nid = self._lib.vkn_graph_unary(self._ptr, op_code, a._id)
        if nid < 0:
            raise RuntimeError("vkn_graph_unary failed")
        return GraphNode(self, nid, a.shape, a.dtype)

    def scale_bias(self, a: GraphNode, scale: float, bias: float = 0.0) -> GraphNode:
        nid = self._lib.vkn_graph_scale_bias(self._ptr, a._id, float(scale), float(bias))
        if nid < 0:
            raise RuntimeError("vkn_graph_scale_bias failed")
        return GraphNode(self, nid, a.shape, a.dtype)

    def rms_norm(self, a: GraphNode, eps: float = 1e-5) -> GraphNode:
        nid = self._lib.vkn_graph_rms_norm(self._ptr, a._id, float(eps))
        if nid < 0:
            raise RuntimeError("vkn_graph_rms_norm failed")
        return GraphNode(self, nid, a.shape, a.dtype)

    def layer_norm(self, a: GraphNode, eps: float = 1e-5) -> GraphNode:
        nid = self._lib.vkn_graph_layer_norm(self._ptr, a._id, float(eps))
        if nid < 0:
            raise RuntimeError("vkn_graph_layer_norm failed")
        return GraphNode(self, nid, a.shape, a.dtype)

    def softmax(self, a: GraphNode) -> GraphNode:
        nid = self._lib.vkn_graph_softmax(self._ptr, a._id)
        if nid < 0:
            raise RuntimeError("vkn_graph_softmax failed")
        return GraphNode(self, nid, a.shape, a.dtype)

    def compile(self, *outputs: GraphNode) -> Tuple[ndarray, ...]:
        """Bind output buffers, build the single ggml_cgraph, and pre-allocate scratch VRAM once."""
        if not outputs:
            raise ValueError("Graph.compile() requires at least one output node")
        out_arrs: List[ndarray] = []
        out_ids: List[int] = []
        for node in outputs:
            arr = ndarray._empty_uninit(node.shape, node.dtype)
            rc = self._lib.vkn_graph_bind_output(self._ptr, node._id, arr._buf.ptr, 0)
            check_rc(rc, "vkn_graph_bind_output")
            out_arrs.append(arr)
            out_ids.append(node._id)
        rc = self._lib.vkn_graph_compile(self._ptr, i32_array(out_ids), len(out_ids))
        check_rc(rc, "vkn_graph_compile")
        self._outputs = out_arrs
        self._compiled = True
        return tuple(out_arrs)

    def run(self) -> Tuple[ndarray, ...]:
        """Execute the entire compiled ggml_cgraph in one Vulkan submission."""
        if not self._compiled:
            raise RuntimeError("Graph must be compiled with .compile(...) before .run()")
        rc = self._lib.vkn_graph_execute(self._ptr)
        check_rc(rc, "vkn_graph_execute")
        return tuple(self._outputs)

    @property
    def num_nodes(self) -> int:
        return int(self._lib.vkn_graph_num_nodes(self._ptr))


__all__ = ["Graph", "GraphNode"]
