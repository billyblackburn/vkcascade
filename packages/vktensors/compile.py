"""vktensors.compile: Compile a vktensors Sequential/MLP into a single-submit Vulkan ggml_cgraph.

Just like ``llama.cpp`` and CUDA Graphs, ``vt.compile(model)`` lowers a chain of
``Linear``, ``ReLU``, ``GELU``, ``SiLU``, ``Tanh``, ``Sigmoid``, ``LayerNorm``,
``RMSNorm``, and ``Dropout`` layers into **one** persistent ``vnp.Graph`` (``ggml_cgraph``).

During inference (``with vt.no_grad():`` or ``not vt.is_grad_enabled()``), every forward
pass rebinds the input buffer in O(1) and runs the entire network in **1 single Vulkan
``ggml_backend_graph_compute`` submission** with zero intermediate Python allocations.
During training (when gradients are enabled), it transparently delegates to autograd.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple
import vknumbers as vnp

from .tensor import Tensor, is_grad_enabled
from . import nn


class CompiledModule(nn.Module):
    """Wrapper returned by ``vktensors.compile(model)``."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module
        self._graphs: Dict[Tuple[int, ...], Tuple[vnp.Graph, Any, vnp.ndarray]] = {}

    def _can_compile_seq(self) -> bool:
        if not isinstance(self.module, nn.Sequential):
            return False
        supported = (nn.Linear, nn.ReLU, nn.GELU, nn.SiLU, nn.Tanh, nn.Sigmoid, nn.LayerNorm, nn.RMSNorm, nn.Dropout)
        return all(isinstance(layer, supported) for layer in self.module.layers)

    def _build_graph(self, x_arr: vnp.ndarray) -> Tuple[vnp.Graph, Any, vnp.ndarray]:
        g = vnp.Graph()
        x_node = g.input(x_arr)
        cur = x_node
        assert isinstance(self.module, nn.Sequential)
        for layer in self.module.layers:
            if isinstance(layer, nn.Linear):
                # Linear stores weight as (out_features, in_features); .T is zero-copy ggml native layout!
                w_node = g.input(layer.weight.data.T)
                cur = cur @ w_node
                if layer.bias is not None:
                    b_node = g.input(layer.bias.data)
                    cur = cur + b_node
            elif isinstance(layer, nn.ReLU):
                cur = cur.relu()
            elif isinstance(layer, nn.GELU):
                cur = cur.gelu()
            elif isinstance(layer, nn.SiLU):
                cur = cur.silu()
            elif isinstance(layer, nn.Tanh):
                cur = cur.tanh()
            elif isinstance(layer, nn.Sigmoid):
                cur = cur.sigmoid()
            elif isinstance(layer, nn.LayerNorm):
                cur = cur.layer_norm(layer.eps)
                if layer.weight is not None:
                    cur = cur * g.input(layer.weight.data)
                if layer.bias is not None:
                    cur = cur + g.input(layer.bias.data)
            elif isinstance(layer, nn.RMSNorm):
                cur = cur.rms_norm(layer.eps)
                if layer.weight is not None:
                    cur = cur * g.input(layer.weight.data)
            elif isinstance(layer, nn.Dropout):
                pass  # Identity in inference mode
        (out_arr,) = g.compile(cur)
        return g, x_node, out_arr

    def forward(self, x: Tensor) -> Tensor:
        if is_grad_enabled() or not self._can_compile_seq():
            return self.module(x)

        x_arr = x.data.contiguous() if isinstance(x, Tensor) else vnp.asarray(x, dtype=vnp.float32).contiguous()
        key = x_arr.shape
        entry = self._graphs.get(key)
        if entry is None:
            entry = self._build_graph(x_arr)
            self._graphs[key] = entry
        g, x_node, _ = entry
        g.rebind(x_node, x_arr)
        (out_arr,) = g.run()
        # Return a Tensor wrapping the output buffer (copy if caller mutates, zero-copy for read-only)
        return Tensor(out_arr, requires_grad=False)

    def invalidate_cache(self) -> None:
        """Clear compiled graphs (call if model weight buffers are replaced in-place)."""
        self._graphs.clear()


def compile(module: nn.Module) -> CompiledModule:
    """Compile a ``vktensors`` module into a single-submit Vulkan ``ggml_cgraph`` for fast inference."""
    return CompiledModule(module)


__all__ = ["CompiledModule", "compile"]
