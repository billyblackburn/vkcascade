"""vkgraph: Zero-copy Pure-Vulkan GraphBLAS & GPU Graph Analytics on vksparse CSR."""

from .datasets import karate_club, load_cora
from .graph import (
    Graph,
    bfs,
    connected_components,
    from_csr,
    from_vkdataframes,
    louvain,
    pagerank,
    sssp,
    triangle_count,
)
from .viz import render_graph, spring_layout

__all__ = [
    "Graph",
    "from_vkdataframes",
    "from_csr",
    "pagerank",
    "bfs",
    "sssp",
    "connected_components",
    "louvain",
    "triangle_count",
    "karate_club",
    "load_cora",
    "render_graph",
    "spring_layout",
]

from vkops import __version__  # noqa: F401  (the distribution owns the version)
