<p align="center">
  <img src="docs/assets/vkcascade-logo.png" alt="vkCascade" width="380" />
</p>

# `vkcascade` — Hands-On GPU Computing in Python with Khronos Vulkan, SPIR-V, GLSL & Slang

[![CI](https://github.com/billyblackburn/vkcascade/actions/workflows/ci.yml/badge.svg)](https://github.com/billyblackburn/vkcascade/actions/workflows/ci.yml)

> **Read the Interactive Online Book:** **[https://billyblackburn.github.io/vkcascade/](https://billyblackburn.github.io/vkcascade/)**  
> **[API Reference (20 Packages)](https://billyblackburn.github.io/vkcascade/reference.html)** &nbsp;|&nbsp; **[Interactive Glossary](https://billyblackburn.github.io/vkcascade/glossary.html)** &nbsp;|&nbsp; **[GPU Benchmarks vs. NVIDIA](https://billyblackburn.github.io/vkcascade/chapters/bonus_gpu_benchmarks.html)** &nbsp;|&nbsp; **[Roadmap](ROADMAP.md)**

`vkcascade` is a **cross-vendor Khronos Vulkan 1.3+** GPU computing toolkit (**20 Python packages** plus a Pythonic GPU kernel language targeting Khronos SPIR-V through GLSL or Slang) paired with an interactive, follow-along online book. Everything runs live on the Vulkan GPU you already own — **Steam Deck, AMD APUs/Radeon, Intel Arc/iGPU, NVIDIA, or Apple Silicon (MoltenVK)**.

---

## Quick Start

### Option 1 · Prebuilt Linux / Google Colab Wheel (~5 seconds)

```bash
# Ubuntu / Debian / Google Colab (libvulkan1 + glslangValidator for SPIR-V kernels)
sudo apt-get -qq install -y libvulkan1 glslang-tools

# Install the universal Linux x86_64 Vulkan wheel (Python 3.10–3.13)
pip install "vkcascade[all] @ https://github.com/billyblackburn/vkcascade/releases/download/v0.1.0a2/vkcascade-0.1.0a2-py3-none-manylinux_2_35_x86_64.whl"
```

### Option 2 · Build from Source with Pixi

```bash
pixi run setup      # Fetch pinned third_party/llama.cpp and apply Vulkan ownership patch
pixi run build      # Build native Vulkan backends (libvknumpy, libvkshader, libvkspatial)
pixi run gpu-specs  # Inspect your Vulkan GPU specs & run a 1-second bandwidth check
pixi run test       # Run the full test suite (176 tests across all 20 packages)
pixi run lab        # Launch JupyterLab to run any book chapter locally
```

---

## What's Inside

- **Interactive Online Book ([`billyblackburn.github.io/vkcascade`](https://billyblackburn.github.io/vkcascade/)):** Start with ML Foundations (Perceptron, MLPs, & Qubits), then pick any of the **10 domain modalities** (2-chapter pairs from Classical → Deep Learning) across Tabular, Image, Vector/Text, Time-Series, Graph, Geospatial, Sequence/Language, 3D Point Clouds, Genomics/DNA, and Quantum Statevectors.
- **20 Pure-Vulkan Packages ([`packages/`](packages/) · [API Docs](https://billyblackburn.github.io/vkcascade/reference.html)):** `vknumpy` (`@vnp.kernel`, `vnp.fuse()`, `vnp.batch()`, `vnp.Graph`, `cuSOLVER`-style `linalg`, `CUB`/`Thrust`-style `cub`), `vkpandas`, `vksparse`, `vkscipy` (incl. `cuSPARSE`/`cuDSS`-style `sparse`), `vklearn`, `vktorch`, `vkvec`, `vktime`, `vkgraph`, `vkspatial`, `vkvis`, `vkshader`, `vkcolorcet`, `vkholoviews`, `vkgeoviews`, `vkplot`, `vkpanel`, `vkastro`, `vkbio`, and `vkquantum`.
- **Notebooks & Bonus Labs ([`examples/`](examples/)):** Every book chapter notebook, Vulkan GPU compute puzzles (`examples/00_vulkan_gpu_puzzles/`), VRAM/OOM streaming lab, and 3D GPU showcases.
- **Benchmarks ([`benchmarks/`](benchmarks/)):** Reproducible Vulkan vs. NVIDIA CUDA (15 W) and CPU benchmarks for GEMM, bandwidth, `vnp.Graph`, `vknumpy.cub`, and `vkscipy.sparse`.

---

## Zero-Template Architecture

**Why doesn't `vkcascade` balloon into hundreds of thousands of lines of C++ like PyTorch (ATen), NVIDIA RAPIDS (`cuDF`), or AMD `rocPRIM`?**

Traditional GPU stacks rely heavily on **C++ template metaprogramming**: every data type, iterator, functor, and memory layout generates a fresh tree of compiled C++ templates across each layer — inflating compile times, binary sizes, and C++ ABI complexity.

`vkcascade` takes the opposite path with a **zero-template C core** (~6,300 lines across `libvknumpy`, `libvkshader`, and `libvkspatial`). One thin `extern "C"` runtime handles Vulkan device setup, AMD VMA `VkBuffer` suballocation, and SPIR-V compute dispatch (`vkn_dispatch_spv`). Every higher layer — `vkpandas`, `vksparse`, `vkgraph`, `vktorch`, `vkscipy`, `vkbio`, and `vkquantum` — lives in Python and tiny GLSL/SPIR-V compute shaders sharing the exact same GPU `VkBuffer` handles **zero-copy**.

| Design Axis | Traditional Stacks (PyTorch, `cuDF`, `rocPRIM`) | `vkcascade` (Flat C ABI + SPIR-V) |
|---|---|---|
| **Native Footprint & Builds** | Large C++/CUDA/HIP template hierarchies instantiated at compile time | Flat `extern "C"` Vulkan runtime (~6.3k lines); fast native rebuilds |
| **Adding New Capabilities** | Requires new C++ wrappers, custom allocators, or recompiling extensions | Pure Python + small cached `.comp` SPIR-V shaders (`vksparse` & `vkgraph` added with 0 C++ changes) |
| **Cross-Layer Buffer Sharing** | Separate C++ array/table objects bridged across extension boundaries | All 20 packages wrap the same `vknumpy` `VkBuffer` handles zero-copy in VRAM |

---

## Acknowledgments

- **[`llama.cpp` / `ggml-vulkan`](https://github.com/ggml-org/llama.cpp)** — powers `vknumpy`'s core Vulkan GEMM/BLAS kernels and unified device allocator.
- **[Tencent `ncnn`](https://github.com/Tencent/ncnn)** — `vknumpy`'s early Vulkan compute architecture, elementwise math/reduction coverage, and atomic histogram/bincount shader patterns were directly inspired by `ncnn`'s Vulkan design before evolving into our zero-copy native SPIR-V fusion engine.
