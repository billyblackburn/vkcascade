# `vkdata` — Hands-On AI, Machine Learning & Scientific Computing on Open Vulkan

> **Read the Interactive Online Book:** **[https://billyblackburn.github.io/vkdata/](https://billyblackburn.github.io/vkdata/)**  
> **[API Reference (18 Packages)](https://billyblackburn.github.io/vkdata/reference.html)** &nbsp;|&nbsp; **[Interactive Glossary](https://billyblackburn.github.io/vkdata/glossary.html)** &nbsp;|&nbsp; **[GPU Benchmarks vs. NVIDIA](https://billyblackburn.github.io/vkdata/chapters/bonus_gpu_benchmarks.html)** &nbsp;|&nbsp; **[Roadmap](ROADMAP.md)**

`vkdata` is a **pure-Vulkan 1.3+** GPU computing toolkit (**18 packages**, zero CUDA, zero ROCm) paired with an interactive, follow-along online book. Everything runs live on the Vulkan GPU you already own — **Steam Deck, AMD APUs/Radeon, Intel Arc/iGPU, NVIDIA, or Apple Silicon (MoltenVK)**.

---

## Quick Start

### Option 1 · Prebuilt Linux / Google Colab Wheel (~5 seconds)

```bash
# Ubuntu / Debian / Google Colab (libvulkan1 + glslangValidator for SPIR-V kernels)
sudo apt-get -qq install -y libvulkan1 glslang-tools

# Install the universal Linux x86_64 Vulkan wheel (Python 3.10–3.13)
pip install "vkdata[all] @ https://github.com/billyblackburn/vkdata/releases/download/v0.1.0a1/vkdata-0.1.0a1-py3-none-manylinux_2_35_x86_64.whl"
```

### Windows and macOS wheels

Tagged releases also attach `win_amd64` and Apple Silicon `macosx` wheels, retagged `py3-none` the same way as Linux. They are not on the `v0.1.0a1` release yet — they show up on the next tag after the cross-platform workflow lands.

Windows needs a Vulkan-capable GPU driver (`vulkan-1.dll`). macOS needs a Vulkan loader on the dynamic linker path (`brew install vulkan-loader molten-vk`, or the LunarG macOS SDK). `glslangValidator` is only required at build time, not for the prebuilt wheel.

### Option 2 · Build from Source with Pixi

```bash
pixi run setup      # Clone third_party/llama.cpp and apply Vulkan accessor patch
pixi run build      # Build native Vulkan backends (libvknumpy, libvkshader, libvkspatial)
pixi run gpu-specs  # Inspect your Vulkan GPU specs & run a 1-second bandwidth check
pixi run test       # Run the full test suite (139 tests across all 18 packages)
pixi run lab        # Launch JupyterLab to run any book chapter locally
```

---

## What's Inside

- **Interactive Online Book ([`billyblackburn.github.io/vkdata`](https://billyblackburn.github.io/vkdata/)):** Start with AI Foundations, then pick any **2-chapter track** (Classical ML / Science → Deep Learning in `vktorch`) across Tabular, Image, Vector/Text, Time-Series, Graph, Geospatial, Sequence/Language, and Scientific Computing (Genomics & Bioinformatics).
- **18 Pure-Vulkan Packages ([API Docs](https://billyblackburn.github.io/vkdata/reference.html)):** `vknumpy` (`@vnp.kernel`, `vnp.fuse()`, `vnp.batch()`, `vnp.Graph`, `cuSOLVER`-style `linalg`, `CUB`/`Thrust`-style `cub`), `vkpandas`, `vkscipy` (incl. `cuSPARSE`/`cuDSS`-style `sparse`), `vklearn`, `vktorch`, `vkvec`, `vktime`, `vkgraph`, `vkspatial`, `vkvis`, `vkshader`, `vkcolorcet`, `vkholoviews`, `vkgeoviews`, `vkplot`, `vkpanel`, `vkastro`, and `vkbio`.
- **Notebooks & Bonus Labs ([`examples/`](examples/)):** Every book chapter notebook, Vulkan GPU compute puzzles (`examples/00_vulkan_gpu_puzzles/`), VRAM/OOM streaming lab, and 3D GPU showcases.
- **Benchmarks ([`benchmarks/`](benchmarks/)):** Reproducible Vulkan vs. NVIDIA CUDA (15 W) and CPU benchmarks for GEMM, bandwidth, `vnp.Graph`, `vknumpy.cub`, and `vkscipy.sparse`.

---

## Acknowledgments

- **[`llama.cpp` / `ggml-vulkan`](https://github.com/ggml-org/llama.cpp)** — powers `vknumpy`'s core Vulkan GEMM/BLAS kernels and unified device allocator.
- **[Tencent `ncnn`](https://github.com/Tencent/ncnn)** — `vknumpy`'s early Vulkan compute architecture, elementwise math/reduction coverage, and atomic histogram/bincount shader patterns were directly inspired by `ncnn`'s Vulkan design before evolving into our zero-copy native SPIR-V fusion engine.
