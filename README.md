<p align="center">
  <img src="docs/assets/vkcascade-logo.png" alt="vkCascade" width="380" />
</p>

# `vkCascade` — Hands-On GPU Computing in Python with Khronos Vulkan, SPIR-V, GLSL & Slang

*AI became infrastructure faster than most of us learned how it works. These notebooks are how you open it.*

[![CI](https://github.com/billyblackburn/vkcascade/actions/workflows/ci.yml/badge.svg)](https://github.com/billyblackburn/vkcascade/actions/workflows/ci.yml)

> **Read the Interactive Notebooks:** **[https://billyblackburn.github.io/vkcascade/](https://billyblackburn.github.io/vkcascade/)**  
> **[Vulkan GPU Puzzles](https://billyblackburn.github.io/vkcascade/chapters/00_vulkan_gpu_puzzles.html)** &nbsp;|&nbsp; **[SPIR-V Anatomy & the Khronos Toolchain](https://billyblackburn.github.io/vkcascade/chapters/00_spirv_toolchain.html)** &nbsp;|&nbsp; **[API Reference (20 Packages)](https://billyblackburn.github.io/vkcascade/reference.html)** &nbsp;|&nbsp; **[Interactive Glossary](https://billyblackburn.github.io/vkcascade/glossary.html)** &nbsp;|&nbsp; **[GPU Benchmarks](https://billyblackburn.github.io/vkcascade/chapters/bonus_gpu_benchmarks.html)** &nbsp;|&nbsp; **[Roadmap](ROADMAP.md)**

`vkCascade` is a **cross-vendor Khronos Vulkan 1.3+** GPU computing toolkit (**20 Python packages** plus a Pythonic GPU kernel language targeting Khronos SPIR-V through GLSL or Slang) paired with interactive, follow-along notebooks. Everything runs live on the GPU you already own — **Steam Deck, AMD APUs/Radeon, Intel Arc/iGPU, NVIDIA, or Apple Silicon (MoltenVK)**.

> **Why vkCascade exists.** AI became infrastructure faster than most of us learned how it works. Handing someone a calculator doesn't teach arithmetic, and handing someone a chatbot doesn't teach them how a model thinks. These notebooks are the opposite of a black box: every chapter is a notebook that runs on the GPU you already own, so you can open the machinery, measure it and change it — on open, vendor-neutral Khronos Vulkan, with no CUDA or ROCm.

---

## Quick Start

### Option 1 · pip or uv (prebuilt wheel, ~5 seconds)

```bash
# Ubuntu / Debian / Google Colab (Vulkan loader + glslangValidator)
sudo apt-get -qq install -y libvulkan1 glslang-tools

# Install the pre-release from PyPI
pip install --pre "vkcascade[all]"
# or, with uv:
uv pip install --pre "vkcascade[all]"

# Or install the universal Linux x86_64 wheel directly (Python 3.10–3.13):
pip install "vkcascade[all] @ https://github.com/billyblackburn/vkcascade/releases/download/v0.1.0a2/vkcascade-0.1.0a2-py3-none-manylinux_2_35_x86_64.whl"
```

Windows wheels are published on the same release. macOS builds from source against MoltenVK (`brew install molten-vk`), and every platform needs a Vulkan 1.3-capable driver.

### Option 2 · micromamba or conda (conda-forge environment)

```bash
micromamba env create -f environment.yml
micromamba activate vkcascade
pip install --pre "vkcascade[all]"

# conda works the same way:
# conda env create -f environment.yml && conda activate vkcascade
```

[`environment.yml`](environment.yml) pulls Python, NumPy, the Vulkan loader, glslang, shaderc and Jupyter from conda-forge; pip then installs the `vkcascade[all]` wheel. This is the closest match to a normal scientific-Python setup.

### Option 3 · pixi (build from source)

```bash
pixi run setup      # Fetch pinned third_party/llama.cpp and apply Vulkan ownership patch
pixi run build      # Build native Vulkan backends (libvknumpy, libvkshader, libvkspatial)
pixi run gpu-specs  # Inspect your Vulkan GPU specs & run a 1-second bandwidth check
pixi run test       # Run the full test suite (249 tests across all 20 packages)
pixi run lab        # Launch JupyterLab to run any notebook locally
```

### Option 4 · Google Colab (no local GPU)

```bash
!pip install --pre "vkcascade[all]"
```

Every notebook runs on a free T4. The same code runs on a Steam Deck, an AMD APU, Intel Arc, NVIDIA or Apple Silicon.

---

## Ecosystem fit: Khronos standards, PyData habits

We want to bring Vulkan and SPIR-V into the mature Python ecosystem — the arrays, frames, notebooks, wheels and environments Python users already rely on — not build a parallel universe beside it.

**The Khronos way**

- Vulkan 1.3 core plus registered extensions, with no private runtime and no CUDA/ROCm dependency.
- GLSL through `glslang`, Slang through `shader-slang`, and SPIR-V you can check with SPIRV-Tools (`spirv-val`, `spirv-dis`, `spirv-opt`).
- The Khronos loader and validation layers, any conformant driver on AMD, Intel or NVIDIA, and MoltenVK on Apple.
- SPIR-V stays portable: export it, validate it, or hand it to a C++ or Rust host.

**The PyData & Anaconda way**

- NumPy interop through `__array__`, pandas-shaped frames, and Jupyter notebooks.
- A `scikit-build-core` wheel on PyPI, plus conda-forge packages for the Vulkan loader, glslang and shaderc.
- `pip`, `uv`, `pixi`, `micromamba` and `conda` are all supported; there is no bespoke installer.
- If you can install NumPy, you already know how to install this.

---

## Write GPU Kernels in Python (`@vnp.kernel`)

Keep one Python syntax across both Khronos shader toolchains (`backend="auto" | "glsl" | "slang"`):
- **Default (`glsl`):** ~2 ms in-process `libshaderc` compilation with zero external dependencies for elementwise kernels, shared memory, subgroups, BDA pointers, and atomics.
- **Automatic `slang`:** Engages seamlessly when a kernel uses `@dataclass` structs, reverse-mode `autodiff=True`, `bf16`/`fp8`, or explicit `backend="slang"`.

```python
from dataclasses import dataclass
import vknumpy as vnp
from vknumpy import global_id_x, exp

@vnp.kernel(local_size=64)  # Compiles via GLSL 450 -> SPIR-V
def add_bias(out: "f32", a: "f32", bias: float, n: int):
    i = global_id_x()
    if i < n:
        out[i] = a[i] + bias

@dataclass
class Particle:
    x: float; y: float; vx: float; vy: float

@vnp.kernel(local_size=64, structs=[Particle])  # Auto-selects Slang -> SPIR-V
def step_particles(pts: Particle, n: int, dt: float):
    i = global_id_x()
    if i < n:
        p = pts[i]
        p.x += p.vx * dt
        p.y += p.vy * dt
        pts[i] = p

@vnp.kernel(local_size=64, autodiff=True)  # Emits forward + bwd_diff SPIR-V pipelines
def swiglu(gate: "f32", up: "f32") -> "f32":
    return gate * (1.0 / (1.0 + exp(-gate))) * up
```

**What is a `Particle` here?** A bare 2D point — position `(x, y)` and velocity `(vx, vy)`, moved by explicit Euler steps (`x += vx·dt`). It has no mass, forces, collisions or lifetime: the struct exists to show Slang's `@dataclass` path and a tightly packed 16-byte GPU layout. A physical particle would add acceleration (or mass and forces), a collision radius and a lifetime.

Try all 7 interactive walkthroughs in **[Vulkan GPU Puzzles](https://billyblackburn.github.io/vkcascade/chapters/00_vulkan_gpu_puzzles.html)**!

---

## SPIR-V Interop (`vnp.spirv`)

Bring SPIR-V in from any Khronos toolchain, or take vkCascade's SPIR-V out:

```python
import struct
import vknumpy as vnp

n = 1_000_000
spv = vnp.compile_glsl("""#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Out { float o[]; };
layout(set = 0, binding = 1) buffer In  { float i[]; };
layout(push_constant) uniform P { float scale; uint n; };
void main() { uint g = gl_GlobalInvocationID.x; if (g < n) o[g] = i[g] * scale; }
""")

print(vnp.describe_spirv(spv).describe())   # entry point, workgroup size, bindings, push-constant layout

kernel = vnp.load_spirv(spv)                # bytes, or load_spirv("my_kernel.spv")
out, a = vnp.zeros(n, dtype=vnp.float32), vnp.arange(n, dtype=vnp.float32)
kernel[kernel.groups_for(n)](out, a, push_constants=struct.pack("<fI", 2.0, n))

spv_bytes = my_kernel.to_spirv()            # take a @vnp.kernel to C++ / Rust
```

- `describe_spirv` is pure Python: entry points, workgroup size, descriptor bindings, push-constant layout and specialization constants.
- `validate_spirv`, `disassemble_spirv` and `optimize_spirv` wrap `spirv-val`, `spirv-dis` and `spirv-opt` when they are installed.
- `load_spirv` **normalizes** the module for the native dispatcher: the selected compute entry point is renamed to `main`, descriptor sets are flattened into set 0, and bindings are renumbered in buffer order. Shaders keep their own entry-point names, sets and binding numbers, and `kernel.normalized_spirv()` returns the rewritten bytes.
- Buffers are passed positionally in ascending `(set, binding)` order, or bound by name or `(set, binding)` with `binding_map=`; `entry_point=` picks between several compute entry points.
- Still rejected up front: modules with no compute entry point, and descriptors that are not storage buffers (uniform buffers, images, samplers).
- Names in the report depend on the compiler emitting SPIR-V debug info (`OpName`).

---

## Scope & What's Inside (3 GPU Computing Pillars)

Both the toolkit ([`packages/`](packages/) · [API Docs](https://billyblackburn.github.io/vkcascade/reference.html)) and the interactive notebooks ([`examples/`](examples/) · [`ROADMAP.md`](ROADMAP.md)) cover the full spectrum of GPU-accelerated computing:

### 1. GPU Systems & Custom Kernels
- **Kernel Compilation & Graph Fusion:** `@vnp.kernel` (Python AST &rarr; GLSL/Slang &rarr; SPIR-V), lazy kernel fusion (`with vnp.fuse():`), async batching (`with vnp.batch():`), and persistent `vnp.Graph` (`ggml_cgraph`).
- **Parallel Primitives & Linear Algebra (`vknumpy`, `vkscipy.sparse`):** Blocked BLAS/`cuSOLVER`-style `vknumpy.linalg` (`cholesky`, `qr`, `lu_factor`, Jacobi `eigh`, `svd_lowrank`), `vknumpy.cub` (`scan`, LSD `radix_sort`, `reduce_by_key`, `histogram_even`), and zero-copy CSR SpMV/SpMM/SpGEMM & iterative solvers (`cg`, `pcg`, `bicgstab`).
- **Hands-On Systems Labs & Benchmarks ([`benchmarks/`](benchmarks/)):** [Vulkan GPU Puzzles](https://billyblackburn.github.io/vkcascade/chapters/00_vulkan_gpu_puzzles.html), [SPIR-V Anatomy & the Khronos Toolchain](https://billyblackburn.github.io/vkcascade/chapters/00_spirv_toolchain.html), [Vulkan VRAM Profiling & OOM](https://billyblackburn.github.io/vkcascade/chapters/bonus_vram_profiling.html) (`2M rows/s`), and reproducible Vulkan 1.4 vs. 15 W strict-FP32 benchmarks.

- **SPIR-V Interop (`vnp.spirv`):** Load and dispatch SPIR-V from any toolchain (`load_spirv`), export kernels for C++/Rust (`kernel.to_spirv()`, `compile_glsl`), and inspect or check modules (`describe_spirv`, `validate_spirv`, `disassemble_spirv`, `optimize_spirv`).

### 2. Machine Learning & Deep Learning
- **Foundations & Toolkits (`vktorch`, `vklearn`):** Perceptron & MLP foundations plus fused SPIR-V `Conv1d`, `Conv2d`, `MaxPool2d`, `LayerNorm`, `RMSNorm`, `SwiGLU`, `RoPE`, `KVCache`, `LoRALinear`, and GPU `XGBRegressor`/`XGBClassifier`.
- **5 Classical & Neural Pairs:** Tabular Housing (`XGBRegressor` vs. `HousingResNet`), Computer Vision (`PCA + HOG` vs. `FashionCNN`), Vector Search & RAG (`TF-IDF` vs. 64-D Neural Embeddings + `IVFIndex`), Graphs (`CSR Semirings` vs. 2-layer `GCN`), and Language Models (`N-Grams` vs. `Mini-Llama`). The science-flavoured pairs now live in pillar 3.

### 3. Scientific Computing
- **Earth, Sky, Life & Matter (Science Domains):** Geospatial (`Haversine`/`Morton`/`DBSCAN` vs. Fourier `GeoSeismicNet`), Time-Series (`Periodogram`/`phase_fold` vs. `SolarForecasterNet`), 3D Point Clouds (`k-NN` Eigen-Shapes vs. `PointNet`), Genomics (`k`-mers/Smith-Waterman vs. DeepBind CNN), and Quantum (statevectors/Grover vs. `VQE`).
- **DataFrames, Search, Graphs & Spatial:** GPU joins/groupbys (`vkpandas`), hybrid BM25/RRF retrieval (`vkvec`), GraphBLAS semirings (`vkgraph`), Morton Z-order & Barnes-Hut 3D (`vkspatial`), Datashader-style rendering & 3D viewers (`vkshader`, `vkvis`, `vkcolorcet`, `vkholoviews`, `vkgeoviews`, `vkplot`, `vkpanel`).
- **Science, Signal & Quantum:** Spectral FFT/STFT & periodograms (`vktime`), astrophysics (`vkastro`), GPU *k*-mers + batched Smith-Waterman + DeepBind DNA CNN (`vkbio`), and 20+-qubit SPIR-V statevectors, QFT, Grover's Search & $H_2$ VQE (`vkquantum`).
- **Expanding Beyond ML ([`ROADMAP.md`](ROADMAP.md)):** Core `VkImage`/sampler support, `VK_KHR_ray_query` BVH traversal, counter-based GPU RNG (Philox/PCG/Sobol), parallel compression/hashing (`vknumpy.cub`), differentiable physics (`vksim` via `@vnp.kernel(autodiff=True)`), CV/audio/video DSP, and `vksql`.
- **Formats & data centers:** samples ship as CSV/NPZ so every chapter runs the same way. Production uses Parquet/Arrow for tables, HDF5/NetCDF/Zarr for arrays, GeoParquet for geospatial, LAS/LAZ for point clouds, FASTA/VCF/BAM for genomics, and QASM for circuits. In a data center the same table lives in object storage behind a query engine, with GPU nodes scheduled next to the bytes; the notebook code is unchanged once the paths point at the lake.

---

## Zero-Template Architecture

**Why doesn't `vkCascade` balloon into hundreds of thousands of lines of C++ like PyTorch (ATen), NVIDIA RAPIDS (`cuDF`), or AMD `rocPRIM`?**

Traditional GPU stacks rely heavily on **C++ template metaprogramming**: every data type, iterator, functor, and memory layout generates a fresh tree of compiled C++ templates across each layer — inflating compile times, binary sizes, and C++ ABI complexity.

`vkCascade` takes the opposite path with a **zero-template C core** (~6,300 lines across `libvknumpy`, `libvkshader`, and `libvkspatial`). One thin `extern "C"` runtime handles Vulkan device setup, AMD VMA `VkBuffer` suballocation, and SPIR-V compute dispatch (`vkn_dispatch_spv`). Every higher layer — `vkpandas`, `vksparse`, `vkgraph`, `vktorch`, `vkscipy`, `vkbio`, `vkquantum`, and `@vnp.kernel` — lives in Python and compact GLSL/Slang &rarr; SPIR-V compute shaders sharing the exact same GPU `VkBuffer` handles **zero-copy**.

| Design Axis | Traditional Stacks (PyTorch, `cuDF`, `rocPRIM`) | `vkCascade` (Flat C ABI + SPIR-V) |
|---|---|---|
| **Native Footprint & Builds** | Large C++/CUDA/HIP template hierarchies instantiated at compile time | Flat `extern "C"` Vulkan runtime (~6.3k lines); fast native rebuilds |
| **Adding New Capabilities** | Requires new C++ wrappers, custom allocators, or recompiling extensions | Pure Python + `@vnp.kernel` / `.comp` shaders compiled via GLSL or Slang to SPIR-V |
| **Cross-Layer Buffer Sharing** | Separate C++ array/table objects bridged across extension boundaries | All 20 packages wrap the same `vknumpy` `VkBuffer` handles zero-copy in VRAM |

---

## Acknowledgments

- **[`llama.cpp` / `ggml-vulkan`](https://github.com/ggml-org/llama.cpp)** — powers `vknumpy`'s core Vulkan GEMM/BLAS kernels and unified device allocator.
- **[Tencent `ncnn`](https://github.com/Tencent/ncnn)** — `vknumpy`'s early Vulkan compute architecture, elementwise math/reduction coverage, and atomic histogram/bincount shader patterns were directly inspired by `ncnn`'s Vulkan design before evolving into our zero-copy native SPIR-V fusion engine.
