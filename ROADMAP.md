# `vkCascade` & Khronos Vulkan GPU Toolkit Roadmap

This roadmap tracks what is complete and where to build next across both the **interactive follow-along notebooks** ([billyblackburn.github.io/vkcascade](https://billyblackburn.github.io/vkcascade/)) and the bundled **Khronos Vulkan GPU computing toolkit** (**20 Python packages · SPIR-V via GLSL & Slang**).

The project is organized into three pillars covering the full spectrum of GPU-accelerated computing:
1. **GPU Systems & Custom Kernels** — Vulkan runtime, VRAM management, parallel math/algorithms primitives, and `@vnp.kernel` (Python → GLSL or Slang → SPIR-V).
2. **Machine Learning & Deep Learning** — Foundations, classical GPU ML, and `vktensors` deep learning across domain datasets.
3. **Data, Science, Simulation & Media** — DataFrames, vector search, graphs, spatial analytics, signal processing, bioinformatics, quantum computing, physics simulation, computer vision, and hardware ray query.

---

## 1. GPU Systems & Custom Kernels

### Completed
- [x] **Unified `@vnp.kernel` DSL (`backend="auto" | "glsl" | "slang"`):** Python AST → GLSL (`libshaderc`, ~2 ms in-process) or Slang (`slangc` + reflection + disk cache), with `autodiff=True`, `@dataclass` structs (SSBO & BDA), subgroups, quad control, device shader clock, compute derivatives, and atomic CAS fallbacks.
- [x] **Lazy Kernel Fusion (`with vnp.fuse():` / `@vnp.fuse`):** Automatic GLSL 450 → SPIR-V elementwise + shared-memory reduction fusion with CSE, push-constant caching, multi-output fusion, broadcasting/sliced views, and persistent disk SPIR-V cache (`~/.cache/vknumbers/spv/`).
- [x] **Async SPIR-V Command-Buffer Batching & Zero-Copy Native SPIR-V:** Self-contained `vkn_dispatch_spv` with per-buffer offsets, `with vnp.batch():` / `vnp.flush()` deferred recording (`vktensors.optim`, sparse solvers, & `vkquantum` circuits), and 100% zero-copy native SPIR-V.
- [x] **Persistent Multi-Op `ggml_cgraph` (`vnp.Graph` & `vktensors.compile`):** Single-submit Vulkan graph execution (`4.8×` faster 4-layer MLP inference, `622 GFLOPS` on `1024×1024` GEMM on Steam Deck).
- [x] **GPU Linear Algebra & Parallel Primitives in Pure Vulkan:**
  - **`vknumbers.linalg` (`cuSOLVER`-style):** Blocked Level-3 BLAS + SPIR-V panel shaders for `cholesky`, `cholesky_solve`, `qr`, `lu_factor`, `solve`, `inv`, `det`, `slogdet`, arbitrary-`N` `solve_triangular`, Cyclic Jacobi `eigh`, `trace`, and randomized `svd_lowrank`.
  - **`vknumbers.cub` (`CUB` / `Thrust`-style):** Exact `int32`/`float32` `inclusive_scan`/`exclusive_scan`, stable 4-bit LSD `radix_sort`/`sort_pairs`/`argsort` (`16.5×` faster than NumPy CPU on 4M floats), `select_flagged`, `run_length_encode`, `reduce_by_key`, adaptive `segmented_reduce`, and `histogram_even`.
  - **`vksparse` & `vkmath.sparse` (`cuSPARSE` / `cuDSS`-style):** Zero-copy GPU `csr_matrix` (COO→CSR radix sort + duplicate merge), adaptive CSR-vector SpMV (`33.6 GB/s` on 1M-row Poisson), SpMM, ESC SpGEMM, GraphBLAS semirings, and batched zero-host-sync `cg` / Jacobi `pcg` / `bicgstab` / `spsolve`.
- [x] **Multi-GPU & Explicit Device Selection:** `vknumbers.device_count()`, `vknumbers.list_devices()`, `vknumbers.current_device()`, and `vknumbers.set_device(idx)`.
- [x] **Systems Labs & Benchmarks:** Vulkan VRAM Profiling & OOM (`vpd.scan_csv` streaming at `2M rows/s`), **Open Vulkan 1.4 vs. NVIDIA 15 W Benchmarks** (`614–807 GFLOPS`, `43 GB/s`, `153k samp/s`), and interactive **Vulkan GPU Puzzles** ([`00_vulkan_gpu_puzzles.html`](docs/chapters/00_vulkan_gpu_puzzles.html) covering `@vnp.kernel`, GLSL, Slang structs, and autodiff).

- [x] **SPIR-V Interop Surface (`vnp.spirv`):** Load SPIR-V from any toolchain (`load_spirv` → `SpirvKernel`, zero-copy dispatch with bindings, push constants and specialization constants), take kernels out (`@vnp.kernel.to_spirv()`, `compile_glsl()`), inspect modules in pure Python (`describe_spirv`: entry points, workgroup size, bindings, push-constant layout, spec constants), and wrap `spirv-val` / `spirv-dis` / `spirv-opt`. `SpirvKernel` normalizes any module for the native dispatcher — the selected compute entry point is renamed to `main`, descriptor sets are flattened into set 0, and bindings are renumbered in buffer order (`normalized_spirv()` exposes the rewritten bytes) — and rejects what normalization cannot fix: no compute entry point, or descriptors that are not storage buffers.
- [x] **SPIR-V Anatomy & Toolchain Chapter:** [`00_spirv_toolchain.html`](docs/chapters/00_spirv_toolchain.html) — compile a kernel, read its interface with `describe_spirv`, walk `spirv-dis` output, validate and optimize with `spirv-val` / `spirv-opt`, run SPIR-V from another toolchain (HLSL through `glslangValidator` with its own entry-point name, a binding gap and specialization constants), and export a `@vnp.kernel` as a `.spv` for C++/Rust.

- [x] **SPIR-V Tooling & Reference:** `spirv-tools` is now a direct pixi dependency (the lock already resolved 2026.4), so the `spirv-*` wrappers are exercised by the test suite, and `docs/reference.html` was regenerated in the pixi environment (777 top-level APIs, 1,156 class methods) so `vknumbers.spirv` appears in the API docs.

### Next Core Hardware Primitives
- [ ] **`VkImage` & Hardware Samplers in `@vnp.kernel`:** 2D/3D hardware-cached texture reads/writes (`Sampler2D`, `RWTexture2D`) powering vision filters, PDE grids, and volume rendering.
- [ ] **Hardware Ray Query & BVH (`VK_KHR_ray_query` + `VK_KHR_acceleration_structure`):** Triangle and AABB ray queries inside compute shaders for collision detection, LiDAR raycasts, GIS visibility, and rendering.
- [ ] **GPU Counter-Based RNG (`vknumbers.random`):** Stateless Philox4x32, PCG, and Sobol/Quasi-Monte-Carlo generators directly in device memory.
- [ ] **Parallel Compression & Hashing (`vknumbers.cub` / codecs):** GPU bitpacking, delta/RLE/LZ4 compression (`nvCOMP`-style), and bulk hashing (BLAKE3, SHA-256).
- [ ] **`CoopMat` / `CoopVec` & `bf16`/`fp8` Kernel Codegen:** Expose Vulkan cooperative matrix/vector tiles and low-precision dtypes natively in Slang `@vnp.kernel`s.
- [ ] **Cross-Platform Wheels & Vulkan 1.4.x Parity:** Complete Linux, Windows, and macOS (MoltenVK) CI wheels and remaining [`VULKAN_TODO.md`](VULKAN_TODO.md) extensions.

---

## 2. Machine Learning & Deep Learning

### Completed Foundations & Tooling
- [x] **Foundations:** *The Perceptron* (5 logic gates + `XOR` wall) and *Multi-Layer Perceptrons* (solving `XOR`, `GELU`, 3-to-8B LLM parameter ladder).
- [x] **Deep Learning & Classical ML (`vktensors` & `vkmodels`):** Fused SPIR-V `Conv1d`, `Conv2d`, `MaxPool2d`, `LayerNorm`, `RMSNorm`, `SwiGLU`, `RoPE`, `Softmax`, `CrossEntropy`, `embedding_backward`, `KVCache`, `LoRALinear`, plus `XGBRegressor` / `XGBClassifier` (`packages/vkmodels/xgb.py`).

### Completed ML & Deep Learning Domains (5 Live)
- [x] **Tabular Data (California Housing):** `$69.6k` Linear → `$52.7k` GPU KNN → **`$46.9k` `XGBRegressor`** (`R² = 0.837`) vs. **`$47.9k` `HousingResNet`** (`R² = 0.830`).
- [x] **Image Data / Computer Vision (Fashion-MNIST):** `81.50%` → `86.45%` PCA + Sobel/HOG vs. **`87.45%` `FashionCNN`** (100% VRAM SPIR-V `im2col`/`col2im`).
- [x] **Vector & Text Data / NLP (BBC News):** `97.30%` TF-IDF + RAG vs. **`97.53%` 64-D Neural Embeddings** + **Hybrid BM25/RRF** + **Voronoi `IVFIndex`**.
- [x] **Graph & Network Data (Karate Club & Cora Citations):** `100%` Karate Club, `85.50%` Cora Label Prop vs. **`87.35%` 2-Layer `GCN`** (`1.6s` on GPU) over zero-copy `vksparse` CSR buffers.
- [x] **Sequence & Language / LLMs (BBC News & Mini-Llama):** `7.67` Trigram Perplexity vs. **`5.14` `BBCMiniLlama`** (`RoPE`, `SwiGLU`, `KVCache`, **`0.00 MB/step`** H2D/D2H).

### Remaining ML & Deep Learning
- [ ] **Mixed-Precision (`FP16`/`BF16`) Training & Gradient Accumulation** in `vktensors`.
- [ ] **Foundations Backpropagation & Self-Attention** step-by-step interactive chapters.

---

## 3. Data, Science, Simulation & Media

### Completed Domains & Toolkits
- [x] **Interactive Documentation Infrastructure ([`docs/`](docs/)):** Responsive typography, Reader Mode collapsible code cells, **106-term interactive Glossary** ([`docs/glossary.html`](docs/glossary.html)), **searchable API Docs** ([`docs/reference.html`](docs/reference.html) — **20 packages**), and Vulkan Vivid playgrounds (`vkcolormaps`, `vkcharts`, `vkmaps`, `vkplot`, `vkdashboards`).
- [x] **Dataframes, Search, Graphs, Spatial, Signal & Rendering Toolkits:** `vkdataframes`, `vkvectors`, `vkgraph`, `vktime`, `vkspatial` (`BarnesHut3D`), `vkembed`, `vkastro`, `vkshader`.
- [x] **Earth, Sky & 3D Science Domains:** USGS Earthquakes (`77.90%` → `83.29%` spherical + GPU `DBSCAN` + GBDT vs. **`84.42%`** Fourier `GeoSeismicNet`), 277-yr SILSO Sunspots (`35.39` Ridge vs. **`34.56`** `SolarForecasterNet`, `R² = 0.752`), and 12k Gaia Stars / LiDAR geometry (3D *k*-NN eigen-shapes & `DBSCAN` vs. permutation-invariant **`PointNet`**).
- [x] **Genomics & Bioinformatics / DNA Sequences (`vkbio`):** GPU *k*-mer spectra (`cub.radix_sort` + `run_length_encode`), zero-copy batched Smith-Waterman alignment (`3.08 ms` for 6,380 pairs, `0.00 MB` H2D/D2H), and DeepBind 1D-CNN motif discovery (`vktensors.nn.Conv1d`, **`95.30%`** peak accuracy on UCI primate splice-junction DNA).
- [x] **Quantum Computing / Complex Statevectors (`vkquantum`):** *Qubits & Quantum Gates* foundation + Complex64 SPIR-V statevector simulator (up to 22+ qubits in VRAM, `0.00 MB` host transfers during circuits), QFT, 14-qubit Grover's Search (`99.99%` in 100 steps), and **VQE** solving the $H_2$ molecular dissociation curve to chemical accuracy (`< 1.6 mHa`).

### Planned Non-ML GPU Computing Workloads
- [ ] **SQL Query Layer (`vksql` on `vkdataframes`):** DuckDB-style `SELECT ... WHERE ... JOIN ... GROUP BY` executing directly on GPU DataFrames + compressed columnar scan/filter (`nvCOMP`-style codecs).
- [ ] **Differentiable Physics & Simulation (`vksim`):** Particle/SPH fluids, molecular dynamics (`cub.radix_sort` spatial hashing), LBM/FEM/FDM PDE solvers (`vknumbers.fft` + `vkmath.sparse`), and inverse design powered by `@vnp.kernel(autodiff=True)`.
- [ ] **Monte Carlo & Parallel Optimization:** GPU finance pricing/risk, path-integral simulations, ADMM/LP/QP solvers, and evolutionary/annealing search powered by `vknumbers.random`.
- [ ] **Computer Vision & Signal / Audio / Video DSP:** Hardware `VkImage` transforms, optical flow, bilateral/morphological filters (`OpenCV`-style GPU image ops), STFT/filterbank audio pipelines, and `VK_KHR_video_decode_queue`.
- [ ] **Compute Rendering, Ray Query & Procedural Synthesis:** BVH ray-traced intersections, SDF raymarching, Perlin/Simplex/Worley synthesis, and 3D Gaussian Splatting in `vkshader`.
