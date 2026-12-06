# `vkcascade` Book & Vulkan GPU Toolkit Roadmap

This roadmap tracks what is complete and where to pick up next for both the **interactive follow-along book** ([billyblackburn.github.io/vkcascade](https://billyblackburn.github.io/vkcascade/)) and the bundled **pure-Vulkan GPU toolkit** (**20 cross-vendor Khronos Vulkan packages · SPIR-V via GLSL & Slang**).

---

## Unified Data Domains (Book Scope)

To keep the book concise and cohesive, we removed the separate *Scientific Computing* track and organize the book strictly around **Data Domains** (each pairing *Classical GPU ML* with *Deep Learning* on the same dataset — no numerical chapter labels). Scientific modalities with genuinely distinct data representations — such as **Genomics (DNA sequences)** and **Quantum Computing (complex statevectors)** — live directly inside the unified Data Domains list.

### Completed Data Domains (10 Live)
- [x] **Tabular Data (California Housing):** `$69.6k` Linear → `$52.7k` GPU KNN → **`$46.9k` `XGBRegressor`** (`R² = 0.837`) vs. **`$47.9k` `HousingResNet`** (`R² = 0.830`).
- [x] **Image Data / Computer Vision (Fashion-MNIST):** `81.50%` → `86.45%` PCA + Sobel/HOG vs. **`87.45%` `FashionCNN`** (100% VRAM SPIR-V `im2col`/`col2im`).
- [x] **Vector & Text Data / NLP (BBC News):** `97.30%` TF-IDF + RAG vs. **`97.53%` 64-D Neural Embeddings** + **Hybrid BM25/RRF** + **Voronoi `IVFIndex`**.
- [x] **Time-Series Data (277-Yr Solar Sunspots):** `35.39` Classical Ridge vs. **`34.56` `SolarForecasterNet`** (`R² = 0.752`).
- [x] **Graph & Network Data (Karate Club & Cora Citations):** `100%` Karate Club, `85.50%` Cora Label Prop vs. **`87.35%` 2-Layer `GCN`** (`1.6s` on GPU) over zero-copy `vksparse` CSR buffers.
- [x] **Geospatial Data (Real USGS Earthquakes):** `77.90%` → `83.29%` Spherical + GPU `DBSCAN` + GBDT vs. **`84.42%` Fourier `GeoSeismicNet`**.
- [x] **Sequence & Language / LLMs (BBC News & Mini-Llama):** `7.67` Trigram Perplexity vs. **`5.14` `BBCMiniLlama`** (`RoPE`, `SwiGLU`, `KVCache`, **`0.00 MB/step`** H2D/D2H).
- [x] **Genomics & Bioinformatics / DNA Sequences (`vkbio`):** GPU *k*-mer spectra (`cub.radix_sort` + `run_length_encode`), zero-copy batched Smith-Waterman alignment (`3.08 ms` for 6,380 pairs, `0.00 MB` H2D/D2H), and DeepBind 1D-CNN motif discovery (`vktorch.nn.Conv1d`, **`95.30%`** peak accuracy on UCI primate splice-junction DNA).
- [x] **Quantum Computing / Complex Statevectors (`vkquantum`):** Complex64 SPIR-V statevector simulator (up to 22+ qubits in VRAM, `0.00 MB` host transfers during circuits), QFT, 14-qubit Grover's Search (`99.99%` in 100 steps), and **VQE** solving the $H_2$ molecular dissociation curve to chemical accuracy (`< 1.6 mHa`).
- [x] **3D Point Cloud Data (12k 3D Stars & LiDAR Geometry):** GPU spherical-to-Cartesian transforms, 3D *k*-NN covariance eigen-shapes & 3D `DBSCAN` vs. permutation-invariant **`PointNet`** in `vktorch`.

### Optional Future Data Domains (Only Distinct Data Modalities)
Applied verticals from the old Science track (Weather/Climate, Astrophysics, Medical CT, Operations Research, Quantitative Finance) overlap heavily with existing domains (Geospatial, 3D Point Clouds, Images, Graphs, Time-Series) and are omitted to keep the book concise. Only truly distinct data modalities remain as optional additions:

- [ ] **Audio & Signals (Waveforms & Spectrograms):** Pure SPIR-V 1D/2D Radix-2 FFT (`vknumpy.fft`), STFT spectrograms, MFCCs & matched filters → Spectrogram CNN / Audio Transformer.
- [ ] **Continuous Fields & Grids (2D/3D PDEs & Volumetric Data):** Spectral / sparse grid solvers (`vknumpy.fft` + `vkscipy.sparse`) → Fourier Neural Operator (**FNO**) / **PINN** in `vktorch`.
- [ ] **Video & Spatiotemporal Streams (Optional):** Optical flow & frame differencing → 3D-CNN / spatiotemporal attention.
- [ ] **Molecular / 3D Particle Systems (Optional):** Spatial-hash neighbor lists (`cub.radix_sort`) + Lennard-Jones / Velocity Verlet → Neural Interatomic Potential GNN.

---

## Completed Milestones

### Interactive Online Book ([`docs/`](docs/))
- **Vulkan Vivid Web Book:** Responsive Plus Jakarta Sans + DM Sans + JetBrains Mono typography, persistent `A-`/`A+` controls, Reader Mode collapsible code cells, **106-term interactive Glossary** ([`docs/glossary.html`](docs/glossary.html)), **searchable API Docs** ([`docs/reference.html`](docs/reference.html) — **20 packages**), and Vulkan Vivid interactive charts & playgrounds (`vkcolorcet`, `vkholoviews`, `vkplot`, `vkpanel`).
- **Foundations (`examples/00_foundations/`):** *The Perceptron* (5 Yes/No logic gates + `XOR` wall), *Multi-Layer Perceptrons* (solving `XOR`, `GELU`, 3-to-8B LLM parameter ladder), and *Qubits & Quantum Gates* (percentage probabilities `0%–100%`, `RY(θ)`, interference, & `CNOT` entanglement).
- **10 Data Domains:** All 10 domains complete with Classical vs. Deep Learning wrap-up tables (listed above).
- **Bonus Labs & Benchmarks:** Vulkan VRAM Profiling & OOM (`vpd.scan_csv` streaming at `2M rows/s`), **Open Vulkan vs. NVIDIA CUDA (15 W) Benchmarks** (`614–807 GFLOPS`, `43 GB/s`, `153k samp/s`), and Vulkan GPU Puzzles (`@vnp.kernel`).

### Pure-Vulkan GPU Toolkit (20 Packages)
- [x] **Lazy Kernel Fusion (`with vnp.fuse():` / `@vnp.fuse`):** Automatic GLSL 450 → SPIR-V elementwise + shared-memory reduction fusion with CSE, push-constant caching, multi-output fusion, broadcasting/sliced views, and persistent disk SPIR-V cache (`~/.cache/vknumpy/spv/`).
- [x] **Async SPIR-V Command-Buffer Batching & Zero-Copy Native SPIR-V:** Self-contained `vkn_dispatch_spv` with per-buffer offsets, `with vnp.batch():` / `vnp.flush()` deferred recording (`vktorch.optim`, sparse solvers, & `vkquantum` circuits), and 100% zero-copy native SPIR-V (removed `third_party/ncnn`, shrinking `libvknumpy.so` by `32%`).
- [x] **Persistent Multi-Op `ggml_cgraph` (`vnp.Graph` & `vktorch.compile`):** Single-submit Vulkan graph execution (`4.8×` faster 4-layer MLP inference, `622 GFLOPS` on `1024×1024` GEMM on Steam Deck).
- [x] **Full NVIDIA Math & Parallel Algorithms Stack in Pure Vulkan:**
  - **`cuSOLVER` (`vknumpy.linalg`):** Blocked Level-3 BLAS + SPIR-V panel shaders for `cholesky`, `cholesky_solve`, `qr`, `lu_factor`, `solve`, `inv`, `det`, `slogdet`, arbitrary-`N` `solve_triangular`, Cyclic Jacobi `eigh`, `trace`, and randomized `svd_lowrank`.
  - **`CUB` / `Thrust` (`vknumpy.cub`):** Exact `int32`/`float32` `inclusive_scan`/`exclusive_scan`, stable 4-bit LSD `radix_sort`/`sort_pairs`/`argsort` (`16.5×` faster than NumPy CPU on 4M floats), `select_flagged`, `run_length_encode`, `reduce_by_key`, adaptive `segmented_reduce`, and `histogram_even`.
  - **`cuSPARSE` / `cuDSS` (`vksparse` & `vkscipy.sparse`):** Zero-copy GPU `csr_matrix` (COO→CSR radix sort + duplicate merge), adaptive CSR-vector SpMV (`33.6 GB/s` on 1M-row Poisson), SpMM, ESC SpGEMM, GraphBLAS semirings, and batched zero-host-sync `cg` / Jacobi `pcg` / `bicgstab` / `spsolve`.
- [x] **Deep Learning & Classical ML (`vktorch` & `vklearn`):** Fused SPIR-V `Conv1d`, `Conv2d`, `MaxPool2d`, `LayerNorm`, `RMSNorm`, `SwiGLU`, `RoPE`, `Softmax`, `CrossEntropy`, `embedding_backward`, `KVCache`, `LoRALinear`, plus `XGBRegressor` / `XGBClassifier` (`packages/vklearn/xgb.py`).
- [x] **Data, Visualization & Domain Toolkits:** `vkpandas`, `vksparse`, `vkvec`, `vkgraph`, `vktime`, `vkspatial` (`BarnesHut3D`), `vkvis`, `vkastro`, `vkbio`, `vkquantum`, `vkshader`, `vkcolorcet`, `vkholoviews`, `vkgeoviews`, `vkplot`, `vkpanel`.

---

## Remaining Core Infrastructure & Book Polish

- [ ] **SQL Query Layer (`vksql` on `vkpandas`):** DuckDB-style `SELECT ... WHERE ... JOIN ... GROUP BY` directly on GPU DataFrames.
- [ ] **Mixed-Precision (`FP16`) Training & Gradient Accumulation** in `vktorch`.
- [x] **Multi-GPU & Explicit Device Selection:** `vknumpy.device_count()`, `vknumpy.list_devices()`, `vknumpy.current_device()`, and `vknumpy.set_device(idx)`.
- [ ] **Cross-Platform Wheels:** Pre-built manylinux, Windows, and macOS (MoltenVK) wheels via GitHub Actions.
- [ ] **Vulkan 1.4.x & Full Compute Feature Parity:** See [`VULKAN_TODO.md`](VULKAN_TODO.md) for the phased upstream Vulkan 1.4.x core + compute/ML extension roadmap.
- [ ] **Part 0 Foundations #D & #E:** Step-by-step Backpropagation & Self-Attention chapters + publishing Vulkan GPU Puzzles 01–06 to `docs/`.
