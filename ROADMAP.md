# `vkdata` Book & Vulkan GPU Toolkit Roadmap

This roadmap tracks what is complete and where to pick up next for both the **interactive follow-along book** ([billyblackburn.github.io/vkdata](https://billyblackburn.github.io/vkdata/)) and the bundled **pure-Vulkan GPU toolkit** (**19 packages · 144/144 tests passing · zero CUDA / zero ROCm / zero `ncnn`**).

---

## Pick Up Here Next · Scientific Computing & Scientific ML Track

Each Science domain is a self-contained **2-chapter pair** (*Part 1: Classical GPU Science → Part 2: Scientific ML*), mirroring NVIDIA's **CUDA-X Science** stack in pure Vulkan SPIR-V:

- [x] **Science 1 · Genomics & Bioinformatics (`vkbio` · Clara Parabricks / `cuAlign`):** GPU *k*-mer spectra (`cub.radix_sort` + `run_length_encode`), zero-copy batched Smith-Waterman alignment (`3.08 ms` for 6,380 pairs, `0.00 MB` H2D/D2H), and DeepBind 1D-CNN motif discovery (`vktorch.nn.Conv1d`, **`95.30%`** peak accuracy on real UCI primate splice-junction DNA). *(Chapters 15–16 live!)*
- [x] **Science 2 · Quantum Computing (`vkquantum` · `cuQuantum` / `cuStateVec`):** Complex64 SPIR-V statevector simulator (up to 22+ qubits in VRAM, `0.00 MB` host transfers during circuits), QFT, 14-qubit Grover's Search (`99.99%` in 100 steps), and **VQE** solving the $H_2$ molecular dissociation curve to chemical accuracy (`< 1.6 mHa`) + **Foundations Part C** (Qubits & Percentage Gates). *(Foundations C + Chapters 17–18 live!)*
- [ ] **Science 3 · Molecular Dynamics & Chemistry (`vkmol` · OpenMM / `cuChem` / BioNeMo):** SPIR-V spatial-hash neighbor list (`vknumpy.cub.radix_sort`), Lennard-Jones + Coulomb forces, Velocity Verlet integrator, & radial distribution $g(r)$ → *Part 1:* Argon fluid phase transition + 3D `vkshader` render → *Part 2:* Neural Interatomic Potential (force-field GNN in `vktorch`).
- [ ] **Science 4 · Spectral PDEs & Fluid Dynamics (`vknumpy.fft` · `cuFFT` + `cuDSS` + PhysicsNeMo):** Pure SPIR-V 1D/2D Radix-2 FFT/IFFT paired with `vkscipy.sparse` → *Part 1:* 100k-cell 2D Poisson (`vkscipy.sparse.linalg.cg`) + 2D spectral fluid vorticity → *Part 2:* Fourier Neural Operator (**FNO**) / **PINN** in `vktorch`.
- [ ] **Science 5 · Medical Imaging & CT Reconstruction (`cuCIM` / MONAI):** GPU Radon / Filtered Back-Projection via `vknumpy.fft` + SPIR-V sinogram backprojection → `vktorch` U-Net segmentation.
- [ ] **Science 6 · Weather & Climate (`Earth-2` / FourCastNet):** Shallow-water atmospheric PDEs (`vknumpy.fft` + `vkscipy.sparse` + `vkgeoviews`) → neural weather forecaster.
- [ ] **Science 7 · Signal Processing, Audio & Radar (`cuSignal`):** GPU STFT spectrograms, matched filters, & Doppler beamforming → spectrogram CNN/Transformer.
- [ ] **Science 8 · Astrophysics & Cosmology (`vkastro` + `BarnesHut3D`):** Galaxy collision $N$-body sim (`vkshader` 3D HDR bloom) → exoplanet / galaxy-morphology ML.
- [ ] **Science 9 · Operations Research (`cuOpt`):** SPIR-V parallel Simulated Annealing / 2-opt Vehicle Routing (`vkspatial` Haversine) → Graph Neural / RL routing.
- [ ] **Science 10 · Quantitative Finance (`cuRAND` / QuantLib-GPU):** SPIR-V Philox RNG + `vknumpy.linalg.cholesky` million-path Monte Carlo option pricing & VaR → neural option hedging.

---

## Completed Milestones

### Interactive Online Book ([`docs/`](docs/))
- **Antigravity Dark Web Book:** Responsive Inter + JetBrains Mono typography (phone & PC harmonized), persistent `A-`/`A+` controls, Reader Mode collapsible code cells, **98-term interactive Glossary** ([`docs/glossary.html`](docs/glossary.html)), **searchable API Docs** ([`docs/reference.html`](docs/reference.html) — **19 packages**), and Antigravity Dark charts (`vkholoviews`).
- **Foundations (`examples/00_foundations/`):** *Part A · The Perceptron* (5 Yes/No logic gates + `XOR` wall), *Part B · Multi-Layer Perceptrons* (solving `XOR`, `GELU`, 3-to-8B LLM parameter ladder), and *Part C · Qubits & Quantum Gates* (percentage probabilities `0%–100%`, `RY(θ)`, interference, & `CNOT` entanglement).
- **Track · Learn by Data Type (7 Data Types · 2 Chapters Each, all with Part 1 vs. Part 2 wrap-up tables):**
  - *Ch. 1–2 · Tabular (California Housing):* `$69.6k` Linear → `$52.7k` GPU KNN → **`$46.9k` `XGBRegressor`** (`R² = 0.837`) vs. **`$47.9k` `HousingResNet`** (`R² = 0.830`).
  - *Ch. 3–4 · Images (Fashion-MNIST):* `81.50%` → `86.45%` PCA + Sobel/HOG vs. **`87.45%` `FashionCNN`** (100% VRAM SPIR-V `im2col`/`col2im`).
  - *Ch. 5–6 · Vector & Text (BBC News):* `97.30%` TF-IDF + RAG vs. **`97.53%` 64-D Neural Embeddings** + **Hybrid BM25/RRF** + **Voronoi `IVFIndex`**.
  - *Ch. 7–8 · Time-Series (277-Yr Solar Sunspots):* `35.39` Classical Ridge vs. **`34.56` `SolarForecasterNet`** (`R² = 0.752`).
  - *Ch. 9–10 · Graph & Network (Karate Club & Cora Citations):* `100%` Karate Club, `85.50%` Cora Label Prop vs. **`87.35%` 2-Layer `GCN`** (`1.6s` on GPU).
  - *Ch. 11–12 · Geospatial (Real USGS Earthquakes):* `77.90%` → `83.29%` Spherical + GPU `DBSCAN` + GBDT vs. **`84.42%` Fourier `GeoSeismicNet`**.
  - *Ch. 13–14 · Sequence & Language (BBC News & Mini-Llama):* `7.67` Trigram Perplexity vs. **`5.14` `BBCMiniLlama`** (`RoPE`, `SwiGLU`, `KVCache`, **`0.00 MB/step`** H2D/D2H!).
- **Track · Scientific Computing & Scientific ML:** *Ch. 15–16 · Genomics & Bioinformatics* (`vkbio` + `Conv1d`) and *Ch. 17–18 · Quantum Computing* (`vkquantum` + `VQE`).
- **Bonus Labs & Benchmarks:** Vulkan VRAM Profiling & OOM (`vpd.scan_csv` streaming at `2M rows/s`), **Open Vulkan vs. NVIDIA CUDA (15 W) Benchmarks** (`614–807 GFLOPS`, `43 GB/s`, `153k samp/s`), and Vulkan GPU Puzzles (`@vnp.kernel`).

### Pure-Vulkan GPU Toolkit (19 Packages · 144/144 Tests Passing)
- [x] **Lazy Kernel Fusion (`with vnp.fuse():` / `@vnp.fuse`):** Automatic GLSL 450 → SPIR-V elementwise + shared-memory reduction fusion with CSE, push-constant caching, multi-output fusion, broadcasting/sliced views, and persistent disk SPIR-V cache (`~/.cache/vknumpy/spv/`).
- [x] **Async SPIR-V Command-Buffer Batching & Zero-Copy Native SPIR-V:** Self-contained `vkn_dispatch_spv` with per-buffer offsets, `with vnp.batch():` / `vnp.flush()` deferred recording (`vktorch.optim`, sparse solvers, & `vkquantum` circuits), and 100% zero-copy native SPIR-V (removed `third_party/ncnn`, shrinking `libvknumpy.so` by `32%`).
- [x] **Persistent Multi-Op `ggml_cgraph` (`vnp.Graph` & `vktorch.compile`):** Single-submit Vulkan graph execution (`4.8×` faster 4-layer MLP inference, `622 GFLOPS` on `1024×1024` GEMM on Steam Deck).
- [x] **Full NVIDIA Math & Parallel Algorithms Stack in Pure Vulkan:**
  - **`cuSOLVER` (`vknumpy.linalg`):** Blocked Level-3 BLAS + SPIR-V panel shaders for `cholesky`, `cholesky_solve`, `qr`, `lu_factor`, `solve`, `inv`, `det`, `slogdet`, arbitrary-`N` `solve_triangular`, Cyclic Jacobi `eigh`, `trace`, and randomized `svd_lowrank`.
  - **`CUB` / `Thrust` (`vknumpy.cub`):** Exact `int32`/`float32` `inclusive_scan`/`exclusive_scan`, stable 4-bit LSD `radix_sort`/`sort_pairs`/`argsort` (`16.5×` faster than NumPy CPU on 4M floats), `select_flagged`, `run_length_encode`, `reduce_by_key`, adaptive `segmented_reduce`, and `histogram_even`.
  - **`cuSPARSE` / `cuDSS` (`vkscipy.sparse` & `vkscipy.sparse.linalg`):** GPU `csr_matrix` (COO→CSR radix sort + duplicate merge), adaptive CSR-vector SpMV (`33.6 GB/s` on 1M-row Poisson), SpMM, ESC SpGEMM, and batched zero-host-sync `cg` / Jacobi `pcg` / `bicgstab` / `spsolve`.
- [x] **Deep Learning & Classical ML (`vktorch` & `vklearn`):** Fused SPIR-V `Conv1d`, `Conv2d`, `MaxPool2d`, `LayerNorm`, `RMSNorm`, `SwiGLU`, `RoPE`, `Softmax`, `CrossEntropy`, `embedding_backward`, `KVCache`, `LoRALinear`, plus `XGBRegressor` / `XGBClassifier` (`packages/vklearn/xgb.py`).
- [x] **Databases & Science Toolkits:** `vkpandas`, `vkvec`, `vkgraph`, `vktime`, `vkspatial` (`BarnesHut3D`), `vkvis`, `vkastro`, `vkbio`, `vkquantum`, `vkshader`, `vkcolorcet`, `vkholoviews`, `vkgeoviews`, `vkplot`, `vkpanel`.

---

## Remaining Core Infrastructure & Book Polish

- [ ] **SQL Query Layer (`vksql` on `vkpandas`):** DuckDB-style `SELECT ... WHERE ... JOIN ... GROUP BY` directly on GPU DataFrames.
- [ ] **Mixed-Precision (`FP16`) Training & Gradient Accumulation** in `vktorch`.
- [ ] **Multi-GPU & Explicit Device Selection:** `vknumpy.list_devices()` and `vknumpy.set_device(idx)`.
- [ ] **Cross-Platform Wheels:** Pre-built manylinux, Windows, and macOS (MoltenVK) wheels via GitHub Actions.
- [ ] **Part 0 Foundations #D & #E:** Step-by-step Backpropagation & Self-Attention chapters + publishing Vulkan GPU Puzzles 01–06 to `docs/`.
