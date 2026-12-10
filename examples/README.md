# `vkops` Interactive Notebooks

Every folder below mirrors the **[Online Notebooks](https://billyblackburn.github.io/vkops/)** chapter-for-chapter — 100% pure Vulkan GPU, zero NumPy, zero CUDA/ROCm.

## Part 0 · ML Foundations (`00_foundations/`)
| Notebook | Topic |
|---|---|
| [`00_foundations/00a_the_perceptron.ipynb`](00_foundations/00a_the_perceptron.ipynb) | How a single artificial neuron works (`AND`/`OR`/`NOT`/`NAND`/`NOR`, learning a line, hitting `XOR`) |
| [`00_foundations/00b_multi_layer_perceptron.ipynb`](00_foundations/00b_multi_layer_perceptron.ipynb) | Bending space with `GELU`, solving `XOR` & concentric circles, and the 3 → 8B parameter ladder |

## Machine Learning by Data Type
| Folder | Data Type | Part 1 · Classical ML | Part 2 · Deep Learning (`vktensors`) |
|---|---|---|---|
| **`01_tabular/`** | **Tabular** *(California Housing)* | [`01_housing_classical_ml.ipynb`](01_tabular/01_housing_classical_ml.ipynb) | [`02_housing_neural_network.ipynb`](01_tabular/02_housing_neural_network.ipynb) |
| **`02_images/`** | **Images** *(Fashion-MNIST)* | [`03_fashion_classical_ml.ipynb`](02_images/03_fashion_classical_ml.ipynb) | [`04_fashion_cnn_deep_learning.ipynb`](02_images/04_fashion_cnn_deep_learning.ipynb) |
| **`03_vectors_and_text/`** | **Vectors & Text** *(BBC News)* | [`05_vector_search_classical_ml.ipynb`](03_vectors_and_text/05_vector_search_classical_ml.ipynb) | [`06_vector_embeddings_neural_net.ipynb`](03_vectors_and_text/06_vector_embeddings_neural_net.ipynb) |
| **`07_sequences_and_language/`** | **Sequence & Language** *(BBC News)* | [`01_bbc_ngrams_classical_ml.ipynb`](07_sequences_and_language/01_bbc_ngrams_classical_ml.ipynb) | [`02_bbc_transformer_deep_learning.ipynb`](07_sequences_and_language/02_bbc_transformer_deep_learning.ipynb) |
| **`04_time_series/`** | **Time-Series** *(277-Yr Sunspots)* | [`07_solar_timeseries_classical_ml.ipynb`](04_time_series/07_solar_timeseries_classical_ml.ipynb) | [`08_solar_timeseries_neural_net.ipynb`](04_time_series/08_solar_timeseries_neural_net.ipynb) |
| **`05_graphs/`** | **Graphs** *(Karate Club & Cora)* | [`09_graph_classical_ml.ipynb`](05_graphs/09_graph_classical_ml.ipynb) | [`10_graph_neural_network_gcn.ipynb`](05_graphs/10_graph_neural_network_gcn.ipynb) |
| **`06_geospatial/`** | **Geospatial** *(USGS Earthquakes)* | [`01_earthquakes_classical_ml.ipynb`](06_geospatial/01_earthquakes_classical_ml.ipynb) | [`02_earthquakes_geo_neural_net.ipynb`](06_geospatial/02_earthquakes_geo_neural_net.ipynb) |

## Under the Hood · Vulkan GPU Puzzles (`00_vulkan_gpu_puzzles/`)
Write real GPU compute kernels in plain Python (`@vnp.kernel` → GLSL 450 → SPIR-V):
- [`puzzle_01_map.ipynb`](00_vulkan_gpu_puzzles/puzzle_01_map.ipynb)
- [`puzzle_01b_workgroup_sizes.ipynb`](00_vulkan_gpu_puzzles/puzzle_01b_workgroup_sizes.ipynb)
- [`puzzle_02_zip.ipynb`](00_vulkan_gpu_puzzles/puzzle_02_zip.ipynb)

## Under the Hood · SPIR-V Anatomy & the Khronos Toolchain (`00_systems/`)
Read, validate, optimize and dispatch SPIR-V from any toolchain — and take a `@vnp.kernel` out as a `.spv`:
- [`spirv_anatomy_and_toolchain.ipynb`](00_systems/spirv_anatomy_and_toolchain.ipynb)

Follow one dispatch from Python source to `vkCmdDispatch` — the AST, GLSL, push constants, buffer pointers, the three caches, and the exported module:
- [`kernel_lifecycle.ipynb`](00_systems/kernel_lifecycle.ipynb)
- [`differentiable_kernels.ipynb`](00_systems/differentiable_kernels.ipynb) — reverse-mode autodiff through Slang, checked against finite differences, then a trained model.
- [`zero_copy_pipeline.ipynb`](00_systems/zero_copy_pipeline.ipynb) — Parquet → dataframes → sparse → graph with zero host transfers, proven with counters and pointer identity.
- [`pipeline_stats.ipynb`](00_systems/pipeline_stats.ipynb) — registers, spills, LDS and occupancy for a compiled kernel, read back from the driver.
- [`autotuning.ipynb`](00_systems/autotuning.ipynb) — workgroup and subgroup sizes measured per device, checked for correctness, cached.
- [`gpu_fit.ipynb`](00_systems/gpu_fit.ipynb) — when the GPU wins and when it doesn't: launch cost, width, shape and transfer, measured against NumPy.
- [`vkgfx_charts.ipynb`](00_systems/vkgfx_charts.ipynb) — charts drawn by compute kernels: polylines with the transform in-kernel, density rasterization, and ring-buffer streaming, with the PIL crossover measured.

## Bonus Labs (`bonus_labs/`)
- **[`bonus_labs/vram_profiling_and_oom.ipynb`](bonus_labs/vram_profiling_and_oom.ipynb)** — Featured Bonus Chapter: Vulkan VRAM profiling (`memory_info`, `profile_memory`, `memory_summary`, `empty_cache`), 2.0 GB staircase, & triggering/catching a real Vulkan `ErrorOutOfDeviceMemory`!
- **`bonus_labs/package_demos/`** — Focused demos for `vknumbers`, `vkdataframes`, `vkmath`, `vkplot`, `vkdashboards`, `vkcolormaps`, `vkshader`, `vkspatial`, `vkmaps`, and `vkembed`.
- **`bonus_labs/3d_and_deep_dives/`** — 3D GPU showcases (galaxies, ocean FFT, proteins, earthquakes, OpenSky flights) and deep-learning labs (backprop, Mini-GPT, Mini-Llama).
