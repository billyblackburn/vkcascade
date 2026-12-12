<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/vkops-logo.png">
    <img src="docs/assets/vkops-logo-light.png" alt="vkops" width="380" />
  </picture>
</p>

# vkops

**GPU computing in Python that doesn't make you choose.**

Write the code once. `vkops` measures the machine it is running on — dispatch
overhead, GPU throughput, host throughput — and turns "should this go on the
GPU?" into a number you can read:

```
>>> vnp.calibrate()
>>> print(vnp.backend_report())
device      AMD Custom GPU 0405 (RADV VANGOGH)
memory      unified
constants   launch 120.0 us, gpu 0.33 ns/elem, cpu 0.91 ns/elem
crossover   205,954 elements
```

Every decision is a value you can print, log, force (`set_backend("gpu")`), or
replace with your own policy — so a vendor backend is a subclass, not a rewrite.

Rather than guess, ask the machine:

```
$ pixi run advise
  n            gpu sync   gpu queued      cpu   round trip   gpu GB/s   verdict
  4,096           123.3u       56.1u     2.9u       263.2u        0.9   host if resident
  262,144         236.4u      115.9u   154.1u      1061.5u       27.1   device if resident
  4,194,304       985.8u      792.3u  3183.4u      6889.7u       63.5   device if resident
```

The report is a measurement of your hardware, not a promise: it shows what
queuing saves, and that moving an array between host and device costs more than
either path until the array is several hundred thousand elements. A flat
GB/s column is the tool telling you it is bandwidth-bound, not dispatch-bound.

For a single allocation, it can also say where the memory actually is:

```python
>>> vnp.buffer_info(a)["placement"]
'device-local'
```

In a notebook, label a block and it records what happened inside it — including
which call took the time — and keeps the result for the next session:

```python
with vnp.advised("preprocessing"):
    normalise(df)
    build_graph(edges)

vnp.advise_history()   # this run against the last one
```

Or point it at your own loop instead of a synthetic one:

```python
vnp.advise_call(lambda: [vnp.add(x, y) for _ in range(100)], label="add x100")
#   gpu, waiting       :    13.970 ms
#   gpu, queued        :     5.033 ms    2.8x faster
#   -> wrap loops like this in vnp.set_async(True)
```

Underneath: Khronos Vulkan, SPIR-V, GLSL & Slang, running on the hardware you
already own — from a Steam Deck or laptop iGPU to desktop AMD, Intel, NVIDIA,
and Apple Silicon (via MoltenVK).

[![CI](https://github.com/billyblackburn/vkops/actions/workflows/ci.yml/badge.svg)](https://github.com/billyblackburn/vkops/actions/workflows/ci.yml)
&nbsp;
**[Read the Docs →](https://billyblackburn.github.io/vkops/)**

> **Work in Progress:** `vkops` is actively under construction. APIs are still shifting, packages are still being added and refined, and nothing should be treated as frozen yet.

> **Renamed:** the project and its PyPI distribution are now `vkops` (previously `vkCascade` / `vkcascade`). The Python package names (`vknumbers`, `vkdataframes`, ...) are unchanged.

---

## Install

```bash
pip install --pre "vkops[all]"
```

The distribution is `vkops`; the functionality lives in subpackages, imported by
their own names:

```python
import vknumbers as vnp     # arrays, kernels, linalg
import vkgfx                # GPU raster

import vkops
vkops.__version__           # e.g. "0.1.0a4"
vkops.numbers is vnp        # True — subpackages load lazily
```

[Other install options (`uv`, `conda`/`micromamba`, `pixi`, Linux Vulkan deps, Google Colab) →](https://billyblackburn.github.io/vkops/guides/getting-started/#install)

---

## Why vkops?

GPU computing in Python usually pushes you to one of two extremes. On one side are production ecosystems like PyTorch and NVIDIA RAPIDS: fast and battle-tested, but tied to vendor toolchains and hidden behind millions of lines of C++ templates. On the other side are low-level shader wrappers and small teaching repos: great for writing an isolated kernel, but missing the arrays, DataFrames, graphs, and scientific tools you need to build real workflows.

`vkops` sits in the middle. It pairs a small, plain-C Vulkan runtime with a growing set of Python packages and GLSL/Slang shaders that all share the same zero-copy GPU buffers. Every layer is meant to be readable—you can use the high-level APIs directly, or open the code and follow a computation all the way down to the compiled SPIR-V.

Vulkan is what makes that possible. CUDA, ROCm and oneAPI each assume a vendor; Vulkan assumes only a conformant driver—AMD, Intel, NVIDIA, Apple via MoltenVK, even a software rasterizer. The property that makes it portable is the one that makes it legible: memory heaps, queues, barriers, descriptors and SPIR-V stay visible instead of hiding behind a library call. You can run it on a Steam Deck and still see why a kernel is slow.

→ [Read the Zero-Template Architecture overview in the docs](https://billyblackburn.github.io/vkops/guides/getting-started/#architecture)

---

## An Honest Note: Work in Progress & Learning in Public

`vkops` is actively under construction—APIs are still shifting, packages are still being added and refined, and we are nowhere near finished.

Just as importantly: I am not an expert in every algorithm, architecture, or scientific field covered in these docs. Nobody is a master of Vulkan internals, deep learning, astrophysics, genomics, and quantum simulation all at once. I'm building `vkops` to teach myself how these systems actually work from the ground up, writing the code and the documentation as I learn. If you spot a mistake, a naive implementation, or a better way to explain a domain you know well, [issues](https://github.com/billyblackburn/vkops/issues) and [pull requests](https://github.com/billyblackburn/vkops/pulls) are genuinely welcome.

---

## Documentation

Browse the full documentation at **[https://billyblackburn.github.io/vkops/](https://billyblackburn.github.io/vkops/)**:

- **[Getting Started & Foundations](https://billyblackburn.github.io/vkops/guides/getting-started/)** — Installation (`pip`, `uv`, `micromamba`/`conda`, `pixi`, Google Colab), the five-part book, and measuring your own loop.
- **[GPU Systems & Kernels](https://billyblackburn.github.io/vkops/guides/kernels/)** — Writing Python GPU kernels (`@vnp.kernel`), SPIR-V inspection and interop (`vnp.spirv`), VRAM profiling, and hardware benchmarks.
- **[Machine Learning & Deep Learning](https://billyblackburn.github.io/vkops/guides/ml/)** — Worked examples comparing classical baselines against neural models on the same hardware.
- **[Scientific Computing](https://billyblackburn.github.io/vkops/guides/science/)** — Applying the same GPU toolkit to geospatial data, time series, 3D point clouds, genomics, and quantum circuits.
- **[API Reference](https://billyblackburn.github.io/vkops/reference.html)** & **[Glossary](https://billyblackburn.github.io/vkops/glossary.html)** — Searchable package docs and plain-English definitions for GPU, ML, and Vulkan terms (see also [`ROADMAP.md`](ROADMAP.md)).
- **[Running lab record](SHOW_AND_TELL.md)** — improvements, failures and corrections as they happened, with commits and measurements.

---

## Building from Source & Contributing

If you want to build the native Vulkan C runtime libraries locally with [`pixi`](https://pixi.sh/) and run the test suite:

```bash
pixi run setup && pixi run build
pixi run gpu-specs   # Inspect your Vulkan GPU specs & run a 1-second bandwidth check
pixi run test        # Run the test suite
pixi run lab         # Launch JupyterLab locally
```

Source code lives under [`packages/`](packages/), benchmarks under [`benchmarks/`](benchmarks/), and worked examples under [`examples/`](examples/). Bug reports, documentation fixes, and pull requests are welcome!

---

## Acknowledgments

- **[`llama.cpp` / `ggml-vulkan`](https://github.com/ggml-org/llama.cpp)** — powers `vknumbers`'s core Vulkan GEMM/BLAS kernels and unified device allocator.
- **[Tencent `ncnn`](https://github.com/Tencent/ncnn)** — `vknumbers`'s early Vulkan compute architecture, elementwise math/reduction coverage, and atomic histogram/bincount shader patterns were directly inspired by `ncnn`'s Vulkan design before evolving into our zero-copy native SPIR-V fusion engine.
