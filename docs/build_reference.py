"""Generate docs/reference.html: Live, searchable Vulkan Vivid API Reference for all 20 vkops packages."""
from __future__ import annotations

import html as html_lib
import importlib
import inspect
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Curated metadata for all 20 packages:
# (pkg_name, category, accent_hex, equivalent, summary, example_code, extra_submodules)
PACKAGES: List[Tuple[str, str, str, str, str, str, List[str]]] = [
    (
        "vknumbers",
        "Core Compute & Data",
        "#38bdf8",
        "NumPy / CuPy / cuSOLVER / CUB",
        "Core Vulkan GPU ndarray engine backed by ggml-vulkan and zero-copy SPIR-V compute shaders: @vnp.kernel compiler, with vnp.fuse(): lazy fusion, with vnp.batch(): async batching, vnp.Graph persistent graphs, cuSOLVER-style vknumbers.linalg, and CUB/Thrust-style vknumbers.cub parallel primitives.",
        "import vknumbers as vnp\na = vnp.array([[4.0, 1.0], [1.0, 3.0]])\nL = vnp.linalg.cholesky(a)\nidx = vnp.cub.argsort(vnp.array([3.0, 1.0, 2.0]))",
        ["vknumbers.linalg", "vknumbers.cub", "vknumbers.spirv"],
    ),
    (
        "vkdataframes",
        "Core Compute & Data",
        "#38bdf8",
        "pandas / cuDF",
        "GPU-resident DataFrame and Series for tabular data: filtering, groupby aggregations, inner joins, sorting, rolling windows, Parquet/CSV I/O, and zero-copy handoffs to vksparse (.to_csr) and vkgraph (.to_graph) directly in VRAM.",
        "import vkdataframes as vpd\ndf = vpd.DataFrame({'city': ['LA', 'SF', 'LA'], 'price': [500, 900, 650]})\nprint(df.groupby('city')['price'].mean())",
        [],
    ),
    (
        "vksparse",
        "Core Compute & Data",
        "#38bdf8",
        "SciPy Sparse / cuSPARSE / GraphBLAS",
        "Zero-copy Vulkan GPU sparse matrices over three 1D vknumbers VkBuffers (rowptr, col, val): csr_matrix & csc_matrix, zero-copy vkdataframes edge ingestion (from_vkdataframes), Vulkan 1.1 subgroup SpMV, coalesced SpMM with vktensors GNN autograd, ESC SpGEMM, and GraphBLAS semiring_spmv.",
        "import vksparse\nA = df_edges.to_csr(src='src', dst='dst', weight='w', num_nodes=n, already_sorted=True)\ny = vksparse.spmv(A, x)\ndist = vksparse.semiring_spmv(A, d, semiring='min_plus')",
        [],
    ),
    (
        "vkmath",
        "Core Compute & Data",
        "#38bdf8",
        "SciPy / cuSPARSE / cuDSS",
        "GPU scientific computing submodules: cuSPARSE/cuDSS-style sparse CSR matrices & batched GPU solvers (sparse, sparse.linalg), pairwise distances (spatial), correlation & z-scores (stats), special math functions, 2D image filters (ndimage), signals, and curve fitting (optimize).",
        "from vkmath import sparse, stats\nA = sparse.diags([4.0, -1.0, -1.0], [0, 1, -1], shape=(1000, 1000))\nx, info = sparse.linalg.cg(A, b_gpu, M='jacobi')",
        [
            "vkmath.sparse",
            "vkmath.sparse.linalg",
            "vkmath.stats",
            "vkmath.spatial",
            "vkmath.special",
            "vkmath.ndimage",
            "vkmath.signal",
            "vkmath.optimize",
        ],
    ),
    (
        "vkmodels",
        "ML, Search & Time-Series",
        "#34d399",
        "scikit-learn / cuML",
        "Classical Machine Learning on Vulkan GPU: scalers, LinearRegression, Ridge, LogisticRegression, Perceptron, PCA, KMeans, KNN, Pipelines, and evaluation metrics.",
        "import vkmodels as vkl\nmodel = vkl.Ridge(alpha=1.0).fit(X_tr, y_tr)\npreds = model.predict(X_te)",
        [],
    ),
    (
        "vktensors",
        "ML, Search & Time-Series",
        "#34d399",
        "PyTorch",
        "Dynamic reverse-mode autograd and deep learning framework with fused single-pass SPIR-V kernels (LayerNorm, RMSNorm, GELU, SiLU, SwiGLU, Softmax, CrossEntropy, AdamW, Conv2d im2col, MaxPool2d, RoPE, KV-Cache, LoRA).",
        "import vktensors as vt, vktensors.nn as nn, vktensors.functional as F\nlayer = nn.Linear(16, 4)\nloss = F.cross_entropy(layer(vt.Tensor(X)), y)\nloss.backward()",
        ["vktensors.nn", "vktensors.functional", "vktensors.optim"],
    ),
    (
        "vkvectors",
        "ML, Search & Time-Series",
        "#34d399",
        "FAISS / Qdrant / ChromaDB",
        "In-VRAM Vulkan GPU Vector Database & Hybrid Search engine: Cosine/L2/Dot VectorIndex with metadata filters, Okapi BM25Index full-text inverted index, Reciprocal Rank Fusion (HybridIndex), GPU TfidfVectorizer, and RAG chunk_text.",
        "import vkvectors\nhyb = vkvectors.HybridIndex(metric='cosine').add(embs, docs)\nhits = hyb.search(q_emb, 'Sony PlayStation', k=5, mode='rrf')",
        [],
    ),
    (
        "vktime",
        "ML, Search & Time-Series",
        "#fb923c",
        "Timescale / statsmodels",
        "GPU Time-Series database & signal toolkit: TimeSeries container (resampling, detrending, persistence), rolling stats & EWMA, supervised lag matrices, 1D-CNN sliding windows, leak-free temporal_split, GPU autocorrelation, periodogram, anomaly detection, and astronomy phase_fold.",
        "import vktime\nX, y = vktime.make_lag_matrix(series, lags=12, include_rolling=[6, 12])\nX_tr, X_te, y_tr, y_te = vktime.temporal_split(X, y, train_ratio=0.8)",
        [],
    ),
    (
        "vkgraph",
        "ML, Search & Time-Series",
        "#c084fc",
        "NetworkX / PyG / cuGraph / GraphBLAS",
        "Zero-copy GPU Graph Database & GraphBLAS Semiring Analytics over vksparse CSR buffers: Graph.from_vkdataframes / from_csr, (*, +) PageRank, (AND, OR) BFS & shortest_path, tropical (+, min) SSSP, (first, min) connected_components, Louvain community detection, exact triangle_count, Label Propagation, sparse_normalized_adjacency for vktensors GCNs, and Vulkan Vivid render_graph.",
        "import vkgraph\ng, factions = vkgraph.karate_club()\npr = g.pagerank()\ncomms, Q = g.louvain()\ntri = g.triangle_count()",
        [],
    ),
    (
        "vkembed",
        "ML, Search & Time-Series",
        "#34d399",
        "UMAP / mlx-vis",
        "Pure-Vulkan GPU manifold learning and dimensionality reduction (UMAP, TSNE, PaCMAP, LocalMAP, TriMap, DREAMS, CNE, NNDescent) plus crisp 2D/3D embedding renderers.",
        "import vkembed\nY = vkembed.UMAP(n_neighbors=15, metric='cosine', seed=42).fit_transform(X)\nimg = vkembed.render_embedding(Y, labels=y)",
        [],
    ),
    (
        "vkshader",
        "Visualization & Dashboards",
        "#e879f9",
        "Datashader (2D + 3D)",
        "Zero-copy SPIR-V 2D/3D rasterizer for millions of points, lines, and spheres — with 0.91 ms 3-mip HDR Bloom + ACES tonemapping, Esri map tiles, and interactive anywidget viewers.",
        "import vkshader as vks\ncvs = vks.Canvas(plot_width=800, plot_height=500)\nimg = vks.shade(cvs.points(df, 'x', 'y'), cmap='vulkan_vivid')",
        [],
    ),
    (
        "vkcolormaps",
        "Visualization & Dashboards",
        "#e879f9",
        "Colorcet",
        "33+ perceptually uniform scientific colormaps — including the Vulkan Vivid family (vulkan_vivid, vulkan_vivid_plasma, vulkan_vivid_ocean, vulkan_vivid_cat) — cached as 256-entry GPU lookup tables (LUTs) for accurate, artifact-free visualizations.",
        "import vkcolormaps as vcc\nlut = vcc.get_rgb_lut('vulkan_vivid')",
        [],
    ),
    (
        "vkcharts",
        "Visualization & Dashboards",
        "#e879f9",
        "HoloViews",
        "Declarative high-level plotting with Points, Path, Curve, Histogram, Bars, and Tiles — compose overlays with * and side-by-side layouts with +.",
        "import vkcharts as vhv\nplot = vhv.Points(df, kdims=['x', 'y']) * vhv.Curve(line_df)",
        [],
    ),
    (
        "vkmaps",
        "Visualization & Dashboards",
        "#e879f9",
        "GeoViews",
        "Coordinate-system-aware geospatial plotting (Points, Path, Polygons choropleths) layered over live map tile_sources.",
        "import vkmaps as vgv\nmap_view = vgv.tile_sources.EsriDark * vgv.Points(gdf)",
        [],
    ),
    (
        "vkplot",
        "Visualization & Dashboards",
        "#e879f9",
        "hvPlot",
        "One-line .vkplot EDA plotting accessor registered on vkdataframes DataFrames, Series, and vkspatial GeoDataFrames.",
        "import vkplot\ndf.vkplot.scatter(x='longitude', y='latitude', c='price')",
        [],
    ),
    (
        "vkgfx",
        "Visualization & Dashboards",
        "#e879f9",
        "skia-python / PIL ImageDraw",
        "GPU raster primitives for charts and consoles: rectangles, polylines and heatmaps drawn by compute kernels into a packed-RGB framebuffer, with an affine data-to-pixel transform inside the line kernel so a million-point series never takes a per-point host loop. Text stays with the caller.",
        "import vkgfx\nc = vkgfx.Canvas(900, 340)\nc.line([(0, 300), (450, 40), (899, 300)], '#72f1b8', width=2)\nc.save('chart.png')",
        [],
    ),
    (
        "vkdashboards",
        "Visualization & Dashboards",
        "#e879f9",
        "Panel",
        "Reactive notebook dashboards with Row, Column, Card, Tabs, DataTable, sliders/select widgets, and pn.bind(...) live cross-filtering.",
        "import vkdashboards as vpn\nslider = vpn.IntSlider(name='K', start=1, end=25, value=5)\nvpn.Column(slider, vpn.bind(update_plot, slider))",
        [],
    ),
    (
        "vkspatial",
        "Geospatial & Astronomy",
        "#fbbf24",
        "GeoPandas / cuSpatial",
        "Zero-copy SPIR-V 2D Morton-curve GeoDataFrame, single-pass GPU spatial joins (sjoin), point_in_polygon, Haversine distances, GeoJSON I/O, and 6-level 3D Barnes-Hut Octree.",
        "import vkspatial as vsp\ndist_km = vsp.haversine(lat1, lon1, lat2, lon2)",
        [],
    ),
    (
        "vkastro",
        "Geospatial & Science",
        "#fbbf24",
        "Astropy",
        "GPU astronomy toolkit: SkyCoord equatorial/galactic transforms, angular separations, Aitoff sky projections, photometry magnitudes, FlatLambdaCDM cosmology, and FITS reader.",
        "import vkastro as vas\ncoords = vas.SkyCoord(ra=ra_deg, dec=dec_deg)\nx, y = vas.aitoff_projection(ra_deg, dec_deg)",
        [],
    ),
    (
        "vkbio",
        "Geospatial & Science",
        "#fbbf24",
        "Clara Parabricks / BioPython-GPU",
        "Pure-Vulkan GPU Genomics & Bioinformatics: zero-copy SPIR-V DNA encoding, reverse_complement, gc_content, Conv1d-ready one_hot_dna, exact CUB radix-sort k-mer counting & frequency matrices, and batched Smith-Waterman / Needleman-Wunsch alignment.",
        "import vkbio\nseqs = vkbio.encode_dna(['CAGGTAAGT', 'TTTTCCAG'])\nscores = vkbio.smith_waterman(seqs, 'CAGGTAAGT')",
        ["vkbio.seq", "vkbio.kmer", "vkbio.align", "vkbio.datasets"],
    ),
    (
        "vkquantum",
        "Geospatial & Science",
        "#fbbf24",
        "cuQuantum / cuStateVec / PennyLane",
        "Pure-Vulkan GPU Quantum Statevector Simulator (up to 22+ qubits in VRAM, zero host transfers): single- and two-qubit SPIR-V gates (X, Y, Z, H, RX, RY, RZ, CNOT, CZ, CP, RZZ, SWAP), QFT, Grover's Search, and VQE molecular chemistry with exact parameter-shift gradients.",
        "import vkquantum as vkq\nqc = vkq.QuantumCircuit(2).h(0).cx(0, 1)\nprint(qc.probs_dict())  # {'00': 0.5, '11': 0.5}",
        ["vkquantum.state", "vkquantum.circuit", "vkquantum.vqe", "vkquantum.bloch"],
    ),
]

# Plain-English fallback summaries for standard NumPy-style math & array helpers without docstrings
FALLBACK_DOCS: Dict[str, str] = {
    "abs": "Element-wise absolute value |x| on Vulkan GPU.",
    "absolute": "Element-wise absolute value |x| on Vulkan GPU.",
    "add": "Element-wise GPU addition (a + b) with broadcasting.",
    "all": "Test whether all array elements evaluate to True along an axis.",
    "any": "Test whether any array element evaluates to True along an axis.",
    "arange": "Create evenly spaced values within a given interval on GPU.",
    "arccos": "Element-wise inverse cosine (arccos) on GPU.",
    "arccosh": "Element-wise inverse hyperbolic cosine on GPU.",
    "arcsin": "Element-wise inverse sine (arcsin) on GPU.",
    "arcsinh": "Element-wise inverse hyperbolic sine on GPU.",
    "arctan": "Element-wise inverse tangent (arctan) on GPU.",
    "arctan2": "Element-wise two-argument arctangent atan2(y, x) on GPU.",
    "arctanh": "Element-wise inverse hyperbolic tangent on GPU.",
    "argmax": "Return indices of maximum values along an axis on GPU.",
    "argmin": "Return indices of minimum values along an axis on GPU.",
    "argsort": "Return indices that sort an array along an axis on GPU.",
    "array": "Create a Vulkan GPU ndarray from a Python list or NumPy array.",
    "asarray": "Convert input to a Vulkan GPU ndarray without copying if already on GPU.",
    "atleast_1d": "View input as an array with at least one dimension.",
    "atleast_2d": "View input as an array with at least two dimensions.",
    "bincount": "Count occurrences of each non-negative integer value via atomic SPIR-V shader.",
    "broadcast_to": "Broadcast an array to a new compatible shape.",
    "cbrt": "Element-wise cube root on GPU.",
    "ceil": "Element-wise ceiling (round up to integer) on GPU.",
    "clip": "Limit (clamp) array values between a_min and a_max on GPU.",
    "column_stack": "Stack 1D arrays as columns into a 2D GPU array.",
    "concatenate": "Join a sequence of GPU arrays along an existing axis.",
    "copy": "Return an independent VRAM copy of a GPU array.",
    "cos": "Element-wise cosine on GPU.",
    "cosh": "Element-wise hyperbolic cosine on GPU.",
    "count_nonzero": "Count the number of non-zero elements in an array.",
    "cross": "Compute the 3D vector cross product on GPU.",
    "cumprod": "Return the cumulative product of elements along an axis.",
    "cumsum": "Return the cumulative sum of elements along an axis on GPU.",
    "deg2rad": "Convert angles from degrees to radians on GPU.",
    "degrees": "Convert angles from radians to degrees on GPU.",
    "diag": "Extract a diagonal or construct a diagonal 2D matrix.",
    "diagonal": "Return specified diagonals of an array.",
    "diff": "Calculate the n-th discrete difference along an axis.",
    "divide": "Element-wise GPU division (a / b) with broadcasting.",
    "dot": "Dot product or matrix multiplication of two GPU arrays.",
    "einsum": "Einstein summation convention for tensor contractions on GPU.",
    "empty": "Allocate an uninitialized GPU array of the given shape.",
    "empty_like": "Allocate an uninitialized GPU array matching another array's shape.",
    "equal": "Element-wise equality comparison (a == b) on GPU.",
    "exp": "Element-wise exponential e^x on GPU.",
    "exp2": "Element-wise base-2 exponential 2^x on GPU.",
    "expand_dims": "Insert a new length-1 axis into an array's shape.",
    "expm1": "Element-wise exp(x) - 1 with high accuracy near zero.",
    "eye": "Create a 2D identity matrix with ones on the diagonal.",
    "fabs": "Element-wise floating-point absolute value on GPU.",
    "flip": "Reverse the order of elements along an axis.",
    "floor": "Element-wise floor (round down to integer) on GPU.",
    "floor_divide": "Element-wise integer floor division (a // b).",
    "fmax": "Element-wise maximum ignoring NaNs.",
    "fmin": "Element-wise minimum ignoring NaNs.",
    "fmod": "Element-wise remainder of division.",
    "full": "Create a GPU array filled with a constant scalar value.",
    "full_like": "Create a constant-filled GPU array matching another array's shape.",
    "gelu": "Gaussian Error Linear Unit activation function on GPU.",
    "greater": "Element-wise greater-than comparison (a > b).",
    "greater_equal": "Element-wise greater-than-or-equal comparison (a >= b).",
    "histogram": "Compute 1D histogram bin counts on GPU.",
    "histogram2d": "Fast atomic SPIR-V 2D histogram on Vulkan GPU.",
    "hstack": "Stack arrays horizontally (column-wise).",
    "hypot": "Element-wise Euclidean hypotenuse sqrt(x1^2 + x2^2).",
    "identity": "Create a square identity matrix on GPU.",
    "inner": "Inner product of two arrays.",
    "isfinite": "Test element-wise for finiteness (not NaN or infinity).",
    "isinf": "Test element-wise for positive or negative infinity.",
    "isnan": "Test element-wise for NaN (Not a Number).",
    "isclose": "Return boolean array where two arrays are element-wise equal within tolerance.",
    "kron": "Kronecker product of two arrays.",
    "less": "Element-wise less-than comparison (a < b).",
    "less_equal": "Element-wise less-than-or-equal comparison (a <= b).",
    "linspace": "Create evenly spaced numbers over a specified interval on GPU.",
    "log": "Element-wise natural logarithm ln(x) on GPU.",
    "log10": "Element-wise base-10 logarithm on GPU.",
    "log1p": "Element-wise log(1 + x) with high accuracy near zero.",
    "log2": "Element-wise base-2 logarithm on GPU.",
    "logaddexp": "Logarithm of the sum of exponentiations log(exp(x1) + exp(x2)).",
    "logical_and": "Element-wise logical AND.",
    "logical_not": "Element-wise logical NOT.",
    "logical_or": "Element-wise logical OR.",
    "logical_xor": "Element-wise logical XOR.",
    "logspace": "Create numbers spaced evenly on a log scale.",
    "matmul": "Vulkan GPU matrix multiplication (a @ b) via ggml-vulkan.",
    "max": "Return maximum value of an array or along an axis on GPU.",
    "maximum": "Element-wise maximum of two GPU arrays.",
    "mean": "Compute arithmetic mean along an axis on GPU.",
    "median": "Compute median along an axis.",
    "meshgrid": "Create 2D/ND coordinate grids from 1D coordinate vectors.",
    "min": "Return minimum value of an array or along an axis on GPU.",
    "minimum": "Element-wise minimum of two GPU arrays.",
    "mod": "Element-wise remainder of division (a % b).",
    "moveaxis": "Move axes of an array to new positions.",
    "multiply": "Element-wise GPU multiplication (a * b) with broadcasting.",
    "nan_to_num": "Replace NaN with zero and infinity with large finite numbers.",
    "nanmax": "Maximum of an array ignoring NaNs.",
    "nanmean": "Arithmetic mean along an axis ignoring NaNs.",
    "nanmin": "Minimum of an array ignoring NaNs.",
    "nanstd": "Standard deviation along an axis ignoring NaNs.",
    "nansum": "Sum of elements along an axis treating NaNs as zero.",
    "nanvar": "Variance along an axis ignoring NaNs.",
    "negative": "Element-wise numerical negation (-x) on GPU.",
    "nonzero": "Return indices of non-zero elements via GPU stream compaction.",
    "not_equal": "Element-wise inequality comparison (a != b).",
    "ones": "Create a GPU array filled with ones.",
    "ones_like": "Create a ones-filled GPU array matching another array's shape.",
    "outer": "Compute the outer product of two vectors on GPU.",
    "pad": "Pad an array with constant or edge values.",
    "percentile": "Compute the q-th percentile of the data along an axis.",
    "power": "Element-wise exponentiation (a ** b) on GPU.",
    "prod": "Product of array elements over a given axis.",
    "ptp": "Peak-to-peak range (max - min) along an axis.",
    "quantile": "Compute the q-th quantile of the data along an axis.",
    "rad2deg": "Convert angles from radians to degrees on GPU.",
    "radians": "Convert angles from degrees to radians on GPU.",
    "ravel": "Return a contiguous flattened 1D array.",
    "reciprocal": "Element-wise reciprocal (1 / x) on GPU.",
    "relu": "Rectified Linear Unit activation max(0, x) on GPU.",
    "remainder": "Element-wise remainder of division.",
    "repeat": "Repeat elements of an array.",
    "reshape": "Give a new shape to a GPU array without changing its data.",
    "rint": "Round elements to the nearest integer.",
    "roll": "Roll array elements along a given axis.",
    "round": "Evenly round array elements to a given number of decimals.",
    "searchsorted": "Find indices where elements should be inserted to maintain sorted order.",
    "sigmoid": "Element-wise logistic sigmoid 1 / (1 + exp(-x)) on GPU.",
    "sign": "Element-wise sign indicator (-1, 0, or +1).",
    "silu": "Sigmoid Linear Unit (Swish) activation x * sigmoid(x) on GPU.",
    "sin": "Element-wise sine on GPU.",
    "sinh": "Element-wise hyperbolic sine on GPU.",
    "softmax": "Numerically stable Softmax probabilities along an axis on GPU.",
    "sort": "Return a sorted copy of a GPU array along an axis.",
    "split": "Split an array into multiple sub-arrays.",
    "sqrt": "Element-wise square root on GPU.",
    "square": "Element-wise square (x^2) on GPU.",
    "squeeze": "Remove length-1 axes from an array's shape.",
    "stack": "Join a sequence of arrays along a new axis.",
    "std": "Compute standard deviation along an axis on GPU.",
    "subtract": "Element-wise GPU subtraction (a - b) with broadcasting.",
    "sum": "Sum of array elements along an axis on GPU.",
    "swapaxes": "Interchange two axes of an array.",
    "take": "Gather elements from an array along an axis by integer indices.",
    "tan": "Element-wise tangent on GPU.",
    "tanh": "Element-wise hyperbolic tangent on GPU.",
    "tensordot": "Compute tensor dot product along specified axes on GPU.",
    "tile": "Construct an array by repeating A along each axis.",
    "top_k": "Return indices of the top-k largest elements along an axis on GPU.",
    "trace": "Return the sum along diagonals of a 2D array.",
    "transpose": "Permute the dimensions of a GPU array.",
    "tri": "Lower-triangular matrix of ones.",
    "tril": "Lower triangle of a 2D matrix.",
    "triu": "Upper triangle of a 2D matrix.",
    "trunc": "Element-wise truncation toward zero.",
    "unique": "Find the sorted unique elements of an array.",
    "var": "Compute variance along an axis on GPU.",
    "vdot": "Dot product of two flattened vectors.",
    "vstack": "Stack arrays vertically (row-wise).",
    "where": "Return elements chosen from x or y depending on condition.",
    "zeros": "Create a GPU array filled with zeros.",
    "zeros_like": "Create a zeros-filled GPU array matching another array's shape.",
    # linalg
    "cholesky": "Cholesky decomposition of a symmetric positive-definite matrix.",
    "det": "Compute the determinant of a square matrix.",
    "eig": "Compute eigenvalues and right eigenvectors of a square matrix.",
    "eigh": "Compute eigenvalues and eigenvectors of a symmetric/Hermitian matrix.",
    "inv": "Compute the multiplicative inverse of a square matrix.",
    "lstsq": "Return the least-squares solution to a linear matrix equation.",
    "matrix_power": "Raise a square matrix to an integer power.",
    "matrix_rank": "Return matrix rank using SVD.",
    "norm": "Compute vector or matrix norm (L2, L1, Frobenius, etc.) on GPU.",
    "pinv": "Compute the Moore-Penrose pseudo-inverse of a matrix.",
    "qr": "Compute the QR factorization of a matrix.",
    "slogdet": "Compute the sign and natural log of the determinant.",
    "solve": "Solve a linear matrix equation Ax = b.",
    "solve_triangular": "Solve a triangular linear system Tx = b.",
    "svd": "Singular Value Decomposition (U, S, Vt) of a matrix.",
}


def _short_doc(obj: Any, name: str) -> str:
    doc = (inspect.getdoc(obj) or "").strip()
    if doc:
        # Take first non-empty paragraph, collapse whitespace
        para_lines = []
        for line in doc.splitlines():
            s = line.strip()
            if not s:
                if para_lines:
                    break
                continue
            if s.startswith(("Parameters", "Returns", "Examples", "---", "===")):
                break
            para_lines.append(s)
        text = " ".join(para_lines)
        if len(text) > 220:
            text = text[:217].rstrip() + "..."
        return text
    if name in FALLBACK_DOCS:
        return FALLBACK_DOCS[name]
    if inspect.isclass(obj):
        return f"{name} class."
    return f"GPU-accelerated {name} operation."


def _safe_sig(obj: Any) -> str:
    try:
        sig = str(inspect.signature(obj))
    except (ValueError, TypeError):
        return "(...)"
    # Clean overly verbose typing annotations for readability
    sig = sig.replace("typing.", "").replace("numpy.", "np.").replace("vknumbers.ndarray.ndarray", "vnp.ndarray")
    if len(sig) > 110:
        sig = sig[:107] + "...)"
    return sig


def _collect_module_entries(mod_name: str, pkg_root: str) -> List[Dict[str, Any]]:
    mod = importlib.import_module(mod_name)
    has_all = hasattr(mod, "__all__")
    names = list(getattr(mod, "__all__", sorted(k for k in dir(mod) if not k.startswith("_"))))
    prefix = "" if mod_name == pkg_root else mod_name[len(pkg_root) + 1 :] + "."

    entries: List[Dict[str, Any]] = []
    seen = set()
    for name in names:
        if name.startswith("_") or name in seen:
            continue
        obj = getattr(mod, name, None)
        if obj is None or inspect.ismodule(obj):
            continue
        if not (inspect.isclass(obj) or callable(obj)):
            continue
        # If no __all__, filter out imported typing/stdlib helpers
        if not has_all:
            obj_mod = getattr(obj, "__module__", "") or ""
            if not obj_mod.startswith(pkg_root):
                continue
        seen.add(name)

        kind = "class" if inspect.isclass(obj) else "func"
        methods: List[Dict[str, str]] = []
        if kind == "class":
            for mname, mobj in inspect.getmembers(obj):
                if mname.startswith("_"):
                    continue
                if inspect.isfunction(mobj) or inspect.ismethod(mobj) or isinstance(
                    inspect.getattr_static(obj, mname, None), (classmethod, staticmethod, property)
                ):
                    raw = inspect.getattr_static(obj, mname, mobj)
                    if isinstance(raw, property):
                        msig = " (property)"
                        mdoc = _short_doc(raw.fget, mname) if raw.fget else f"{mname} property."
                    else:
                        msig = _safe_sig(mobj)
                        mdoc = _short_doc(mobj, mname)
                    methods.append({"name": mname, "sig": msig, "doc": mdoc})

        entries.append(
            {
                "display": f"{prefix}{name}",
                "name": name,
                "kind": kind,
                "sig": _safe_sig(obj),
                "doc": _short_doc(obj, name),
                "methods": methods,
            }
        )
    # Sort classes first, then functions alphabetically
    entries.sort(key=lambda e: (0 if e["kind"] == "class" else 1, e["display"].lower()))
    return entries


def build_reference() -> Tuple[int, int]:
    pkg_blocks: List[str] = []
    jump_pills: List[str] = []
    total_entries = 0
    total_methods = 0

    for pkg_name, category, accent, equiv, summary, example, extras in PACKAGES:
        entries = _collect_module_entries(pkg_name, pkg_name)
        for sub in extras:
            entries.extend(_collect_module_entries(sub, pkg_name))

        total_entries += len(entries)
        jump_pills.append(
            f'<a class="pkg-pill" href="#pkg-{pkg_name}" style="--accent:{accent};">'
            f'<code>{pkg_name}</code> <span class="cnt">{len(entries)}</span></a>'
        )

        # Compact vs detailed rendering: for huge math modules (>40 funcs), group functions cleanly
        cards_html: List[str] = []
        for e in entries:
            kind_badge = (
                '<span class="kind-badge kind-cls">CLASS</span>'
                if e["kind"] == "class"
                else '<span class="kind-badge kind-fn">FUNC</span>'
            )
            methods_html = ""
            if e["methods"]:
                total_methods += len(e["methods"])
                m_rows = []
                for m in e["methods"]:
                    m_rows.append(
                        f'<div class="m-row" data-search="{html_lib.escape((pkg_name + " " + e["display"] + "." + m["name"] + " " + m["doc"]).lower())}">'
                        f'<code class="m-name">.{html_lib.escape(m["name"])}</code>'
                        f'<span class="m-sig">{html_lib.escape(m["sig"])}</span>'
                        f'<div class="m-doc">{html_lib.escape(m["doc"])}</div>'
                        f"</div>"
                    )
                methods_html = (
                    f'<details class="m-box"><summary>Show {len(e["methods"])} methods &amp; properties</summary>'
                    f'<div class="m-list">{"".join(m_rows)}</div></details>'
                )

            search_blob = f"{pkg_name} {category} {equiv} {e['display']} {e['sig']} {e['doc']} " + " ".join(
                m["name"] for m in e["methods"]
            )
            cards_html.append(
                f'<div class="api-item" data-search="{html_lib.escape(search_blob.lower())}">'
                f'<div class="api-head">{kind_badge}'
                f'<code class="api-name">{html_lib.escape(pkg_name)}.{html_lib.escape(e["display"])}</code>'
                f'<span class="api-sig">{html_lib.escape(e["sig"])}</span></div>'
                f'<p class="api-doc">{html_lib.escape(e["doc"])}</p>'
                f"{methods_html}</div>"
            )

        pkg_blocks.append(
            f'<section class="pkg-sec" id="pkg-{pkg_name}" style="--accent:{accent};">'
            f'<div class="pkg-head">'
            f'<div><span class="pkg-cat">{html_lib.escape(category)}</span>'
            f'<h2><code>{pkg_name}</code> <span class="pkg-eq">({html_lib.escape(equiv)})</span></h2></div>'
            f'<span class="pkg-count">{len(entries)} exported APIs</span>'
            f"</div>"
            f'<p class="pkg-sum">{html_lib.escape(summary)}</p>'
            f'<pre class="pkg-ex"><code>{html_lib.escape(example)}</code></pre>'
            f'<div class="api-grid">{"".join(cards_html)}</div>'
            f"</section>"
        )

    page = f"""<!DOCTYPE html>
<html lang="en" data-theme="vivid">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400..700;1,9..40,400..600&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap" rel="stylesheet">
  <title>vkops API Reference ({len(PACKAGES)} Vulkan GPU Packages)</title>
  <link rel="icon" type="image/png" href="assets/favicon.png" />
  <link rel="stylesheet" href="docs.css" />
  <script src="docs.js"></script>
  <style>
    .top-nav {{
      position: sticky; top: 0; z-index: 100;
      background: var(--vk-nav-bg);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border-bottom: 1px solid var(--vk-border);
      padding: 11px 20px;
    }}
    .nav-inner {{
      max-width: 1120px; margin: 0 auto;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    }}
    .nav-group {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
    .top-nav a, .top-nav button {{
      color: var(--vk-text); text-decoration: none; font-weight: 600; font-size: 13.5px;
      padding: 6px 12px; border-radius: 8px; background: var(--vk-surface-2);
      border: 1px solid var(--vk-border-strong); cursor: pointer;
      white-space: nowrap; flex-shrink: 0;
    }}
    .top-nav a.gloss {{ color: var(--dom-image); }}
    .top-nav a:hover, .top-nav button:hover {{
      border-color: var(--vk-accent); background: var(--vk-surface-hover); color: var(--vk-text-strong);
    }}
    .nav-title {{ font-family: var(--vk-font-display); color: var(--vk-text-strong); font-weight: 700; font-size: 15px; }}
    .wrap {{ max-width: 1120px; margin: 0 auto; padding: 28px 20px 68px; }}
    .ref-hero {{
      border-radius: 18px; border: 1px solid var(--vk-border);
      background-color: var(--vk-surface); background-image: var(--vk-hero-grad);
      padding: 28px 30px; margin-bottom: 22px;
    }}
    .ref-hero h1 {{ margin: 0 0 8px; font-size: clamp(24px, 3.2vw, 35px); color: var(--vk-text-strong); letter-spacing: -0.025em; }}
    .ref-hero h1 code {{ color: var(--vk-accent); background: none; padding: 0; }}
    .sub {{ color: var(--vk-muted); margin: 0; font-size: 15px; max-width: 76ch; line-height: 1.6; }}
    .sub strong {{ color: var(--vk-text-strong); }}
    #search {{
      width: 100%; padding: 12px 16px; font-size: 15px; border-radius: 11px;
      background: var(--vk-surface); color: var(--vk-text-strong);
      border: 1px solid var(--vk-border-strong); font-family: var(--vk-font-body);
      outline: none; margin-bottom: 14px;
    }}
    #search:focus {{ border-color: var(--vk-accent); }}
    .group-bar {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }}
    .grp-btn {{
      padding: 6px 13px; border-radius: 8px; background: var(--vk-surface);
      border: 1px solid var(--vk-border-strong); color: var(--vk-text);
      font-family: var(--vk-font-body); font-size: 13px; font-weight: 600;
      cursor: pointer; white-space: nowrap; flex-shrink: 0;
    }}
    .grp-btn[aria-pressed="true"] {{ background: var(--vk-accent); border-color: var(--vk-accent); color: #0b1020; }}
    .pill-bar {{ display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 26px; }}
    .pkg-pill {{
      text-decoration: none; display: inline-flex; align-items: center; gap: 6px;
      padding: 5px 11px; border-radius: 8px; font-size: 12.8px; font-weight: 600;
      background: var(--vk-surface); border: 1px solid color-mix(in srgb, var(--accent) 34%, var(--vk-border));
      color: var(--vk-text-strong);
    }}
    .pkg-pill code {{ background: none; padding: 0; color: var(--accent); font-size: 12.8px; }}
    .pkg-pill .cnt {{ font-size: 11.5px; color: var(--vk-muted); font-weight: 600; font-variant-numeric: tabular-nums; }}
    .pkg-sec {{
      margin-bottom: 30px; background-color: var(--vk-surface);
      background-image: linear-gradient(180deg, color-mix(in srgb, var(--accent) 10%, transparent) 0%, transparent 110px);
      border: 1px solid color-mix(in srgb, var(--accent) 26%, var(--vk-border));
      border-radius: 16px; padding: 22px 24px 24px; scroll-margin-top: 78px;
    }}
    .pkg-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 10px; flex-wrap: wrap; }}
    .pkg-cat {{ font-size: 12.5px; font-weight: 700; color: var(--accent); }}
    .pkg-sec h2 {{ margin: 4px 0 8px; font-size: 23px; color: var(--vk-text-strong); }}
    .pkg-sec h2 code {{ color: var(--accent); background: none; padding: 0; font-size: 23px; }}
    .pkg-eq {{ font-size: 14px; font-weight: 500; color: var(--vk-muted); }}
    .pkg-count {{ font-size: 13px; font-weight: 600; color: var(--vk-muted); font-variant-numeric: tabular-nums; }}
    .pkg-sum {{ margin: 0 0 14px; color: var(--vk-muted); font-size: 14.5px; line-height: 1.58; }}
    .pkg-ex {{
      margin: 0 0 18px; padding: 14px 72px 14px 16px; border-radius: 11px; overflow-x: auto;
      background: var(--vk-code-bg); border: 1px solid var(--vk-code-border);
      color: var(--syn-str); font-size: 13.2px; line-height: 1.52;
    }}
    .api-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 11px; }}
    .api-item {{ background: var(--vk-surface-2); border: 1px solid var(--vk-border); border-radius: 10px; padding: 12px 14px; }}
    .api-head {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px; margin-bottom: 5px; }}
    .kind-badge {{ font-size: 11px; font-weight: 700; letter-spacing: 0.03em; }}
    .kind-cls {{ color: var(--dom-foundations); }}
    .kind-fn  {{ color: var(--dom-tabular); }}
    .api-name {{ color: var(--vk-text-strong); font-weight: 700; font-size: 13.8px; word-break: break-word; }}
    .api-sig {{ color: var(--vk-accent); font-family: var(--vk-font-mono); font-size: 11.8px; word-break: break-word; }}
    .api-doc {{ margin: 0; color: var(--vk-muted); font-size: 13.2px; line-height: 1.5; }}
    .m-box {{ margin-top: 9px; border-top: 1px solid var(--vk-border); padding-top: 7px; }}
    .m-box summary {{ cursor: pointer; color: var(--vk-accent); font-size: 12.5px; font-weight: 600; }}
    .m-list {{ margin-top: 7px; display: flex; flex-direction: column; gap: 6px; }}
    .m-row {{ background: var(--vk-surface); border: 1px solid var(--vk-border); border-radius: 8px; padding: 7px 10px; }}
    .m-name {{ color: var(--dom-vector); font-weight: 700; font-size: 12.5px; }}
    .m-sig {{ color: var(--dom-timeseries); font-family: var(--vk-font-mono); font-size: 11.5px; margin-left: 4px; }}
    .m-doc {{ color: var(--vk-muted); font-size: 12.2px; margin-top: 2px; }}
    .match-status {{ color: var(--dom-foundations); font-size: 13.5px; margin: -6px 0 14px; font-weight: 600; }}
  </style>
</head>
<body>
  <nav class="top-nav">
    <div class="nav-inner">
      <div class="nav-group">
        <a href="index.html" class="vk-nav-brand" style="background:none !important;border:none !important;padding:0 4px 0 0 !important;display:inline-flex !important;align-items:center !important;" title="vkops Home"><img src="assets/vkops-logo.png" alt="vkops" height="38" style="height:38px !important;width:auto !important;max-width:96px !important;display:block !important;"></a>
        <a href="index.html">&larr; Home</a>
      </div>
      <span class="nav-title">vkops API Reference &middot; {len(PACKAGES)} Packages</span>
      <div class="nav-group">
        <a class="gloss" href="glossary.html">Acronym Glossary &rarr;</a>
      </div>
    </div>
  </nav>

  <main class="wrap">
    <section class="ref-hero">
      <h1><code>vkops</code> Toolset API Reference</h1>
      <p class="sub">
        Auto-generated directly from live source across all <strong>{len(PACKAGES)} pure-Vulkan GPU packages</strong>
        ({total_entries} top-level classes &amp; functions + {total_methods} class methods).
        Filter by package group or search below, and click <strong>Copy</strong> on any quick-start snippet.
      </p>
    </section>

    <input id="search" type="search" placeholder="Search functions, classes, or topics (e.g. cosine, bm25, rolling, conv2d, umap, haversine, groupby)..." autocomplete="off" />
    <div id="status" class="match-status"></div>

    <div class="group-bar" role="group" aria-label="Filter packages by category">
      <button type="button" class="grp-btn" data-grp="all" aria-pressed="true">All {len(PACKAGES)} Packages</button>
      <button type="button" class="grp-btn" data-grp="core" aria-pressed="false">Core Compute (4)</button>
      <button type="button" class="grp-btn" data-grp="ml" aria-pressed="false">ML, Search &amp; Graph (6)</button>
      <button type="button" class="grp-btn" data-grp="viz" aria-pressed="false">Visualization (6)</button>
      <button type="button" class="grp-btn" data-grp="science" aria-pressed="false">Spatial &amp; Science (4)</button>
    </div>

    <div class="pill-bar">{"".join(jump_pills)}</div>

    {"".join(pkg_blocks)}
  </main>

  <script>
    (function initReference() {{
      const input = document.getElementById('search');
      const status = document.getElementById('status');
      const sections = Array.from(document.querySelectorAll('.pkg-sec'));
      const grpBtns = Array.from(document.querySelectorAll('.grp-btn'));
      const pills = Array.from(document.querySelectorAll('.pkg-pill'));
      const GROUP_MAP = {{
        'pkg-vknumbers': 'core', 'pkg-vkdataframes': 'core', 'pkg-vksparse': 'core', 'pkg-vkmath': 'core',
        'pkg-vkmodels': 'ml', 'pkg-vktensors': 'ml', 'pkg-vkvectors': 'ml', 'pkg-vktime': 'ml', 'pkg-vkgraph': 'ml', 'pkg-vkembed': 'ml',
        'pkg-vkshader': 'viz', 'pkg-vkcolormaps': 'viz', 'pkg-vkcharts': 'viz', 'pkg-vkmaps': 'viz', 'pkg-vkplot': 'viz', 'pkg-vkdashboards': 'viz',
        'pkg-vkspatial': 'science', 'pkg-vkastro': 'science', 'pkg-vkbio': 'science', 'pkg-vkquantum': 'science',
      }};
      let activeGrp = 'all';
      function applyFilter() {{
        const q = input.value.trim().toLowerCase();
        let shown = 0;
        sections.forEach(sec => {{
          const inGrp = activeGrp === 'all' || GROUP_MAP[sec.id] === activeGrp;
          const items = Array.from(sec.querySelectorAll('.api-item'));
          let secHits = 0;
          items.forEach(item => {{
            const ok = inGrp && (!q || item.dataset.search.includes(q));
            item.style.display = ok ? '' : 'none';
            if (ok) {{ secHits++; shown++; }}
          }});
          sec.style.display = (inGrp && (!q || secHits > 0)) ? '' : 'none';
        }});
        pills.forEach(pill => {{
          const targetId = (pill.getAttribute('href') || '').replace('#', '');
          pill.style.display = (activeGrp === 'all' || GROUP_MAP[targetId] === activeGrp) ? '' : 'none';
        }});
        status.textContent = q ? `Showing ${{shown}} matching APIs for "${{input.value.trim()}}"` : '';
      }}
      input.addEventListener('input', applyFilter);
      grpBtns.forEach(btn => {{
        btn.addEventListener('click', () => {{
          activeGrp = btn.dataset.grp;
          grpBtns.forEach(b => b.setAttribute('aria-pressed', b === btn ? 'true' : 'false'));
          applyFilter();
        }});
      }});
    }})();
  </script>
</body>
</html>
"""
    out = Path("docs/reference.html")
    out.write_text(page, encoding="utf-8")
    print(f"Generated {out} -> {len(PACKAGES)} packages, {total_entries} top-level APIs, {total_methods} class methods")
    return total_entries, total_methods


if __name__ == "__main__":
    import sys

    pkgs_dir = Path(__file__).resolve().parent.parent / "packages"
    if pkgs_dir.is_dir() and str(pkgs_dir) not in sys.path:
        sys.path.insert(0, str(pkgs_dir))
    build_reference()
