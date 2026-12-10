"""Rebuild docs/chapters/*.html, docs/glossary.html, & docs/index.html with Vulkan Vivid theme + Acronym Glossary."""
from __future__ import annotations

import html as html_lib
import re
from pathlib import Path

CHAPTERS = [
    ("examples/00_vulkan_gpu_puzzles/vulkan_gpu_puzzles.ipynb",         "00_vulkan_gpu_puzzles.html",       "Systems &middot; Vulkan GPU Puzzles (@vnp.kernel)"),
    ("examples/00_systems/spirv_anatomy_and_toolchain.ipynb",         "00_spirv_toolchain.html",            "Systems &middot; SPIR-V Anatomy &amp; the Khronos Toolchain"),
    ("examples/00_systems/kernel_lifecycle.ipynb",                      "00_kernel_lifecycle.html",           "Systems &middot; What Happens When You Call a Kernel"),
    ("examples/00_systems/pipeline_stats.ipynb",                     "00_pipeline_stats.html",             "Systems &middot; Reading a Kernel's Pipeline"),
    ("examples/00_systems/autotuning.ipynb",                        "00_autotuning.html",                 "Systems &middot; Autotuning a Kernel"),
    ("examples/00_systems/gpu_fit.ipynb",                           "00_gpu_fit.html",                    "Systems &middot; When the GPU Wins (and When It Doesn't)"),
    ("examples/00_systems/vkgfx_charts.ipynb",                     "00_vkgfx.html",                     "Systems &middot; Charts That Never Leave the Device"),
    ("examples/00_systems/differentiable_kernels.ipynb",               "00_differentiable_kernels.html",     "Systems &middot; Differentiable Kernels on Vulkan"),
    ("examples/00_systems/zero_copy_pipeline.ipynb",                    "00_zero_copy_pipeline.html",         "Systems &middot; One Buffer, Four Libraries"),
    ("examples/00_foundations/00a_the_perceptron.ipynb",                 "00_the_perceptron.html",            "Foundations &middot; The Perceptron"),
    ("examples/00_foundations/00b_multi_layer_perceptron.ipynb",         "00b_multi_layer_perceptron.html",   "Foundations &middot; Multi-Layer Perceptrons"),
    ("examples/00_foundations/00c_qubits_and_quantum_gates.ipynb",       "00c_qubits_and_quantum_gates.html", "Foundations &middot; Qubits &amp; Quantum Gates"),
    ("examples/01_tabular/01_housing_classical_ml.ipynb",                "01_housing_classical_ml.html",      "Tabular &middot; Classical ML"),
    ("examples/01_tabular/02_housing_neural_network.ipynb",              "02_housing_neural_network.html",    "Tabular &middot; Deep Learning"),
    ("examples/02_images/03_fashion_classical_ml.ipynb",                 "03_fashion_classical_ml.html",      "Images &middot; Classical CV"),
    ("examples/02_images/04_fashion_cnn_deep_learning.ipynb",            "04_fashion_cnn_deep_learning.html", "Images &middot; 2D CNN"),
    ("examples/03_vectors_and_text/05_vector_search_classical_ml.ipynb", "05_vector_search_classical_ml.html","Vectors &amp; Text &middot; Classical NLP"),
    ("examples/03_vectors_and_text/06_vector_embeddings_neural_net.ipynb","06_vector_embeddings_neural_net.html","Vectors &amp; Text &middot; Neural Embeddings"),
    ("examples/04_time_series/07_solar_timeseries_classical_ml.ipynb",   "07_solar_timeseries_classical_ml.html","Time-Series &middot; Classical Forecasting"),
    ("examples/04_time_series/08_solar_timeseries_neural_net.ipynb",     "08_solar_timeseries_neural_net.html", "Time-Series &middot; Deep Forecasting"),
    ("examples/05_graphs/09_graph_classical_ml.ipynb",                   "09_graph_classical_ml.html",          "Graphs &middot; Classical Graph ML"),
    ("examples/05_graphs/10_graph_neural_network_gcn.ipynb",             "10_graph_neural_network_gcn.html",    "Graphs &middot; Graph Neural Net (GCN)"),
    ("examples/06_geospatial/01_earthquakes_classical_ml.ipynb",         "11_geospatial_classical_ml.html",     "Geospatial &middot; Classical Geo-ML"),
    ("examples/06_geospatial/02_earthquakes_geo_neural_net.ipynb",       "12_geospatial_neural_net.html",       "Geospatial &middot; Deep Geo-ML"),
    ("examples/07_sequences_and_language/01_bbc_ngrams_classical_ml.ipynb", "13_sequence_ngrams_classical_ml.html", "Sequence &amp; Language &middot; N-Grams &amp; Perplexity"),
    ("examples/07_sequences_and_language/02_bbc_transformer_deep_learning.ipynb", "14_sequence_transformer_deep_learning.html", "Sequence &amp; Language &middot; Mini-Llama Transformer"),
    ("examples/08_genomics_and_bioinformatics/01_dna_kmer_alignment_classical_ml.ipynb", "15_genomics_kmer_alignment_classical_ml.html", "Genomics &amp; Bioinformatics &middot; k-mers &amp; Smith-Waterman"),
    ("examples/08_genomics_and_bioinformatics/02_dna_motif_cnn_deep_learning.ipynb", "16_genomics_motif_cnn_deep_learning.html", "Genomics &amp; Bioinformatics &middot; DeepBind 1D-CNN"),
    ("examples/09_quantum_computing/01_quantum_circuits_and_grover.ipynb", "17_quantum_circuits_and_grover.html", "Quantum Computing &middot; Statevectors, QFT &amp; Grover"),
    ("examples/09_quantum_computing/02_vqe_quantum_chemistry.ipynb",     "18_quantum_vqe_chemistry.html",     "Quantum Computing &middot; VQE &amp; H2 Chemistry"),
    ("examples/10_point_clouds/01_pointclouds_classical_ml.ipynb",       "19_pointclouds_classical_ml.html",  "3D Point Clouds &middot; Classical 3D ML"),
    ("examples/10_point_clouds/02_pointclouds_pointnet_deep_learning.ipynb", "20_pointclouds_pointnet_deep_learning.html", "3D Point Clouds &middot; PointNet Deep Learning"),
    ("examples/bonus_labs/vram_profiling_and_oom.ipynb",                 "bonus_vram_profiling.html",           "Bonus &middot; Vulkan VRAM Profiling &amp; OOM"),
    ("examples/bonus_labs/gpu_benchmarks_vs_nvidia.ipynb",               "bonus_gpu_benchmarks.html",           "Benchmarking &middot; Vulkan 1.4 vs. NVIDIA (15 W FP32)"),
]

# (Term, Full Name, Category, Plain-English Explanation)
GLOSSARY = [
    ("ML", "Machine Learning", "General",
     "Teaching a computer to learn rules from data examples instead of hand-coding every if-statement yourself."),
    ("DL", "Deep Learning", "General",
     "A branch of Machine Learning that stacks multiple layers of artificial neurons (neural networks) to learn complex patterns."),
    ("NN", "Neural Network", "Deep Learning",
     "A network of interconnected artificial neurons organized in layers that learn weights from data via backpropagation."),
    ("MLP", "Multi-Layer Perceptron", "Deep Learning",
     "The classic neural network: stacked layers of neurons with non-linear activation functions (like GELU or ReLU) in between so it can learn curved boundaries."),
    ("CNN", "Convolutional Neural Network", "Deep Learning",
     "A neural network designed for images that slides small learned 2D filters (like 3x3 patches) across pixels to detect edges, shapes, and textures."),
    ("LLM", "Large Language Model", "Deep Learning",
     "A giant Transformer neural network (like Llama or GPT) trained on massive text datasets to predict the next word/token."),
    ("FFN", "Feed-Forward Network", "Deep Learning",
     "The MLP block inside every Transformer layer that processes each token independently and stores most of an LLM's factual knowledge."),
    ("GELU", "Gaussian Error Linear Unit", "Activations",
     "A smooth modern activation function used in Transformers and ResNets that gently bends negative values toward zero so stacked layers can learn curves."),
    ("ReLU", "Rectified Linear Unit", "Activations",
     "The simplest popular activation function: max(0, x). Keeps positive numbers unchanged and turns negative numbers into 0."),
    ("SiLU", "Sigmoid Linear Unit (Swish)", "Activations",
     "A smooth activation function defined as x * sigmoid(x), widely used inside modern Llama/Gemma SwiGLU blocks."),
    ("SwiGLU", "Swish-Gated Linear Unit", "Deep Learning",
     "A modern gated MLP block (silu(gate) * up) used in Llama and Gemma Transformers that outperforms standard ReLU/GELU FFNs."),
    ("LayerNorm", "Layer Normalization", "Deep Learning",
     "Rescales each row of neuron outputs to mean 0 and variance 1 so deep networks train smoothly without exploding or vanishing numbers."),
    ("RMSNorm", "Root Mean Square Normalization", "Deep Learning",
     "A simpler, faster version of LayerNorm (skips subtracting the mean) used in modern LLMs like Llama and Gemma."),
    ("SGD", "Stochastic Gradient Descent", "Training",
     "The classic training algorithm that nudges model weights downhill (against the gradient) on small random batches of data."),
    ("AdamW", "Adam with Decoupled Weight Decay", "Training",
     "The go-to modern neural network optimizer: adapts the learning rate for every weight individually and gently shrinks large weights to prevent overfitting."),
    ("MSE", "Mean Squared Error", "Metrics & Losses",
     "Average of (prediction - actual)^2. Penalizes big mistakes heavily; the standard training loss for regression."),
    ("RMSE", "Root Mean Squared Error", "Metrics & Losses",
     "Square root of MSE — puts your typical prediction error back into real-world units (like dollars for house prices!). Lower is better."),
    ("MAE", "Mean Absolute Error", "Metrics & Losses",
     "Average of |prediction - actual|. Your average mistake in real-world units, less sensitive to extreme outliers than RMSE."),
    ("BCE", "Binary Cross-Entropy", "Metrics & Losses",
     "The standard loss function for Yes/No (0 vs 1) classification that rewards confident correct probabilities and heavily penalizes confident wrong guesses."),
    ("EDA", "Exploratory Data Analysis", "Data & ML",
     "Inspecting and visualizing your dataset (maps, histograms, missing values, caps/outliers) BEFORE training any model."),
    ("PCA", "Principal Component Analysis", "Classical ML",
     "A classic dimensionality-reduction algorithm that compresses many correlated features (like 784 pixels) into a smaller set of top visual patterns."),
    ("KNN", "K-Nearest Neighbors", "Classical ML",
     "A simple non-linear algorithm that predicts an answer by finding the K most similar training examples and averaging or voting on their labels."),
    ("OvR", "One-vs-Rest", "Classical ML",
     "A strategy that turns a binary (Yes/No) classifier into a multi-class classifier by training one model per class ('Is it a Shirt? Is it a Sneaker? ...')."),
    ("CV", "Computer Vision", "General",
     "Teaching computers to understand images and video — from hand-crafted edge detectors (Classical CV) to learned 2D CNNs."),
    ("HOG", "Histogram of Oriented Gradients", "Classical ML",
     "A classic computer vision feature descriptor that summarizes the direction and strength of edges inside small image grid cells."),
    ("RBF", "Radial Basis Function", "Classical ML",
     "A smooth bell-curve similarity score exp(-dist^2 / 2*sigma^2) that equals 1 right next to a landmark/hub and fades smoothly to 0 far away."),
    ("CSV", "Comma-Separated Values", "Data & ML",
     "A plain-text table format where each line is a row and columns are separated by commas."),
    ("XOR", "Exclusive OR", "Logic Gates",
     "A logic rule that outputs 1 when the two inputs are DIFFERENT ((0,1) or (1,0)) and 0 when they are the same. Famous because 1 straight line cannot solve it!"),
    ("NAND", "Not-AND", "Logic Gates",
     "Outputs 0 ONLY when both inputs are 1 (and 1 otherwise). Every digital computer chip can be built purely from NAND gates!"),
    ("NOR", "Not-OR", "Logic Gates",
     "Outputs 1 ONLY when both inputs are 0 ('neither x1 NOR x2')."),
    ("GPU", "Graphics Processing Unit", "Hardware & Vulkan",
     "A chip with thousands of tiny parallel cores originally built for 3D graphics, now ideal for doing millions of matrix and math operations at once."),
    ("VRAM", "Video RAM (GPU Memory)", "Hardware & Vulkan",
     "The high-speed memory attached to your GPU where tensors, model weights, and shaders live while training."),
    ("APU", "Accelerated Processing Unit", "Hardware & Vulkan",
     "A single chip combining a CPU and GPU that share unified memory — like the AMD chip inside the Steam Deck."),
    ("CUDA", "Compute Unified Device Architecture", "Hardware & Vulkan",
     "NVIDIA's proprietary GPU programming platform. Most ML and deep learning libraries require it — vkops uses open Vulkan instead so you don't need an NVIDIA card!"),
    ("ROCm", "Radeon Open Compute", "Hardware & Vulkan",
     "AMD's GPU compute platform, which only supports select desktop/datacenter Radeon cards — unlike Vulkan, which works on almost any GPU."),
    ("SPIR-V", "Standard Portable Intermediate Representation", "Hardware & Vulkan",
     "The compact binary bytecode that Vulkan GPUs execute. Our fused kernels compile GLSL shaders into SPIR-V once and run natively in VRAM."),
    ("GLSL", "OpenGL Shading Language", "Hardware & Vulkan",
     "A C-like language for writing GPU compute shaders that compile to SPIR-V for Vulkan."),
    ("Kernel Fusion", "Automatic GPU Kernel Fusion (with vnp.fuse():)", "Hardware & Vulkan",
     "Combining a chain of elementwise math ops (and even reductions like mean/sum) into a single Vulkan SPIR-V shader so intermediate arrays stay in fast GPU registers instead of round-tripping through VRAM."),
    ("cuSOLVER", "GPU Dense Linear Algebra Solvers (vknumbers.linalg)", "Hardware & Vulkan",
     "NVIDIA's dense matrix factorization library (Cholesky, QR, LU, eigensolvers, SVD). In vkops, vknumbers.linalg implements the same blocked Level-3 BLAS + SPIR-V panel algorithms in pure Vulkan VRAM."),
    ("CUB / Thrust", "GPU Parallel Primitives (vknumbers.cub)", "Hardware & Vulkan",
     "NVIDIA's foundational GPU building blocks: prefix scan, LSD radix sort, stream compaction, run-length encoding, and reduce-by-key. In vkops, vknumbers.cub implements them in portable GLSL 450 SPIR-V."),
    ("CSR", "Compressed Sparse Row Matrix (vksparse.csr_matrix)", "Data & ML",
     "A zero-copy sparse matrix format storing only three 1D GPU arrays — val (non-zeros), col (column indices), and rowptr (row boundaries) — shared seamlessly across vkdataframes edge tables, vksparse, vkgraph, and vktensors (shrinking Cora's adjacency matrix 251x from 28 MB to 114 KB)."),
    ("SpMV", "Sparse Matrix-Vector Multiplication (vksparse.spmv)", "Hardware & Vulkan",
     "Multiplying a sparse matrix by a dense vector (y = A @ x) using Vulkan 1.1 subgroup reductions (subgroupAdd) per row. Powers iterative PDE solvers (CG, BiCGSTAB) and GraphBLAS algorithms like PageRank."),
    ("SpMM", "Sparse-Dense Matrix Multiplication (vksparse.spmm)", "Hardware & Vulkan",
     "Multiplying a sparse CSR matrix by a dense 2D feature matrix (Y = A @ X) on GPU — powering sparse GNN / GCN message passing and autograd backward passes in vktensors."),
    ("GraphBLAS", "Graph Algorithms as Sparse Semiring Linear Algebra", "Graph & Network",
     "The mathematical unifying insight behind vkgraph and cuGraph: replacing (*, +) in sparse matrix-vector multiply with alternate semirings executes PageRank, BFS, SSSP, and Connected Components on the exact same 3-buffer CSR."),
    ("Semiring", "Algebraic (Add, Multiply) Operator Pair for GraphBLAS", "Graph & Network",
     "Swapping standard (+, *) for (OR, AND) computes BFS reachability, (+, min) computes weighted shortest paths (tropical SSSP), and (min, first) propagates connected component IDs in pure SPIR-V."),
    ("SSSP", "Single-Source Shortest Paths (Tropical (+, min) Semiring)", "Graph & Network",
     "Finds minimum total edge-weight paths from a start vertex to all reachable nodes via GPU Bellman-Ford relaxation over the tropical (+, min) semiring (vkgraph.Graph.sssp)."),
    ("Louvain", "Modularity Community Detection (vkgraph.Graph.louvain)", "Graph & Network",
     "An unsupervised multi-level graph clustering algorithm that discovers tightly knit communities by maximizing modularity Q directly on GPU CSR graphs."),
    ("Connected Components", "Graph Reachability Clusters (vkgraph.Graph.connected_components)", "Graph & Network",
     "Identifies disconnected subgraphs on GPU by propagating minimum node IDs across edges via the (first, min) semiring and pointer jumping."),
    ("Triangle Count", "Local Clustering & Triangle Motif Counting (vkgraph.Graph.triangle_count)", "Graph & Network",
     "Counts every closed 3-node triangle (A-B-C) in a graph on GPU via sorted CSR neighbor-list intersection."),
    ("Radix Sort", "Non-Comparison O(N) GPU Sorting (vknumbers.cub.radix_sort)", "Hardware & Vulkan",
     "Sorts millions of integers or floats in 8 fixed 4-bit passes using histograms and prefix scans — avoiding O(N log N) comparisons and running 16× faster than CPU argsort on Vulkan."),
    ("k-mer", "DNA Substring of Length k (vkbio.kmer_counts)", "Science & Genomics",
     "Every overlapping k-letter window of a DNA sequence (e.g. 6-mers like CAGGTA). Packing 2 bits per base lets Vulkan GPUs count millions of k-mers via radix sort + run-length encoding."),
    ("Smith-Waterman", "Local DNA Sequence Alignment (vkbio.smith_waterman)", "Science & Genomics",
     "Dynamic programming algorithm that finds the highest-scoring matching region between two DNA sequences while allowing substitutions and gaps — the core kernel of NVIDIA Clara Parabricks."),
    ("Splice Junction", "Exon-Intron Gene Boundary (EI / IE)", "Science & Genomics",
     "The exact DNA boundary where a cell cuts out non-coding introns (marked by canonical GT donor and AG acceptor motifs) before translating a gene into protein."),
    ("Conv1d", "1D Convolutional Layer (vktensors.nn.Conv1d)", "Deep Learning",
     "Slides learned 1D motif filters across a sequence (DNA, audio, or time-series). On one-hot DNA, each Conv1d filter acts as a learned Position Weight Matrix (PWM) motif scanner."),
    ("Qubit", "Quantum Bit (vkquantum)", "Science & Quantum",
     "Unlike a classical bit (strictly 0 or 1), a qubit exists in a superposition of both states at once and produces percentage probabilities P(0) + P(1) = 100% when measured."),
    ("Ket", "Dirac State Label Box (|0⟩, |1⟩)", "Science & Quantum",
     "A label box around a quantum state (like |0⟩ or |1⟩) so you can write blends like 0.707|0⟩ + 0.707|1⟩ without ordinary algebra multiplying by the number 0."),
    ("Bloch Sphere", "3D Geometric Qubit Map (vkquantum.interact_bloch)", "Science & Quantum",
     "Represents any pure 1-qubit state as a point on a 3D unit sphere: North Pole = |0⟩ (100% No), South Pole = |1⟩ (100% Yes), and the Equator = 50/50 superpositions with different phases."),
    ("Superposition", "Quantum Wave Combination", "Science & Quantum",
     "A qubit carrying complex amplitudes for both |0> and |1> simultaneously (e.g., H|0> gives 50% No / 50% Yes). Amplitudes can interfere constructively or cancel out!"),
    ("Entanglement", "Linked Multi-Qubit Correlation (Bell / GHZ)", "Science & Quantum",
     "When two or more qubits (via H + CNOT) share a joint quantum state so measuring one immediately determines the others — e.g., 50% |00> and 50% |11> with 0% mismatch."),
    ("QFT", "Quantum Fourier Transform", "Science & Quantum",
     "The quantum analog of the Fast Fourier Transform, transforming 2^n quantum amplitudes using O(n^2) gates — the core building block of Shor's factoring and phase estimation."),
    ("VQE", "Variational Quantum Eigensolver", "Science & Quantum",
     "A hybrid quantum-classical algorithm that tunes rotation angles in a shallow quantum circuit using parameter-shift gradients to find a molecule's lowest (ground-state) energy."),
    ("LUT", "Lookup Table", "Data & ML",
     "A fast 256-entry color table (used by vkcolormaps) that maps numbers to RGB colors in one instant lookup."),
    ("R²", "Coefficient of Determination (R-Squared)", "Metrics & Losses",
     "Measures what fraction of the variation in the target your model explains. 1.00 = perfect predictions, 0.00 = no better than guessing the average."),
    ("Conv2d", "2D Convolution Layer", "Deep Learning",
     "Slides small learned 2D filters (like 3x3 patches) across an image to detect edges, shapes, and textures anywhere in the picture."),
    ("MaxPool2d", "2D Max Pooling Layer", "Deep Learning",
     "Shrinks a 2D feature map by taking the strongest value in each small patch (e.g. 2x2), making a CNN less sensitive to tiny pixel shifts."),
    ("KMeans", "K-Means Clustering", "Classical ML",
     "An unsupervised algorithm that automatically groups points into K natural clusters (like discovering 12 California housing sub-markets from lat/lon!)."),
    ("Ridge", "Ridge Regression (L2 Regularization)", "Classical ML",
     "Linear regression with a gentle penalty (alpha) on huge weights so correlated features don't make the model overfit."),
    ("Dropout", "Dropout Regularization", "Training",
     "Randomly turns off a small fraction of neurons during training so the network can't memorize single examples and generalizes better."),
    ("Sigmoid", "Sigmoid Activation Function", "Activations",
     "Squashes any number from -infinity..+infinity into a smooth probability between 0.0 and 1.0 (an S-shaped curve)."),
    ("Softmax", "Softmax Function", "Activations",
     "Turns a list of raw class scores (logits) into positive probabilities that add up to 1.0 (100%)."),
    ("Epoch", "Training Epoch", "Training",
     "One full pass through the entire training dataset during model training."),
    ("Tensor", "Multi-Dimensional GPU Array", "Deep Learning",
     "A grid of numbers (1D vector, 2D matrix, 4D image batch) stored in GPU VRAM that tracks gradients for automatic backpropagation."),
    ("Autograd", "Automatic Differentiation", "Deep Learning",
     "The engine inside vktensors/PyTorch that remembers every math operation in the forward pass and automatically computes exact gradients on .backward()."),
    ("Backpropagation", "Backward Propagation of Errors", "Deep Learning",
     "Using the chain rule of calculus in reverse from the loss back to every weight so the optimizer knows which way to nudge each knob."),
    ("Overfitting", "Memorizing Training Data", "Training",
     "When a model learns noise in the training set instead of the true pattern, scoring great on training data but poorly on unseen test data."),
    ("RoPE", "Rotary Positional Embeddings", "Deep Learning",
     "Encodes each token's position by rotating pairs of Query/Key features in 2D space — the standard position encoding used in Llama, Gemma, and Qwen."),
    ("KV-Cache", "Key-Value Cache", "Deep Learning",
     "Saves past attention Keys and Values in GPU VRAM during text generation so each new token only computes 1 step instead of reprocessing the whole prompt."),
    ("LoRA", "Low-Rank Adaptation", "Training",
     "Fine-tunes a frozen pretrained model by adding two tiny trainable matrices (A and B) alongside a Linear layer — then merges them back with zero inference overhead."),
    ("TF-IDF", "Term Frequency - Inverse Document Frequency", "Vector & Text",
     "A classic formula that turns text into a vector by boosting distinctive topic words and down-weighting common filler words like 'the' and 'said'."),
    ("Embedding", "Dense Meaning Vector", "Vector & Text",
     "A learned list of numbers (e.g. 64 or 4,096 floats) representing a word, sentence, or image so that similar meanings live close together in vector space."),
    ("Cosine Similarity", "Angle-Based Vector Similarity", "Vector & Text",
     "Measures how closely two vectors point in the same direction (1.0 = identical direction, 0.0 = unrelated). For unit-length vectors, it's just one dot product!"),
    ("RAG", "Retrieval-Augmented Generation", "Vector & Text",
     "Searching a Vector Database for the most relevant documents first, then feeding those retrieved snippets into an LLM so it answers with grounded facts."),
    ("UMAP", "Uniform Manifold Approximation and Projection", "Vector & Text",
     "A fast dimensionality-reduction algorithm that projects high-dimensional vectors (like 64-D or 2,000-D embeddings) into 2D/3D maps while keeping clusters intact."),
    ("BoW", "Bag-of-Words", "Vector & Text",
     "The simplest text-to-vector method: count how many times each vocabulary word appears in a document, ignoring grammar and word order."),
    ("NLP", "Natural Language Processing", "Vector & Text",
     "The branch of computer science focused on helping computers read, search, classify, and generate human language — from TF-IDF keyword vectors to neural embeddings and LLMs."),
    ("Tokenization", "Splitting Text into Tokens", "Vector & Text",
     "Step 1 of every NLP pipeline: chopping raw text into clean pieces (words, subwords, or characters) and mapping each piece to an integer ID so a computer can do math on it."),
    ("BM25", "Best Matching 25 (Okapi BM25)", "Vector & Text",
     "The gold-standard full-text keyword search algorithm used by Elasticsearch and Lucene — scores exact word matches while balancing term frequency and document length."),
    ("RRF", "Reciprocal Rank Fusion", "Vector & Text",
     "A simple, scale-invariant formula (sum of 1 / (60 + rank)) that combines ranked results from keyword search (BM25) and neural vector search into one stronger Hybrid Search list."),
    ("Hybrid Search", "BM25 Keyword + Neural Vector Search", "Vector & Text",
     "Running exact full-text search (BM25) and semantic GPU vector search together and fusing them with RRF — the production standard for RAG so both rare names/codes and synonyms match."),
    ("ACF", "Autocorrelation Function", "Time-Series",
     "Measures how strongly a time series correlates with a shifted copy of itself at lag k — peaks reveal repeating cycles like the 11-year solar cycle or 24-hour daily demand."),
    ("FFT", "Fast Fourier Transform", "Time-Series",
     "An algorithm that breaks a time-series signal into its underlying sine-wave frequencies, revealing hidden periodic cycles instantly."),
    ("Periodogram", "Power Spectral Density Plot", "Time-Series",
     "A plot of signal power vs. frequency computed via FFT — the tallest spike tells you the dominant repeating period (e.g. 11.11 years for solar sunspots)."),
    ("Lookahead Leakage", "Peeking into the Future During Training", "Time-Series",
     "The #1 time-series bug: randomly shuffling chronological data so your model trains on future timestamps to predict the past. Always use a chronological temporal_split instead!"),
    ("PageRank", "Graph Node Importance Algorithm", "Graph & Network",
     "Google's classic graph algorithm: a node is important if other important nodes link to it — computed on GPU by repeated matrix multiplication."),
    ("BFS", "Breadth-First Search", "Graph & Network",
     "Explores a graph layer-by-layer (1-hop, then 2-hop, ...) to find the shortest path between two nodes or retrieve k-hop neighborhoods for GraphRAG."),
    ("GNN", "Graph Neural Network", "Graph & Network",
     "A neural network that learns directly on graphs by passing messages between connected nodes so every node learns from both its own features and its neighbors."),
    ("GCN", "Graph Convolutional Network", "Graph & Network",
     "The classic GNN layer: H' = GELU(A_hat @ H @ W) — averages each node with its neighbors via the normalized adjacency matrix A_hat before a Linear + activation layer."),
    ("GraphRAG", "Graph-Augmented Retrieval", "Graph & Network",
     "Combines a Knowledge Graph with RAG: after finding a relevant node, traverses 1-hop or 2-hop graph edges to pull connected context before answering."),
    ("Cora", "Cora Citation Network Benchmark", "Graph & Network",
     "The 'MNIST of Graph ML' (McCallum et al., 2000): 2,708 real ML research papers linked by 5,429 citation edges, grouped into 7 subfields (Neural Networks, Reinforcement Learning, Genetic Algorithms, etc.), each described by 1,433 bag-of-words features."),
    ("Label Propagation", "Graph Semi-Supervised Diffusion", "Graph & Network",
     "Spreads known labels from a few labeled nodes across graph edges until every unlabeled node inherits the dominant label of its neighborhood."),
    ("Perplexity", "Language Model Uncertainty (PPL = exp(loss))", "Sequence & Language",
     "The standard score for language models: the average number of equally likely next tokens the model is torn between. Random guessing over V tokens has perplexity V; lower is better."),
    ("N-Gram", "Contiguous Sequence of N Tokens", "Sequence & Language",
     "A classical sequence model that predicts the next token by counting how often exact (n-1)-token histories were followed by each token in training (Unigram=1, Bigram=2, Trigram=3)."),
    ("Markov Chain", "Finite-Memory Sequence Process", "Sequence & Language",
     "A probabilistic sequence model where the next state depends only on the last few states (ignoring everything earlier in the document)."),
    ("Self-Attention", "Scaled Dot-Product Attention (Q, K, V)", "Sequence & Language",
     "The core Transformer operation: every token compares its Query (Q) against earlier Keys (K) via softmax((Q @ K^T) / sqrt(d_k)) to pull a weighted blend of their Values (V)."),
    ("Causal Mask", "Lower-Triangular Autoregressive Attention Mask", "Sequence & Language",
     "Sets future attention scores to -infinity before softmax so token t can only attend to tokens 0..t and can never cheat by peeking at the next word during training."),
    ("Autoregressive", "Token-by-Token Sequential Generation", "Sequence & Language",
     "Generating a sequence one token at a time by predicting the next token, appending it to the prompt, and feeding it back in (accelerated in VRAM with a KV-Cache)."),
]

def _slug(term: str) -> str:
    return "term-" + re.sub(r"[^a-z0-9]+", "-", term.lower()).strip("-")

GLOSSARY_MAP = {term: (_slug(term), full, desc) for term, full, _, desc in GLOSSARY}
# Sort longest terms first so e.g. 'RMSNorm' matches before 'NN' or 'ML', 'RMSE' before 'MSE'
SORTED_TERMS = sorted(GLOSSARY_MAP.keys(), key=len, reverse=True)
TERM_RE = re.compile(r"\b(" + "|".join(re.escape(t) for t in SORTED_TERMS) + r")\b")

def link_acronyms_in_markdown(html: str) -> str:
    """Safely wrap acronyms inside .jp-RenderedMarkdown prose only (never inside code/pre/a/headings)."""
    def process_md_block(block_match: re.Match) -> str:
        block = block_match.group(0)
        # Tokenize HTML tags vs text
        parts = re.split(r"(<[^>]+>)", block)
        out = []
        skip_depth = 0
        skip_tags = {"code", "pre", "a", "h1", "h2", "h3", "h4", "script", "style"}
        for part in parts:
            if part.startswith("<"):
                m = re.match(r"^<\s*(/?)\s*([a-zA-Z0-9]+)", part)
                if m:
                    is_close, tag = bool(m.group(1)), m.group(2).lower()
                    if tag in skip_tags:
                        if is_close:
                            skip_depth = max(0, skip_depth - 1)
                        elif not part.rstrip().endswith("/>"):
                            skip_depth += 1
                out.append(part)
            else:
                if skip_depth == 0 and part.strip():
                    def repl(tm: re.Match) -> str:
                        t = tm.group(1)
                        slug, full, desc = GLOSSARY_MAP[t]
                        tip = html_lib.escape(f"{full}: {desc}", quote=True)
                        return (f'<a class="vk-term" href="../glossary.html#{slug}" title="{tip}" '
                                f'data-term="{html_lib.escape(t, quote=True)}" '
                                f'data-full="{html_lib.escape(full, quote=True)}" '
                                f'data-desc="{html_lib.escape(desc, quote=True)}">{t}</a>')
                    out.append(TERM_RE.sub(repl, part))
                else:
                    out.append(part)
        res = "".join(out)
        # Also make standalone inline <code>TERM</code> (and <code>nn.TERM()</code>) in markdown prose tap-explainable!
        def code_repl(cm: re.Match) -> str:
            inner = cm.group(1)
            clean = inner.strip().rstrip("()").split(".")[-1]
            if clean in GLOSSARY_MAP:
                slug, full, desc = GLOSSARY_MAP[clean]
                tip = html_lib.escape(f"{full}: {desc}", quote=True)
                return (f'<a class="vk-term vk-code-term" href="../glossary.html#{slug}" title="{tip}" '
                        f'data-term="{html_lib.escape(clean, quote=True)}" '
                        f'data-full="{html_lib.escape(full, quote=True)}" '
                        f'data-desc="{html_lib.escape(desc, quote=True)}"><code>{inner}</code></a>')
            return cm.group(0)
        # Only replace <code>...</code> that isn't already inside an <a> or <pre>
        res = re.sub(r'(?<!<pre>)<code>([^<]{1,40})</code>', code_repl, res)
        return res

    # Match each RenderedMarkdown div up to its closing wrapper (nbconvert emits clean single-level divs inside)
    return re.sub(
        r'<div class="jp-RenderedHTMLCommon jp-RenderedMarkdown jp-MarkdownOutput[^"]*"[^>]*>.*?</div>\s*</div>\s*</div>',
        process_md_block,
        html,
        flags=re.S,
    )


SYNTHWAVE84_CSS = """
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --vk-font-scale: 1;
    --jp-ui-font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    --jp-content-font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    --jp-code-font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
    --jp-content-font-size1: calc(clamp(15.5px, 0.35vw + 14.5px, 16.8px) * var(--vk-font-scale, 1)) !important;
    --jp-code-font-size: calc(14px * var(--vk-font-scale, 1)) !important;
    --jp-layout-color0: #0d0f12 !important;
    --jp-layout-color1: #14171c !important;
    --jp-layout-color2: #1c2028 !important;
    --jp-border-color1: #262b33 !important;
    --jp-border-color2: #22272f !important;
    --jp-ui-font-color1: #e6ebf2 !important;
    --jp-content-font-color1: #e6ebf2 !important;
    --jp-cell-editor-background: #14171c !important;
    --jp-cell-editor-border-color: #262b33 !important;
    --jp-mirror-editor-keyword-color: #7dcfff !important;
    --jp-mirror-editor-atom-color: #e0af68 !important;
    --jp-mirror-editor-number-color: #e0af68 !important;
    --jp-mirror-editor-def-color: #8ab4f8 !important;
    --jp-mirror-editor-variable-color: #e6ebf2 !important;
    --jp-mirror-editor-variable-2-color: #8ab4f8 !important;
    --jp-mirror-editor-variable-3-color: #a8db8f !important;
    --jp-mirror-editor-punctuation-color: #9aa4b2 !important;
    --jp-mirror-editor-property-color: #8ab4f8 !important;
    --jp-mirror-editor-operator-color: #7dcfff !important;
    --jp-mirror-editor-comment-color: #6e7787 !important;
    --jp-mirror-editor-string-color: #a8db8f !important;
    --jp-mirror-editor-string-2-color: #a8db8f !important;
    --jp-mirror-editor-meta-color: #d2a8ff !important;
    --jp-mirror-editor-qualifier-color: #7dcfff !important;
    --jp-mirror-editor-builtin-color: #8ab4f8 !important;
    --jp-mirror-editor-bracket-color: #9aa4b2 !important;
    --jp-mirror-editor-tag-color: #7dcfff !important;
    --jp-mirror-editor-attribute-color: #8ab4f8 !important;
    --jp-mirror-editor-header-color: #ffffff !important;
    --jp-mirror-editor-quote-color: #a8db8f !important;
    --jp-mirror-editor-link-color: #8ab4f8 !important;
    --jp-mirror-editor-error-color: #f7768e !important;
  }
  html, body, body.jp-Notebook {
    background-color: #0d0f12 !important;
    background-image: none !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
    text-rendering: optimizeLegibility;
  }
  .jp-Notebook {
    max-width: 960px !important;
    margin: 0 auto !important;
    padding: 16px 24px 40px !important;
  }
  .jp-RenderedMarkdown {
    color: #e2e8f0 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    font-size: calc(clamp(15.5px, 0.35vw + 14.5px, 16.8px) * var(--vk-font-scale, 1)) !important;
    line-height: 1.72 !important;
  }
  .jp-RenderedMarkdown p {
    font-size: calc(clamp(15.5px, 0.35vw + 14.5px, 16.8px) * var(--vk-font-scale, 1)) !important;
    line-height: 1.72 !important;
    margin-bottom: 0.85em !important;
  }
  .jp-RenderedMarkdown li {
    font-size: calc(clamp(15.5px, 0.35vw + 14.5px, 16.8px) * var(--vk-font-scale, 1)) !important;
    line-height: 1.68 !important;
    margin-bottom: 0.4em !important;
  }
  .jp-RenderedMarkdown li::marker {
    color: #8ab4f8 !important;
  }
  .jp-RenderedMarkdown h1 {
    color: #f8fafc !important;
    text-shadow: none !important;
    border-color: #262b33 !important;
    font-size: calc(clamp(24px, 1.4vw + 19px, 28px) * var(--vk-font-scale, 1)) !important;
    font-weight: 700 !important;
    letter-spacing: -0.022em;
    line-height: 1.24 !important;
    margin-bottom: 0.6em !important;
  }
  .jp-RenderedMarkdown h2 {
    color: #f1f5f9 !important;
    text-shadow: none !important;
    border-bottom: 1px solid #262b33 !important;
    padding-bottom: 0.3em !important;
    margin-top: 1.5em !important;
    font-size: calc(clamp(19px, 0.8vw + 16px, 22px) * var(--vk-font-scale, 1)) !important;
    font-weight: 700 !important;
    letter-spacing: -0.016em;
    line-height: 1.32 !important;
  }
  .jp-RenderedMarkdown h3 {
    color: #8ab4f8 !important;
    text-shadow: none !important;
    font-size: calc(clamp(16.5px, 0.5vw + 15px, 18.5px) * var(--vk-font-scale, 1)) !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em;
    margin-top: 1.2em !important;
  }
  .jp-RenderedImage img {
    border-radius: 8px;
  }
  .jp-RenderedMarkdown strong { color: #ffffff !important; }
  .jp-RenderedMarkdown a { color: #8ab4f8 !important; }
  .jp-RenderedMarkdown a.vk-term {
    color: inherit !important;
    text-decoration: underline dotted #8ab4f8 !important;
    text-underline-offset: 3px;
    cursor: help;
  }
  .jp-RenderedMarkdown a.vk-code-term code { border-bottom: 1.5px dotted #8ab4f8 !important; }
  .jp-RenderedMarkdown a.vk-term:hover {
    color: #8ab4f8 !important;
    text-shadow: none !important;
  }
  .jp-RenderedMarkdown code {
    background: #1e232b !important; color: #93b4f8 !important;
    border: 1px solid #2b323d;
    padding: 2px 6px; border-radius: 5px;
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
    font-size: 0.88em !important;
  }
  .jp-RenderedMarkdown blockquote {
    border-left: 3px solid #8ab4f8 !important;
    background: #14171c; padding: 10px 14px; border-radius: 0 8px 8px 0;
    color: #c5cedb !important;
    box-shadow: none;
  }
  .jp-RenderedMarkdown hr {
    border: none; height: 1px;
    background: #262b33;
  }
  .jp-InputArea-editor {
    background: #14171c !important;
    border: 1px solid #262b33 !important;
    border-radius: 10px !important;
    box-shadow: none;
  }
  .jp-OutputArea-output pre {
    color: #cfd7e3 !important;
    background: #111418 !important;
    border: 1px solid #22272f;
    border-radius: 8px; padding: 10px 12px;
  }

  /* Antigravity Dark Clean Syntax Highlighting */
  .jp-CodeMirrorEditor, .jp-InputArea-editor, .highlight, .highlight pre { background: #14171c !important; color: #e6ebf2 !important; }
  /* Always allow smooth horizontal scrolling for long code & output lines (phones portrait + landscape!) */
  .jp-Cell, .jp-Cell-inputWrapper, .jp-Cell-outputWrapper, .jp-InputArea, .jp-OutputArea, .jp-OutputArea-child {
    min-width: 0 !important;
    max-width: 100% !important;
  }
  .jp-InputArea-editor, .jp-CodeMirrorEditor, .jp-InputArea-editor .highlight, .jp-OutputArea-output {
    min-width: 0 !important;
    max-width: 100% !important;
    overflow-x: auto !important;
    -webkit-overflow-scrolling: touch !important;
  }
  .jp-InputArea-editor pre, .highlight pre, .jp-OutputArea-output pre {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
    font-size: calc(15px * var(--vk-font-scale, 1)) !important;
    line-height: 1.6 !important;
    font-variant-numeric: tabular-nums;
    white-space: pre !important;
    word-wrap: normal !important;
    overflow-wrap: normal !important;
    overflow-x: auto !important;
    -webkit-overflow-scrolling: touch !important;
    max-width: 100% !important;
    padding-bottom: 6px !important;
  }
  .jp-InputArea-editor::-webkit-scrollbar, .highlight pre::-webkit-scrollbar, .jp-OutputArea-output pre::-webkit-scrollbar {
    height: 6px;
  }
  .jp-InputArea-editor::-webkit-scrollbar-thumb, .highlight pre::-webkit-scrollbar-thumb, .jp-OutputArea-output pre::-webkit-scrollbar-thumb {
    background: #363e4b;
    border-radius: 3px;
  }
  .highlight .c, .highlight .c1, .highlight .cm, .highlight .ch { color: #6e7787 !important; font-style: italic; }
  .highlight .k, .highlight .kn, .highlight .kd, .highlight .kc, .highlight .ow { color: #7dcfff !important; font-weight: 500; }
  .highlight .o { color: #9aa4b2 !important; }
  .highlight .nn, .highlight .nc, .highlight .nb, .highlight .bp { color: #8ab4f8 !important; font-weight: 500; }
  .highlight .nf, .highlight .fm, .highlight .nd { color: #8ab4f8 !important; font-weight: 500; }
  .highlight .s, .highlight .s1, .highlight .s2, .highlight .sa, .highlight .sb, .highlight .sc, .highlight .sd, .highlight .se, .highlight .si { color: #a8db8f !important; }
  .highlight .m, .highlight .mi, .highlight .mf, .highlight .mh, .highlight .mo { color: #e0af68 !important; }
  .highlight .n { color: #e6ebf2 !important; }
  .highlight .p { color: #9aa4b2 !important; }

  /* Sticky Antigravity Dark top & bottom chapter navigation */
  .vkdocs-nav {
    position: sticky; top: 0; z-index: 1000;
    background: #14171c;
    color: #e6ebf2;
    border-bottom: 1px solid #262b33;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.35);
    padding: 10px 14px; display: flex; flex-wrap: wrap;
    align-items: center; justify-content: space-between; gap: 8px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 14px;
  }
  .vkdocs-nav a {
    color: #e6ebf2; text-decoration: none; font-weight: 500;
    padding: 5px 10px; border-radius: 6px; background: #1e232b;
    border: 1px solid #2e3541;
    text-shadow: none;
  }
  .vkdocs-nav a.gloss-btn {
    color: #93b4f8; border-color: #2e3541;
    text-shadow: none;
  }
  .vkdocs-nav a:hover { background: #262d38; border-color: #8ab4f8; color: #ffffff; }
  .vkdocs-nav .title {
    color: #ffffff; font-weight: 600;
    text-shadow: none;
  }
  .vkdocs-footer {
    margin: 32px 0 24px; padding: 14px;
    border-top: 1px solid #262b33;
    display: flex; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  .vkdocs-footer a {
    color: #8ab4f8; text-decoration: none; font-weight: 500;
    padding: 8px 14px; background: #14171c;
    border: 1px solid #262b33; border-radius: 8px;
  }
  .vkdocs-footer a:hover { background: #1e232b; border-color: #8ab4f8; }

  /* In-chapter tap-to-explain glossary drawer */
  #vk-tip-box {
    position: fixed; left: 50%; bottom: 16px; transform: translateX(-50%);
    width: min(94vw, 540px); z-index: 2000; display: none;
    background: #14171c; color: #e6ebf2;
    border: 1px solid #3b4351; border-radius: 12px; padding: 14px 16px;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.7);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  #vk-tip-box .vk-tip-head {
    display: flex; justify-content: space-between; align-items: baseline; gap: 10px;
  }
  #vk-tip-box .vk-tip-term { color: #ffffff; font-weight: 700; font-size: 18px; }
  #vk-tip-box .vk-tip-full { color: #8ab4f8; font-weight: 600; font-size: 14px; margin: 2px 0 6px; }
  #vk-tip-box .vk-tip-desc { color: #c5cedb; font-size: 14px; margin: 0 0 10px; line-height: 1.5; }
  #vk-tip-box .vk-tip-actions { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  #vk-tip-box button {
    background: #1e232b; color: #e6ebf2; border: 1px solid #2e3541;
    border-radius: 7px; padding: 5px 12px; font-weight: 600; cursor: pointer; font-size: 13px;
  }
  #vk-tip-box a { color: #8ab4f8; font-size: 13px; font-weight: 600; text-decoration: none; }

  /* Collapsible Python Code Cells (Reader Mode by default — tap to inspect code!) */
  .vkdocs-nav button.code-all-btn,
  .vkdocs-nav button.font-btn {
    color: #a8db8f; background: #1e232b; border: 1px solid #2e3541;
    border-radius: 6px; padding: 5px 10px; font-weight: 600; font-size: 13.5px;
    cursor: pointer; font-family: inherit;
  }
  .vkdocs-nav button.font-btn { color: #e2e8f0; padding: 5px 9px; }
  .vkdocs-nav button.code-all-btn:hover { background: #262d38; border-color: #a8db8f; color: #ffffff; }
  .vkdocs-nav button.font-btn:hover { background: #262d38; border-color: #8ab4f8; color: #ffffff; }
  .vk-reader-banner {
    max-width: 960px; margin: 14px auto 4px; padding: 12px 16px;
    background: #14171c; border: 1px solid #262b33; border-left: 3px solid #8ab4f8;
    border-radius: 8px; color: #b0bac9; font-size: calc(15px * var(--vk-font-scale, 1)); line-height: 1.6;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  .vk-reader-banner strong { color: #e6ebf2; }
  .vk-reader-banner code {
    background: #1e232b; color: #93b4f8; padding: 1px 6px; border-radius: 4px; font-size: 12.5px;
  }
  .vk-code-toggle {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    width: 100%; margin: 4px 0 6px; padding: 7px 12px;
    background: #14171c; color: #9aa4b2;
    border: 1px solid #262b33; border-radius: 8px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 12.5px; font-weight: 600; cursor: pointer; text-align: left;
    transition: border-color 0.15s, background 0.15s, color 0.15s;
  }
  .vk-code-toggle:hover { border-color: #8ab4f8; background: #1a1f28; color: #e6ebf2; }
  .vk-code-toggle .vk-code-tag { color: #93b4f8; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .vk-code-toggle .vk-code-chev { transition: transform 0.15s; }
  .vk-code-open .vk-code-toggle .vk-code-chev { transform: rotate(180deg); color: #8ab4f8; }
  .vk-code-collapsed .jp-Cell-inputWrapper { display: none !important; }

  /* Dark-theme HTML tables (fixes JupyterLab white zebra-striping on df.head()/df.describe()) */
  .jp-RenderedHTMLCommon table {
    background: #14171c !important;
    color: #e6ebf2 !important;
    border-collapse: collapse !important;
    border: 1px solid #262b33 !important;
    border-radius: 6px;
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
    font-size: calc(14.5px * var(--vk-font-scale, 1)) !important;
    line-height: 1.5 !important;
    font-variant-numeric: tabular-nums;
  }
  .jp-RenderedHTMLCommon thead tr,
  .jp-RenderedHTMLCommon thead th {
    background: #1a1f28 !important;
    color: #ffffff !important;
    border-bottom: 2px solid #8ab4f8 !important;
    padding: 8px 12px !important;
  }
  .jp-RenderedHTMLCommon tbody tr:nth-child(odd) {
    background: #14171c !important;
    color: #e6ebf2 !important;
  }
  .jp-RenderedHTMLCommon tbody tr:nth-child(even) {
    background: #1b2029 !important;
    color: #e6ebf2 !important;
  }
  .jp-RenderedHTMLCommon tbody tr:hover {
    background: #232a36 !important;
  }
  .jp-RenderedHTMLCommon th,
  .jp-RenderedHTMLCommon td {
    color: #e6ebf2 !important;
    border-color: #262b33 !important;
    padding: 7px 12px !important;
  }

  @media (max-width: 768px) {
    body.jp-Notebook { padding: 0 !important; margin: 0 !important; }
    .jp-Notebook { padding: 10px !important; }
    .jp-Cell { padding: 4px 2px !important; }
    .jp-InputPrompt, .jp-OutputPrompt { display: none !important; }
    .jp-RenderedImage img, .jp-Notebook img { max-width: 100% !important; height: auto !important; }
    pre, code { font-size: calc(14px * var(--vk-font-scale, 1)) !important; }
    .jp-CodeMirrorEditor, .jp-OutputArea-output pre { overflow-x: auto !important; }
    table { display: block; overflow-x: auto; max-width: 100%; }
  }
</style>
"""

POPOVER_JS = """
<div id="vk-tip-box" role="dialog" aria-live="polite">
  <div class="vk-tip-head">
    <span class="vk-tip-term" id="vk-t-abbr"></span>
    <button type="button" onclick="document.getElementById('vk-tip-box').style.display='none'">Close</button>
  </div>
  <div class="vk-tip-full" id="vk-t-full"></div>
  <p class="vk-tip-desc" id="vk-t-desc"></p>
  <div class="vk-tip-actions">
    <span style="font-size:12px;color:#6e7787;">Tap anywhere outside to dismiss</span>
    <a id="vk-t-more" href="../glossary.html">Open Full Glossary &rarr;</a>
  </div>
</div>
<script>
  // 1. Tap-to-explain acronym glossary drawer
  document.addEventListener('click', (e) => {
    const box = document.getElementById('vk-tip-box');
    const a = e.target.closest('a.vk-term');
    if (a) {
      e.preventDefault();
      document.getElementById('vk-t-abbr').textContent = a.dataset.term || a.textContent;
      document.getElementById('vk-t-full').textContent = a.dataset.full || '';
      document.getElementById('vk-t-desc').textContent = a.dataset.desc || a.title || '';
      document.getElementById('vk-t-more').href = a.getAttribute('href');
      box.style.display = 'block';
    } else if (box.style.display === 'block' && !e.target.closest('#vk-tip-box')) {
      box.style.display = 'none';
    }
  });

  // 2. Collapsible Python code cells (collapsed by default for clean reading!)
  (function initCollapsibleCode() {
    const cells = Array.from(document.querySelectorAll('.jp-CodeCell'));
    const allBtn = document.getElementById('vk-toggle-all-code');
    let allOpen = false;

    function setCellState(cell, open) {
      cell.classList.toggle('vk-code-collapsed', !open);
      cell.classList.toggle('vk-code-open', open);
      const lbl = cell.querySelector('.vk-code-lbl');
      if (lbl) lbl.textContent = open ? 'Hide Code' : 'Show Code';
    }

    cells.forEach((cell) => {
      const inp = cell.querySelector('.jp-Cell-inputWrapper');
      if (!inp) return;
      const pre = inp.querySelector('pre');
      const lines = pre ? pre.textContent.trim().split('\\n').length : 0;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'vk-code-toggle';
      btn.innerHTML =
        '<span><span class="vk-code-tag">&lt;/&gt;</span> <span class="vk-code-lbl">Show Code</span>' +
        (lines ? ' <span style="color:#6e7787;font-weight:500;">(' + lines + ' lines)</span>' : '') +
        '</span><span class="vk-code-chev">&#9662;</span>';
      btn.addEventListener('click', () => {
        setCellState(cell, cell.classList.contains('vk-code-collapsed'));
      });
      cell.insertBefore(btn, inp);
      setCellState(cell, false);
    });

    if (allBtn) {
      allBtn.addEventListener('click', () => {
        allOpen = !allOpen;
        cells.forEach((c) => setCellState(c, allOpen));
        allBtn.textContent = allOpen ? 'Hide All Code' : 'Show All Code';
      });
    }
  })();

  // 3. Persistent A- / A+ reading font-size controls (saved in localStorage)
  (function initFontScale() {
    const KEY = 'vkdocs_font_scale';
    let scale = parseFloat(localStorage.getItem(KEY) || '1');
    if (isNaN(scale) || scale < 0.85 || scale > 1.45) scale = 1;
    function apply(s) {
      scale = Math.round(Math.min(1.45, Math.max(0.85, s)) * 100) / 100;
      document.documentElement.style.setProperty('--vk-font-scale', scale);
      try { localStorage.setItem(KEY, String(scale)); } catch (_) {}
    }
    apply(scale);
    const dec = document.getElementById('vk-font-dec');
    const inc = document.getElementById('vk-font-inc');
    if (dec) dec.addEventListener('click', () => apply(scale - 0.1));
    if (inc) inc.addEventListener('click', () => apply(scale + 0.1));
  })();
</script>
"""

CHAPTER_DOMAINS = {
    "00_vulkan_gpu_puzzles.html": "geo",
    "00_spirv_toolchain.html": "geo",
    "00_the_perceptron.html": "foundations",
    "00b_multi_layer_perceptron.html": "foundations",
    "00c_qubits_and_quantum_gates.html": "quantum",
    "01_housing_classical_ml.html": "tabular",
    "02_housing_neural_network.html": "tabular",
    "03_fashion_classical_ml.html": "image",
    "04_fashion_cnn_deep_learning.html": "image",
    "05_vector_search_classical_ml.html": "vector",
    "06_vector_embeddings_neural_net.html": "vector",
    "07_solar_timeseries_classical_ml.html": "timeseries",
    "08_solar_timeseries_neural_net.html": "timeseries",
    "09_graph_classical_ml.html": "graph",
    "10_graph_neural_network_gcn.html": "graph",
    "11_geospatial_classical_ml.html": "geo",
    "12_geospatial_neural_net.html": "geo",
    "13_sequence_ngrams_classical_ml.html": "seq",
    "14_sequence_transformer_deep_learning.html": "seq",
    "15_genomics_kmer_alignment_classical_ml.html": "genomics",
    "16_genomics_motif_cnn_deep_learning.html": "genomics",
    "17_quantum_circuits_and_grover.html": "quantum",
    "18_quantum_vqe_chemistry.html": "quantum",
    "19_pointclouds_classical_ml.html": "pointcloud",
    "20_pointclouds_pointnet_deep_learning.html": "pointcloud",
    "bonus_vram_profiling.html": "bonus",
    "bonus_gpu_benchmarks.html": "bench",
}

SHARED_CHAPTER_HEAD = (
    '<!-- vkdocs-shared-start -->\n'
    '  <link rel="icon" type="image/png" href="../assets/favicon.png">\n'
    '  <link rel="preconnect" href="https://fonts.googleapis.com">\n'
    '  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
    '  <link href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400..700;1,9..40,400..600&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap" rel="stylesheet">\n'
    '  <link rel="stylesheet" href="../docs.css">\n'
    '  <script src="../docs.js"></script>\n'
    '<!-- vkdocs-shared-end -->'
)


_VIVID_VISUAL_REPL = [
    ("font-family:'Inter',-apple-system,sans-serif", "font-family:'DM Sans',-apple-system,sans-serif"),
    ("font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif", "font-family:'DM Sans',-apple-system,sans-serif"),
    ("'Inter', sans-serif", "'DM Sans', -apple-system, sans-serif"),
    ("Inter, sans-serif", "'DM Sans', -apple-system, sans-serif"),
    ("system-ui,sans-serif", "'DM Sans',-apple-system,sans-serif"),
    ("11px system-ui,sans-serif", "11px 'JetBrains Mono',monospace"),
    ("11px 'DM Sans',-apple-system,sans-serif", "11px 'JetBrains Mono',monospace"),
    ("bold 11.5px 'DM Sans',-apple-system,sans-serif", "700 11.5px 'JetBrains Mono',monospace"),
    ("#14171c", "#141c33"),
    ("#0f1115", "#0d1326"),
    ("#12141a", "#10172b"),
    ("#12151b", "#10172b"),
    ("#161a22", "#141c33"),
    ("#181b24", "#141c33"),
    ("#181d26", "#16203a"),
    ("#1a1f28", "#1a2442"),
    ("#1c2128", "#1a2442"),
    ("#1e2430", "#1a2442"),
    ("#1f2530", "rgba(148,177,255,0.12)"),
    ("#21262d", "rgba(148,177,255,0.12)"),
    ("#222630", "rgba(148,177,255,0.16)"),
    ("#222730", "rgba(148,177,255,0.18)"),
    ("#262b33", "rgba(148,177,255,0.22)"),
    ("#262b35", "rgba(148,177,255,0.22)"),
    ("#2e3541", "rgba(148,177,255,0.24)"),
    ("#30363d", "rgba(148,177,255,0.24)"),
    ("#384252", "rgba(148,177,255,0.34)"),
    ("#3c4454", "rgba(148,177,255,0.34)"),
    ("#484f58", "rgba(148,177,255,0.34)"),
    ("#484f5c", "rgba(148,177,255,0.34)"),
    ("#e6edf3", "#edf2ff"),
    ("#e8eaed", "#edf2ff"),
    ("#c9d1d9", "#c6d4f0"),
    ("#b0b8c4", "#c6d4f0"),
    ("#b0bac9", "#c6d4f0"),
    ("#9aa5b5", "#c6d4f0"),
    ("#9aa7b8", "#9eb0d1"),
    ("#8b95a7", "#9eb0d1"),
    ("#8b949e", "#9eb0d1"),
    ("#6e7681", "#7a8db5"),
    ("#8ab4f8", "#38bdf8"),
    ("#6ea8fe", "#38bdf8"),
    ("#4c7bd9", "#38bdf8"),
    ("#72f1b8", "#34d399"),
    ("#2ea07c", "#10b981"),
    ("#c099ff", "#c084fc"),
    ("#fede5d", "#fbbf24"),
    ("#ff7edb", "#e879f9"),
    ("#ff7eb6", "#e879f9"),
    ("#f2a679", "#fb923c"),
    ("#ff9e64", "#fb923c"),
    ("#ff6b6b", "#fb7185"),
    ("rgba(138,180,248,", "rgba(56,189,248,"),
    ("rgba(114,241,184,", "rgba(52,211,153,"),
    ("rgba(192,153,255,", "rgba(192,132,252,"),
    ("rgba(254,222,93,", "rgba(251,191,36,"),
    ("rgba(255,126,219,", "rgba(232,121,249,"),
    ("rgba(15,17,21,", "rgba(11,16,32,"),
    ("rgba(20,23,28,", "rgba(11,16,32,"),
    ("border-left:3px solid #38bdf8", "border-top:2px solid #38bdf8"),
    ("border-left:3px solid #34d399", "border-top:2px solid #34d399"),
    ("border-left:3px solid #c084fc", "border-top:2px solid #c084fc"),
    ("border-left:3px solid #fbbf24", "border-top:2px solid #fbbf24"),
    ("border-left:3px solid #e879f9", "border-top:2px solid #e879f9"),
    ("border-left:3px solid #fb923c", "border-top:2px solid #fb923c"),
]


def _apply_vivid_visuals(html_text: str) -> str:
    """Upgrade rendered interactive chart/widget HTML inside OutputArea blocks to Vulkan Vivid.

    Never touches InputArea Python source code cells or base64-encoded image payloads.
    """
    b64_re = re.compile(r'data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+')

    def _transform_output_chunk(chunk: str) -> str:
        saved = []

        def _stash(m: re.Match) -> str:
            saved.append(m.group(0))
            return f"__VKB64_{len(saved) - 1}__"

        out = b64_re.sub(_stash, chunk)
        for old, new in _VIVID_VISUAL_REPL:
            out = out.replace(old, new)
        # Convert any single-quoted JS font strings containing nested single quotes to double-quoted JS strings
        out = re.sub(
            r"(?<=[\s=+(])'([0-9a-zA-Z. ]+?px )'(DM Sans|JetBrains Mono)'([^';\"\n]*?)'",
            r'"\1\'\2\'\3"',
            out,
        )
        for idx, raw in enumerate(saved):
            out = out.replace(f"__VKB64_{idx}__", raw)
        return out

    # Process every jp-Cell-outputWrapper block (all rendered plots/widgets live here; never touches jp-Cell-inputWrapper)
    parts = re.split(r'(<div class="jp-Cell-outputWrapper">)', html_text)
    if len(parts) <= 1:
        return html_text
    rebuilt = [parts[0]]
    for i in range(1, len(parts), 2):
        marker = parts[i]
        seg = parts[i + 1]
        # Only transform up to the next cell/input wrapper boundary
        end_m = re.search(r'<div class="jp-Cell(?:-inputWrapper| )', seg)
        if end_m:
            rebuilt.append(marker + _transform_output_chunk(seg[:end_m.start()]) + seg[end_m.start():])
        else:
            # Stop before footer/body closing if last output in document
            foot_m = re.search(r'<div class="vkdocs-footer">|</body>', seg)
            if foot_m:
                rebuilt.append(marker + _transform_output_chunk(seg[:foot_m.start()]) + seg[foot_m.start():])
            else:
                rebuilt.append(marker + _transform_output_chunk(seg))
    return "".join(rebuilt)


def _apply_shared_chapter_theme(html_text: str, fname: str, title: str | None = None) -> str:
    domain = CHAPTER_DOMAINS.get(fname, "tabular")
    html_text = re.sub(
        r'<html\b[^>]*>',
        f'<html lang="en" data-theme="vivid" data-domain="{domain}">',
        html_text,
        count=1,
    )
    if title:
        html_text = re.sub(
            r'<title>.*?</title>',
            f'<title>{title} &mdash; vkops</title>',
            html_text,
            count=1,
            flags=re.S,
        )
    if "<!-- vkdocs-shared-start -->" in html_text:
        html_text = re.sub(
            r'<!-- vkdocs-shared-start -->.*?<!-- vkdocs-shared-end -->',
            SHARED_CHAPTER_HEAD,
            html_text,
            count=1,
            flags=re.S,
        )
    else:
        html_text = html_text.replace("</head>", SHARED_CHAPTER_HEAD + "\n</head>", 1)
    return _apply_vivid_visuals(html_text)


chap_dir = Path("docs/chapters")
for idx, (_, fname, title) in enumerate(CHAPTERS):
    fp = chap_dir / fname
    html = fp.read_text(encoding="utf-8")
    prev_link = f'<a href="{CHAPTERS[idx-1][1]}">&larr; Prev</a>' if idx > 0 else ""
    next_link = f'<a href="{CHAPTERS[idx+1][1]}">Next &rarr;</a>' if idx + 1 < len(CHAPTERS) else ""
    nav_html = (
        f'<div class="vkdocs-nav">'
        f'<span style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">'
        f'<a href="../index.html" class="vk-nav-brand" style="background:none !important;border:none !important;padding:0 4px 0 0 !important;display:inline-flex !important;align-items:center !important;" title="vkops Home"><img src="../assets/vkops-icon.png" alt="vkops" height="38" style="height:38px !important;width:auto !important;max-width:96px !important;display:block !important;"></a>'
        f'<a href="../index.html">&larr; Home</a>'
        f'<a class="gloss-btn" href="../glossary.html">Glossary</a>'
        f'<a class="gloss-btn" href="../reference.html">API Docs</a>'
        f'<button type="button" class="code-all-btn" id="vk-toggle-all-code">Show All Code</button>'
        f'<button type="button" class="font-btn" id="vk-font-dec" title="Decrease font size">A&minus;</button>'
        f'<button type="button" class="font-btn" id="vk-font-inc" title="Increase font size">A+</button>'
        f'</span>'
        f'<span class="title">{title}</span>'
        f'<span style="display:flex;gap:6px;">{prev_link}{next_link}</span>'
        f'</div>'
        f'<div class="vk-reader-banner">'
        f'<strong>Reader Mode:</strong> Modern coding assistants can write and run this code for you &mdash; '
        f'so Python cells start collapsed to keep each page easy to read. Tap any <code>&lt;/&gt; Show Code</code> bar '
        f'(or <strong>Show All Code</strong> above) whenever you want to peek under the hood and see how it works.'
        f'</div>'
    )
    prev_footer = prev_link or '<a href="../index.html">&larr; Home</a>'
    next_footer = next_link or '<a href="../index.html">Back to Table of Contents &rarr;</a>'
    footer_html = (
        f'<div class="vkdocs-footer">'
        f'{prev_footer}'
        f'<a href="../glossary.html">Acronym Glossary</a>'
        f'<a href="../reference.html">vkops API Docs</a>'
        f'{next_footer}'
        f'</div>'
    )
    if "vkdocs-nav" in html:
        # Refresh CSS + top nav/banner + bottom footer + popover/collapsible-code JS in place
        html = re.sub(
            r'<meta name="viewport"[^>]*>.*?</style>',
            lambda _m: SYNTHWAVE84_CSS.strip(),
            html, count=1, flags=re.S,
        )
        html = re.sub(
            r'<div class="vkdocs-nav">.*?</div>(?:\s*<div class="vk-reader-banner">.*?</div>)?',
            lambda _m: nav_html,
            html, count=1, flags=re.S,
        )
        html = re.sub(r'<div class="vkdocs-footer">.*?</div>', lambda _m: footer_html, html, count=1, flags=re.S)
        html = re.sub(r'<div id="vk-tip-box".*?</script>', lambda _m: POPOVER_JS.strip(), html, count=1, flags=re.S)
        html = _apply_shared_chapter_theme(html, fname, title=title)
        fp.write_text(html, encoding="utf-8")
        print("Refreshed CSS, Nav & Collapsible Code ->", fp)
        continue
    html = link_acronyms_in_markdown(html)
    html = html.replace("</head>", SYNTHWAVE84_CSS + "\n</head>", 1)
    html = _apply_shared_chapter_theme(html, fname, title=title)
    bi = html.find(">", html.find("<body")) + 1
    html = html[:bi] + "\n" + nav_html + "\n" + html[bi:]
    html = html.replace("</body>", "\n" + footer_html + POPOVER_JS + "\n</body>", 1)
    fp.write_text(html, encoding="utf-8")
    print("Styled Vulkan Vivid + Glossary links ->", fp)

# Generate searchable Vulkan Vivid docs/glossary.html
cards_html = []
for term, full, cat, desc in sorted(GLOSSARY, key=lambda r: r[0].lower()):
    slug = _slug(term)
    cards_html.append(f"""      <div class="term-card" id="{slug}" data-search="{html_lib.escape((term + ' ' + full + ' ' + cat + ' ' + desc).lower())}">
        <div class="term-head">
          <span class="term-abbr">{html_lib.escape(term)}</span>
          <span class="term-cat">{html_lib.escape(cat)}</span>
        </div>
        <div class="term-full">{html_lib.escape(full)}</div>
        <p class="term-desc">{html_lib.escape(desc)}</p>
      </div>""")

glossary_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Acronym Glossary &amp; Index &mdash; Hands-On GPU Computing in Python with Khronos Vulkan (vkops)</title>
  <style>
    :root {{
      --bg: #0d0f12; --card: #14171c; --border: #262b33;
      --text: #e6ebf2; --muted: #9aa4b2;
      --pink: #8ab4f8; --cyan: #8ab4f8; --yellow: #e0af68; --mint: #a8db8f;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; background-color: var(--bg); color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.6; min-height: 100vh;
    }}
    .nav {{
      position: sticky; top: 0; z-index: 100;
      background: #14171c;
      border-bottom: 1px solid var(--border);
      box-shadow: 0 2px 12px rgba(0, 0, 0, 0.35);
      padding: 10px 14px; display: flex; justify-content: space-between; align-items: center; gap: 10px;
    }}
    .nav a, .nav button {{
      color: var(--text); background: #1e232b; border: 1px solid #2e3541;
      border-radius: 6px; padding: 5px 11px; font-weight: 500; font-size: 14px;
      text-decoration: none; cursor: pointer;
    }}
    .nav a:hover, .nav button:hover {{ border-color: #8ab4f8; background: #262d38; }}
    .nav .title {{ color: #ffffff; font-weight: 600; }}
    .wrap {{ max-width: 860px; margin: 0 auto; padding: 24px 16px 60px; }}
    h1 {{ color: #ffffff; margin: 0 0 8px; }}
    .sub {{ color: var(--muted); margin: 0 0 18px; font-size: 15px; }}
    .search {{
      width: 100%; padding: 11px 14px; border-radius: 10px;
      background: #14171c; color: var(--text); font-size: 15px;
      border: 1px solid #2e3541; outline: none; margin-bottom: 20px;
    }}
    .search:focus {{ border-color: #8ab4f8; }}
    .search::placeholder {{ color: #6e7787; }}
    .grid {{ display: grid; grid-template-columns: 1fr; gap: 12px; }}
    .term-card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 10px; padding: 14px 16px; scroll-margin-top: 72px;
      transition: border-color 0.15s;
    }}
    .term-card:target {{
      border-color: #8ab4f8;
      background: #1a1f28;
    }}
    .term-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 10px; }}
    .term-abbr {{
      font-size: 19px; font-weight: 700; color: #ffffff;
    }}
    .term-cat {{
      font-size: 12px; font-weight: 600; color: #a8db8f;
      background: rgba(168, 219, 143, 0.10); border: 1px solid rgba(168, 219, 143, 0.28);
      padding: 2px 8px; border-radius: 6px;
    }}
    .term-full {{ color: #8ab4f8; font-weight: 600; font-size: 14.5px; margin: 2px 0 6px; }}
    .term-desc {{ color: #cfd7e3; margin: 0; font-size: 14.5px; }}
  </style>
</head>
<body>
  <div class="nav">
    <button onclick="if (history.length > 1) history.back(); else location.href='index.html';">&larr; Back</button>
    <span class="title">Acronym Glossary ({len(GLOSSARY)} Terms)</span>
    <span style="display:flex;gap:6px;flex-wrap:wrap;">
      <a href="reference.html" style="color:var(--mint);border-color:rgba(114,241,184,0.45);">&#128218; API Docs</a>
      <a href="index.html">Home</a>
    </span>
  </div>
  <div class="wrap">
    <h1>Plain-English Acronym Glossary</h1>
    <p class="sub">Every acronym on this site is clickable (dotted cyan underline) and links straight here. Looking for Python functions &amp; signatures across all 20 packages? Jump to the <a href="reference.html" style="color:var(--mint);font-weight:700;text-decoration:none;border-bottom:1px dotted var(--mint);">vkops API Reference &rarr;</a></p>
    <input class="search" id="q" type="search" placeholder="Filter acronyms (e.g. MLP, RMSE, SPIR-V, GELU, PCA)..." autofocus>
    <div class="grid" id="list">
{chr(10).join(cards_html)}
    </div>
  </div>
  <script>
    const q = document.getElementById('q');
    const cards = Array.from(document.querySelectorAll('.term-card'));
    q.addEventListener('input', () => {{
      const v = q.value.trim().toLowerCase();
      for (const c of cards) c.style.display = (!v || c.dataset.search.includes(v)) ? '' : 'none';
    }});
  </script>
</body>
</html>
"""
Path("docs/glossary.html").write_text(glossary_html, encoding="utf-8")
print(f"Generated docs/glossary.html ({len(GLOSSARY)} terms)")

# Regenerate docs/index.html with prominent Glossary button/card
index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <title>vkops — Hands-On GPU Computing in Python with Khronos Vulkan, SPIR-V, GLSL &amp; Slang</title>
  <style>
    :root {{
      --bg: #0d0f12; --card: #14171c; --border: #262b33;
      --text: #e6ebf2; --muted: #9aa4b2;
      --pink: #8ab4f8; --cyan: #8ab4f8; --yellow: #e0af68; --mint: #a8db8f;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; background-color: var(--bg); color: var(--text);
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: clamp(15.5px, 0.35vw + 14.5px, 17px); line-height: 1.65; min-height: 100vh;
      -webkit-font-smoothing: antialiased;
      -moz-osx-font-smoothing: grayscale;
    }}
    .wrap {{ max-width: 900px; margin: 0 auto; padding: 28px 18px 60px; }}
    .top-bar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px; }}
    .badge {{
      display: inline-block; font-size: 13px; font-weight: 600;
      color: #93b4f8; border: 1px solid #2e3541;
      background: #1a1f28; padding: 5px 13px; border-radius: 999px;
    }}
    .gloss-pill {{
      display: inline-block; font-size: 13px; font-weight: 600; text-decoration: none;
      color: #e6ebf2; border: 1px solid #2e3541;
      background: #14171c; padding: 5px 13px; border-radius: 999px;
    }}
    .gloss-pill:hover {{ background: #1e232b; border-color: #8ab4f8; }}
    h1 {{
      font-size: clamp(26px, 4.5vw, 38px); line-height: 1.18; margin: 0 0 12px;
      color: #ffffff;
    }}
    .sub {{ color: var(--muted); font-size: clamp(15.5px, 0.3vw + 14.5px, 16.5px); margin: 0 0 26px; }}
    h2 {{
      font-size: clamp(20px, 0.7vw + 17px, 22px); margin: 32px 0 14px; color: #ffffff;
      border-bottom: 1px solid var(--border); padding-bottom: 8px;
    }}
    .grid {{ display: grid; grid-template-columns: 1fr; gap: 12px; }}
    .dt-legend {{
      display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 14px;
    }}
    .dt-chip {{
      display: inline-flex; align-items: center; gap: 6px;
      font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 999px;
      background: #14171c; border: 1px solid var(--border);
      color: var(--accent, var(--text));
    }}
    .dt-chip .dot {{
      width: 7px; height: 7px; border-radius: 50%; background: var(--accent, var(--cyan));
    }}
    .rw-wrap {{
      overflow-x: auto; margin: 0 0 18px;
      background: #14171c; border: 1px solid var(--border); border-radius: 10px;
    }}
    .rw-table {{
      width: 100%; border-collapse: collapse; font-size: 14.5px;
    }}
    .rw-table th {{
      text-align: left; padding: 10px 13px; color: #9aa4b2;
      border-bottom: 1px solid var(--border); font-size: 12.5px; text-transform: uppercase; letter-spacing: 0.04em;
    }}
    .rw-table td {{
      padding: 9px 13px; border-bottom: 1px solid #1e232b; color: #cfd7e3; vertical-align: top;
    }}
    .rw-table tr:last-child td {{ border-bottom: none; }}
    .rw-type {{ font-weight: 700; }}
    .card {{
      --accent: #8ab4f8;
      --accent-bg: rgba(138, 180, 248, 0.10);
      display: block; text-decoration: none; color: inherit;
      background: var(--card);
      border: 1px solid var(--border);
      border-left: 3px solid var(--accent);
      border-radius: 10px; padding: 15px 18px;
      transition: border-color 0.15s, background 0.15s, transform 0.15s;
    }}
    .card.dt-foundations {{ --accent: #e0af68; --accent-bg: rgba(224, 175, 104, 0.10); }}
    .card.dt-tabular     {{ --accent: #8ab4f8; --accent-bg: rgba(138, 180, 248, 0.10); }}
    .card.dt-image       {{ --accent: #d2a8ff; --accent-bg: rgba(210, 168, 255, 0.10); }}
    .card.dt-vector      {{ --accent: #a8db8f; --accent-bg: rgba(168, 219, 143, 0.10); }}
    .card.dt-timeseries  {{ --accent: #f2a679; --accent-bg: rgba(242, 166, 121, 0.10); }}
    .card.dt-graph       {{ --accent: #7dcfff; --accent-bg: rgba(125, 207, 255, 0.10); }}
    .card.dt-geo         {{ --accent: #f7768e; --accent-bg: rgba(247, 118, 142, 0.10); }}
    .card.dt-seq         {{ --accent: #c099ff; --accent-bg: rgba(192, 153, 255, 0.10); }}
    .card:hover {{
      border-color: #3b4351; border-left-color: var(--accent);
      background: #191d24; transform: translateY(-1px);
    }}
    .card-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 10px; flex-wrap: wrap; }}
    .ch {{
      color: var(--accent); font-weight: 600; font-size: 13px;
      text-transform: uppercase; letter-spacing: 0.04em;
    }}
    .pill {{
      font-size: 13px; font-weight: 600; color: var(--accent);
      background: var(--accent-bg); border: 1px solid rgba(255, 255, 255, 0.08);
      padding: 3px 10px; border-radius: 6px;
    }}
    .card h3 {{ margin: 6px 0 6px; font-size: 18.5px; color: #ffffff; font-weight: 600; }}
    .card p {{ margin: 0; color: var(--muted); font-size: 15px; }}
    .note {{
      margin-top: 30px; background: #14171c; border: 1px solid var(--border);
      border-radius: 10px; padding: 16px 19px; font-size: 15px; color: var(--muted);
    }}
    .note strong {{ color: #ffffff; }}
    .note a {{ color: #8ab4f8; text-decoration: none; font-weight: 600; }}
    .num-list {{ margin: 10px 0 0; padding-left: 18px; display: flex; flex-direction: column; gap: 10px; color: var(--muted); }}
    .num-list li {{ line-height: 1.55; }}
    code {{ background: #1e232b; padding: 2px 6px; border-radius: 5px; font-size: 14px; color: #93b4f8; overflow-wrap: anywhere; }}

    /* Collapsible 1-box-per-data-type Table of Contents */
    details.dt-box {{
      --accent: #8ab4f8;
      --accent-bg: rgba(138, 180, 248, 0.10);
      background: var(--card);
      border: 1px solid var(--border);
      border-left: 3px solid var(--accent);
      border-radius: 10px;
      overflow: hidden;
      transition: border-color 0.15s, background 0.15s;
    }}
    details.dt-box.dt-foundations {{ --accent: #e0af68; --accent-bg: rgba(224, 175, 104, 0.10); }}
    details.dt-box.dt-tabular     {{ --accent: #8ab4f8; --accent-bg: rgba(138, 180, 248, 0.10); }}
    details.dt-box.dt-image       {{ --accent: #d2a8ff; --accent-bg: rgba(210, 168, 255, 0.10); }}
    details.dt-box.dt-vector      {{ --accent: #a8db8f; --accent-bg: rgba(168, 219, 143, 0.10); }}
    details.dt-box.dt-timeseries  {{ --accent: #f2a679; --accent-bg: rgba(242, 166, 121, 0.10); }}
    details.dt-box.dt-graph       {{ --accent: #7dcfff; --accent-bg: rgba(125, 207, 255, 0.10); }}
    details.dt-box.dt-geo         {{ --accent: #f7768e; --accent-bg: rgba(247, 118, 142, 0.10); }}
    details.dt-box.dt-seq         {{ --accent: #c099ff; --accent-bg: rgba(192, 153, 255, 0.10); }}
    details.dt-box:hover {{ border-color: #3b4351; border-left-color: var(--accent); }}
    details.dt-box[open] {{ border-color: #3b4351; border-left-color: var(--accent); background: #161a21; }}
    details.dt-box > summary {{
      list-style: none; cursor: pointer; padding: 15px 18px; user-select: none;
      display: flex; flex-direction: column; gap: 4px;
    }}
    details.dt-box > summary::-webkit-details-marker {{ display: none; }}
    .dt-sum-top {{
      display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
    }}
    .dt-sum-left {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .dt-sum-title {{ font-size: 18.5px; font-weight: 600; color: #ffffff; }}
    .dt-sum-sub {{ font-size: 15px; color: var(--muted); margin: 3px 0 0; }}
    .dt-chev {{
      color: var(--muted); font-size: 15px; transition: transform 0.18s; margin-left: 6px;
    }}
    details.dt-box[open] > summary .dt-chev {{ transform: rotate(180deg); color: var(--accent); }}
    /* Outer "track" card that groups several data-type cards */
    details.dt-box.dt-track {{ --accent: #72f1b8; --accent-bg: rgba(114, 241, 184, 0.10); }}
    details.dt-box.dt-track > summary .dt-sum-title {{ font-size: 20px; }}
    .dt-track-inner {{
      display: grid; grid-template-columns: 1fr; gap: 12px;
      padding: 12px 14px 14px; border-top: 1px solid #22272f;
    }}
    .dt-track-inner details.dt-box {{ background: #111419; }}
    .dt-meta {{
      display: flex; flex-wrap: wrap; gap: 6px 18px;
      padding: 9px 16px; border-top: 1px solid #22272f;
      background: #0d1015; font-size: 13.5px; color: var(--muted);
    }}
    .dt-meta strong {{ color: var(--accent); font-weight: 600; }}
    .dt-parts {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 10px; padding: 0 16px 16px; border-top: 1px solid #22272f; padding-top: 12px;
    }}
    .dt-part {{
      display: block; text-decoration: none; color: inherit;
      background: #0f1217; border: 1px solid #262b33; border-radius: 8px;
      padding: 13px 15px; transition: border-color 0.15s, background 0.15s, transform 0.12s;
    }}
    .dt-part:hover {{ border-color: var(--accent); background: #1b2029; transform: translateY(-1px); }}
    .dt-part-tag {{
      font-size: 12.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
      color: var(--accent); display: flex; justify-content: space-between; gap: 8px; margin-bottom: 5px;
    }}
    .dt-part h4 {{ margin: 0 0 5px; font-size: 16.5px; color: #ffffff; font-weight: 600; }}
    .dt-part p {{ margin: 0; font-size: 14.8px; color: var(--muted); line-height: 1.5; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="top-bar">
      <span class="badge">Interactive Follow-Along Notebooks &middot; Khronos Vulkan, SPIR-V, GLSL &amp; Slang</span>
      <a class="gloss-pill" href="glossary.html">&#128214; Acronym Glossary ({len(GLOSSARY)} Terms)</a>
      <a class="gloss-pill" href="reference.html" style="color:var(--mint);border-color:rgba(114,241,184,0.55);background:rgba(114,241,184,0.10);">&#128218; vkops API Reference (20 Packages)</a>
    </div>
    <h1>Hands-On GPU Computing in Python &mdash; Khronos Vulkan, SPIR-V, GLSL &amp; Slang</h1>
    <p class="sub">
      Learn how machine learning and neural networks actually work on the Vulkan GPU you already own (Steam Deck, AMD APU, Intel iGPU/Arc, older Radeon/NVIDIA, or Apple MoltenVK) &mdash; powered by the bundled <code>vkops</code> toolkit.
      <strong>Modern coding assistants can handle writing the code for you</strong>, so code cells start collapsed inside every chapter for distraction-free reading &mdash; tap any <code>&lt;/&gt; Show Code</code> bar anytime to see exactly how it works under the hood.
      <em>Tip: Tap any <span style="border-bottom:1px dotted #8ab4f8;color:#e6ebf2;">dotted acronym</span> for its plain-English definition!</em>
    </p>

    <h2>Table of Contents &middot; Tap Any Section to Open</h2>
    <p style="color:var(--muted);font-size:14px;margin:-6px 0 14px;">Start with <strong>ML Foundations</strong>, then open <strong>Learn by Domain Modality</strong> and click any domain modality to explore its <strong>Classical</strong> and <strong>Deep Learning (<code>vktensors</code>)</strong> chapters.</p>

    <div class="grid">
      <details class="dt-box dt-foundations">
        <summary>
          <div class="dt-sum-top">
            <div class="dt-sum-left">
              <span class="dt-sum-title">ML Foundations &middot; Neurons, MLPs &amp; Qubits</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="pill">Yes/No Gates &rarr; MLPs &rarr; Percentage Qubits</span>
              <span class="dt-chev">&#9662;</span>
            </div>
          </div>
          <p class="dt-sum-sub">Start from zero: how a single Yes/No artificial neuron works, how hidden layers bend space, and how a quantum qubit replaces Yes/No with smooth percentages.</p>
        </summary>
        <div class="dt-parts">
          <a class="dt-part" href="chapters/00_the_perceptron.html">
            <div class="dt-part-tag"><span>1 Artificial Neuron</span><span>5 Gates &rarr; XOR Wall</span></div>
            <h4>The Perceptron</h4>
            <p>Weighted votes (AND, OR, NOT, NAND, NOR), watching a straight line learn with <code>vkmodels.Perceptron</code>, and running a smooth neuron on Vulkan GPU.</p>
          </a>
          <a class="dt-part" href="chapters/00b_multi_layer_perceptron.html">
            <div class="dt-part-tag"><span>Hidden Layers</span><span>XOR 100% &rarr; 8B</span></div>
            <h4>Multi-Layer Perceptrons (MLPs)</h4>
            <p>Solve XOR by hand, see why <code>GELU</code> prevents linear collapse, watch MLPs sculpt concentric circles, and trace the parameter ladder up to 8B LLMs.</p>
          </a>
          <a class="dt-part" href="chapters/00c_qubits_and_quantum_gates.html">
            <div class="dt-part-tag"><span>Quantum Bits</span><span>0%&ndash;100% &middot; vkquantum</span></div>
            <h4>Qubits &amp; Quantum Gates (Percentages vs. Yes/No)</h4>
            <p>Swap binary <code>0/1</code> gates for percentage qubits: 50/50 Hadamard superpositions, dialing exact probabilities with <code>RY(&theta;)</code>, interference, and <code>CNOT</code> entanglement.</p>
          </a>
        </div>
      </details>

      <details class="dt-box dt-track">
        <summary>
          <div class="dt-sum-top">
            <div class="dt-sum-left">
              <span class="dt-sum-title">Learn by Data Domain</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="pill">10 Data Domains &middot; Classical + Deep Learning</span>
              <span class="dt-chev">&#9662;</span>
            </div>
          </div>
          <p class="dt-sum-sub">Pick any <strong>data domain</strong> &mdash; Tabular, Image, Vector &amp; Text, Time-Series, Graph, Geospatial, Sequence &amp; Language, 3D Point Clouds, Genomics / DNA, or Quantum Statevectors. Every domain pairs Classical GPU ML with Deep Learning on the exact same dataset.</p>
        </summary>
        <div class="dt-track-inner">
      <details class="dt-box dt-tabular">
        <summary>
          <div class="dt-sum-top">
            <div class="dt-sum-left">
              <span class="dt-sum-title">Tabular Data &middot; California Housing</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="pill">$69.6k &rarr; $47.9k RMSE &middot; R&sup2; 0.830</span>
              <span class="dt-chev">&#9662;</span>
            </div>
          </div>
          <p class="dt-sum-sub">20,640 Census districts: feature engineering, RandomForest, GradientBoosting, GPU KNN, and a Pre-Norm Residual Neural Net.</p>
        </summary>
        <div class="dt-meta"><span><strong>Popular Algorithms:</strong> Ridge, Random Forest, Gradient Boosting (XGBoost), KNN, Residual MLPs</span><span><strong>Used by:</strong> Zillow, Airbnb, Stripe, Visa, Amazon</span></div>
        <div class="dt-parts">
          <a class="dt-part" href="chapters/01_housing_classical_ml.html">
            <div class="dt-part-tag"><span>Classical ML</span><span>$69.6k &rarr; $52.7k</span></div>
            <h4>Feature Discovery, Tree Ensembles &amp; GPU KNN</h4>
            <p>Engineer 36 domain + Haversine + KMeans-RBF features and race LinearReg, Ridge, <code>RandomForestRegressor</code>, <code>GradientBoostingRegressor</code>, and GPU <code>KNeighborsRegressor</code> + 3-fold CV.</p>
          </a>
          <a class="dt-part" href="chapters/02_housing_neural_network.html">
            <div class="dt-part-tag"><span>Deep Learning</span><span>$47.9k RMSE</span></div>
            <h4>Beating Classical ML with a Deep Residual Net</h4>
            <p>Train a <code>vktensors</code> Pre-Norm Residual MLP (fused SPIR-V LayerNorm, GELU, AdamW) with live <code>vnp.memory_summary()</code> VRAM profiling and .npz checkpointing.</p>
          </a>
        </div>
      </details>

      <details class="dt-box dt-image">
        <summary>
          <div class="dt-sum-top">
            <div class="dt-sum-left">
              <span class="dt-sum-title">Image Data &middot; Fashion-MNIST</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="pill">81.5% &rarr; 87.70% Acc &middot; 2D CNN</span>
              <span class="dt-chev">&#9662;</span>
            </div>
          </div>
          <p class="dt-sum-sub">10 clothing categories (28&times;28 pixels): PCA Eigen-Clothes &amp; Sobel/HOG edges vs. a 100%-VRAM SPIR-V 2D Convolutional Neural Network.</p>
        </summary>
        <div class="dt-meta"><span><strong>Popular Algorithms:</strong> PCA + HOG, 2D CNNs (ResNet, YOLO), Vision Transformers (ViT)</span><span><strong>Used by:</strong> Tesla, Waymo, Apple Face ID, Pinterest, Google Lens</span></div>
        <div class="dt-parts">
          <a class="dt-part" href="chapters/03_fashion_classical_ml.html">
            <div class="dt-part-tag"><span>Classical CV</span><span>81.5% &rarr; 86.45%</span></div>
            <h4>Image Feature Discovery &amp; Classical CV</h4>
            <p>Visualize GPU &ldquo;Average Clothing&rdquo; prototypes, discover Eigen-Clothes with PCA, hand-craft Sobel/HOG edge features, and inspect the 10&times;10 confusion matrix.</p>
          </a>
          <a class="dt-part" href="chapters/04_fashion_cnn_deep_learning.html">
            <div class="dt-part-tag"><span>Deep Learning</span><span>87.70% &middot; 24.5s</span></div>
            <h4>Beating Classical CV with a 2D CNN</h4>
            <p>Train a strided <code>Conv2d</code> CNN directly on raw 28&times;28 pixels (12.8&times; faster SPIR-V <code>im2col</code>), inspect 16 learned 3&times;3 filters, and beat every classical model.</p>
          </a>
        </div>
      </details>

      <details class="dt-box dt-vector">
        <summary>
          <div class="dt-sum-top">
            <div class="dt-sum-left">
              <span class="dt-sum-title">Vector &amp; Text Data (NLP) &middot; BBC News</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="pill">97.53% &middot; Hybrid RRF + IVFIndex</span>
              <span class="dt-chev">&#9662;</span>
            </div>
          </div>
          <p class="dt-sum-sub">2,225 full-length BBC articles: TF-IDF &amp; RAG chunking vs. 64-D Neural Embeddings, BM25 Hybrid Search, and GPU Voronoi <code>IVFIndex</code>.</p>
        </summary>
        <div class="dt-meta"><span><strong>Popular Algorithms:</strong> TF-IDF, BM25, Neural Embeddings + Hybrid RRF, IVF ANN, Transformers</span><span><strong>Used by:</strong> Google, Perplexity, Spotify, Notion, OpenAI / Anthropic</span></div>
        <div class="dt-parts">
          <a class="dt-part" href="chapters/05_vector_search_classical_ml.html">
            <div class="dt-part-tag"><span>Classical NLP</span><span>97.30% Acc</span></div>
            <h4>TF-IDF Vectors, RAG Chunking &amp; Vector Search</h4>
            <p>Chunk long articles with <code>vkvectors.chunk_text</code>, run filtered GPU Cosine Search, map 5 topic islands with <code>vkembed.UMAP</code>, and hit the Synonym Wall.</p>
          </a>
          <a class="dt-part" href="chapters/06_vector_embeddings_neural_net.html">
            <div class="dt-part-tag"><span>Deep NLP &amp; ANN</span><span>97.53% &middot; 100% Recall</span></div>
            <h4>Learned Embeddings, <code>HybridIndex</code> &amp; <code>IVFIndex</code></h4>
            <p>Compress articles into 64-D meaning vectors (31&times; smaller), shatter the Synonym Wall, fuse BM25 + Neural Search, and scale with GPU Voronoi <code>IVFIndex</code>.</p>
          </a>
        </div>
      </details>

      <details class="dt-box dt-timeseries">
        <summary>
          <div class="dt-sum-top">
            <div class="dt-sum-left">
              <span class="dt-sum-title">Time-Series Data &middot; 277-Yr Solar Sunspots</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="pill">11.1-Yr Cycle &middot; 34.56 RMSE</span>
              <span class="dt-chev">&#9662;</span>
            </div>
          </div>
          <p class="dt-sum-sub">3,334 real monthly observations (1749&ndash;2026): GPU spectral discovery (<code>periodogram</code>, <code>phase_fold</code>) vs. <code>SolarForecasterNet</code>.</p>
        </summary>
        <div class="dt-meta"><span><strong>Popular Algorithms:</strong> FFT / Periodogram, ARIMA, Lag-Ridge, 1D Temporal Nets, PatchTST</span><span><strong>Used by:</strong> NASA, NOAA, Uber, Apple Watch, Electric Grids</span></div>
        <div class="dt-parts">
          <a class="dt-part" href="chapters/07_solar_timeseries_classical_ml.html">
            <div class="dt-part-tag"><span>Classical ML</span><span>35.39 RMSE</span></div>
            <h4>Spectral Discovery &amp; Classical Forecasting</h4>
            <p>Automatically discover the 11.11-year Solar Cycle with GPU <code>ACF</code> &amp; <code>periodogram</code>, fold 25 cycles, and forecast 12 months ahead without lookahead leakage.</p>
          </a>
          <a class="dt-part" href="chapters/08_solar_timeseries_neural_net.html">
            <div class="dt-part-tag"><span>Deep Learning</span><span>34.56 RMSE &middot; R&sup2; 0.752</span></div>
            <h4>Beating Classical ML with <code>SolarForecasterNet</code></h4>
            <p>Train a skip-connected Temporal Neural Network in 14s on Vulkan GPU &mdash; beating Classical Ridge across unseen 1973&ndash;2026 Solar Cycles 21&ndash;25.</p>
          </a>
        </div>
      </details>

      <details class="dt-box dt-graph">
        <summary>
          <div class="dt-sum-top">
            <div class="dt-sum-left">
              <span class="dt-sum-title">Graph &amp; Network Data &middot; Karate Club, Cora &amp; 1M Grid</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="pill">Zero-Copy CSR &middot; 1M-Node OOM Wall &middot; 87.17% Sparse GCN</span>
              <span class="dt-chev">&#9662;</span>
            </div>
          </div>
          <p class="dt-sum-sub">From Zachary&rsquo;s Karate Club (&ldquo;Glass Box&rdquo; <code>rowptr</code>/<code>col</code>/<code>val</code> + manual <code>spmv</code> trace) to Cora&rsquo;s dense-vs-sparse <code>SpMV</code>/<code>SpMM</code> benchmarks, a 1,000,000-node 2D Heat-Diffusion &ldquo;OOM Wall&rdquo; grid (4.00 TB dense &rarr; 42 MiB CSR), and a fully sparse 2-Layer <code>GCN</code>.</p>
        </summary>
        <div class="dt-meta"><span><strong>Popular Algorithms:</strong> CSR Semirings (PageRank, BFS, SSSP, CC), Louvain, Conjugate Gradient SpMV, Sparse GCN (X_csr + A_csr)</span><span><strong>Used by:</strong> Google Search, LinkedIn, Pinterest PinSage, ANSYS / PDE Solvers, Uber Eats</span></div>
        <div class="dt-parts">
          <a class="dt-part" href="chapters/09_graph_classical_ml.html">
            <div class="dt-part-tag"><span>Classical &amp; PDE Graphs</span><span>93 KB Cora &middot; 42 MiB / 1M Grid</span></div>
            <h4>Karate &ldquo;Glass Box&rdquo;, Cora Benchmark &amp; 1M-Node Heat Grid</h4>
            <p>Inspect raw <code>rowptr</code>/<code>col</code> arrays, race Cora sparse <code>SpMV</code>/<code>SpMM</code> (6.7&times;&ndash;19.2&times; faster than dense), and dodge a 4.00 TB OOM crash on a 1,000&times;1,000 Poisson grid using 42 MiB CSR + GPU <code>cg</code>.</p>
          </a>
          <a class="dt-part" href="chapters/10_graph_neural_network_gcn.html">
            <div class="dt-part-tag"><span>Fully Sparse Deep Learning</span><span>87.17% &middot; 0.56s Sparse GPU</span></div>
            <h4>Dual-Sparse 2-Layer <code>GCN</code> (<code>X_csr @ W</code> + <code>A_csr @ H</code>)</h4>
            <p>Compress both Cora&rsquo;s adjacency (114 KB vs. 28 MB) and 1,433-word features (395 KB vs. 14.8 MB) into CSR <code>SpMM</code> passes (17.8&times; / 7.2&times; faster), train in 0.56s, and map topics with <code>vkembed.UMAP</code>.</p>
          </a>
        </div>
      </details>

      <details class="dt-box dt-geo">
        <summary>
          <div class="dt-sum-top">
            <div class="dt-sum-left">
              <span class="dt-sum-title">Geospatial Data &middot; Real USGS Earthquakes</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="pill">GPU DBSCAN (7 Belts) &middot; 84.42% Geo-Net</span>
              <span class="dt-chev">&#9662;</span>
            </div>
          </div>
          <p class="dt-sum-sub">1,763 live global earthquakes: Haversine, Morton Z-order indexing, GPU <code>DBSCAN</code> fault-line clustering vs. Spherical Fourier <code>GeoSeismicNet</code>.</p>
        </summary>
        <div class="dt-meta"><span><strong>Popular Algorithms:</strong> Haversine, Morton Z-Order / H3, DBSCAN, GBDT, Fourier Geo-Nets (SatCLIP)</span><span><strong>Used by:</strong> Uber, Google Maps, DoorDash, USGS, NOAA</span></div>
        <div class="dt-parts">
          <a class="dt-part" href="chapters/11_geospatial_classical_ml.html">
            <div class="dt-part-tag"><span>Classical Geo-ML</span><span>83.29% GBDT</span></div>
            <h4>Haversine, Morton Indexing, <code>DBSCAN</code> &amp; Geo-ML</h4>
            <p>Solve the &plusmn;180&deg; Pacific wrap with Haversine &amp; 3D sphere coordinates, trace 7 tectonic belts with GPU <code>DBSCAN</code>, and climb to 83.29% with <code>GradientBoostingClassifier</code>.</p>
          </a>
          <a class="dt-part" href="chapters/12_geospatial_neural_net.html">
            <div class="dt-part-tag"><span>Deep Geo-ML</span><span>84.42% Acc</span></div>
            <h4>Fourier Spatial Encodings &amp; <code>GeoSeismicNet</code></h4>
            <p>Wrap 3D unit-sphere coordinates in multi-scale <code>sin/cos</code> Fourier waves (like Google SatCLIP &amp; Space2Vec) to beat every classical Geo-ML model.</p>
          </a>
        </div>
      </details>

      <details class="dt-box dt-seq">
        <summary>
          <div class="dt-sum-top">
            <div class="dt-sum-left">
              <span class="dt-sum-title">Sequence &amp; Language Data &middot; BBC News &amp; Mini-Llama</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="pill">N-Gram Perplexity &middot; Causal Transformer</span>
              <span class="dt-chev">&#9662;</span>
            </div>
          </div>
          <p class="dt-sum-sub">Why word order matters: break Bag-of-Words, build classical N-Gram language models, then train a real Mini-Llama Transformer (<code>RoPE</code>, <code>SwiGLU</code>, <code>KVCache</code>) on Vulkan GPU.</p>
        </summary>
        <div class="dt-meta"><span><strong>Popular Algorithms:</strong> N-Grams, Perplexity, Causal Self-Attention, RoPE, SwiGLU, Llama / GPT Transformers</span><span><strong>Used by:</strong> Google Gemini, Anthropic Claude, OpenAI, Meta Llama</span></div>
        <div class="dt-parts">
          <a class="dt-part" href="chapters/13_sequence_ngrams_classical_ml.html">
            <div class="dt-part-tag"><span>Classical Sequence ML</span><span>N-Grams &amp; Perplexity</span></div>
            <h4>Word Order, N-Gram Language Models &amp; Perplexity</h4>
            <p>See Bag-of-Words fail on opposite headlines, build Unigram/Bigram/Trigram models with Laplace smoothing, and hit the N-Gram sparsity wall.</p>
          </a>
          <a class="dt-part" href="chapters/14_sequence_transformer_deep_learning.html">
            <div class="dt-part-tag"><span>Deep Learning</span><span>Mini-Llama &middot; vktensors</span></div>
            <h4>Causal Self-Attention &amp; Mini-Llama Transformer</h4>
            <p>Train a decoder-only Mini-Llama (<code>RMSNorm</code>, <code>RoPE</code>, <code>SwiGLU</code>, causal attention, and <code>KVCache</code> generation) from scratch on BBC News in pure Vulkan.</p>
          </a>
        </div>
      </details>

      <details class="dt-box dt-geo">
        <summary>
          <div class="dt-sum-top">
            <div class="dt-sum-left">
              <span class="dt-sum-title">3D Point Cloud Data &middot; Sky Catalogs &amp; LiDAR Geometry</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="pill">12k 3D Stars &middot; 3D k-NN &middot; Eigen-Shapes</span>
              <span class="dt-chev">&#9662;</span>
            </div>
          </div>
          <p class="dt-sum-sub">Unordered 3D coordinate sets in <code>vkastro</code> &amp; <code>vkshader</code>: spherical-to-Cartesian GPU transforms, 3D k-NN covariance shape descriptors (linearity, planarity, sphericity), and 3D DBSCAN cluster discovery.</p>
        </summary>
        <div class="dt-meta"><span><strong>Popular Algorithms:</strong> 3D Voxel Grids, k-NN Eigen-Shapes, RANSAC, 3D DBSCAN, PointNet / PointNet++</span><span><strong>Used by:</strong> Waymo, Tesla FSD, Apple Vision Pro, NASA, ESA Gaia</span></div>
        <div class="dt-parts">
          <a class="dt-part" href="chapters/19_pointclouds_classical_ml.html">
            <div class="dt-part-tag"><span>Classical 3D ML</span><span>12k 3D Stars &middot; Eigen-Shapes</span></div>
            <h4>3D Point Clouds: GPU Coordinates, 3D k-NN &amp; Classical ML</h4>
            <p>Convert Gaia-style spherical catalogs to 3D Cartesian point clouds on Vulkan GPU, engineer 3D k-NN covariance descriptors, classify structures, and discover clusters with 3D DBSCAN.</p>
          </a>
          <a class="dt-part" href="chapters/20_pointclouds_pointnet_deep_learning.html">
            <div class="dt-part-tag"><span>Deep 3D Learning</span><span>PointNet &middot; Permutation-Invariant</span></div>
            <h4>PointNet: End-to-End Deep Learning on Raw 3D Point Sets</h4>
            <p>Build a permutation-invariant <code>PointNet</code> in <code>vktensors</code> (shared per-point MLP + symmetric max-pooling) that classifies raw unordered <code>(x, y, z)</code> clouds with zero hand-crafted features.</p>
          </a>
        </div>
      </details>

      <details class="dt-box dt-vector">
        <summary>
          <div class="dt-sum-top">
            <div class="dt-sum-left">
              <span class="dt-sum-title">Genomics &amp; Bioinformatics &middot; Primate Splice-Junction DNA</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="pill">79.9% &rarr; 95.3% Acc &middot; DeepBind 1D-CNN</span>
              <span class="dt-chev">&#9662;</span>
            </div>
          </div>
          <p class="dt-sum-sub">From Clara Parabricks-style GPU bioinformatics (<em>k</em>-mer radix counting &amp; batched Smith-Waterman in <code>vkbio</code>) to end-to-end DeepBind 1D-CNN motif discovery in <code>vktensors</code>.</p>
        </summary>
        <div class="dt-meta"><span><strong>Popular Algorithms:</strong> k-mer Spectra, Smith-Waterman Alignment, DeepBind 1D-CNNs, AlphaGenome / Evo</span><span><strong>Used by:</strong> Illumina, Broad Institute, Google DeepMind, NVIDIA Parabricks</span></div>
        <div class="dt-parts">
          <a class="dt-part" href="chapters/15_genomics_kmer_alignment_classical_ml.html">
            <div class="dt-part-tag"><span>Classical Bioinformatics</span><span>3.08 ms SW &middot; 79.9% XGB</span></div>
            <h4>GPU k-mer Spectra, Smith-Waterman &amp; Classical ML</h4>
            <p>Count 175k+ DNA 6-mers via CUB radix sort + RLE, align 3,190 primate sequences with zero-copy SPIR-V Smith-Waterman, and train GPU <code>XGBClassifier</code>.</p>
          </a>
          <a class="dt-part" href="chapters/16_genomics_motif_cnn_deep_learning.html">
            <div class="dt-part-tag"><span>Deep Learning</span><span>95.30% &middot; Conv1d</span></div>
            <h4>DeepBind 1D-CNN &amp; Autonomous DNA Motif Discovery</h4>
            <p>Feed raw one-hot <code>ACGT</code> tensors into <code>vktensors.nn.Conv1d</code> to beat classical <em>k</em>-mers and autonomously rediscover biological <code>GT</code>/<code>AG</code> splice motifs.</p>
          </a>
        </div>
      </details>

      <details class="dt-box dt-seq">
        <summary>
          <div class="dt-sum-top">
            <div class="dt-sum-left">
              <span class="dt-sum-title">Quantum Computing &middot; Statevectors, Grover &amp; H&#8322; VQE</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="pill">20 Qubits (1M States) &middot; -1.1373 Ha VQE</span>
              <span class="dt-chev">&#9662;</span>
            </div>
          </div>
          <p class="dt-sum-sub">NVIDIA <code>cuQuantum</code>-style pure-Vulkan statevectors in <code>vkquantum</code>: 1,048,576 simultaneous states with <code>0.00 MB</code> copies, QFT, Grover&rsquo;s Search, and Variational Quantum Eigensolver (VQE) chemistry.</p>
        </summary>
        <div class="dt-meta"><span><strong>Popular Algorithms:</strong> Statevectors, QFT, Grover&rsquo;s Search, VQE, QAOA, Quantum Error Correction</span><span><strong>Used by:</strong> Google Quantum, IBM Quantum, Quantinuum, IonQ, NVIDIA cuQuantum</span></div>
        <div class="dt-parts">
          <a class="dt-part" href="chapters/17_quantum_circuits_and_grover.html">
            <div class="dt-part-tag"><span>Quantum Circuits</span><span>20 Qubits &middot; 99.99% Grover</span></div>
            <h4>GPU Statevectors, QFT &amp; Grover&rsquo;s Quantum Search</h4>
            <p>Simulate 1,048,576 quantum states in Vulkan VRAM with zero host copies, run GPU QFT, and find 1 item in 16,384 in just 100 Grover steps.</p>
          </a>
          <a class="dt-part" href="chapters/18_quantum_vqe_chemistry.html">
            <div class="dt-part-tag"><span>Variational Quantum</span><span>&lt;1.6 mHa Chemical Accuracy</span></div>
            <h4>Solving the H&#8322; Molecule with VQE &amp; Parameter-Shift Adam</h4>
            <p>Optimize a 4-angle quantum circuit on Vulkan GPU to match exact <code>vknumbers.linalg.eigh</code> quantum chemistry across the entire H&#8322; dissociation curve.</p>
          </a>
        </div>
      </details>
        </div>
      </details>
    </div>

    <h2>Architecture &amp; Hardware Types &middot; Tap to Expand</h2>
    <div class="grid">
      <details class="dt-box dt-timeseries">
        <summary>
          <div class="dt-sum-top">
            <div class="dt-sum-left">
              <span class="dt-sum-title">Low-Precision &amp; Hardware Numeric Types (Buffer / Shader Layer)</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="pill">FP16 / BF16 &middot; FP8 / OCP MX &middot; INT4 / Q4_K &middot; coopmat</span>
              <span class="dt-chev">&#9662;</span>
            </div>
          </div>
          <p class="dt-sum-sub">Unlike the 10 problem-level domain modalities above, these packed numeric types live at the GPU buffer &amp; shader layer &mdash; bridging introductory <code>float32</code>/<code>int32</code> buffers to modern 2026 Vulkan ML workloads.</p>
        </summary>
        <div class="dt-track-inner">
          <div class="note" style="margin:0;">
            <strong>Domain Modalities vs. Hardware Numeric Types:</strong>
            <p style="margin:8px 0 0;color:var(--muted);">
              <strong>Domain modalities</strong> describe <em>what</em> your data represents (tables, images, graphs, sequences, 3D point clouds). <strong>Numeric &amp; hardware tensor types</strong> describe <em>how</em> values are packed in <code>VkBuffer</code> memory and computed inside shader registers &mdash; bridging introductory <code>float32</code>/<code>int32</code> buffers to modern 2026 Vulkan ML workloads (inspect live hardware support anytime via <code>vnp.device_info()</code>):
            </p>
            <ul class="num-list">
              <li><strong style="color:#8ab4f8;">16-Bit Floating Point (<code>FP16</code> &amp; <code>BF16</code>):</strong> <code>FP16</code> halves memory bandwidth for inference, while <code>BF16</code> (<code>VK_KHR_shader_bfloat16</code>) keeps <code>float32</code>&rsquo;s 8-bit exponent range so gradients do not underflow during training.</li>
              <li><strong style="color:#f2a679;">8-Bit &amp; Sub-Byte Microscaling Floats (<code>FP8</code> &amp; <code>OCP MX</code>):</strong> <code>FP8</code> (<code>E4M3</code> / <code>E5M2</code> via <code>VK_KHR_shader_float8</code>) and block-scaled <code>MXFP8</code> / <code>MXFP6</code> / <code>MXFP4</code> (<code>VK_EXT_shader_ocp_microscaling_types</code> in Vulkan 1.4) pack weights tightly with shared exponent scales for high-throughput matrix math.</li>
              <li><strong style="color:#a8db8f;">Block-Quantized Integer Formats (<code>INT8</code>, <code>INT4</code>, <code>ggml</code> <code>Q4_K</code> / <code>Q8_0</code>):</strong> Bit-packed integer payloads paired with per-block scale and zero-point headers (DP4a / <code>ggml</code>) &mdash; built directly atop <code>llama.cpp</code> and <code>ggml</code> quantization pipelines.</li>
              <li><strong style="color:#c099ff;">Opaque Tile Fragments (<code>coopmat</code>):</strong> Subgroup- or workgroup-distributed matrix tiles (<code>VK_KHR_cooperative_matrix</code>) where elements live in opaque hardware registers across shader invocations rather than linear array indices.</li>
            </ul>
          </div>
        </div>
      </details>

      <details class="dt-box dt-graph">
        <summary>
          <div class="dt-sum-top">
            <div class="dt-sum-left">
              <span class="dt-sum-title">Under the Hood &middot; Zero-Template Architecture</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="pill">~6.3k-Line C ABI &middot; vs. PyTorch, cuDF &amp; rocPRIM</span>
              <span class="dt-chev">&#9662;</span>
            </div>
          </div>
          <p class="dt-sum-sub">Why <code>vkops</code> stays lightweight and fast to compile using a flat <code>extern &quot;C&quot;</code> Vulkan core + cached SPIR-V shaders instead of massive C++ template metaprogramming.</p>
        </summary>
        <div class="dt-track-inner">
          <div class="note" style="margin:0;">
            <strong>Why doesn&rsquo;t <code>vkops</code> balloon into hundreds of thousands of lines of C++ like PyTorch (ATen), NVIDIA RAPIDS (<code>cuDF</code>), or AMD <code>rocPRIM</code>?</strong>
            <p style="margin:8px 0 0;color:var(--muted);">
              Traditional GPU stacks rely heavily on <strong>C++ template metaprogramming</strong>: every data type, iterator, functor, and memory layout generates a fresh tree of compiled C++ templates across each layer &mdash; inflating compile times, binary sizes, and C++ ABI complexity.
            </p>
            <p style="margin:8px 0 0;color:var(--muted);">
              <code>vkops</code> takes the opposite path with a <strong>zero-template C core</strong> (~6,300 lines across <code>libvkcore</code>, <code>libvkshader</code>, and <code>libvkspatial</code>). One thin <code>extern &quot;C&quot;</code> runtime handles Vulkan device setup, AMD VMA <code>VkBuffer</code> suballocation, and SPIR-V compute dispatch (<code>vkn_dispatch_spv</code>). Every higher layer &mdash; <code>vkdataframes</code>, <code>vksparse</code>, <code>vkgraph</code>, <code>vktensors</code>, <code>vkmath</code>, <code>vkbio</code>, and <code>vkquantum</code> &mdash; lives in Python and tiny GLSL/SPIR-V compute shaders sharing the exact same GPU <code>VkBuffer</code> handles <strong>zero-copy</strong>.
            </p>
            <ul class="num-list">
              <li><strong style="color:#f7768e;">Native Footprint &amp; Builds:</strong> Traditional stacks (PyTorch, <code>cuDF</code>, <code>rocPRIM</code>) instantiate large C++/CUDA/HIP template hierarchies at compile time; <code>vkops</code> uses a flat <code>extern &quot;C&quot;</code> Vulkan runtime (~6.3k lines) for fast native rebuilds.</li>
              <li><strong style="color:#a8db8f;">Adding New Capabilities:</strong> Traditional stacks require new C++ wrappers, custom allocators, or recompiled extensions; <code>vkops</code> adds whole layers in pure Python + cached <code>.comp</code> SPIR-V shaders (<code>vksparse</code> &amp; <code>vkgraph</code> required 0 C++ changes).</li>
              <li><strong style="color:#7dcfff;">Cross-Layer Buffer Sharing:</strong> Traditional stacks bridge separate C++ array/table objects across extension boundaries; all 20 packages wrap the exact same <code>vknumbers</code> <code>VkBuffer</code> handles zero-copy in VRAM.</li>
            </ul>
          </div>
        </div>
      </details>
    </div>

    <h2>Bonus Lab &middot; GPU Systems &amp; Out-of-Core Streaming</h2>
    <div class="grid">
      <a class="card dt-foundations" href="chapters/bonus_vram_profiling.html">
        <div class="card-head">
          <span class="ch">Bonus &middot; Vulkan VRAM &amp; Out-of-Core Streaming</span>
          <span class="pill">4 GB Sharding &middot; Real OOM &middot; 2M rows/s</span>
        </div>
        <h3>Vulkan VRAM Profiling, Out-of-Memory (OOM) &amp; <code>vpd.scan_csv</code> Streaming Lab</h3>
        <p>Tour every <code>vknumbers</code> memory tool, watch the 4 GB BIOS UMA vs. 12 GB GTT spillover live, push past the 4 GB single-buffer limit, trigger a real Vulkan OOM, and stream 10M+ rows at 2.0M rows/sec with <code>vpd.scan_csv</code>.</p>
      </a>
    </div>

    <h2>Benchmarking &middot; Open Vulkan 1.4 vs. NVIDIA Strict FP32 (15 W)</h2>
    <div class="grid">
      <a class="card dt-tabular" href="chapters/bonus_gpu_benchmarks.html">
        <div class="card-head">
          <span class="ch">Benchmarking &middot; Steam Deck (15 W) vs. Jetson Orin Nano (15 W FP32)</span>
          <span class="pill">613&ndash;762 GFLOPS &middot; 55 GB/s &middot; 170k samp/s</span>
        </div>
        <h3>Head-to-Head GPU Benchmarks: <code>vnp.Graph</code>, <code>vnp.fuse()</code>, <code>vnp.batch()</code> &amp; <code>vt.compile()</code></h3>
        <p>Run the exact same FP32 GEMM, STREAM Triad memory bandwidth, fused MSE reduction, Vulkan 1.4 timeline batching, and 4-layer MLP inference benchmarks on your Vulkan GPU &mdash; and compare live charts directly against NVIDIA&rsquo;s 15 W Jetson Orin Nano running strict-FP32 CUDA cores (no Tensor Cores).</p>
      </a>
    </div>

    <h2>Reference &middot; Glossary &amp; <code>vkops</code> Toolset Documentation</h2>
    <div class="grid">
      <a class="card dt-vector" href="reference.html">
        <div class="card-head">
          <span class="ch">API Reference &middot; 20 Vulkan GPU Packages</span>
          <span class="pill">Searchable Functions, Classes &amp; Signatures</span>
        </div>
        <h3><code>vkops</code> Toolset Documentation (Complete Function Guide)</h3>
        <p>Browse and search every exported class, method, and function across <code>vknumbers</code>, <code>vkdataframes</code>, <code>vksparse</code>, <code>vkmath</code>, <code>vkmodels</code>, <code>vktensors</code>, <code>vkvectors</code>, <code>vktime</code>, <code>vkgraph</code>, <code>vkembed</code>, <code>vkspatial</code>, <code>vkastro</code>, <code>vkbio</code>, <code>vkquantum</code>, and the visualization stack &mdash; with signatures, plain-English explanations, and quick-start examples.</p>
      </a>

      <a class="card dt-foundations" href="glossary.html">
        <div class="card-head">
          <span class="ch">Glossary &middot; {len(GLOSSARY)} Plain-English Terms</span>
          <span class="pill">Tap-to-Explain in Every Chapter</span>
        </div>
        <h3>Plain-English ML, Deep Learning &amp; Vulkan Acronym Glossary</h3>
        <p>Instant definitions for every acronym and layer name on this site &mdash; from <code>MLP</code>, <code>GELU</code>, and <code>Conv2d</code> to <code>SPIR-V</code>, <code>TF-IDF</code>, <code>BM25</code>, <code>RRF</code>, and <code>RoPE</code>.</p>
      </a>
    </div>

    <div class="note">
      <strong>Want to run the notebooks interactively on your own GPU?</strong><br>
      Clone <a href="https://github.com/billyblackburn/vkops">github.com/billyblackburn/vkops</a> and run
      <code>pixi run setup &amp;&amp; pixi run build &amp;&amp; pixi run lab</code>.
      Parts II&ndash;VI (Vulkan GPU Puzzles, GPU DataFrames, UMAP/Manifold Learning, Classical ML at scale, and Mini-Llama) are all included in the repo!
    </div>
  </div>
</body>
</html>
"""
# The landing page is maintained by hand (the Core section and the landscape map
# are not in this template). Generate it only when it is missing so a docs rebuild
# cannot clobber edits.
index_path = Path("docs/index.html")
if not index_path.exists():
    index_path.write_text(index_html, encoding="utf-8")
    print("Generated docs/index.html (was missing)")
else:
    print("Kept existing docs/index.html (hand-maintained)")

# Also regenerate the searchable 20-package vkops API reference
import sys
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "packages"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_reference import build_reference
build_reference()
