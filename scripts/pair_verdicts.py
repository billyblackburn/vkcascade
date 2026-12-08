"""Single source of truth for the per-pair verdicts.

Each pair is a classical baseline and a neural counterpart on the same data.
The verdict names the winner *and the axis* (accuracy, speed, memory) so
"wins" never has to stand alone.

`scripts/add_verdicts.py` applies these to both the notebooks and the built
chapter HTML, so a reader sees the same answer in either place.
"""

PAIRS = [
    {
        "id": "tabular",
        "title": "Tabular Data · California Housing",
        "chapters": ("01_housing_classical_ml.html", "02_housing_neural_network.html"),
        "notebooks": (
            "examples/01_tabular/01_housing_classical_ml.ipynb",
            "examples/01_tabular/02_housing_neural_network.ipynb",
        ),
        "rows": [
            ("Accuracy", "XGBoost", "USD 46.9k vs 47.9k test RMSE (R² 0.837 vs 0.830)."),
            ("Speed / cost", "XGBoost", "About 12.8 s to fit the trees vs roughly 35 s to train the ResNet."),
            ("Pick the neural model when", "—", "The table is much larger, interactions are dense, or the model shares embeddings with text or images."),
        ],
    },
    {
        "id": "images",
        "title": "Image Data · Fashion-MNIST",
        "chapters": ("03_fashion_classical_ml.html", "04_fashion_cnn_deep_learning.html"),
        "notebooks": (
            "examples/02_images/03_fashion_classical_ml.ipynb",
            "examples/02_images/04_fashion_cnn_deep_learning.ipynb",
        ),
        "rows": [
            ("Accuracy", "CNN", "About 87.5% vs 86.45% for PCA + Sobel/HOG features — roughly one point."),
            ("Speed / cost", "Classical", "4.7 s for the hand-built PCA + Sobel/HOG pipeline vs about 24 s to train the CNN."),
            ("Pick the neural model when", "—", "The images are more varied than Fashion-MNIST and hand-built descriptors stop transferring."),
        ],
    },
    {
        "id": "text",
        "title": "Vector & Text · BBC News",
        "chapters": ("05_vector_search_classical_ml.html", "06_vector_embeddings_neural_net.html"),
        "notebooks": (
            "examples/03_vectors_and_text/05_vector_search_classical_ml.ipynb",
            "examples/03_vectors_and_text/06_vector_embeddings_neural_net.ipynb",
        ),
        "rows": [
            ("Accuracy", "Near-tie", "97.5% vs 97.30%; the real gain is paraphrase recall, not fractions of a point."),
            ("Speed", "Lexical", "0.94 s to fit TF-IDF + Ridge vs 10.6 s to train the encoder."),
            ("Storage", "Embeddings", "64-D vectors are 31× smaller than 2,000-D TF-IDF — which is what makes a hybrid index practical."),
        ],
    },
    {
        "id": "graphs",
        "title": "Graph & Network · Cora Citations",
        "chapters": ("09_graph_classical_ml.html", "10_graph_neural_network_gcn.html"),
        "notebooks": (
            "examples/05_graphs/09_graph_classical_ml.ipynb",
            "examples/05_graphs/10_graph_neural_network_gcn.ipynb",
        ),
        "rows": [
            ("Accuracy", "Tie", "87.17% for both the GCN and A_hat² @ X + Ridge; an edge-blind MLP gets 73.96%."),
            ("Speed", "Tie", "40 epochs in 0.56 s vs 0.65 s for smoothed features — close enough to call even."),
            ("Memory", "GCN", "Sparse CSR cuts A_hat 251× (to 114 KB) and X 38×."),
            ("Pick the classical model when", "—", "You need a transparent propagation baseline or the graph is too large to train on."),
        ],
    },
    {
        "id": "sequence",
        "title": "Sequence & Language · BBC News",
        "chapters": ("13_sequence_ngrams_classical_ml.html", "14_sequence_transformer_deep_learning.html"),
        "notebooks": (
            "examples/07_sequences_and_language/01_bbc_ngrams_classical_ml.ipynb",
            "examples/07_sequences_and_language/02_bbc_transformer_deep_learning.ipynb",
        ),
        "rows": [
            ("Accuracy", "Transformer", "5.14 vs 7.67 test perplexity (lower is better)."),
            ("Speed / cost", "N-grams", "1.62 s to fit vs 160.9 s to train the transformer."),
            ("Pick the neural model when", "—", "Word order or long context carries the signal; otherwise the Markov model is the cheap baseline."),
        ],
    },
    {
        "id": "geospatial",
        "title": "Geospatial Data · USGS Earthquakes",
        "chapters": ("11_geospatial_classical_ml.html", "12_geospatial_neural_net.html"),
        "notebooks": (
            "examples/06_geospatial/01_earthquakes_classical_ml.ipynb",
            "examples/06_geospatial/02_earthquakes_geo_neural_net.ipynb",
        ),
        "rows": [
            ("Accuracy", "Fourier net", "84.42% vs 83.29% for the Haversine + DBSCAN + GBDT pipeline — about one point."),
            ("Speed / cost", "Classical", "1.5 s for the geo-feature pipeline vs 18.5 s to train the Fourier net."),
            ("Pick the neural model when", "—", "You need a continuous spatial basis or dense gridded inputs rather than a few domain features."),
        ],
    },
    {
        "id": "timeseries",
        "title": "Time Series · Solar Sunspots",
        "chapters": ("07_solar_timeseries_classical_ml.html", "08_solar_timeseries_neural_net.html"),
        "notebooks": (
            "examples/04_time_series/07_solar_timeseries_classical_ml.ipynb",
            "examples/04_time_series/08_solar_timeseries_neural_net.ipynb",
        ),
        "rows": [
            ("Accuracy", "Neural", "34.56 vs 35.39 test RMSE — about 2% lower error."),
            ("Speed / cost", "Classical", "One Ridge solve on spectral features vs training the skip-MLP forecaster."),
            ("Pick the classical model when", "—", "The history is short, seasonality is strong, or you need a forecast you can explain today."),
        ],
    },
    {
        "id": "pointclouds",
        "title": "3D Point Clouds · Stars & LiDAR",
        "chapters": ("19_pointclouds_classical_ml.html", "20_pointclouds_pointnet_deep_learning.html"),
        "notebooks": (
            "examples/10_point_clouds/01_pointclouds_classical_ml.ipynb",
            "examples/10_point_clouds/02_pointclouds_pointnet_deep_learning.ipynb",
        ),
        "rows": [
            ("Accuracy", "PointNet", "98.44% vs 94.22% for XGBoost on eigen-shape features."),
            ("Setup / cost", "Classical", "Descriptor features are computed once; PointNet needs about 7 s of GPU training."),
            ("Interpretability", "Classical", "Eigen-shape and k-NN features are inspectable; PointNet's channels are not."),
        ],
    },
    {
        "id": "genomics",
        "title": "Genomics · Primate Splice Sites",
        "chapters": ("15_genomics_kmer_alignment_classical_ml.html", "16_genomics_motif_cnn_deep_learning.html"),
        "notebooks": (
            "examples/08_genomics_and_bioinformatics/01_dna_kmer_alignment_classical_ml.ipynb",
            "examples/08_genomics_and_bioinformatics/02_dna_motif_cnn_deep_learning.ipynb",
        ),
        "rows": [
            ("Accuracy", "1D CNN", "95.30% peak vs 79.94% for k-mers + XGBoost — about 15 points."),
            ("Speed / cost", "Classical", "About 9.9 s to fit XGBoost (features take milliseconds) vs 18.1 s to train the CNN."),
            ("Pick the classical model when", "—", "You already know the motif, need alignment scores, or want an interpretable baseline."),
        ],
    },
    {
        "id": "quantum",
        "title": "Quantum Computing · Statevectors & VQE",
        "chapters": ("17_quantum_circuits_and_grover.html", "18_quantum_vqe_chemistry.html"),
        "notebooks": (
            "examples/09_quantum_computing/01_quantum_circuits_and_grover.ipynb",
            "examples/09_quantum_computing/02_vqe_quantum_chemistry.ipynb",
        ),
        "winner_label": "Use it for",
        "rows": [
            ("Exact statevector", "Learning and verification", "Grover finds the marked state 99.99% of the time; memory grows as 2ⁿ."),
            ("Variational hybrid (VQE)", "Chemistry", "Reaches chemical accuracy (<1.6 mHa) with four angles on a shallow circuit."),
            ("Verdict", "Neither wins", "Different jobs — not a classical-vs-neural contest."),
        ],
    },
]
