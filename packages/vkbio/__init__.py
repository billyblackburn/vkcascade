"""vkbio: Pure-Vulkan GPU Genomics & Bioinformatics (Clara Parabricks / cuAlign style).

Zero-copy SPIR-V compute shaders + ``vknumbers.cub`` parallel primitives for:
- DNA encoding, reverse complement, GC content, & Conv1d-ready one-hot tensors
- Exact GPU k-mer counting (``cub.radix_sort`` + ``cub.run_length_encode``),
  k-mer frequency feature matrices, and k-mer Jaccard similarity
- Batched GPU Smith-Waterman (local) & Needleman-Wunsch (global) sequence alignment
- Real UCI Primate Splice-Junction DNA dataset loader
"""

from __future__ import annotations

from . import align, datasets, kmer, seq
from .align import (
    hamming_distance,
    needleman_wunsch,
    smith_waterman,
    smith_waterman_trace,
)
from .datasets import load_splice_junctions
from .kmer import (
    decode_kmer,
    extract_kmers,
    kmer_counts,
    kmer_frequency_matrix,
    kmer_jaccard,
)
from .seq import (
    BASE_TO_INT,
    INT_TO_BASE,
    decode_dna,
    encode_dna,
    gc_content,
    one_hot_dna,
    read_fasta,
    reverse_complement,
    write_fasta,
)

__all__ = [
    "seq",
    "kmer",
    "align",
    "datasets",
    "BASE_TO_INT",
    "INT_TO_BASE",
    "encode_dna",
    "decode_dna",
    "reverse_complement",
    "gc_content",
    "one_hot_dna",
    "read_fasta",
    "write_fasta",
    "extract_kmers",
    "decode_kmer",
    "kmer_counts",
    "kmer_frequency_matrix",
    "kmer_jaccard",
    "smith_waterman",
    "needleman_wunsch",
    "hamming_distance",
    "smith_waterman_trace",
    "load_splice_junctions",
]

from vkops import __version__  # noqa: F401  (the distribution owns the version)
