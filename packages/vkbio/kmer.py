"""vkbio.kmer: GPU k-mer encoding, counting, frequency matrices & Jaccard similarity.

Built directly on ``vknumbers.cub`` (LSD radix sort + stream compaction + run-length
encoding) so k-mer spectra on millions of base pairs stay 100% in Vulkan VRAM.
"""

from __future__ import annotations

import struct
from typing import Tuple, Union

import numpy as _np

import vknumbers as vnp
from vknumbers import cub as _cub
from vknumbers.cub import _WG, _fill_i32, _launch
from vknumbers.ndarray import ndarray

from .seq import INT_TO_BASE, encode_dna

__all__ = [
    "extract_kmers",
    "decode_kmer",
    "kmer_counts",
    "kmer_frequency_matrix",
    "kmer_jaccard",
]

_BID = "uint blk = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;"


def _groups(n: int) -> int:
    return (max(int(n), 1) + _WG - 1) // _WG


_GLSL_ENCODE_KMERS = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Seq {{ int seq[]; }};
layout(set = 0, binding = 1) writeonly buffer Out {{ int outp[]; }};
layout(set = 0, binding = 2) writeonly buffer Valid {{ int valid[]; }};
layout(push_constant) uniform PC {{ uint B; uint L; uint K; uint canonical; }} pc;
void main() {{
    {_BID}
    uint tid = blk * 256u + gl_LocalInvocationID.x;
    uint per_seq = pc.L - pc.K + 1u;
    uint total = pc.B * per_seq;
    if (tid >= total) return;
    uint b = tid / per_seq;
    uint pos = tid - b * per_seq;
    uint base_off = b * pc.L + pos;
    uint fwd = 0u;
    uint rev = 0u;
    int ok = 1;
    for (uint j = 0u; j < pc.K; ++j) {{
        int c = seq[base_off + j];
        if (c < 0 || c > 3) {{
            ok = 0;
            break;
        }}
        fwd = (fwd << 2u) | uint(c);
        if (pc.canonical == 1u) {{
            uint rc = uint(3 - c);
            rev |= (rc << (2u * j));
        }}
    }}
    outp[tid] = (ok == 1) ? int((pc.canonical == 1u) ? min(fwd, rev) : fwd) : -1;
    valid[tid] = ok;
}}
"""

_GLSL_KMER_FREQ_MATRIX = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Seq {{ int seq[]; }};
layout(set = 0, binding = 1) buffer Out {{ float outp[]; }};
layout(push_constant) uniform PC {{ uint B; uint L; uint K; uint n_bins; uint normalize; }} pc;
// One thread per sequence: computes exact k-mer counts/frequencies into [B, 4^K]
void main() {{
    {_BID}
    uint b = blk * 256u + gl_LocalInvocationID.x;
    if (b >= pc.B) return;
    uint row_off = b * pc.n_bins;
    for (uint j = 0u; j < pc.n_bins; ++j) outp[row_off + j] = 0.0;
    uint per_seq = pc.L - pc.K + 1u;
    uint base_off = b * pc.L;
    float total_valid = 0.0;
    for (uint p = 0u; p < per_seq; ++p) {{
        uint code = 0u;
        bool ok = true;
        for (uint j = 0u; j < pc.K; ++j) {{
            int c = seq[base_off + p + j];
            if (c < 0 || c > 3) {{ ok = false; break; }}
            code = (code << 2u) | uint(c);
        }}
        if (ok) {{
            outp[row_off + code] += 1.0;
            total_valid += 1.0;
        }}
    }}
    if (pc.normalize == 1u && total_valid > 0.0) {{
        float inv = 1.0 / total_valid;
        for (uint j = 0u; j < pc.n_bins; ++j) outp[row_off + j] *= inv;
    }}
}}
"""


def _as_encoded(seqs: Union[str, ndarray]) -> ndarray:
    if isinstance(seqs, str):
        return encode_dna(seqs)
    if isinstance(seqs, ndarray):
        return seqs.contiguous()
    if isinstance(seqs, (list, tuple)) and seqs and isinstance(seqs[0], str):
        return encode_dna(seqs)
    return vnp.asarray(seqs, dtype=_np.int32).contiguous()


def decode_kmer(code: int, k: int) -> str:
    """Decode a 2-bit packed integer k-mer code back into an ACGT string."""
    chars = []
    v = int(code)
    for _ in range(k):
        chars.append(INT_TO_BASE[v & 3])
        v >>= 2
    return "".join(reversed(chars))


def extract_kmers(seqs, k: int = 6, canonical: bool = False) -> ndarray:
    """Extract all valid 2-bit packed ``int32`` k-mers from DNA sequence(s) on GPU.

    Supports ``1 <= k <= 15`` (fits cleanly in non-negative 30-bit ``int32``).
    K-mers containing ambiguous ``N`` bases are filtered out via GPU stream compaction.
    """
    if not 1 <= k <= 15:
        raise ValueError(f"k must be in 1..15 for 2-bit int32 packing, got {k}")
    x = _as_encoded(seqs)
    B, L = (1, x.shape[0]) if x.ndim == 1 else (x.shape[0], x.shape[1])
    if B == 0 or L < k:
        return ndarray._empty_uninit((0,), _np.int32)
    total = B * (L - k + 1)
    codes = ndarray._empty_uninit((total,), _np.int32)
    valid = ndarray._empty_uninit((total,), _np.int32)
    _launch(
        "bio_kmers",
        _GLSL_ENCODE_KMERS,
        [x, codes, valid],
        struct.pack("<IIII", B, L, k, 1 if canonical else 0),
        _groups(total),
    )
    return _cub.select_flagged(codes, valid)


def kmer_counts(seqs, k: int = 6, canonical: bool = False) -> Tuple[ndarray, ndarray]:
    """Count exact k-mer frequencies on Vulkan GPU via ``cub.radix_sort`` + ``cub.run_length_encode``.

    Returns ``(unique_kmer_codes_i32, counts_i32)`` sorted by k-mer code.
    """
    kmers = extract_kmers(seqs, k=k, canonical=canonical)
    if kmers.size == 0:
        return kmers, ndarray._empty_uninit((0,), _np.int32)
    sorted_k = _cub.radix_sort(kmers)
    return _cub.run_length_encode(sorted_k)


def kmer_frequency_matrix(seqs, k: int = 3, normalize: bool = True) -> ndarray:
    """Build a dense ``(B, 4**k)`` float32 k-mer frequency feature matrix on Vulkan GPU.

    Ideal input for ``vkmodels`` classifiers (``LogisticRegression``, ``XGBClassifier``, ``PCA``).
    Supports ``1 <= k <= 6`` (4 to 4,096 features).
    """
    if not 1 <= k <= 6:
        raise ValueError(f"kmer_frequency_matrix supports 1 <= k <= 6 (4..4096 features), got {k}")
    x = _as_encoded(seqs)
    if x.ndim == 1:
        x = x.reshape(1, x.shape[0])
    B, L = x.shape
    n_bins = 1 << (2 * k)
    out = ndarray._empty_uninit((B, n_bins), _np.float32)
    if B > 0 and L >= k:
        _launch(
            "bio_kmer_mat",
            _GLSL_KMER_FREQ_MATRIX,
            [x, out],
            struct.pack("<IIIII", B, L, k, n_bins, 1 if normalize else 0),
            _groups(B),
        )
    elif B > 0:
        out = vnp.zeros((B, n_bins), dtype=_np.float32)
    return out


def kmer_jaccard(seq_a, seq_b, k: int = 8, canonical: bool = True) -> float:
    """Compute exact k-mer set Jaccard similarity ``|A ∩ B| / |A ∪ B|`` using GPU k-mer sets."""
    ua, _ = kmer_counts(seq_a, k=k, canonical=canonical)
    ub, _ = kmer_counts(seq_b, k=k, canonical=canonical)
    if ua.size == 0 and ub.size == 0:
        return 1.0
    if ua.size == 0 or ub.size == 0:
        return 0.0
    both = vnp.concatenate([ua, ub])
    _, cnts = _cub.run_length_encode(_cub.radix_sort(both))
    # Elements present in both sets appear with count == 2
    inter = int(vnp.sum(vnp.equal(cnts, 2).astype(_np.float32)).item())
    union = int(cnts.size)
    return float(inter) / float(union)
