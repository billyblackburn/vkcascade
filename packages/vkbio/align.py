"""vkbio.align: Clara Parabricks / cuAlign-style Vulkan GPU Sequence Alignment.

Pure-Vulkan SPIR-V batched dynamic programming kernels:
- ``smith_waterman``       — Batched local alignment (query batch vs. target batch or single motif/reference)
- ``needleman_wunsch``     — Batched global alignment
- ``hamming_distance``     — Batched GPU Hamming mismatch count
- ``smith_waterman_trace`` — Single-pair local alignment with full visual traceback strings
"""

from __future__ import annotations

import struct
from typing import Tuple, Union

import numpy as _np

import vknumbers as vnp
from vknumbers.cub import _WG, _launch
from vknumbers.ndarray import ndarray

from .seq import INT_TO_BASE, encode_dna

__all__ = [
    "smith_waterman",
    "needleman_wunsch",
    "hamming_distance",
    "smith_waterman_trace",
]

_BID = "uint blk = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;"
_MAX_DP_LEN = 256


def _groups(n: int) -> int:
    return (max(int(n), 1) + _WG - 1) // _WG


# Linear-gap Smith-Waterman (mode=0) & Needleman-Wunsch (mode=1) in pure GLSL 450.
# One thread per sequence pair (perfect for aligning 1,000 - 1,000,000 DNA reads in parallel!).
# Uses a compact O(Lt) DP row in private registers (Lt <= 256) -> 0 global scratch & 0 host copies.
_GLSL_ALIGN_BATCH = f"""#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer Q {{ int q[]; }};
layout(set = 0, binding = 1) readonly buffer T {{ int t[]; }};
layout(set = 0, binding = 2) writeonly buffer Scores {{ int scores[]; }};
layout(push_constant) uniform PC {{
    uint B;
    uint Lq;
    uint Lt;
    uint broadcast_t; // 1 = single target compared against all B queries
    int match_s;
    int mismatch_s;
    int gap_s;
    int mode;         // 0 = Smith-Waterman (local), 1 = Needleman-Wunsch (global)
}} pc;
void main() {{
    {_BID}
    uint b = blk * 64u + gl_LocalInvocationID.x;
    if (b >= pc.B) return;
    int row[{_MAX_DP_LEN + 1}];
    uint q_off = b * pc.Lq;
    uint t_off = (pc.broadcast_t == 1u) ? 0u : (b * pc.Lt);

    if (pc.mode == 0) {{
        for (uint j = 0u; j <= pc.Lt; ++j) row[j] = 0;
    }} else {{
        for (uint j = 0u; j <= pc.Lt; ++j) row[j] = int(j) * pc.gap_s;
    }}

    int best = 0;
    for (uint i = 1u; i <= pc.Lq; ++i) {{
        int qb = q[q_off + i - 1u];
        int prev_diag = row[0];
        row[0] = (pc.mode == 0) ? 0 : (int(i) * pc.gap_s);
        for (uint j = 1u; j <= pc.Lt; ++j) {{
            int tb = t[t_off + j - 1u];
            int sub = (qb == tb && qb < 4) ? pc.match_s : pc.mismatch_s;
            int diag = prev_diag + sub;
            int up = row[j] + pc.gap_s;
            int left = row[j - 1u] + pc.gap_s;
            int val = max(diag, max(up, left));
            if (pc.mode == 0) {{
                val = max(0, val);
                if (val > best) best = val;
            }}
            prev_diag = row[j];
            row[j] = val;
        }}
    }}
    scores[b] = (pc.mode == 0) ? best : row[pc.Lt];
}}
"""

_GLSL_HAMMING = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Q {{ int q[]; }};
layout(set = 0, binding = 1) readonly buffer T {{ int t[]; }};
layout(set = 0, binding = 2) writeonly buffer Out {{ int outp[]; }};
layout(push_constant) uniform PC {{ uint B; uint L; uint broadcast_t; }} pc;
void main() {{
    {_BID}
    uint b = blk * 256u + gl_LocalInvocationID.x;
    if (b >= pc.B) return;
    uint q_off = b * pc.L;
    uint t_off = (pc.broadcast_t == 1u) ? 0u : (b * pc.L);
    int dist = 0;
    for (uint i = 0u; i < pc.L; ++i) {{
        if (q[q_off + i] != t[t_off + i]) dist += 1;
    }}
    outp[b] = dist;
}}
"""


def _prep_seqs(x) -> Tuple[ndarray, int, int, bool]:
    if isinstance(x, str):
        arr = encode_dna(x)
    elif isinstance(x, ndarray):
        arr = x.contiguous()
    elif isinstance(x, (list, tuple)) and x and isinstance(x[0], str):
        arr = encode_dna(x)
    else:
        arr = vnp.asarray(x, dtype=_np.int32).contiguous()
    if arr.ndim == 1:
        return arr, 1, arr.shape[0], True
    return arr, arr.shape[0], arr.shape[1], False


def _run_align(
    queries,
    targets,
    mode: int,
    match: int = 2,
    mismatch: int = -1,
    gap: int = -2,
) -> ndarray:
    q, Bq, Lq, q1d = _prep_seqs(queries)
    t, Bt, Lt, t1d = _prep_seqs(targets)
    if Lt > _MAX_DP_LEN:
        raise ValueError(f"Batched GPU alignment supports target length <= {_MAX_DP_LEN}, got {Lt}")
    broadcast_t = 1 if (Bt == 1 and Bq >= 1) else 0
    if not broadcast_t and Bq != Bt:
        raise ValueError(f"Batch sizes must match or target must be a single sequence ({Bq} vs {Bt})")
    out = ndarray._empty_uninit((Bq,), _np.int32)
    if Bq > 0:
        pc = struct.pack("<IIIIiiii", Bq, Lq, Lt, broadcast_t, int(match), int(mismatch), int(gap), int(mode))
        _launch("bio_align", _GLSL_ALIGN_BATCH, [q, t, out], pc, (Bq + 63) // 64)
    return out[0] if (q1d and t1d) else out


def smith_waterman(
    queries,
    targets,
    match: int = 2,
    mismatch: int = -1,
    gap: int = -2,
) -> ndarray:
    """Batched Smith-Waterman local DNA alignment on Vulkan GPU (zero host copies).

    ``queries`` can be ``(B, Lq)`` or ``(Lq,)``; ``targets`` can be ``(B, Lt)`` (paired)
    or a single reference/motif ``(Lt,)`` broadcast across all ``B`` queries.
    Returns ``int32`` GPU array of optimal local alignment scores.
    """
    return _run_align(queries, targets, mode=0, match=match, mismatch=mismatch, gap=gap)


def needleman_wunsch(
    queries,
    targets,
    match: int = 2,
    mismatch: int = -1,
    gap: int = -2,
) -> ndarray:
    """Batched Needleman-Wunsch global DNA alignment on Vulkan GPU (zero host copies)."""
    return _run_align(queries, targets, mode=1, match=match, mismatch=mismatch, gap=gap)


def hamming_distance(queries, targets) -> ndarray:
    """Batched GPU Hamming mismatch count between equal-length DNA sequences."""
    q, Bq, Lq, q1d = _prep_seqs(queries)
    t, Bt, Lt, t1d = _prep_seqs(targets)
    if Lq != Lt:
        raise ValueError(f"Hamming distance requires equal lengths ({Lq} vs {Lt})")
    broadcast_t = 1 if (Bt == 1 and Bq >= 1) else 0
    if not broadcast_t and Bq != Bt:
        raise ValueError(f"Batch sizes must match or target must be a single sequence ({Bq} vs {Bt})")
    out = ndarray._empty_uninit((Bq,), _np.int32)
    if Bq > 0:
        _launch("bio_hamming", _GLSL_HAMMING, [q, t, out], struct.pack("<III", Bq, Lq, broadcast_t), _groups(Bq))
    return out[0] if (q1d and t1d) else out


def smith_waterman_trace(
    query: str,
    target: str,
    match: int = 2,
    mismatch: int = -1,
    gap: int = -2,
) -> Tuple[int, str, str, int, int]:
    """Single-pair Smith-Waterman local alignment with full traceback for display.

    Returns ``(best_score, aligned_query, aligned_target, query_start, target_start)``.
    """
    q = query.upper()
    t = target.upper()
    m, n = len(q), len(t)
    H = _np.zeros((m + 1, n + 1), dtype=_np.int32)
    best_score, best_i, best_j = 0, 0, 0
    for i in range(1, m + 1):
        qi = q[i - 1]
        for j in range(1, n + 1):
            sub = match if (qi == t[j - 1] and qi in "ACGT") else mismatch
            val = max(0, int(H[i - 1, j - 1]) + sub, int(H[i - 1, j]) + gap, int(H[i, j - 1]) + gap)
            H[i, j] = val
            if val > best_score:
                best_score, best_i, best_j = val, i, j
    aq, at = [], []
    i, j = best_i, best_j
    while i > 0 and j > 0 and H[i, j] > 0:
        cur = int(H[i, j])
        sub = match if (q[i - 1] == t[j - 1] and q[i - 1] in "ACGT") else mismatch
        if cur == int(H[i - 1, j - 1]) + sub:
            aq.append(q[i - 1])
            at.append(t[j - 1])
            i -= 1
            j -= 1
        elif cur == int(H[i - 1, j]) + gap:
            aq.append(q[i - 1])
            at.append("-")
            i -= 1
        else:
            aq.append("-")
            at.append(t[j - 1])
            j -= 1
    return best_score, "".join(reversed(aq)), "".join(reversed(at)), i, j
