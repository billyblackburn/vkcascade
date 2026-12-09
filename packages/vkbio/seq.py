"""vkbio.seq: Zero-copy Vulkan GPU DNA sequence encoding, reverse complement, GC content & one-hot."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import numpy as _np

import vknumbers as vnp
from vknumbers.cub import _WG, _launch
from vknumbers.ndarray import ndarray

__all__ = [
    "BASE_TO_INT",
    "INT_TO_BASE",
    "encode_dna",
    "decode_dna",
    "reverse_complement",
    "gc_content",
    "one_hot_dna",
    "read_fasta",
    "write_fasta",
]

BASE_TO_INT = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
INT_TO_BASE = "ACGTN"

# Fast ASCII lookup table (256 -> int32 in {0,1,2,3,4})
_ASCII_LUT = _np.full(256, 4, dtype=_np.int32)
for _ch, _code in (("A", 0), ("a", 0), ("C", 1), ("c", 1), ("G", 2), ("g", 2), ("T", 3), ("t", 3), ("U", 3), ("u", 3)):
    _ASCII_LUT[ord(_ch)] = _code

_BID = "uint blk = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;"


def _groups(n: int) -> int:
    return (max(int(n), 1) + _WG - 1) // _WG


_GLSL_REVCOMP = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In {{ int inp[]; }};
layout(set = 0, binding = 1) writeonly buffer Out {{ int outp[]; }};
layout(push_constant) uniform PC {{ uint B; uint L; }} pc;
void main() {{
    {_BID}
    uint tid = blk * 256u + gl_LocalInvocationID.x;
    uint total = pc.B * pc.L;
    if (tid >= total) return;
    uint b = tid / pc.L;
    uint pos = tid - b * pc.L;
    int base = inp[b * pc.L + (pc.L - 1u - pos)];
    // A(0)<->T(3), C(1)<->G(2), N(4)->N(4)
    outp[tid] = (base >= 0 && base <= 3) ? (3 - base) : 4;
}}
"""

_GLSL_GC_CONTENT = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In {{ int inp[]; }};
layout(set = 0, binding = 1) writeonly buffer Out {{ float outp[]; }};
layout(push_constant) uniform PC {{ uint B; uint L; }} pc;
void main() {{
    {_BID}
    uint b = blk * 256u + gl_LocalInvocationID.x;
    if (b >= pc.B) return;
    uint gc = 0u;
    uint valid = 0u;
    uint base_off = b * pc.L;
    for (uint i = 0u; i < pc.L; ++i) {{
        int c = inp[base_off + i];
        if (c == 1 || c == 2) gc += 1u;
        if (c >= 0 && c <= 3) valid += 1u;
    }}
    outp[b] = (valid > 0u) ? (float(gc) / float(valid)) : 0.0;
}}
"""

_GLSL_ONE_HOT = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In {{ int inp[]; }};
layout(set = 0, binding = 1) writeonly buffer Out {{ float outp[]; }};
layout(push_constant) uniform PC {{ uint B; uint L; }} pc;
// Writes [B, 4, L] row-major float32 (channel-first for Conv1d / DeepBind CNNs)
void main() {{
    {_BID}
    uint tid = blk * 256u + gl_LocalInvocationID.x;
    uint total = pc.B * pc.L;
    if (tid >= total) return;
    uint b = tid / pc.L;
    uint pos = tid - b * pc.L;
    int c = inp[tid];
    uint base_out = b * 4u * pc.L + pos;
    outp[base_out + 0u * pc.L] = (c == 0) ? 1.0 : 0.0;
    outp[base_out + 1u * pc.L] = (c == 1) ? 1.0 : 0.0;
    outp[base_out + 2u * pc.L] = (c == 2) ? 1.0 : 0.0;
    outp[base_out + 3u * pc.L] = (c == 3) ? 1.0 : 0.0;
}}
"""


def encode_dna(seqs: Union[str, Sequence[str]]) -> ndarray:
    """Encode a DNA string ``'ACGT...'`` or batch of equal-length strings into an ``int32`` GPU array.

    Mapping: ``A=0, C=1, G=2, T/U=3, N/other=4``.
    Returns shape ``(L,)`` for a single string or ``(B, L)`` for a list/sequence of strings.
    """
    if isinstance(seqs, str):
        raw = _np.frombuffer(seqs.encode("ascii", errors="replace"), dtype=_np.uint8)
        return vnp.asarray(_ASCII_LUT[raw], dtype=_np.int32)
    seq_list = list(seqs)
    if not seq_list:
        return ndarray._empty_uninit((0, 0), _np.int32)
    L = len(seq_list[0])
    if any(len(s) != L for s in seq_list):
        raise ValueError("All DNA sequences in a batch must have the same length (pad with 'N' if needed)")
    joined = "".join(seq_list).encode("ascii", errors="replace")
    raw = _np.frombuffer(joined, dtype=_np.uint8).reshape(len(seq_list), L)
    return vnp.asarray(_ASCII_LUT[raw], dtype=_np.int32)


def decode_dna(encoded: ndarray) -> Union[str, List[str]]:
    """Decode an ``int32`` GPU DNA array of shape ``(L,)`` or ``(B, L)`` back to ASCII string(s)."""
    arr = encoded.to_numpy() if isinstance(encoded, ndarray) else _np.asarray(encoded)
    lut = _np.frombuffer(INT_TO_BASE.encode("ascii"), dtype=_np.uint8)
    clipped = _np.clip(arr.astype(_np.int32), 0, 4)
    if clipped.ndim == 1:
        return lut[clipped].tobytes().decode("ascii")
    return [lut[row].tobytes().decode("ascii") for row in clipped]


def reverse_complement(encoded: ndarray) -> ndarray:
    """Compute the DNA reverse complement on Vulkan GPU (zero host copies).

    Accepts ``(L,)`` or ``(B, L)`` ``int32`` GPU arrays (``A<->T, C<->G, N->N``).
    """
    x = vnp.asarray(encoded, dtype=_np.int32).contiguous()
    squeeze = x.ndim == 1
    B, L = (1, x.shape[0]) if squeeze else (x.shape[0], x.shape[1])
    out = ndarray._empty_uninit((L,) if squeeze else (B, L), _np.int32)
    if B * L > 0:
        _launch("bio_revcomp", _GLSL_REVCOMP, [x, out], struct.pack("<II", B, L), _groups(B * L))
    return out


def gc_content(encoded: ndarray) -> ndarray:
    """Compute per-sequence GC fraction in ``[0, 1]`` on Vulkan GPU (ignores ``N`` bases)."""
    x = vnp.asarray(encoded, dtype=_np.int32).contiguous()
    squeeze = x.ndim == 1
    B, L = (1, x.shape[0]) if squeeze else (x.shape[0], x.shape[1])
    out = ndarray._empty_uninit((B,), _np.float32)
    if B > 0:
        _launch("bio_gc", _GLSL_GC_CONTENT, [x, out], struct.pack("<II", B, L), _groups(B))
    return out[0] if squeeze else out


def one_hot_dna(encoded: ndarray) -> ndarray:
    """One-hot encode ``(B, L)`` or ``(L,)`` DNA bases into ``(B, 4, L)`` ``float32`` on Vulkan GPU.

    Channel order is ``[A, C, G, T]`` (ambiguous ``N`` bases map to all-zeros),
    directly matching ``vktensors.nn.Conv1d`` input layout ``(N, C_in=4, L)``.
    """
    x = vnp.asarray(encoded, dtype=_np.int32).contiguous()
    squeeze = x.ndim == 1
    B, L = (1, x.shape[0]) if squeeze else (x.shape[0], x.shape[1])
    out = ndarray._empty_uninit((4, L) if squeeze else (B, 4, L), _np.float32)
    if B * L > 0:
        _launch("bio_onehot", _GLSL_ONE_HOT, [x, out], struct.pack("<II", B, L), _groups(B * L))
    return out


def read_fasta(path: Union[str, Path]) -> List[Tuple[str, str]]:
    """Read a FASTA file into a list of ``(header, sequence)`` tuples."""
    records: List[Tuple[str, str]] = []
    header = None
    chunks: List[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks).upper()))
                header = s[1:].strip()
                chunks = []
            else:
                chunks.append(s)
    if header is not None:
        records.append((header, "".join(chunks).upper()))
    return records


def write_fasta(path: Union[str, Path], records: Sequence[Tuple[str, str]], width: int = 80) -> None:
    """Write ``(header, sequence)`` records to a FASTA file."""
    with open(path, "w", encoding="utf-8") as fh:
        for header, seq in records:
            fh.write(f">{header}\n")
            for i in range(0, len(seq), width):
                fh.write(seq[i : i + width] + "\n")
