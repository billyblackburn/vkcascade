"""vkbio.datasets: Real molecular biology benchmark loaders (UCI Primate Splice-Junction DNA)."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as _np

__all__ = ["load_splice_junctions"]

_UCI_SPLICE_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "molecular-biology/splice-junction-gene-sequences/splice.data"
)

_CLASS_MAP = {"EI": 0, "IE": 1, "N": 2}
_CLASS_NAMES = ["EI (Exon-Intron Donor)", "IE (Intron-Exon Acceptor)", "N (Neither)"]


def _fallback_splice_dataset(n_samples: int = 3000, seed: int = 42) -> Tuple[List[str], _np.ndarray, List[str]]:
    """Deterministic biologically realistic fallback if offline (canonical GT donor & AG acceptor motifs)."""
    rng = _np.random.default_rng(seed)
    bases = _np.array(list("ACGT"))
    seqs: List[str] = []
    labels = _np.zeros(n_samples, dtype=_np.int32)
    # Canonical primate splice-site PWMs centered at index 28..35
    ei_consensus = "CAGGTAAGT"  # Exon-Intron donor (invariant GT at 30-31)
    ie_consensus = "TTTTTTCCAG"  # Polypyrimidine tract + invariant AG acceptor at 28-29
    for idx in range(n_samples):
        cls = idx % 3
        labels[idx] = cls
        arr = rng.choice(bases, size=60, p=[0.24, 0.26, 0.26, 0.24])
        if cls == 0:
            for k, ch in enumerate(ei_consensus):
                if k in (3, 4) or rng.random() < 0.78:
                    arr[27 + k] = ch
        elif cls == 1:
            for k, ch in enumerate(ie_consensus):
                if k in (8, 9) or rng.random() < 0.72:
                    arr[20 + k] = ch
            # Secondary G bias at +1
            if rng.random() < 0.55:
                arr[30] = "G"
        seqs.append("".join(arr.tolist()))
    return seqs, labels, list(_CLASS_NAMES)


def load_splice_junctions(cache_dir: Optional[Union[str, Path]] = None) -> Tuple[List[str], _np.ndarray, List[str]]:
    """Load the real UCI Primate Splice-Junction Gene Sequences dataset (3,190 × 60 bp DNA).

    Classes:
      - ``0``: ``EI`` (Exon → Intron donor boundary, canonical ``GT`` motif)
      - ``1``: ``IE`` (Intron → Exon acceptor boundary, canonical ``AG`` motif)
      - ``2``: ``N``  (Neither splice boundary)

    Downloads and caches ``splice.data`` locally; falls back to a deterministic
    biological splice-site generator if offline.
    """
    cdir = Path(cache_dir) if cache_dir is not None else (Path.home() / ".cache" / "vkbio")
    cdir.mkdir(parents=True, exist_ok=True)
    fpath = cdir / "splice.data"

    if not fpath.is_file():
        try:
            urllib.request.urlretrieve(_UCI_SPLICE_URL, fpath)
        except Exception:
            return _fallback_splice_dataset()

    seqs: List[str] = []
    labels: List[int] = []
    try:
        with open(fpath, "r", encoding="utf-8") as fh:
            for line in fh:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3:
                    continue
                cls_str, _, seq = parts[0], parts[1], parts[2].upper()
                if cls_str in _CLASS_MAP and len(seq) == 60:
                    # Normalize IUPAC ambiguity codes (D, N, S, R) -> N
                    clean = "".join(c if c in "ACGT" else "N" for c in seq)
                    seqs.append(clean)
                    labels.append(_CLASS_MAP[cls_str])
    except Exception:
        return _fallback_splice_dataset()

    if len(seqs) < 100:
        return _fallback_splice_dataset()
    return seqs, _np.asarray(labels, dtype=_np.int32), list(_CLASS_NAMES)
