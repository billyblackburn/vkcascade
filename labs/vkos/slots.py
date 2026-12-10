"""TensorSlot: a named registry of VRAM tensors with a device-side table."""
from __future__ import annotations

import numpy as np

import vknumbers as vnp

SLOT_MAX = 16
SLOT_WORDS = 12


def _name_words(name: str):
    raw = name.encode("ascii", "replace")[:24].ljust(24, b"\0")
    return np.frombuffer(raw, dtype=np.int32)


@vnp.kernel(local_size=(1, 1, 1))
def slot_set(meta: "uint32_buf", name: "int32_buf", idx: int, kind: int,
             rows: int, cols: int):
    base = idx * 12
    meta[base] = 1
    meta[base + 1] = kind
    meta[base + 2] = rows
    meta[base + 3] = cols
    k = 0
    while k < 6:
        meta[base + 4 + k] = name[k]
        k = k + 1


class Slots:
    def __init__(self):
        self.meta = vnp.zeros((SLOT_MAX * SLOT_WORDS,), dtype="uint32")
        self.items = {}

    def add(self, name: str, arr, kind: int = 1) -> bool:
        idx = -1
        for i in range(SLOT_MAX):
            if i not in self.items:
                idx = i
                break
        if idx < 0:
            return False
        rows = int(arr.shape[0]) if arr.ndim >= 1 else 1
        cols = int(arr.shape[1]) if arr.ndim >= 2 else 1
        slot_set[1](self.meta, vnp.array(_name_words(name)), idx, kind, rows, cols)
        vnp.flush()
        self.items[idx] = {"name": name, "arr": arr, "kind": kind,
                           "rows": rows, "cols": cols}
        return True

    def table(self):
        words = self.meta.to_numpy()
        out = []
        for i in range(SLOT_MAX):
            base = i * SLOT_WORDS
            if int(words[base]) == 0:
                continue
            raw = words[base + 4: base + 10].astype(np.uint32).tobytes()
            name = raw.split(b"\0")[0].decode("ascii", "replace")
            out.append({"idx": i, "name": name, "kind": int(words[base + 1]),
                        "rows": int(words[base + 2]), "cols": int(words[base + 3])})
        return out

    def get(self, name: str):
        for entry in self.items.values():
            if entry["name"] == name:
                return entry
        return None

    def remove(self, name: str) -> bool:
        for idx, entry in list(self.items.items()):
            if entry["name"] == name:
                del self.items[idx]
                return True
        return False
