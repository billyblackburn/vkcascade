"""vkfs: a tiny VRAM filesystem.

One device buffer holds a fixed inode table and a byte-addressed slab. File
contents never leave the card: `cat` copies bytes from the slab straight into
terminal cells with a kernel.

Layout (uint32 words):
  [0 .. MAX_INODES*INODE_WORDS)          inode table
  [SLAB_WORD .. FS_WORDS)                data slab

Inode (INODE_WORDS words):
  0 used, 1 size_bytes, 2 data_word, 3..8 name (24 bytes), 9..11 reserved
"""
from __future__ import annotations

import numpy as np

import vknumbers as vnp
from vknumbers import global_id_x

FS_WORDS = 1 << 18          # 1 MB
INODE_WORDS = 12
MAX_INODES = 32
SLAB_WORD = MAX_INODES * INODE_WORDS
NAME_WORDS = 6


def _pack_name(name: str):
    raw = name.encode("ascii", "replace")[: NAME_WORDS * 4]
    raw = raw + b"\0" * (NAME_WORDS * 4 - len(raw))
    return np.frombuffer(raw, dtype=np.uint32).astype(np.int32)


def _unpack_name(words):
    raw = np.asarray(words, dtype=np.uint32).tobytes()
    return raw.split(b"\0")[0].decode("ascii", "replace")


@vnp.kernel(local_size=(1, 1, 1))
def fs_write(fs: "uint32_buf", cursor: "int32_buf", name: "int32_buf",
             nwords: int, data: "int32_buf", dwords: int, nbytes: int):
    found = -1
    i = 0
    while i < 32:
        if found < 0:
            if fs[i * 12] == 0:
                found = i
        i = i + 1
    if found >= 0:
        base = found * 12
        off = cursor[0]
        fs[base] = 1
        fs[base + 1] = nbytes
        fs[base + 2] = off
        k = 0
        while k < nwords:
            fs[base + 3 + k] = name[k]
            k = k + 1
        k = 0
        while k < dwords:
            fs[off + k] = data[k]
            k = k + 1
        cursor[0] = off + dwords
    else:
        cursor[0] = -1


@vnp.kernel(local_size=(1, 1, 1))
def fs_save_cells(fs: "uint32_buf", cursor: "int32_buf", ring: "uint32_buf",
                  idx: int, first: int, nlines: int, cols: int, ring_rows: int):
    off = cursor[0]
    max_words = (nlines * cols + 3) // 4
    i = 0
    while i < max_words:
        fs[off + i] = 0
        i = i + 1
    pos = 0
    r = 0
    while r < nlines:
        row = (first + r) % ring_rows
        last = cols - 1
        keep = 1
        while last >= 0 and keep == 1:
            ch = ring[row * cols + last] & 255
            if ch != 32:
                keep = 0
            else:
                last = last - 1
        c = 0
        while c <= last:
            ch2 = ring[row * cols + c] & 255
            w = off + (pos >> 2)
            sh = (pos & 3) * 8
            fs[w] = fs[w] | (uint32(ch2) << sh)
            pos = pos + 1
            c = c + 1
        if r < nlines - 1:
            w2 = off + (pos >> 2)
            sh2 = (pos & 3) * 8
            fs[w2] = fs[w2] | (uint32(10) << sh2)
            pos = pos + 1
        r = r + 1
    base = idx * 12
    fs[base + 1] = pos
    fs[base + 2] = off
    cursor[0] = off + (pos + 3) // 4


@vnp.kernel(local_size=(1, 1, 1))
def fs_rm(fs: "uint32_buf", idx: int):
    fs[idx * 12] = 0


@vnp.kernel(local_size=(1, 1, 1))
def fs_cat(fs: "uint32_buf", ring: "uint32_buf", row0: int, rows_avail: int,
           ring_rows: int, cols: int, off: int, nbytes: int,
           fg: int, bg: int, used: "int32_buf"):
    i = 0
    r = 0
    c = 0
    while i < nbytes:
        if r < rows_avail:
            word = fs[off + i // 4]
            ch = (word >> ((i % 4) * 8)) & 255
            if ch == 10:
                r = r + 1
                c = 0
            else:
                ring[((row0 + r) % ring_rows) * cols + c] = ch | (fg << 8) | (bg << 12)
                c = c + 1
                if c >= cols:
                    c = 0
                    r = r + 1
        i = i + 1
    used[0] = r + 1


class VKFS:
    def __init__(self):
        self.fs = vnp.zeros((FS_WORDS,), dtype="uint32")
        self.cursor = vnp.zeros((1,), dtype="int32")
        self.cursor[0] = SLAB_WORD
        vnp.flush()

    # -- metadata ---------------------------------------------------
    def table(self):
        words = self.fs[: MAX_INODES * INODE_WORDS].to_numpy()
        out = []
        for idx in range(MAX_INODES):
            base = idx * INODE_WORDS
            if int(words[base]) == 0:
                continue
            out.append({
                "idx": idx,
                "name": _unpack_name(words[base + 3: base + 3 + NAME_WORDS]),
                "size": int(words[base + 1]),
                "off": int(words[base + 2]),
            })
        return out

    def find(self, name: str):
        for entry in self.table():
            if entry["name"] == name:
                return entry
        return None

    # -- operations -------------------------------------------------
    def write(self, name: str, text: str) -> bool:
        raw = text.encode("ascii", "replace")
        padded = raw + b"\0" * ((4 - len(raw) % 4) % 4)
        data = np.frombuffer(padded, dtype=np.int32) if padded else np.zeros((0,), np.int32)
        name_words = _pack_name(name)
        fs_write[1](self.fs, self.cursor, vnp.array(name_words), NAME_WORDS,
                    vnp.array(data), len(data), len(raw))
        vnp.flush()
        ok = int(self.cursor.to_numpy()[0]) >= 0
        if not ok:
            self.cursor[0] = SLAB_WORD
        return ok

    def save_cells(self, term, name: str, first: int, nlines: int) -> bool:
        entry = self.find(name)
        if not entry:
            return False
        fs_save_cells[1](self.fs, self.cursor, term.ring, entry["idx"], int(first),
                         int(nlines), term.cols, 256)
        vnp.flush()
        return True

    def rm(self, name: str) -> bool:
        entry = self.find(name)
        if not entry:
            return False
        fs_rm[1](self.fs, entry["idx"])
        vnp.flush()
        return True

    def cat_into(self, term, name: str) -> bool:
        entry = self.find(name)
        if not entry:
            return False
        used = vnp.zeros((1,), dtype="int32")
        row = term.head % 256
        fs_cat[1](self.fs, term.ring, row, term.rows - 1, 256, term.cols,
                  entry["off"], entry["size"], 7, 0, used)
        vnp.flush()
        term.head += max(1, int(used.to_numpy()[0]))
        return True

    def save(self, path: str) -> None:
        np.savez(path, fs=self.fs.to_numpy(), cursor=self.cursor.to_numpy())

    def load(self, path: str) -> bool:
        try:
            data = np.load(path)
        except OSError:
            return False
        words = data["fs"]
        if words.size != FS_WORDS:
            return False
        self.fs = vnp.array(words.astype(np.uint32))
        self.cursor = vnp.array(data["cursor"].astype(np.int32))
        vnp.flush()
        return True
