#!/usr/bin/env python3
"""Retag a ctypes-only wheel to py3-none-<platform>.

Native libs do not use the CPython C-API, so one wheel covers Python 3.10-3.13.
"""

from __future__ import annotations

import base64
import hashlib
import sys
import zipfile
from pathlib import Path


def retag(src: Path, dest_dir: Path) -> Path:
    stem = src.name[: -len(".whl")]
    parts = stem.split("-")
    if len(parts) < 5:
        raise SystemExit(f"unexpected wheel name: {src.name}")
    platform = parts[-1]
    old_tag = "-".join(parts[2:])
    new_tag = f"py3-none-{platform}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst = dest_dir / f"{parts[0]}-{parts[1]}-{new_tag}.whl"
    if src.resolve() == dst.resolve() and old_tag == new_tag:
        print("already retagged:", dst)
        return dst

    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(
        dst, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        records: list[str] = []
        record_name = None
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith(".dist-info/RECORD"):
                record_name = item.filename
                continue
            if item.filename.endswith(".dist-info/WHEEL"):
                text = data.decode("utf-8")
                if f"Tag: {old_tag}" in text:
                    text = text.replace(f"Tag: {old_tag}", f"Tag: {new_tag}")
                elif "Tag: py3-none-" not in text:
                    text = text.replace(f"Tag: {parts[2]}-{parts[3]}-{platform}", f"Tag: {new_tag}")
                data = text.encode("utf-8")
            zout.writestr(item, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            records.append(f"{item.filename},sha256={digest},{len(data)}")
        if record_name is None:
            raise SystemExit(f"{src} has no RECORD")
        records.append(f"{record_name},,")
        zout.writestr(record_name, ("\n".join(records) + "\n").encode("utf-8"))

    if src.resolve() != dst.resolve():
        src.unlink()
    print("universal wheel:", dst.name)
    return dst


def main() -> int:
    src_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
    dest_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "wheelhouse")
    wheels = sorted(src_dir.glob("*.whl"))
    if not wheels:
        raise SystemExit(f"no wheels in {src_dir}")
    for wheel in wheels:
        retag(wheel, dest_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
