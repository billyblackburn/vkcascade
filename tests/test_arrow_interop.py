"""Apache Arrow interop: the PyCapsule protocol, zero-copy views and imports.

The zero-copy paths need either host-visible device memory (UMA / ReBAR) or
VK_EXT_external_memory_host. Both are probed at runtime, and the tests skip on
hardware that offers neither (for example Lavapipe in CI).
"""

from __future__ import annotations

import gc

import numpy as np
import pytest

import vknumpy as vnp

pa = pytest.importorskip("pyarrow")

from vknumpy import global_id_x  # noqa: E402


@pytest.fixture(scope="module")
def add_ten():
    """Compiled lazily: importing this module must not initialise the GPU."""

    @vnp.kernel(local_size=64)
    def _add_ten(out: "f32", n: int):
        i = global_id_x()
        if i < n:
            out[i] = out[i] + 10.0

    return _add_ten


def _host_visible() -> bool:
    try:
        return bool(vnp.arange(4, dtype=np.float32)._buf.is_host_visible)
    except Exception:
        return False


def _import_alignment() -> int:
    try:
        return int(vnp.host_import_alignment())
    except Exception:
        return 0


needs_host_memory = pytest.mark.skipif(
    not _host_visible(),
    reason="device memory is not host-visible; zero-copy views need UMA or ReBAR",
)
needs_host_import = pytest.mark.skipif(
    _import_alignment() <= 0,
    reason="driver lacks VK_EXT_external_memory_host",
)


# ----------------------------------------------------------------------
# Export: GPU memory as a host view / Arrow array
# ----------------------------------------------------------------------


@needs_host_memory
def test_numpy_view_aliases_device_memory(add_ten):
    x = vnp.arange(16, dtype=np.float32)
    view = x.numpy_view()

    view[0] = 99.0
    np.testing.assert_array_equal(x.to_numpy()[:2], np.array([99.0, 1.0], dtype=np.float32))

    add_ten[1](x, x.size)
    vnp.flush()
    assert view[0] == 109.0


@needs_host_memory
def test_numpy_view_keeps_owner_alive():
    x = vnp.arange(8, dtype=np.float32)
    view = x.numpy_view()
    del x
    gc.collect()
    # The view holds a reference, so the VkBuffer must not have been freed.
    assert view[3] == 3.0


@needs_host_memory
def test_arrow_export_is_zero_copy(add_ten):
    x = vnp.arange(8, dtype=np.float32)
    arr = vnp.to_arrow(x, zero_copy=True)

    assert arr.to_pylist() == [float(i) for i in range(8)]

    add_ten[1](x, x.size)
    vnp.flush()
    # No copy happened: the Arrow array sees the kernel's write.
    assert arr.to_pylist()[0] == 10.0


@needs_host_memory
def test_arrow_capsule_protocol_in_pa_table(add_ten):
    x = vnp.arange(4, dtype=np.float32)
    table = pa.table({"x": x})

    assert table.column("x").to_pylist() == [0.0, 1.0, 2.0, 3.0]

    add_ten[1](x, x.size)
    vnp.flush()
    assert table.column("x").to_pylist()[0] == 10.0


# ----------------------------------------------------------------------
# Import: Arrow memory used in place by Vulkan
# ----------------------------------------------------------------------


@needs_host_import
def test_from_arrow_zero_copy_roundtrip(add_ten):
    host = vnp.HostBuffer(64)
    source = host.numpy((16,), np.float32)
    source[:] = np.arange(16, dtype=np.float32)

    arr = host.arrow(pa.float32(), 16)
    gpu = vnp.from_arrow(arr, zero_copy=True)

    assert gpu.dtype == np.float32
    np.testing.assert_array_equal(gpu.to_numpy(), np.arange(16, dtype=np.float32))

    add_ten[1](gpu, 16)
    vnp.flush()
    # The Arrow buffer aliases the Vulkan buffer, so it sees the write.
    assert arr.to_pylist()[0] == 10.0


@needs_host_import
def test_from_arrow_zero_copy_handles_slices():
    host = vnp.HostBuffer(64)
    source = host.numpy((32,), np.float32)
    source[:] = np.arange(32, dtype=np.float32)

    full = host.arrow(pa.float32(), 32)
    sliced = full.slice(16)          # byte offset 64, still 4 KiB-aligned
    gpu = vnp.from_arrow(sliced, zero_copy=True)

    np.testing.assert_array_equal(gpu.to_numpy(), np.arange(16, 32, dtype=np.float32))


@needs_host_import
def test_from_arrow_zero_copy_rejects_misaligned_buffer():
    arr = pa.array([1.0, 2.0, 3.0], type=pa.float32())
    with pytest.raises(ValueError, match="multiples of"):
        vnp.from_arrow(arr, zero_copy=True)


def test_from_arrow_default_still_copies_and_downcasts():
    raw = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    arr = pa.Array.from_buffers(pa.float64(), 3, [None, pa.py_buffer(raw)])
    gpu = vnp.from_arrow(arr)

    assert gpu.dtype == np.float32
    np.testing.assert_array_equal(gpu.to_numpy(), np.array([1.0, 2.0, 3.0], dtype=np.float32))

    # Not aliased: editing the Arrow buffer after the copy changes nothing on GPU.
    raw[0] = 99.0
    assert gpu.to_numpy()[0] == 1.0


def test_to_arrow_default_roundtrip():
    x = vnp.arange(5, dtype=np.float32)
    arr = vnp.to_arrow(x)
    assert arr.to_pylist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_from_arrow_strings_factorize():
    arr = pa.array(["a", "b", "a"])
    codes, categories = vnp.from_arrow(arr)
    np.testing.assert_array_equal(codes.to_numpy(), np.array([0, 1, 0], dtype=np.int32))
    assert list(categories) == ["a", "b"]
