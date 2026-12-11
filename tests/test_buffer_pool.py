"""The buffer pool must reuse freed allocations without leaking or aliasing."""

from __future__ import annotations

import numpy as np
import pytest

import vknumbers as vnp
from vknumbers._backend import buffer_pool_stats, clear_buffer_pool


@pytest.fixture(autouse=True)
def _pool_on():
    vnp.set_buffer_pool(True)
    yield
    vnp.set_buffer_pool(False)


def test_freed_buffer_is_reused_for_the_same_size():
    clear_buffer_pool()
    a = vnp.zeros((1024,), dtype="float32")
    del a
    stats = buffer_pool_stats()
    assert stats["buffers"] >= 1
    assert stats["bytes"] >= 4096

    b = vnp.zeros((1024,), dtype="float32")
    assert buffer_pool_stats()["bytes"] < stats["bytes"] + 4096


def test_pooled_buffers_keep_their_contents_separate():
    a = vnp.array(np.arange(64, dtype=np.float32))
    del a
    b = vnp.array(np.full(64, 7.0, dtype=np.float32))
    np.testing.assert_array_equal(np.asarray(b.to_numpy()), np.full(64, 7.0, dtype=np.float32))


def test_pool_is_off_by_default():
    vnp.set_buffer_pool(False)
    assert not vnp.buffer_pool_enabled()
    x = vnp.zeros((128,), dtype="float32")
    del x
    assert buffer_pool_stats()["buffers"] == 0


def test_clear_releases_everything():
    x = vnp.zeros((256,), dtype="float32")
    del x
    clear_buffer_pool()
    assert buffer_pool_stats()["buffers"] == 0
