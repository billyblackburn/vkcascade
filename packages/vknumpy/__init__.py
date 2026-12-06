"""vknumpy: NumPy drop-in accelerated by llama.cpp's ggml-vulkan GEMM & BLAS."""

from __future__ import annotations

import numpy as _np

# Dtypes & constants matching NumPy namespace
float16 = _np.float16
float32 = _np.float32
float64 = _np.float64
int8 = _np.int8
int16 = _np.int16
int32 = _np.int32
int64 = _np.int64
uint8 = _np.uint8
bool_ = _np.bool_
dtype = _np.dtype

pi = _np.pi
e = _np.e
inf = _np.inf
nan = _np.nan
newaxis = None

# Core ndarray & submodules
from .ndarray import ndarray
from . import linalg
from . import cub
from . import random
from .device import (
    current_device,
    device_count,
    device_info,
    device_name,
    empty_cache,
    is_vulkan_available,
    list_devices,
    max_memory_allocated,
    memory_allocated,
    memory_info,
    memory_summary,
    profile_memory,
    reset_peak_memory_stats,
    set_device,
)

# Creation & random
from .creation import (
    arange,
    array,
    asarray,
    diag,
    empty,
    empty_like,
    eye,
    full,
    full_like,
    identity,
    linspace,
    ones,
    ones_like,
    tril,
    triu,
    zeros,
    zeros_like,
)

# GEMM, BLAS, ufuncs, reductions, manipulation
from .ops import (
    abs,
    absolute,
    add,
    all,
    allclose,
    any,
    arccos,
    arccosh,
    arcsin,
    arcsinh,
    arctan,
    arctan2,
    arctanh,
    argmax,
    argmin,
    argsort,
    array_equal,
    array_split,
    bfill,
    bincount,
    broadcast_to,
    cbrt,
    ceil,
    clip,
    column_stack,
    compress,
    concatenate,
    copy,
    cos,
    cosh,
    count_nonzero,
    cumsum,
    diff,
    divide,
    dot,
    dstack,
    einsum,
    equal,
    exp,
    exp2,
    expand_dims,
    expm1,
    factorize,
    ffill,
    flatnonzero,
    flip,
    floor,
    floor_divide,
    fmod,
    from_arrow,
    gelu,
    greater,
    greater_equal,
    groupby_agg,
    heaviside,
    histogram,
    histogram2d,
    hsplit,
    hstack,
    inner,
    isclose,
    isfinite,
    isin,
    isinf,
    isnan,
    less,
    less_equal,
    lexsort,
    log,
    log10,
    log1p,
    log2,
    logaddexp,
    logical_and,
    logical_not,
    logical_or,
    logical_xor,
    matmul,
    max,
    maximum,
    mean,
    merge_indices,
    min,
    minimum,
    mod,
    moveaxis,
    multiply,
    nan_to_num,
    nanmax,
    nanmean,
    nanmin,
    nanstd,
    nansum,
    nanvar,
    negative,
    nonzero,
    not_equal,
    outer,
    pad,
    power,
    prod,
    put,
    reciprocal,
    relu,
    remainder,
    reshape,
    rint,
    roll,
    rolling_mean,
    rolling_sum,
    round,
    scatter_rows,
    searchsorted,
    sigmoid,
    sign,
    silu,
    sin,
    sinh,
    sort,
    split,
    sqrt,
    square,
    squeeze,
    stack,
    std,
    subtract,
    sum,
    swapaxes,
    take,
    tan,
    tanh,
    tensordot,
    tile,
    to_arrow,
    top_k,
    transpose,
    true_divide,
    trunc,
    unique,
    var,
    vdot,
    vsplit,
    vstack,
    where,
)
from .kernel import (
    VulkanKernel,
    assume,
    barrier,
    expect,
    global_id_x,
    global_id_y,
    global_id_z,
    group_id_x,
    group_id_y,
    group_id_z,
    group_size_x,
    group_size_y,
    group_size_z,
    kernel,
    local_id_x,
    local_id_y,
    local_id_z,
    shared_array,
)
from .slang import (
    SlangKernel,
    compile_slang_to_spirv,
    compile_slang_with_reflection,
    is_slang_available,
    load_slang_kernel,
    slang_compiler_info,
    slang_kernel,
)
from .fuse import (
    fuse,
    is_fusing,
    realize,
)
from ._backend import (
    HostImage2D,
    batch,
    flush,
)
from .graph import (
    Graph,
    GraphNode,
)

__version__ = "0.1.0"
