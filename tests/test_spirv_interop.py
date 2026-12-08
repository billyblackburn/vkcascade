"""SPIR-V interop: describe, validate, load and dispatch SPIR-V from any toolchain."""

import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

import vknumbers as vnp
from vknumbers import SpirvLayoutError, global_id_x

_SAXPY_GLSL = """#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Out { float out_data[]; };
layout(set = 0, binding = 1) buffer In { float in_data[]; };
layout(push_constant) uniform Params { float scale; uint n; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < n) out_data[i] = in_data[i] * scale;
}
"""

_SPEC_GLSL = """#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Out { float out_data[]; };
layout(set = 0, binding = 1) buffer In { float in_data[]; };
layout(push_constant) uniform Params { uint n; };
layout(constant_id = 0) const float SCALE = 1.0;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < n) out_data[i] = in_data[i] * SCALE;
}
"""

_GAP_GLSL = """#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Out { float out_data[]; };
layout(set = 0, binding = 2) buffer In { float in_data[]; };
layout(push_constant) uniform Params { float scale; uint n; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < n) out_data[i] = in_data[i] * scale;
}
"""

_SAMPLER_GLSL = """#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) uniform sampler2D tex;
layout(set = 0, binding = 1) buffer Out { float out_data[]; };
void main() { out_data[gl_GlobalInvocationID.x] = texelFetch(tex, ivec2(0), 0).r; }
"""


@vnp.kernel(local_size=(64, 1, 1))
def _k_scale(out, a, scale: float, n: int):
    i = global_id_x()
    if i < n:
        out[i] = a[i] * scale


# --- helpers ---------------------------------------------------------------------------------

_PUSH_FORMATS = {"float32": "<f", "float64": "<d", "uint32": "<I", "int32": "<i"}


def _pack_push(info, values):
    """Pack push constants positionally using only the layout from ``describe_spirv``.

    Members are packed in offset order, so this works whether or not the compiler
    emitted ``OpName`` / ``OpMemberName`` debug info.
    """
    pc = info.push_constants
    assert pc is not None, "module declares no push-constant block"
    buf = bytearray(pc.size)
    members = sorted(pc.members, key=lambda m: m[1])
    assert len(members) == len(values), f"expected {len(members)} push-constant values, got {len(values)}"
    for (_name, offset, _size, type_str), value in zip(members, values):
        fmt = _PUSH_FORMATS.get(type_str)
        assert fmt is not None, f"unsupported push-constant type {type_str!r}"
        struct.pack_into(fmt, buf, offset, value)
    return bytes(buf)


def _inst(opcode, *operands):
    return [((1 + len(operands)) << 16) | opcode, *operands]


def _str_words(text):
    raw = text.encode("utf-8") + b"\x00"
    raw = raw.ljust((len(raw) + 3) & ~3, b"\x00")
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def _handbuilt_module(binding=0, descriptor_set=0, entry="main", extra_entry=None, duplicate=False):
    """Minimal hand-assembled SPIR-V 1.5 compute module (no compiler needed)."""
    words = [0x07230203, 0x00010500, 0, 32, 0]
    words += _inst(17, 1)  # OpCapability Shader
    words += _inst(10, *_str_words("SPV_KHR_storage_buffer_storage_class"))  # OpExtension
    words += _inst(14, 0, 1)  # OpMemoryModel Logical GLSL450
    words += _inst(15, 5, 1, *_str_words(entry))  # OpEntryPoint GLCompute %1 "<entry>"
    words += _inst(16, 1, 17, 64, 1, 1)  # OpExecutionMode %1 LocalSize 64 1 1
    if extra_entry:
        words += _inst(15, 5, 20, *_str_words(extra_entry))  # second compute entry point
        words += _inst(16, 20, 17, 32, 1, 1)
    words += _inst(19, 2)  # %2 = OpTypeVoid
    words += _inst(33, 3, 2)  # %3 = OpTypeFunction %2
    words += _inst(22, 4, 32)  # %4 = OpTypeFloat 32
    words += _inst(29, 5, 4)  # %5 = OpTypeRuntimeArray %4
    words += _inst(71, 5, 6, 4)  # OpDecorate %5 ArrayStride 4
    words += _inst(30, 6, 5)  # %6 = OpTypeStruct %5
    words += _inst(71, 6, 3)  # OpDecorate %6 BufferBlock
    words += _inst(32, 7, 12, 6)  # %7 = OpTypePointer StorageBuffer %6
    words += _inst(59, 7, 8, 12)  # %8 = OpVariable %7 StorageBuffer
    words += _inst(5, 8, *_str_words("Out"))  # OpName %8 "Out"
    words += _inst(71, 8, 34, descriptor_set)  # OpDecorate %8 DescriptorSet
    words += _inst(71, 8, 33, binding)  # OpDecorate %8 Binding
    if duplicate:
        words += _inst(59, 7, 13, 12)  # %13 = a second StorageBuffer variable...
        words += _inst(5, 13, *_str_words("In"))
        words += _inst(71, 13, 34, descriptor_set)  # ...claiming the same (set, binding)
        words += _inst(71, 13, 33, binding)
    words += _inst(30, 9, 4)  # %9 = OpTypeStruct %4  (push-constant block)
    words += _inst(71, 9, 2)  # OpDecorate %9 Block
    words += _inst(72, 9, 0, 35, 0)  # OpMemberDecorate %9 0 Offset 0
    words += _inst(6, 9, 0, *_str_words("scale"))  # OpMemberName %9 0 "scale"
    words += _inst(32, 10, 9, 9)  # %10 = OpTypePointer PushConstant %9
    words += _inst(59, 10, 11, 9)  # %11 = OpVariable %10 PushConstant
    return struct.pack(f"<{len(words)}I", *words)


# --- parser ----------------------------------------------------------------------------------


def test_describe_handbuilt_module_without_compiler():
    info = vnp.describe_spirv(_handbuilt_module())

    assert info.version == "1.5"
    assert info.capabilities == (1,)
    assert info.extensions == ("SPV_KHR_storage_buffer_storage_class",)

    entry = info.compute_entry
    assert entry is not None and entry.name == "main"
    assert info.local_size == (64, 1, 1)

    assert len(info.bindings) == 1
    b = info.bindings[0]
    assert (b.set, b.binding, b.storage_class, b.name) == (0, 0, "StorageBuffer", "Out")
    assert b.access == "read_write"
    assert b.array_stride == 4
    assert b.block_size is None  # block ends in a runtime array

    assert info.push_constants is not None
    assert info.push_constants.size == 4
    assert info.push_constants.members == (("scale", 0, 4, "float32"),)

    vnp.check_dispatchable(info)  # contract satisfied
    assert "GLCompute" in info.describe()
    assert info.to_dict()["bindings"][0]["binding"] == 0


def test_describe_rejects_non_spirv_and_big_endian():
    with pytest.raises(ValueError, match="Not a SPIR-V module"):
        vnp.describe_spirv(b"\x00" * 32)
    big_endian = struct.pack(">5I", 0x07230203, 0x00010500, 0, 1, 0) + b"\x00" * 8
    with pytest.raises(ValueError, match="Big-endian"):
        vnp.describe_spirv(big_endian)


def test_arbitrary_bindings_and_sets_are_normalized():
    kernel = vnp.load_spirv(_handbuilt_module(binding=2, descriptor_set=1), name="odd")
    assert [(b.set, b.binding) for b in kernel.info.bindings] == [(1, 2)]

    normalized = vnp.describe_spirv(kernel.normalized_spirv())
    assert [(b.set, b.binding) for b in normalized.bindings] == [(0, 0)]
    assert normalized.compute_entry.name == "main"
    # A module that already matches the dispatcher is passed through untouched.
    plain = _handbuilt_module()
    assert vnp.load_spirv(plain).normalized_spirv() == plain


def test_entry_point_selection_and_rename():
    spv = _handbuilt_module(entry="computeMain")
    kernel = vnp.load_spirv(spv)  # single compute entry point: selected automatically
    assert kernel.entry_point == "computeMain"
    assert vnp.describe_spirv(kernel.normalized_spirv()).compute_entry.name == "main"

    with pytest.raises(SpirvLayoutError, match="no compute entry point named"):
        vnp.load_spirv(spv, entry_point="nope")


def test_multiple_entry_points_require_a_name():
    spv = _handbuilt_module(entry="first", extra_entry="second")
    with pytest.raises(SpirvLayoutError, match="compute entry points"):
        vnp.load_spirv(spv)

    kernel = vnp.load_spirv(spv, entry_point="second")
    assert kernel.entry_point == "second"
    names = [e.name for e in vnp.describe_spirv(kernel.normalized_spirv()).entry_points]
    assert "main" in names and "first" in names


def test_non_storage_buffer_descriptors_are_rejected():
    with pytest.raises(SpirvLayoutError, match="UniformConstant"):
        vnp.load_spirv(vnp.compile_glsl(_SAMPLER_GLSL, target_env="vulkan1.2"))


def test_duplicate_descriptors_are_rejected():
    with pytest.raises(SpirvLayoutError, match="two descriptors at"):
        vnp.load_spirv(_handbuilt_module(duplicate=True))


# --- compile / describe / dispatch -----------------------------------------------------------


def test_compile_glsl_and_describe_interface():
    spv = vnp.compile_glsl(_SAXPY_GLSL, target_env="vulkan1.2")
    info = vnp.describe_spirv(spv)

    assert info.version == "1.5"
    assert info.local_size == (64, 1, 1)
    assert [(b.set, b.binding) for b in info.bindings] == [(0, 0), (0, 1)]
    assert all(b.storage_class == "StorageBuffer" for b in info.bindings)
    assert all(b.array_stride == 4 and b.block_size is None for b in info.bindings)

    pc = info.push_constants
    assert pc is not None and pc.size == 8
    assert [(m[1], m[3]) for m in pc.members] == [(0, "float32"), (4, "uint32")]
    vnp.check_dispatchable(info)


def test_load_spirv_dispatch_matches_numpy():
    n = 1000  # not a multiple of 64, so the in-shader bounds check matters
    a_np = np.arange(n, dtype=np.float32)
    a = vnp.array(a_np)
    out = vnp.zeros((n,), dtype=np.float32)

    kernel = vnp.load_spirv(vnp.compile_glsl(_SAXPY_GLSL, target_env="vulkan1.2"), name="saxpy")
    assert kernel.push_constant_size == 8
    assert kernel.groups_for(n) == ((n + 63) // 64, 1, 1)

    kernel[kernel.groups_for(n)](out, a, push_constants=struct.pack("<fI", 2.5, n))
    np.testing.assert_allclose(out.to_numpy(), a_np * 2.5, atol=1e-5)


def test_dispatch_argument_validation():
    kernel = vnp.load_spirv(vnp.compile_glsl(_SAXPY_GLSL, target_env="vulkan1.2"))
    out = vnp.zeros((8,), dtype=np.float32)
    a = vnp.zeros((8,), dtype=np.float32)

    with pytest.raises(ValueError, match="storage-buffer binding"):
        kernel[1](out, push_constants=struct.pack("<fI", 1.0, 8))
    with pytest.raises(ValueError, match="push-constant bytes"):
        kernel[1](out, a, push_constants=b"\x00\x00\x00\x00")


def test_dispatch_with_binding_gap_and_binding_map():
    spv = vnp.compile_glsl(_GAP_GLSL, target_env="vulkan1.2")
    kernel = vnp.load_spirv(spv, name="gap")
    assert [(b.set, b.binding) for b in kernel.info.bindings] == [(0, 0), (0, 2)]

    n = 128
    a_np = np.arange(n, dtype=np.float32)
    a = vnp.array(a_np)
    out = vnp.zeros((n,), dtype=np.float32)

    # Positional buffers in declared order work even though binding 1 is missing.
    kernel[kernel.groups_for(n)](out, a, push_constants=struct.pack("<fI", 2.0, n))
    np.testing.assert_allclose(out.to_numpy(), a_np * 2.0, atol=1e-5)

    # The same module bound explicitly by (set, binding), in any dict order.
    out2 = vnp.zeros((n,), dtype=np.float32)
    kernel[kernel.groups_for(n)](
        push_constants=struct.pack("<fI", 3.0, n),
        binding_map={(0, 2): a, (0, 0): out2},
    )
    np.testing.assert_allclose(out2.to_numpy(), a_np * 3.0, atol=1e-5)

    with pytest.raises(SpirvLayoutError, match="no buffer supplied"):
        kernel[1](push_constants=struct.pack("<fI", 1.0, 1), binding_map={(0, 0): out})
    with pytest.raises(SpirvLayoutError, match="no binding"):
        kernel[1](
            push_constants=struct.pack("<fI", 1.0, 1),
            binding_map={(0, 0): out, (0, 2): a, (0, 5): out},
        )
    with pytest.raises(SpirvLayoutError, match="more than once"):
        kernel[1](
            push_constants=struct.pack("<fI", 1.0, 1),
            binding_map={(0, 0): out, (0, 2): a, 0: out},  # (0, 0) and 0 are the same binding
        )


_HLSL_SCALE = """[[vk::binding(0, 0)]] RWStructuredBuffer<float> out_data;
[[vk::binding(2, 0)]] StructuredBuffer<float> in_data;
[[vk::constant_id(0)]] const float scale = 1.0;
[[vk::constant_id(1)]] const uint n = 1024;

[numthreads(64, 1, 1)]
void scale_main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if (i < n)
        out_data[i] = in_data[i] * scale;
}
"""

_SET1_GLSL = """#version 450
layout(local_size_x = 64) in;
layout(set = 1, binding = 0) buffer Out { float out_data[]; };
layout(set = 1, binding = 1) buffer In { float in_data[]; };
layout(push_constant) uniform Params { float scale; uint n; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < n) out_data[i] = in_data[i] * scale;
}
"""


def _compile_hlsl(source):
    glslang = vnp.find_spirv_tool("glslangValidator")
    if glslang is None:
        pytest.skip("glslangValidator is not installed")
    with tempfile.TemporaryDirectory() as td:
        src, out = Path(td) / "shader.hlsl", Path(td) / "shader.spv"
        src.write_text(source, encoding="utf-8")
        subprocess.run(
            [glslang, "-D", "-e", "scale_main", "-V", "--target-env", "vulkan1.2",
             "-S", "comp", str(src), "-o", str(out)],
            check=True,
            capture_output=True,
        )
        return out.read_bytes()


def _spy_dispatch(monkeypatch):
    """Record the arguments SpirvKernel hands to the native dispatcher."""
    from vknumbers import _backend

    calls = {}
    real = _backend.dispatch_spv_gpu

    def spy(spv_bytes, bufs, push_data=b"", grid=(1, 1, 1), offsets=None, **kwargs):
        calls.update(spv=spv_bytes, entry=kwargs.get("entry_point"), bindings=kwargs.get("bindings"))
        return real(spv_bytes, bufs, push_data, grid, offsets, **kwargs)

    monkeypatch.setattr(_backend, "dispatch_spv_gpu", spy)
    return calls


def test_native_entry_point_and_binding_numbers(monkeypatch):
    spv = _compile_hlsl(_HLSL_SCALE)
    kernel = vnp.load_spirv(spv, name="hlsl", entry_point="scale_main")
    assert kernel.entry_point == "scale_main"
    assert [(b.set, b.binding) for b in kernel.info.bindings] == [(0, 0), (0, 2)]

    calls = _spy_dispatch(monkeypatch)
    n = 1000
    a_np = np.arange(n, dtype=np.float32)
    a = vnp.array(a_np)
    out = vnp.zeros((n,), dtype=np.float32)
    kernel[kernel.groups_for(n)](out, a, spec_constants={0: 2.5, 1: n})

    assert calls["entry"] == "scale_main"   # passed natively, not rewritten to "main"
    assert calls["bindings"] == [0, 2]      # the binding gap survives
    assert calls["spv"] is kernel.spirv     # module bytes untouched
    np.testing.assert_allclose(out.to_numpy(), a_np * 2.5, atol=1e-5)


def test_multi_set_modules_are_rewritten_for_dispatch(monkeypatch):
    spv = vnp.compile_glsl(_SET1_GLSL, target_env="vulkan1.2")
    kernel = vnp.load_spirv(spv, name="set1")
    assert [b.set for b in kernel.info.bindings] == [1, 1]

    calls = _spy_dispatch(monkeypatch)
    n = 128
    a_np = np.arange(n, dtype=np.float32)
    a = vnp.array(a_np)
    out = vnp.zeros((n,), dtype=np.float32)
    kernel[kernel.groups_for(n)](out, a, push_constants=struct.pack("<fI", 2.0, n))

    assert calls["entry"] is None and calls["bindings"] is None   # fully normalized
    assert calls["spv"] != kernel.spirv
    assert [b.set for b in vnp.describe_spirv(calls["spv"]).bindings] == [0, 0]
    np.testing.assert_allclose(out.to_numpy(), a_np * 2.0, atol=1e-5)


def test_spec_constants_are_reported_and_applied():
    n = 256
    a_np = np.arange(n, dtype=np.float32)
    a = vnp.array(a_np)
    out = vnp.zeros((n,), dtype=np.float32)

    spv = vnp.compile_glsl(_SPEC_GLSL, target_env="vulkan1.2")
    info = vnp.describe_spirv(spv)
    assert [(c.id, c.type, c.default) for c in info.spec_constants] == [(0, "float32", 1.0)]

    kernel = vnp.load_spirv(spv, name="spec_scale")
    kernel[kernel.groups_for(n)](
        out, a, push_constants=struct.pack("<I", n), spec_constants={0: 3.0}
    )
    np.testing.assert_allclose(out.to_numpy(), a_np * 3.0, atol=1e-5)


def test_kernel_to_spirv_roundtrip(tmp_path):
    n = 300
    a_np = np.arange(n, dtype=np.float32)
    a = vnp.array(a_np)
    out_kernel = vnp.zeros((n,), dtype=np.float32)
    out_spirv = vnp.zeros((n,), dtype=np.float32)

    _k_scale[(n + 63) // 64](out_kernel, a, 2.0, n)

    spv = _k_scale.to_spirv()
    assert spv[:4] == b"\x03\x02\x23\x07"

    info = vnp.describe_spirv(spv)
    assert info.local_size == (64, 1, 1)
    assert [b.binding for b in info.bindings] == [0, 1]

    reloaded = vnp.load_spirv(spv, name="exported")
    pc = _pack_push(info, [2.0, n])
    reloaded[reloaded.groups_for(n)](out_spirv, a, push_constants=pc)

    np.testing.assert_allclose(out_spirv.to_numpy(), a_np * 2.0, atol=1e-5)
    np.testing.assert_allclose(out_spirv.to_numpy(), out_kernel.to_numpy(), atol=1e-6)

    # Loading from a .spv file on disk works the same way.
    path = tmp_path / "exported.spv"
    path.write_bytes(spv)
    assert vnp.load_spirv(path).name == "exported"


def test_kernel_to_spirv_backward_requires_autodiff():
    with pytest.raises(RuntimeError, match="no backward SPIR-V module"):
        _k_scale.to_spirv("backward")
    with pytest.raises(ValueError, match="which must be"):
        _k_scale.to_spirv("sideways")


# --- Khronos spirv-* tools (optional) --------------------------------------------------------


def test_spirv_tools_when_available():
    if not (
        vnp.is_spirv_tool_available("spirv-val")
        and vnp.is_spirv_tool_available("spirv-dis")
        and vnp.is_spirv_tool_available("spirv-opt")
    ):
        pytest.skip("SPIR-V tools (spirv-val/dis/opt) are not installed in this environment")

    spv = vnp.compile_glsl(_SAXPY_GLSL, target_env="vulkan1.2")

    vnp.validate_spirv(spv, target_env="vulkan1.2")

    disassembly = vnp.disassemble_spirv(spv)
    assert "OpEntryPoint" in disassembly and "main" in disassembly

    optimized = vnp.optimize_spirv(spv)
    assert optimized[:4] == b"\x03\x02\x23\x07"
    vnp.check_dispatchable(vnp.describe_spirv(optimized))
