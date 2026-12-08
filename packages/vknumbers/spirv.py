"""vknumbers.spirv: SPIR-V interop — inspect, validate, load and dispatch SPIR-V from any toolchain.

Everything in vkCascade ultimately runs through ``vkn_dispatch_spv``: a SPIR-V compute
module plus a flat list of GPU buffers and an optional push-constant blob. Until now that
path was internal to :mod:`vknumbers.kernel` and :mod:`vknumbers.slang`. This module makes it
public in both directions:

* **Bring your own SPIR-V** — compile with ``glslangValidator``, ``slangc``, DXC, ``spirv-opt``
  or anything else, then ``load_spirv()`` and dispatch it on vkCascade's zero-copy buffers.
* **Take SPIR-V out** — ``@vnp.kernel`` objects expose ``to_spirv()``, and ``compile_glsl()``
  returns raw bytes, so kernels can be embedded in a C++/Rust Vulkan application.
* **See what is inside** — ``describe_spirv()`` parses the module and reports entry points,
  workgroup size, descriptor bindings, push-constant layout and specialization constants;
  ``validate_spirv()`` / ``disassemble_spirv()`` / ``optimize_spirv()`` wrap the Khronos
  ``spirv-*`` command line tools when they are installed.

Normalization for the native dispatcher
---------------------------------------
``vkn_dispatch_spv`` takes the compute entry-point name and one storage-buffer binding number
per buffer, so modules from other tools run unchanged when their descriptors live in set 0:
:class:`SpirvKernel` passes ``entry_point`` and the binding numbers straight to the dispatcher.
Modules that use other descriptor sets are rewritten first — sets are flattened into set 0,
bindings are renumbered in buffer order, and the selected entry point is renamed to ``main``;
:meth:`SpirvKernel.normalized_spirv` returns that rewritten form.

What neither path can fix is checked up front and raises :class:`SpirvLayoutError`:

* there must be a ``GLCompute`` entry point (pass ``entry_point=`` when there are several);
* every descriptor must be a storage buffer — uniform buffers, images and samplers are not
  supported by the dispatcher yet;
* two descriptors may not claim the same ``(set, binding)``, and there is at most one
  push-constant block.
"""

from __future__ import annotations

import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

__all__ = [
    "SpirvBinding",
    "SpirvEntryPoint",
    "SpirvInfo",
    "SpirvKernel",
    "SpirvLayoutError",
    "SpirvPushConstant",
    "SpirvSpecConstant",
    "SpirvToolError",
    "check_dispatchable",
    "compile_glsl",
    "describe_spirv",
    "disassemble_spirv",
    "find_spirv_tool",
    "is_spirv_tool_available",
    "load_spirv",
    "optimize_spirv",
    "validate_spirv",
]

_SPIRV_MAGIC = 0x07230203

# --- opcodes -------------------------------------------------------------------------------
_OP_NAME = 5
_OP_MEMBER_NAME = 6
_OP_EXTENSION = 10
_OP_ENTRY_POINT = 15
_OP_EXECUTION_MODE = 16
_OP_CAPABILITY = 17
_OP_TYPE_BOOL = 20
_OP_TYPE_INT = 21
_OP_TYPE_FLOAT = 22
_OP_TYPE_VECTOR = 23
_OP_TYPE_MATRIX = 24
_OP_TYPE_ARRAY = 28
_OP_TYPE_RUNTIME_ARRAY = 29
_OP_TYPE_STRUCT = 30
_OP_TYPE_POINTER = 32
_OP_CONSTANT_TRUE = 41
_OP_CONSTANT_FALSE = 42
_OP_CONSTANT = 43
_OP_SPEC_CONSTANT_TRUE = 48
_OP_SPEC_CONSTANT_FALSE = 49
_OP_SPEC_CONSTANT = 50
_OP_VARIABLE = 59
_OP_DECORATE = 71
_OP_MEMBER_DECORATE = 72
_OP_EXECUTION_MODE_ID = 331

# --- decorations ---------------------------------------------------------------------------
_DEC_SPEC_ID = 1
_DEC_BLOCK = 2
_DEC_BUFFER_BLOCK = 3
_DEC_ARRAY_STRIDE = 6
_DEC_MATRIX_STRIDE = 7
_DEC_NON_WRITABLE = 24
_DEC_NON_READABLE = 25
_DEC_BINDING = 33
_DEC_DESCRIPTOR_SET = 34
_DEC_OFFSET = 35

# --- execution models / modes --------------------------------------------------------------
_EXEC_MODELS = {
    0: "Vertex",
    1: "TessellationControl",
    2: "TessellationEvaluation",
    3: "Geometry",
    4: "Fragment",
    5: "GLCompute",
    6: "Kernel",
}
_EXEC_MODEL_COMPUTE = 5
_EXEC_MODE_LOCAL_SIZE = 17
_EXEC_MODE_LOCAL_SIZE_ID = 38

# --- storage classes -----------------------------------------------------------------------
_SC_NAMES = {
    0: "UniformConstant",
    1: "Input",
    2: "Uniform",
    3: "Output",
    4: "Workgroup",
    5: "CrossWorkgroup",
    6: "Private",
    7: "Function",
    8: "Generic",
    9: "PushConstant",
    10: "AtomicCounter",
    11: "Image",
    12: "StorageBuffer",
}
_SC_UNIFORM_CONSTANT = 0
_SC_UNIFORM = 2
_SC_PUSH_CONSTANT = 9
_SC_STORAGE_BUFFER = 12
_SC_PHYSICAL_STORAGE_BUFFER = 5349

_ENTRY_POINT_REQUIRED = "main"


class SpirvLayoutError(ValueError):
    """A SPIR-V module does not satisfy the dispatcher's binding contract."""


class SpirvToolError(RuntimeError):
    """A ``spirv-*`` command line tool is missing or reported an error."""


# --- parsed representation -----------------------------------------------------------------


@dataclass(frozen=True)
class SpirvEntryPoint:
    name: str
    execution_model: str
    local_size: Optional[Tuple[int, int, int]]


@dataclass(frozen=True)
class SpirvBinding:
    set: int
    binding: int
    storage_class: str
    descriptor_type: str  # "storage_buffer" | "uniform_buffer" | "uniform_constant" | "other"
    name: str
    access: str  # "read_write" | "read_only" | "write_only"
    array_stride: Optional[int]
    block_size: Optional[int]  # None when the block ends in a runtime array


@dataclass(frozen=True)
class SpirvPushConstant:
    size: int
    members: Tuple[Tuple[str, int, Optional[int], str], ...]  # (name, offset, size, type)

    def describe(self) -> str:
        lines = [f"push constants: {self.size} bytes"]
        for name, offset, size, type_str in self.members:
            size_str = "?" if size is None else str(size)
            lines.append(f"  +{offset:<4} {type_str:<18} {name or '<unnamed>'} ({size_str} bytes)")
        return "\n".join(lines)


@dataclass(frozen=True)
class SpirvSpecConstant:
    id: int
    name: str
    type: str
    default: Optional[Union[int, float, bool]]


@dataclass(frozen=True)
class SpirvInfo:
    version: str
    generator: int
    bound: int
    capabilities: Tuple[int, ...]
    extensions: Tuple[str, ...]
    entry_points: Tuple[SpirvEntryPoint, ...]
    bindings: Tuple[SpirvBinding, ...]
    push_constants: Optional[SpirvPushConstant]
    spec_constants: Tuple[SpirvSpecConstant, ...]

    @property
    def compute_entry(self) -> Optional[SpirvEntryPoint]:
        for entry in self.entry_points:
            if entry.execution_model == "GLCompute":
                return entry
        return None

    @property
    def local_size(self) -> Optional[Tuple[int, int, int]]:
        entry = self.compute_entry
        return entry.local_size if entry is not None else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "generator": self.generator,
            "bound": self.bound,
            "capabilities": list(self.capabilities),
            "extensions": list(self.extensions),
            "entry_points": [
                {"name": e.name, "execution_model": e.execution_model, "local_size": e.local_size}
                for e in self.entry_points
            ],
            "bindings": [
                {
                    "set": b.set,
                    "binding": b.binding,
                    "storage_class": b.storage_class,
                    "descriptor_type": b.descriptor_type,
                    "name": b.name,
                    "access": b.access,
                    "array_stride": b.array_stride,
                    "block_size": b.block_size,
                }
                for b in self.bindings
            ],
            "push_constants": (
                None
                if self.push_constants is None
                else {
                    "size": self.push_constants.size,
                    "members": [
                        {"name": n, "offset": o, "size": s, "type": t}
                        for n, o, s, t in self.push_constants.members
                    ],
                }
            ),
            "spec_constants": [
                {"id": c.id, "name": c.name, "type": c.type, "default": c.default}
                for c in self.spec_constants
            ],
        }

    def describe(self) -> str:
        lines = [
            f"SPIR-V {self.version} (generator {self.generator}, bound {self.bound})",
            f"entry points: "
            + ", ".join(
                f"{e.name} [{e.execution_model}"
                + (f", local_size={e.local_size}" if e.local_size else "")
                + "]"
                for e in self.entry_points
            ),
        ]
        if self.capabilities:
            lines.append("capabilities: " + ", ".join(str(c) for c in self.capabilities))
        if self.extensions:
            lines.append("extensions: " + ", ".join(self.extensions))
        for b in self.bindings:
            stride = "" if b.array_stride is None else f", stride {b.array_stride}"
            size = "unbounded" if b.block_size is None else f"{b.block_size} bytes"
            lines.append(
                f"binding set={b.set} binding={b.binding} {b.storage_class} "
                f"[{b.descriptor_type}] {b.name or '<unnamed>'} ({b.access}, {size}{stride})"
            )
        if self.push_constants is not None:
            lines.append(self.push_constants.describe())
        for c in self.spec_constants:
            lines.append(f"spec constant id={c.id} {c.type} {c.name or '<unnamed>'} = {c.default!r}")
        return "\n".join(lines)


# --- parsing -------------------------------------------------------------------------------


def _decode_string(words: Sequence[int], index: int) -> Tuple[str, int]:
    parts: List[bytes] = []
    i = index
    while i < len(words):
        raw = struct.pack("<I", words[i])
        if b"\x00" in raw:
            parts.append(raw.split(b"\x00", 1)[0])
            i += 1
            break
        parts.append(raw)
        i += 1
    return b"".join(parts).decode("utf-8", errors="replace"), i


class _Module:
    """Minimal SPIR-V reader: just enough to describe a compute module's interface."""

    def __init__(self, spv_bytes: bytes) -> None:
        from ._spirv_rewrite import _parse_stream

        if len(spv_bytes) < 20 or len(spv_bytes) % 4 != 0:
            raise ValueError("Not a SPIR-V module: length must be a multiple of 4 words (>= 20 bytes)")
        magic = struct.unpack("<I", spv_bytes[:4])[0]
        if magic != _SPIRV_MAGIC:
            if struct.unpack(">I", spv_bytes[:4])[0] == _SPIRV_MAGIC:
                raise ValueError("Big-endian SPIR-V is not supported; recompile for a little-endian target")
            raise ValueError("Not a SPIR-V module: missing 0x07230203 magic word")

        parsed = _parse_stream(spv_bytes)
        if parsed is None:
            raise ValueError("Malformed SPIR-V module: instruction stream could not be parsed")
        self.header, insts = parsed
        self.insts: List[Tuple[int, Tuple[int, ...]]] = insts

        self.names: Dict[int, str] = {}
        self.member_names: Dict[Tuple[int, int], str] = {}
        self.decorations: Dict[int, Dict[int, int]] = {}
        self.member_decorations: Dict[Tuple[int, int], Dict[int, int]] = {}
        self.types: Dict[int, Tuple[Any, ...]] = {}
        self.constants: Dict[int, Tuple[int, Tuple[int, ...]]] = {}
        self.spec_constants: List[Tuple[int, int, Tuple[int, ...]]] = []
        self.variables: List[Tuple[int, int, int]] = []  # (result_type, result_id, storage_class)
        self.entry_points: List[Tuple[int, int, str]] = []  # (model, entry_id, name)
        self.local_size: Dict[int, Tuple[int, int, int]] = {}
        self.local_size_ids: Dict[int, Tuple[int, int, int]] = {}
        self.capabilities: List[int] = []
        self.extensions: List[str] = []

        for op, words in insts:
            operands = words[1:]
            if op == _OP_CAPABILITY:
                self.capabilities.append(operands[0])
            elif op == _OP_EXTENSION:
                self.extensions.append(_decode_string(operands, 0)[0])
            elif op == _OP_NAME:
                self.names[operands[0]] = _decode_string(operands, 1)[0]
            elif op == _OP_MEMBER_NAME:
                self.member_names[(operands[0], operands[1])] = _decode_string(operands, 2)[0]
            elif op == _OP_DECORATE:
                self.decorations.setdefault(operands[0], {})[operands[1]] = operands[2] if len(operands) > 2 else 0
            elif op == _OP_MEMBER_DECORATE:
                self.member_decorations.setdefault((operands[0], operands[1]), {})[operands[2]] = (
                    operands[3] if len(operands) > 3 else 0
                )
            elif op in (_OP_TYPE_BOOL,):
                self.types[operands[0]] = ("bool",)
            elif op == _OP_TYPE_INT:
                self.types[operands[0]] = ("int", operands[1], operands[2])
            elif op == _OP_TYPE_FLOAT:
                self.types[operands[0]] = ("float", operands[1])
            elif op == _OP_TYPE_VECTOR:
                self.types[operands[0]] = ("vector", operands[1], operands[2])
            elif op == _OP_TYPE_MATRIX:
                self.types[operands[0]] = ("matrix", operands[1], operands[2])
            elif op == _OP_TYPE_ARRAY:
                self.types[operands[0]] = ("array", operands[1], operands[2])
            elif op == _OP_TYPE_RUNTIME_ARRAY:
                self.types[operands[0]] = ("runtime_array", operands[1])
            elif op == _OP_TYPE_STRUCT:
                self.types[operands[0]] = ("struct", tuple(operands[1:]))
            elif op == _OP_TYPE_POINTER:
                self.types[operands[0]] = ("pointer", operands[1], operands[2])
            elif op in (_OP_CONSTANT, _OP_SPEC_CONSTANT):
                entry = (operands[0], tuple(operands[2:]))
                if op == _OP_CONSTANT:
                    self.constants[operands[1]] = entry
                else:
                    self.spec_constants.append((operands[0], operands[1], tuple(operands[2:])))
            elif op in (_OP_CONSTANT_TRUE, _OP_CONSTANT_FALSE):
                self.constants[operands[1]] = (operands[0], (1 if op == _OP_CONSTANT_TRUE else 0,))
            elif op in (_OP_SPEC_CONSTANT_TRUE, _OP_SPEC_CONSTANT_FALSE):
                self.spec_constants.append((operands[0], operands[1], (1 if op == _OP_SPEC_CONSTANT_TRUE else 0,)))
            elif op == _OP_VARIABLE:
                self.variables.append((operands[0], operands[1], operands[2]))
            elif op == _OP_ENTRY_POINT:
                name, _ = _decode_string(operands, 2)
                self.entry_points.append((operands[0], operands[1], name))
            elif op == _OP_EXECUTION_MODE:
                if operands[1] == _EXEC_MODE_LOCAL_SIZE and len(operands) >= 5:
                    self.local_size[operands[0]] = (operands[2], operands[3], operands[4])
            elif op == _OP_EXECUTION_MODE_ID:
                if operands[1] == _EXEC_MODE_LOCAL_SIZE_ID and len(operands) >= 5:
                    self.local_size_ids[operands[0]] = (operands[2], operands[3], operands[4])

    # -- type helpers -----------------------------------------------------------------------

    def constant_value(self, const_id: int) -> Optional[int]:
        entry = self.constants.get(const_id)
        if entry is None:
            return None
        type_id, literals = entry
        kind = self.types.get(type_id, ("unknown",))[0]
        if kind == "int" and literals:
            width, signed = self.types[type_id][1], self.types[type_id][2]
            value = literals[0]
            if signed and width == 32 and value >= 0x80000000:
                value -= 0x100000000
            return value
        return literals[0] if literals else None

    def type_str(self, type_id: int) -> str:
        t = self.types.get(type_id)
        if t is None:
            return f"type#{type_id}"
        kind = t[0]
        if kind == "bool":
            return "bool"
        if kind == "int":
            return f"{'int' if t[2] else 'uint'}{t[1]}"
        if kind == "float":
            return f"float{t[1]}"
        if kind == "vector":
            return f"vec{t[2]}<{self.type_str(t[1])}>"
        if kind == "matrix":
            return f"mat{t[2]}<{self.type_str(t[1])}>"
        if kind == "array":
            length = self.constant_value(t[2])
            return f"{self.type_str(t[1])}[{length if length is not None else '?'}]"
        if kind == "runtime_array":
            return f"{self.type_str(t[1])}[]"
        if kind == "struct":
            return self.names.get(type_id, f"struct#{type_id}")
        if kind == "pointer":
            return f"{_SC_NAMES.get(t[1], f'sc{t[1]}')} {self.type_str(t[2])}"
        return f"type#{type_id}"

    def type_size(self, type_id: int, _depth: int = 0) -> Optional[int]:
        """Byte size of a type, or ``None`` when unbounded (runtime array) or unknown."""
        if _depth > 16:
            return None
        t = self.types.get(type_id)
        if t is None:
            return None
        kind = t[0]
        if kind == "bool":
            return 4
        if kind in ("int", "float"):
            return t[1] // 8
        if kind == "vector":
            comp = self.type_size(t[1], _depth + 1)
            return None if comp is None else comp * t[2]
        if kind == "matrix":
            stride = self.decorations.get(type_id, {}).get(_DEC_MATRIX_STRIDE)
            if stride:
                return stride * t[2]
            col = self.type_size(t[1], _depth + 1)
            return None if col is None else col * t[2]
        if kind == "array":
            length = self.constant_value(t[2])
            if length is None:
                return None
            stride = self.decorations.get(type_id, {}).get(_DEC_ARRAY_STRIDE)
            if not stride:
                stride = self.type_size(t[1], _depth + 1)
            return None if stride is None else stride * length
        if kind == "runtime_array":
            return None
        if kind == "struct":
            extent = 0
            for idx, member_type in enumerate(t[1]):
                offset = self.member_decorations.get((type_id, idx), {}).get(_DEC_OFFSET)
                size = self.type_size(member_type, _depth + 1)
                if offset is None or size is None:
                    return None
                extent = max(extent, offset + size)
            return extent
        if kind == "pointer":
            return self.type_size(t[2], _depth + 1)
        return None

    def pointee(self, pointer_type_id: int) -> Optional[int]:
        t = self.types.get(pointer_type_id)
        return t[2] if t is not None and t[0] == "pointer" else None

    def is_buffer_block(self, type_id: Optional[int]) -> bool:
        """True when a struct carries ``BufferBlock`` (the pre-1.3 spelling of a storage buffer)."""
        return type_id is not None and _DEC_BUFFER_BLOCK in self.decorations.get(type_id, {})

    def descriptor_vars(self) -> List[Tuple[int, int, int, int]]:
        """``(variable_id, set, binding, storage_class)`` for every descriptor-bound variable."""
        out: List[Tuple[int, int, int, int]] = []
        for _result_type, result_id, storage_class in self.variables:
            if storage_class in (_SC_PUSH_CONSTANT, _SC_PHYSICAL_STORAGE_BUFFER):
                continue
            decorations = self.decorations.get(result_id, {})
            if _DEC_DESCRIPTOR_SET not in decorations and _DEC_BINDING not in decorations:
                continue
            out.append(
                (
                    result_id,
                    decorations.get(_DEC_DESCRIPTOR_SET, 0),
                    decorations.get(_DEC_BINDING, 0),
                    storage_class,
                )
            )
        out.sort(key=lambda t: (t[1], t[2], t[0]))
        return out

    def entry_id(self, name: str, model: int = _EXEC_MODEL_COMPUTE) -> Optional[int]:
        for model_id, entry_id, entry_name in self.entry_points:
            if model_id == model and entry_name == name:
                return entry_id
        return None

    def array_stride(self, struct_type_id: int) -> Optional[int]:
        """Stride of the first runtime-array member of a block, if any."""
        t = self.types.get(struct_type_id)
        if t is None or t[0] != "struct":
            return None
        for member_type in t[1]:
            mt = self.types.get(member_type)
            if mt is not None and mt[0] == "runtime_array":
                return self.decorations.get(member_type, {}).get(_DEC_ARRAY_STRIDE)
        return None

    def local_size_for(self, entry_id: int) -> Optional[Tuple[int, int, int]]:
        if entry_id in self.local_size:
            return self.local_size[entry_id]
        ids = self.local_size_ids.get(entry_id)
        if ids is None:
            return None
        values = tuple(self.constant_value(i) for i in ids)
        if any(v is None for v in values):
            return None
        return (int(values[0]), int(values[1]), int(values[2]))  # type: ignore[arg-type]

    def literal_value(self, type_id: int, literals: Sequence[int]) -> Optional[Union[int, float, bool]]:
        t = self.types.get(type_id)
        if t is None or not literals:
            return None
        kind = t[0]
        if kind == "bool":
            return bool(literals[0])
        if kind == "int":
            value = literals[0]
            if t[2] and t[1] == 32 and value >= 0x80000000:
                value -= 0x100000000
            return value
        if kind == "float":
            if t[1] == 32:
                return struct.unpack("<f", struct.pack("<I", literals[0]))[0]
            if t[1] == 64 and len(literals) >= 2:
                return struct.unpack("<d", struct.pack("<II", literals[0], literals[1]))[0]
        return None


def describe_spirv(spv: Union[bytes, bytearray, memoryview]) -> SpirvInfo:
    """Parse a SPIR-V module and describe its interface.

    Returns entry points (with workgroup size), descriptor bindings, the push-constant
    layout, specialization constants, capabilities and extensions. Pure Python — no GPU
    and no external tools required.
    """
    module = _Module(bytes(spv))
    version_word = module.header[1]
    version = f"{(version_word >> 16) & 0xFF}.{(version_word >> 8) & 0xFF}"

    entry_points = tuple(
        SpirvEntryPoint(
            name=name,
            execution_model=_EXEC_MODELS.get(model, f"model{model}"),
            local_size=module.local_size_for(entry_id),
        )
        for model, entry_id, name in module.entry_points
    )

    bindings: List[SpirvBinding] = []
    push_constants: Optional[SpirvPushConstant] = None
    for result_type, result_id, storage_class in module.variables:
        decorations = module.decorations.get(result_id, {})
        if storage_class == _SC_PUSH_CONSTANT:
            block = module.pointee(result_type)
            if block is not None and module.types.get(block, ("",))[0] == "struct":
                members: List[Tuple[str, int, Optional[int], str]] = []
                extent = 0
                for idx, member_type in enumerate(module.types[block][1]):
                    offset = module.member_decorations.get((block, idx), {}).get(_DEC_OFFSET, 0)
                    size = module.type_size(member_type)
                    members.append(
                        (
                            module.member_names.get((block, idx), ""),
                            offset,
                            size,
                            module.type_str(member_type),
                        )
                    )
                    if size is not None:
                        extent = max(extent, offset + size)
                push_constants = SpirvPushConstant(size=extent, members=tuple(members))
            continue

        if storage_class == _SC_PHYSICAL_STORAGE_BUFFER:
            continue  # buffer-device-address pointers travel through push constants
        if _DEC_DESCRIPTOR_SET not in decorations and _DEC_BINDING not in decorations:
            continue

        block = module.pointee(result_type)
        if storage_class == _SC_STORAGE_BUFFER:
            descriptor_type = "storage_buffer"
        elif storage_class == _SC_UNIFORM:
            descriptor_type = "storage_buffer" if module.is_buffer_block(block) else "uniform_buffer"
        elif storage_class == _SC_UNIFORM_CONSTANT:
            descriptor_type = "uniform_constant"
        else:
            descriptor_type = "other"
        if decorations.get(_DEC_NON_WRITABLE):
            access = "read_only"
        elif decorations.get(_DEC_NON_READABLE):
            access = "write_only"
        else:
            access = "read_write"
        bindings.append(
            SpirvBinding(
                set=decorations.get(_DEC_DESCRIPTOR_SET, 0),
                binding=decorations.get(_DEC_BINDING, 0),
                storage_class=_SC_NAMES.get(storage_class, f"sc{storage_class}"),
                descriptor_type=descriptor_type,
                name=module.names.get(result_id, ""),
                access=access,
                array_stride=module.array_stride(block) if block is not None else None,
                block_size=module.type_size(block) if block is not None else None,
            )
        )
    bindings.sort(key=lambda b: (b.set, b.binding))

    spec_constants: List[SpirvSpecConstant] = []
    for type_id, result_id, literals in module.spec_constants:
        spec_id = module.decorations.get(result_id, {}).get(_DEC_SPEC_ID)
        if spec_id is None:
            continue
        spec_constants.append(
            SpirvSpecConstant(
                id=spec_id,
                name=module.names.get(result_id, ""),
                type=module.type_str(type_id),
                default=module.literal_value(type_id, literals),
            )
        )
    spec_constants.sort(key=lambda c: c.id)

    return SpirvInfo(
        version=version,
        generator=module.header[2],
        bound=module.header[3],
        capabilities=tuple(module.capabilities),
        extensions=tuple(module.extensions),
        entry_points=entry_points,
        bindings=tuple(bindings),
        push_constants=push_constants,
        spec_constants=tuple(spec_constants),
    )


def check_dispatchable(info: SpirvInfo, *, entry_point: Optional[str] = None) -> None:
    """Raise :class:`SpirvLayoutError` unless the module can be normalized for the dispatcher.

    Entry-point names, descriptor sets and binding numbers are no longer restrictions:
    :class:`SpirvKernel` rewrites them before dispatch. What still has to hold is that there
    is a compute entry point to run and that every descriptor the module declares is a
    storage buffer.
    """
    compute = [e for e in info.entry_points if e.execution_model == "GLCompute"]
    if not compute:
        raise SpirvLayoutError(
            "SPIR-V module has no GLCompute entry point; the dispatcher only runs compute shaders"
        )
    names = [e.name for e in compute]
    if entry_point is None and len(compute) > 1:
        raise SpirvLayoutError(
            f"SPIR-V module declares {len(compute)} compute entry points ({', '.join(names)}); "
            "select one with entry_point=..."
        )
    if entry_point is not None and entry_point not in names:
        raise SpirvLayoutError(
            f"no compute entry point named {entry_point!r}; available: {', '.join(names)}"
        )

    for b in info.bindings:
        if b.descriptor_type == "storage_buffer":
            continue
        label = f"binding (set={b.set}, binding={b.binding})"
        if b.name:
            label += f" '{b.name}'"
        if b.descriptor_type == "uniform_constant":
            raise SpirvLayoutError(
                f"{label} is a UniformConstant descriptor (image/sampler); "
                "the SPIR-V dispatcher only binds storage buffers today"
            )
        if b.descriptor_type == "uniform_buffer":
            raise SpirvLayoutError(
                f"{label} is a uniform buffer (UBO); the SPIR-V dispatcher binds storage buffers only"
            )
        raise SpirvLayoutError(
            f"{label} uses storage class {b.storage_class}, which the SPIR-V dispatcher cannot bind"
        )

    seen: Dict[Tuple[int, int], SpirvBinding] = {}
    for b in info.bindings:
        key = (b.set, b.binding)
        if key in seen:
            raise SpirvLayoutError(
                f"module declares two descriptors at (set={b.set}, binding={b.binding}): "
                f"{seen[key].storage_class} {seen[key].name or '<unnamed>'} and "
                f"{b.storage_class} {b.name or '<unnamed>'}; a Vulkan descriptor set cannot hold both"
            )
        seen[key] = b


def _str_words(text: str) -> List[int]:
    raw = text.encode("utf-8") + b"\x00"
    raw = raw.ljust((len(raw) + 3) & ~3, b"\x00")
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def _rewrite_module(spv: bytes, entry_id: int, entry_name: str, remap: Dict[int, int]) -> bytes:
    """Return ``spv`` with ``entry_id`` renamed to ``main`` and descriptor bindings remapped.

    ``remap`` maps SPIR-V variable result ids to the binding numbers the native dispatcher
    expects (0..N-1 in buffer order); every descriptor set is flattened into set 0. The
    module is returned untouched when nothing needs changing.
    """
    module = _Module(spv)
    needs_rewrite = entry_name != _ENTRY_POINT_REQUIRED
    for var_id, new_binding in remap.items():
        decorations = module.decorations.get(var_id, {})
        if (
            decorations.get(_DEC_BINDING, 0) != new_binding
            or decorations.get(_DEC_DESCRIPTOR_SET, 0) != 0
        ):
            needs_rewrite = True
            break
    if not needs_rewrite:
        return bytes(spv)

    out: List[int] = list(module.header)
    for op, words in module.insts:
        operands = list(words[1:])
        if op == _OP_ENTRY_POINT and len(operands) >= 3 and operands[1] == entry_id:
            _name, next_index = _decode_string(operands, 2)
            operands = [
                operands[0],
                operands[1],
                *_str_words(_ENTRY_POINT_REQUIRED),
                *operands[next_index:],
            ]
        elif op == _OP_DECORATE and len(operands) >= 3 and operands[0] in remap:
            if operands[1] == _DEC_BINDING:
                operands[2] = int(remap[operands[0]])
            elif operands[1] == _DEC_DESCRIPTOR_SET:
                operands[2] = 0
        out.append(((1 + len(operands)) << 16) | op)
        out.extend(operands)
    return struct.pack(f"<{len(out)}I", *out)


# --- Khronos spirv-* tool wrappers ----------------------------------------------------------


def find_spirv_tool(name: str) -> Optional[str]:
    """Locate a ``spirv-*`` CLI (env override, PATH, Python prefix, VULKAN_SDK)."""
    from .slang import _find_tool_binary

    return _find_tool_binary(name, extra_win_name=f"{name}.exe")


def is_spirv_tool_available(name: str) -> bool:
    """Return True when the named ``spirv-*`` tool can be located."""
    return find_spirv_tool(name) is not None


def _run_spirv_tool(name: str, spv: bytes, args: Sequence[str], *, capture: bool) -> bytes:
    tool = find_spirv_tool(name)
    if tool is None:
        raise SpirvToolError(
            f"{name} not found — install the SPIR-V tools (Vulkan SDK, or `spirv-tools` via pixi) "
            f"or set {name.upper().replace('-', '_')} in the environment"
        )
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "module.spv"
        src.write_bytes(bytes(spv))
        cmd = [tool, *args, str(src)]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            raise SpirvToolError(
                f"{name} failed (exit {proc.returncode}):\n"
                f"{proc.stdout.decode('utf-8', 'replace')}\n{proc.stderr.decode('utf-8', 'replace')}"
            )
        return proc.stdout if capture else b""


def validate_spirv(
    spv: Union[bytes, bytearray, memoryview],
    *,
    target_env: Optional[str] = None,
) -> None:
    """Run ``spirv-val`` on a module; raises :class:`SpirvToolError` when it is invalid."""
    from .kernel import _SPIRV_TARGET_SPECS, resolve_spirv_target_env

    env = target_env or resolve_spirv_target_env()
    if env not in _SPIRV_TARGET_SPECS:
        raise ValueError(f"Unsupported target_env={env!r}; expected one of {tuple(_SPIRV_TARGET_SPECS)}")
    _run_spirv_tool("spirv-val", bytes(spv), ["--target-env", env], capture=False)


def disassemble_spirv(spv: Union[bytes, bytearray, memoryview]) -> str:
    """Return human-readable SPIR-V assembly via ``spirv-dis``."""
    return _run_spirv_tool("spirv-dis", bytes(spv), [], capture=True).decode("utf-8", "replace")


def optimize_spirv(
    spv: Union[bytes, bytearray, memoryview],
    *,
    passes: Optional[Sequence[str]] = None,
) -> bytes:
    """Optimize a module with ``spirv-opt`` (``-O`` by default, or ``--passes=...``)."""
    args = ["-O"] if not passes else [f"--passes={','.join(passes)}"]
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "optimized.spv"
        tool = find_spirv_tool("spirv-opt")
        if tool is None:
            raise SpirvToolError(
                "spirv-opt not found — install the SPIR-V tools (Vulkan SDK, or `spirv-tools` via pixi)"
            )
        src = Path(td) / "module.spv"
        src.write_bytes(bytes(spv))
        proc = subprocess.run([tool, *args, str(src), "-o", str(out)], capture_output=True)
        if proc.returncode != 0 or not out.is_file():
            raise SpirvToolError(
                "spirv-opt failed (exit "
                f"{proc.returncode}):\n{proc.stdout.decode('utf-8', 'replace')}\n"
                f"{proc.stderr.decode('utf-8', 'replace')}"
            )
        return out.read_bytes()


# --- compile / load / dispatch --------------------------------------------------------------


def compile_glsl(
    source: str,
    *,
    target_env: Optional[str] = None,
    use_cache: bool = True,
) -> bytes:
    """Compile GLSL 450 compute source to SPIR-V bytes (libshaderc or glslangValidator)."""
    from .kernel import _compile_glsl_to_spirv

    return _compile_glsl_to_spirv(source, target_env=target_env, use_cache=use_cache)


def load_spirv(
    source: Union[bytes, bytearray, memoryview, str, Path],
    *,
    name: Optional[str] = None,
    entry_point: Optional[str] = None,
    validate_layout: bool = True,
) -> "SpirvKernel":
    """Load SPIR-V from bytes or a ``.spv`` file and return a dispatchable kernel.

    ``entry_point`` selects which compute entry point to run when the module declares more
    than one (defaults to the only one). ``validate_layout=True`` (default) rejects modules
    the dispatcher cannot run — no compute entry point, or descriptors that are not storage
    buffers — as :class:`SpirvLayoutError` instead of a driver error at dispatch time.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        data = path.read_bytes()
        name = name or path.stem
    else:
        data = bytes(source)
    return SpirvKernel(data, name=name, entry_point=entry_point, validate_layout=validate_layout)


class SpirvKernel:
    """A loaded SPIR-V compute module bound to vkCascade's zero-copy dispatch path.

    Modules from other tools keep their own entry-point names, sets and binding numbers: the
    native dispatcher takes the entry point and storage-buffer binding numbers as parameters.
    Modules that use descriptor sets other than 0 are rewritten first (sets flattened into
    set 0, bindings renumbered, entry point renamed to ``main``) before dispatch.

    Buffers are passed positionally (ascending ``(set, binding)`` order) or by name /
    ``(set, binding)`` through ``binding_map``. Push constants are raw bytes; the module's
    expected size is ``info.push_constants.size``.
    """

    def __init__(
        self,
        spirv: Union[bytes, bytearray, memoryview],
        *,
        name: Optional[str] = None,
        entry_point: Optional[str] = None,
        validate_layout: bool = True,
    ) -> None:
        self.spirv = bytes(spirv)
        self.name = name or "spirv_kernel"
        self.info = describe_spirv(self.spirv)
        self._module: Optional[_Module] = None
        self._normalized: Dict[Tuple[Tuple[int, int], ...], bytes] = {}
        self.entry_point = self._select_entry_point(entry_point)
        if validate_layout:
            check_dispatchable(self.info, entry_point=self.entry_point)

    def _select_entry_point(self, entry_point: Optional[str]) -> str:
        compute = [e for e in self.info.entry_points if e.execution_model == "GLCompute"]
        if not compute:
            raise SpirvLayoutError(
                "SPIR-V module has no GLCompute entry point; the dispatcher only runs compute shaders"
            )
        names = [e.name for e in compute]
        if entry_point is None:
            if len(compute) > 1:
                raise SpirvLayoutError(
                    f"SPIR-V module declares {len(compute)} compute entry points ({', '.join(names)}); "
                    "select one with entry_point=..."
                )
            return names[0]
        if entry_point not in names:
            raise SpirvLayoutError(
                f"no compute entry point named {entry_point!r}; available: {', '.join(names)}"
            )
        return entry_point

    @property
    def module(self) -> _Module:
        if self._module is None:
            self._module = _Module(self.spirv)
        return self._module

    def _resolve_binding_key(self, key: Any) -> SpirvBinding:
        bindings = self.info.bindings
        if isinstance(key, tuple) and len(key) == 2:
            for b in bindings:
                if (b.set, b.binding) == (int(key[0]), int(key[1])):
                    return b
            raise SpirvLayoutError(f"module declares no binding (set={key[0]}, binding={key[1]})")
        if isinstance(key, int) and not isinstance(key, bool):
            for b in bindings:
                if b.set == 0 and b.binding == key:
                    return b
            raise SpirvLayoutError(f"module declares no binding {key} in descriptor set 0")
        if isinstance(key, str):
            matches = [b for b in bindings if b.name == key]
            if not matches:
                raise SpirvLayoutError(
                    f"module declares no binding named {key!r} (names come from SPIR-V debug info)"
                )
            if len(matches) > 1:
                raise SpirvLayoutError(f"binding name {key!r} is ambiguous; use (set, binding) keys")
            return matches[0]
        raise TypeError(
            "binding_map keys must be a binding name, a binding number, or a (set, binding) "
            f"tuple; got {type(key).__name__}"
        )

    def normalized_spirv(
        self, bindings: Optional[Sequence[Tuple[int, int]]] = None
    ) -> bytes:
        """Return a fully normalized copy of the module (entry point ``main``, set 0, bindings 0..N-1).

        ``bindings`` is the ``(set, binding)`` order the buffers will be bound in; it defaults
        to the module's own order (ascending ``(set, binding)``). Dispatch only needs this
        rewritten form for modules that use descriptor sets other than 0; otherwise the entry
        point and binding numbers are passed to the native dispatcher directly. The result is
        cached per order, and the original bytes are returned untouched when no rewrite is
        needed.
        """
        order: Tuple[Tuple[int, int], ...] = (
            tuple((int(s), int(b)) for s, b in bindings)
            if bindings is not None
            else tuple((b.set, b.binding) for b in self.info.bindings)
        )
        cached = self._normalized.get(order)
        if cached is not None:
            return cached

        var_by_key = {(s, b): var_id for var_id, s, b, _sc in self.module.descriptor_vars()}
        remap: Dict[int, int] = {}
        for index, key in enumerate(order):
            var_id = var_by_key.get(key)
            if var_id is None:
                raise SpirvLayoutError(f"module declares no binding (set={key[0]}, binding={key[1]})")
            remap[var_id] = index

        entry_id = self.module.entry_id(self.entry_point)
        if entry_id is None:
            raise SpirvLayoutError(f"entry point {self.entry_point!r} not found while normalizing")
        data = _rewrite_module(self.spirv, entry_id, self.entry_point, remap)
        self._normalized[order] = data
        return data

    def __repr__(self) -> str:
        return (
            f"SpirvKernel(name={self.name!r}, spirv={len(self.spirv)} bytes, "
            f"entry={self.entry_point!r}, local_size={self.info.local_size}, "
            f"bindings={[(b.set, b.binding) for b in self.info.bindings]})"
        )

    @property
    def push_constant_size(self) -> int:
        return self.info.push_constants.size if self.info.push_constants is not None else 0

    def groups_for(self, elements: int, dim: int = 0) -> Tuple[int, int, int]:
        """Workgroup grid covering ``elements`` items along ``dim`` using the module's local size."""
        local = self.info.local_size
        if local is None:
            raise SpirvLayoutError(
                f"{self.name}: module does not declare a LocalSize execution mode; pass an explicit grid"
            )
        size = local[dim]
        if size <= 0:
            raise SpirvLayoutError(f"{self.name}: invalid local size {local}")
        grid = [1, 1, 1]
        grid[dim] = max(1, (int(elements) + size - 1) // size)
        return (grid[0], grid[1], grid[2])

    def dispatch(
        self,
        *buffers: Any,
        grid: Union[int, Tuple[int, ...]] = (1, 1, 1),
        push_constants: Union[bytes, bytearray] = b"",
        spec_constants: Optional[Dict[int, Any]] = None,
        binding_map: Optional[Dict[Any, Any]] = None,
        offsets: Optional[Sequence[int]] = None,
        required_subgroup_size: Optional[int] = None,
        require_full_subgroups: bool = False,
        robustness: object = "default",
    ) -> None:
        """Dispatch the module once.

        Parameters
        ----------
        buffers:
            GPU arrays (``vnp.ndarray``) or ``DeviceBuffer`` objects, one per declared
            storage-buffer binding, in ascending ``(set, binding)`` order. Ignored when
            ``binding_map`` is given.
        grid:
            Workgroup counts ``gx`` or ``(gx, gy, gz)``; see :meth:`groups_for`.
        push_constants:
            Raw push-constant bytes; must be at least ``info.push_constants.size`` and is
            padded to a 4-byte multiple.
        spec_constants:
            ``{constant_id: value}`` specialization constants (see ``info.spec_constants``).
        binding_map:
            ``{key: buffer}`` to bind buffers by name (when the compiler emitted SPIR-V debug
            info), by binding number in set 0, or by ``(set, binding)`` tuple. Every declared
            binding must appear exactly once; the module is normalized so the buffers can sit
            at any sets and binding numbers the shader chose.
        """
        declared = self.info.bindings
        if binding_map is None:
            ordered = list(declared)
            bufs = list(buffers)
            if len(bufs) != len(ordered):
                raise ValueError(
                    f"{self.name} declares {len(ordered)} storage-buffer binding(s) "
                    f"({[(b.set, b.binding) for b in ordered]}), got {len(bufs)} buffer(s); "
                    "pass binding_map={...} to bind by name or (set, binding)"
                )
        else:
            resolved: Dict[Tuple[int, int], Any] = {}
            for key, buf in binding_map.items():
                b = self._resolve_binding_key(key)
                binding_key = (b.set, b.binding)
                if binding_key in resolved:
                    raise SpirvLayoutError(
                        f"binding (set={b.set}, binding={b.binding}) was supplied more than once"
                    )
                resolved[binding_key] = buf
            missing = [(b.set, b.binding) for b in declared if (b.set, b.binding) not in resolved]
            if missing:
                raise SpirvLayoutError(
                    f"{self.name}: no buffer supplied for binding(s) {missing}; declared bindings "
                    f"are {[(b.set, b.binding) for b in declared]}"
                )
            ordered = sorted(declared, key=lambda b: (b.set, b.binding))
            bufs = [resolved[(b.set, b.binding)] for b in ordered]

        order = [(b.set, b.binding) for b in ordered]
        if all(b.set == 0 for b in ordered):
            # Native path: entry point name and binding numbers go straight to the dispatcher.
            spv: Union[bytes, bytearray, memoryview] = self.spirv
            entry_name: Optional[str] = self.entry_point
            binding_numbers: Optional[List[int]] = [b.binding for b in ordered]
        else:
            # Descriptor sets other than 0: flatten them and renumber the bindings.
            spv = self.normalized_spirv(order)
            entry_name = None  # normalization renames the selected entry point to "main"
            binding_numbers = None

        pc = bytes(push_constants)
        needed = self.push_constant_size
        if len(pc) < needed:
            raise ValueError(
                f"{self.name} expects {needed} push-constant bytes "
                f"({self.info.push_constants.describe() if self.info.push_constants else ''}), got {len(pc)}"
            )
        if len(pc) % 4:
            pc += b"\x00" * (-len(pc) % 4)

        if isinstance(grid, int):
            g = (int(grid), 1, 1)
        elif len(grid) == 2:
            g = (int(grid[0]), int(grid[1]), 1)
        elif len(grid) == 3:
            g = (int(grid[0]), int(grid[1]), int(grid[2]))
        else:
            raise ValueError(f"grid must be an int or a 2/3-tuple, got {grid!r}")

        from ._backend import dispatch_spv_gpu

        dispatch_spv_gpu(
            spv,
            bufs,
            pc,
            g,
            offsets,
            spec_constants=spec_constants,
            required_subgroup_size=required_subgroup_size,
            require_full_subgroups=require_full_subgroups,
            robustness=robustness,
            entry_point=entry_name,
            bindings=binding_numbers,
        )

    def __getitem__(self, grid: Union[int, Tuple[int, ...]]):
        """Return a launcher bound to ``grid``: ``kernel[gx](*buffers, push_constants=...)``."""

        def _launch(*buffers: Any, **kwargs: Any) -> None:
            self.dispatch(*buffers, grid=grid, **kwargs)

        return _launch
