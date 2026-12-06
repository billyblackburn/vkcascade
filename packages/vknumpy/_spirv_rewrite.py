"""Pure-Python SPIR-V binary rewriter & inspector for Vulkan 1.4 shader controls."""

from __future__ import annotations

import struct
from typing import List, Optional, Tuple

_SPIRV_MAGIC_LE = 0x07230203

_OP_EXTENSION = 10
_OP_ENTRY_POINT = 15
_OP_EXECUTION_MODE = 16
_OP_CAPABILITY = 17
_OP_TYPE_INT = 21
_OP_TYPE_FLOAT = 22
_OP_CONSTANT = 43
_OP_FUNCTION = 54
_OP_DECORATE = 71
_OP_EXECUTION_MODE_ID = 331

_DECORATION_NO_CONTRACTION = 42

_CAP_FLOAT_CONTROLS2 = 6029
_CAP_EXPECT_ASSUME_KHR = 5629

_EXEC_MODE_CONTRACTION_OFF = 31
_EXEC_MODE_FP_FAST_MATH_DEFAULT = 6028

_EXT_FLOAT_CONTROLS2 = "SPV_KHR_float_controls2"

_FP_MODE_MASKS = {
    "default": None,
    "strict": 0x0,       # None: disable contraction/reassociation/fast-math rewrites
    "contract": 0x10000, # AllowContract (FMA allowed, NaN/Inf/SignedZero preserved)
    "fast": 0x7000F,     # NotNaN | NotInf | NSZ | AllowRecip | AllowContract | AllowReassoc | AllowTransform
}


def _encode_inst(opcode: int, words: Tuple[int, ...]) -> Tuple[int, ...]:
    wc = 1 + len(words)
    return ((wc << 16) | opcode, *words)


def _encode_str_words(text: str) -> Tuple[int, ...]:
    raw = text.encode("utf-8") + b"\x00"
    pad_len = (len(raw) + 3) & ~3
    raw = raw.ljust(pad_len, b"\x00")
    return struct.unpack(f"<{pad_len // 4}I", raw)


def _decode_str_words(words: Tuple[int, ...]) -> str:
    raw = struct.pack(f"<{len(words)}I", *words)
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")


def normalize_fp_mode(fp_mode: Optional[str]) -> str:
    """Normalize and validate an ``fp_mode`` option string."""
    if fp_mode is None or fp_mode == "":
        return "default"
    mode = str(fp_mode).strip().lower()
    if mode not in _FP_MODE_MASKS:
        raise ValueError(
            f"Unsupported fp_mode={fp_mode!r}; expected one of {tuple(_FP_MODE_MASKS)}"
        )
    return mode


def _parse_stream(spv_bytes: bytes) -> Optional[Tuple[List[int], List[Tuple[int, Tuple[int, ...]]]]]:
    if len(spv_bytes) < 20 or (len(spv_bytes) % 4) != 0:
        return None
    words = list(struct.unpack(f"<{len(spv_bytes) // 4}I", spv_bytes))
    if words[0] != _SPIRV_MAGIC_LE:
        return None
    insts: List[Tuple[int, Tuple[int, ...]]] = []
    i = 5
    n = len(words)
    while i < n:
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        if wc == 0 or (i + wc) > n:
            return None
        insts.append((op, tuple(words[i : i + wc])))
        i += wc
    return words[:5], insts


def apply_float_controls2(spv_bytes: bytes, fp_mode: Optional[str]) -> bytes:
    """Annotate a SPIR-V compute module with ``SPV_KHR_float_controls2`` ``FPFastMathDefault``.

    Parameters
    ----------
    spv_bytes:
        Input little-endian SPIR-V binary.
    fp_mode:
        ``"default"`` (no-op), ``"strict"`` (IEEE strict, ``0x0``),
        ``"contract"`` (FMA contraction only, ``0x10000``), or
        ``"fast"`` (full fast-math, ``0x7000F``).
    """
    mode = normalize_fp_mode(fp_mode)
    mask = _FP_MODE_MASKS[mode]
    if mask is None:
        return spv_bytes

    parsed = _parse_stream(spv_bytes)
    if parsed is None:
        return spv_bytes
    header, insts = parsed
    # SPV_KHR_float_controls2 requires SPIR-V 1.4+ (vulkan1.2+)
    if header[1] < 0x00010400:
        return spv_bytes

    bound = int(header[3])
    has_fc2_cap = False
    has_fc2_ext = False
    entry_ids: List[int] = []
    float32_id: Optional[int] = None
    uint32_id: Optional[int] = None

    for op, w in insts:
        if op == _OP_CAPABILITY and len(w) >= 2 and w[1] == _CAP_FLOAT_CONTROLS2:
            has_fc2_cap = True
        elif op == _OP_EXTENSION and len(w) >= 2 and _decode_str_words(w[1:]) == _EXT_FLOAT_CONTROLS2:
            has_fc2_ext = True
        elif op == _OP_ENTRY_POINT and len(w) >= 3:
            entry_ids.append(w[2])
        elif op == _OP_TYPE_FLOAT and len(w) >= 3 and w[2] == 32 and float32_id is None:
            float32_id = w[1]
        elif op == _OP_TYPE_INT and len(w) >= 4 and w[2] == 32 and w[3] == 0 and uint32_id is None:
            uint32_id = w[1]

    if not entry_ids or float32_id is None:
        return spv_bytes

    const_words: List[Tuple[int, ...]] = []
    if uint32_id is None:
        uint32_id = bound
        bound += 1
        const_words.append(_encode_inst(_OP_TYPE_INT, (uint32_id, 32, 0)))

    mask_id = bound
    bound += 1
    const_words.append(_encode_inst(_OP_CONSTANT, (uint32_id, mask_id, int(mask))))

    strip_contraction_off = mode in ("fast", "contract")

    # Filter out conflicting or stale modes first
    filtered: List[Tuple[int, Tuple[int, ...]]] = []
    for op, w in insts:
        if (
            op == _OP_EXECUTION_MODE_ID
            and len(w) >= 4
            and w[2] == _EXEC_MODE_FP_FAST_MATH_DEFAULT
            and w[3] == float32_id
        ):
            continue
        if (
            op == _OP_DECORATE
            and len(w) >= 3
            and w[2] == _DECORATION_NO_CONTRACTION
        ):
            continue
        if (
            strip_contraction_off
            and op == _OP_EXECUTION_MODE
            and len(w) >= 3
            and w[2] == _EXEC_MODE_CONTRACTION_OFF
        ):
            continue
        filtered.append((op, w))

    # Locate section insertion indices
    last_cap_idx = -1
    last_ext_idx = -1
    last_exec_idx = -1
    first_func_idx = len(filtered)
    for idx, (op, _) in enumerate(filtered):
        if op == _OP_CAPABILITY:
            last_cap_idx = idx
        elif op == _OP_EXTENSION:
            last_ext_idx = idx
        elif op in (_OP_ENTRY_POINT, _OP_EXECUTION_MODE, _OP_EXECUTION_MODE_ID):
            last_exec_idx = idx
        elif op == _OP_FUNCTION and first_func_idx == len(filtered):
            first_func_idx = idx

    out_words: List[int] = [header[0], header[1], header[2], bound, header[4]]

    for idx, (op, w) in enumerate(filtered):
        if idx == first_func_idx:
            for cw in const_words:
                out_words.extend(cw)

        out_words.extend(w)

        if not has_fc2_cap and idx == last_cap_idx:
            out_words.extend(_encode_inst(_OP_CAPABILITY, (_CAP_FLOAT_CONTROLS2,)))
            has_fc2_cap = True
            if last_ext_idx < 0 and not has_fc2_ext:
                out_words.extend(_encode_inst(_OP_EXTENSION, _encode_str_words(_EXT_FLOAT_CONTROLS2)))
                has_fc2_ext = True

        if not has_fc2_ext and idx == last_ext_idx:
            out_words.extend(_encode_inst(_OP_EXTENSION, _encode_str_words(_EXT_FLOAT_CONTROLS2)))
            has_fc2_ext = True

        if idx == last_exec_idx:
            for ep_id in entry_ids:
                out_words.extend(
                    _encode_inst(_OP_EXECUTION_MODE_ID, (ep_id, _EXEC_MODE_FP_FAST_MATH_DEFAULT, float32_id, mask_id))
                )

    if first_func_idx == len(filtered):
        for cw in const_words:
            out_words.extend(cw)

    return struct.pack(f"<{len(out_words)}I", *out_words)


def has_float_controls2(spv_bytes: bytes) -> Optional[int]:
    """Return the float32 ``FPFastMathDefault`` mask if ``SPV_KHR_float_controls2`` is present, else None."""
    parsed = _parse_stream(spv_bytes)
    if parsed is None:
        return None
    _, insts = parsed

    has_cap = False
    float32_id: Optional[int] = None
    const_vals: dict[int, int] = {}
    mask_id: Optional[int] = None

    for op, w in insts:
        if op == _OP_CAPABILITY and len(w) >= 2 and w[1] == _CAP_FLOAT_CONTROLS2:
            has_cap = True
        elif op == _OP_TYPE_FLOAT and len(w) >= 3 and w[2] == 32 and float32_id is None:
            float32_id = w[1]
        elif op == _OP_CONSTANT and len(w) >= 4:
            const_vals[w[2]] = w[3]
        elif (
            op == _OP_EXECUTION_MODE_ID
            and len(w) >= 5
            and w[2] == _EXEC_MODE_FP_FAST_MATH_DEFAULT
        ):
            if float32_id is None or w[3] == float32_id:
                mask_id = w[4]

    if has_cap and mask_id is not None and mask_id in const_vals:
        return int(const_vals[mask_id])
    return None


def has_expect_assume(spv_bytes: bytes) -> bool:
    """Return True if the SPIR-V module declares ``OpCapability ExpectAssumeKHR``."""
    parsed = _parse_stream(spv_bytes)
    if parsed is None:
        return False
    _, insts = parsed
    return any(op == _OP_CAPABILITY and len(w) >= 2 and w[1] == _CAP_EXPECT_ASSUME_KHR for op, w in insts)


def _spv_runtime_flag(key: str) -> bool:
    try:
        from ._backend import spv_runtime_info
        from .device import is_vulkan_available

        if not is_vulkan_available():
            return False
        return bool(spv_runtime_info().get(key, False))
    except Exception:
        return False


def is_float_controls2_active() -> bool:
    """Return True when the active Vulkan device has ``shaderFloatControls2`` active."""
    return _spv_runtime_flag("float_controls2_active")


def is_expect_assume_active() -> bool:
    """Return True when the active Vulkan device has ``shaderExpectAssume`` active."""
    return _spv_runtime_flag("expect_assume_active")


def maybe_apply_float_controls2(spv_bytes: bytes, fp_mode: Optional[str]) -> bytes:
    """Apply ``SPV_KHR_float_controls2`` rewriting when ``fp_mode != 'default'`` and active."""
    mode = normalize_fp_mode(fp_mode)
    if mode == "default":
        return spv_bytes
    if is_float_controls2_active():
        return apply_float_controls2(spv_bytes, mode)
    return spv_bytes


__all__ = [
    "apply_float_controls2",
    "has_expect_assume",
    "has_float_controls2",
    "is_expect_assume_active",
    "is_float_controls2_active",
    "maybe_apply_float_controls2",
    "normalize_fp_mode",
]
