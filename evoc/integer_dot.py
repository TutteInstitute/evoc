"""Integer dot products of 8- and 4-bit codes with int8 weights, and prefetch hints.

Ported from PyNNDescent 0.8 (``pynndescent.integer_dot`` and the prefetch
helpers of ``pynndescent.utils``).

The SQ8 kernels score a code row against int8 weights as ``sum_j w_j * c_j``,
with ``c`` the unsigned codes. These intrinsics compute that sum 64 bytes at a
time, with the best kernel family the target offers (chosen when they compile,
see ``available_modes``):

* "vnni": AVX-512 VNNI ``vpdpbusd`` (64 u8 x s8 products per instruction);
* "i8mm": AArch64 I8MM ``usdot`` (16 u8 x s8 products into 4 x i32), four
  independent accumulators per row (Apple M2 and later);
* "dotprod": AArch64 DotProd ``sdot`` on the codes shifted by -128, plus
  ``128 * sum(w)`` (Apple M1);
* "generic": portable vector IR (``zext(c) * sext(w)`` reduced with
  ``llvm.vector.reduce.add``) that LLVM lowers as best it can (LLVM 22 emits
  ``usdot`` for it on I8MM CPUs, widening multiplies elsewhere on AArch64).

Code rows and weight rows must be padded
(with zeros) to a multiple of ``CODE_ALIGNMENT`` bytes, and be at most
``MAX_CODE_BYTES`` wide so the int32 sums cannot overflow.

For 4-bit codes byte ``t`` packs dimension ``2t`` in its low nibble and
``2t + 1`` in its high nibble; the weights are then a (2, n_bytes) array of the
weights for the low and the high nibbles.
"""
import platform
import sys

import numpy as np
from llvmlite import ir
from numba import types
from numba.core import cgutils, config
import numba
from numba.extending import intrinsic

CODE_ALIGNMENT = 64
# Sums accumulate in int32: each byte adds at most 255 * 128 in magnitude (for
# 4-bit codes, two nibble sums of at most 15 * 128 each), so rows of up to this
# many bytes cannot overflow.
MAX_CODE_BYTES = (2**31 - 1) // (255 * 128)

# Apple silicon has 128-byte cache lines; elsewhere assume 64.
CACHE_LINE_BYTES = (
    128 if sys.platform == "darwin" and platform.machine() == "arm64" else 64
)

_I8 = ir.IntType(8)
_I32 = ir.IntType(32)
_V16I8 = ir.VectorType(_I8, 16)
_V4I32 = ir.VectorType(_I32, 4)
_V8I16 = ir.VectorType(ir.IntType(16), 8)
_V64I8 = ir.VectorType(_I8, 64)
_V32I16 = ir.VectorType(ir.IntType(16), 32)
_V16I32 = ir.VectorType(_I32, 16)
_V64I32 = ir.VectorType(_I32, 64)


def _target_cpu():
    """(cpu name, feature list) numba compiles for; the list may be empty when
    LLVM does not report host features (as on macOS), the name never is."""
    import llvmlite.binding as llvm_binding

    cpu_name = config.CPU_NAME
    if cpu_name and cpu_name != "host":
        features = [f for f in (config.CPU_FEATURES or "").split(",") if f]
        return cpu_name, features, False
    try:
        host = llvm_binding.get_host_cpu_features()
        features = ["+" + k for k, v in host.items() if v]
    except Exception:
        features = []
    return llvm_binding.get_host_cpu_name(), features, True


def _target_has_vnni():
    """Whether numba compiles for a CPU with AVX-512 VNNI (and BW)."""
    try:
        _, features, _ = _target_cpu()
    except Exception:
        return False
    return "+avx512vnni" in features and "+avx512bw" in features


def _darwin_sysctl_flag(name):
    import ctypes
    import ctypes.util

    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    value = ctypes.c_int(0)
    size = ctypes.c_size_t(ctypes.sizeof(value))
    if libc.sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None, 0):
        return False
    return value.value == 1


def _apple_cpu_features(cpu_name):
    """(dotprod, i8mm) of an LLVM ``apple-*`` CPU name: M1 (and A14) have
    DotProd only; M2 / A15 and later have both."""
    name = cpu_name.lower()
    if name in ("apple-m1", "apple-a14", "apple-a13", "apple-a12"):
        return name != "apple-a12", False
    if name.startswith("apple-"):
        return True, True
    return False, False


def _aarch64_features():
    """(dotprod, i8mm): whether numba compiles for an AArch64 CPU with the
    DotProd (sdot / udot) and I8MM (usdot) extensions.

    LLVM reports no host CPU features on macOS, so there the sysctl
    ``hw.optional.arm.FEAT_*`` flags decide, and failing those the CPU name.
    """
    try:
        cpu_name, features, is_host = _target_cpu()
    except Exception:
        return False, False
    if is_host and platform.machine().lower() not in ("arm64", "aarch64"):
        return False, False
    if features:
        return "+dotprod" in features, "+i8mm" in features
    if is_host and sys.platform == "darwin":
        try:
            return (
                _darwin_sysctl_flag("hw.optional.arm.FEAT_DotProd"),
                _darwin_sysctl_flag("hw.optional.arm.FEAT_I8MM"),
            )
        except Exception:
            pass
    return _apple_cpu_features(cpu_name)


def _target_has_dotprod():
    return _aarch64_features()[0]


def _target_has_i8mm():
    return _aarch64_features()[1]


TARGET_HAS_VNNI = _target_has_vnni()
TARGET_HAS_DOTPROD, TARGET_HAS_I8MM = _aarch64_features()


def available_modes():
    """Integer dot kernel families this target can compile, best first."""
    modes = []
    if TARGET_HAS_VNNI:
        modes.append("vnni")
    if TARGET_HAS_I8MM:
        modes.append("i8mm")
    if TARGET_HAS_DOTPROD:
        modes.append("dotprod")
    modes.append("generic")
    return modes


def _default_mode():
    """The best available family, or ``EVOC_INTEGER_DOT`` if set to an
    available one (for benchmarking the families against each other). The
    numba disk cache does not see this choice: use a separate
    ``NUMBA_CACHE_DIR`` per family."""
    import os

    requested = os.environ.get("EVOC_INTEGER_DOT", "").strip().lower()
    if requested in available_modes():
        return requested
    return available_modes()[0]


# The kernel family the default dot_u8 / dot4_u8 / dot_u4 / dot4_u4 use
INTEGER_DOT_MODE = _default_mode()


def aligned_padded_codes(codes):
    """``codes`` with rows zero-padded to a multiple of ``CODE_ALIGNMENT`` bytes,
    starting on a ``CODE_ALIGNMENT`` boundary (``codes`` itself if it already is)."""
    n, width = codes.shape
    padded_width = -(-width // CODE_ALIGNMENT) * CODE_ALIGNMENT
    if (
        padded_width == width
        and codes.flags.c_contiguous
        and codes.dtype == np.uint8
        and codes.ctypes.data % CODE_ALIGNMENT == 0
    ):
        return codes
    out = aligned_empty((n, padded_width), np.uint8)
    block = 65536
    for start in range(0, n, block):
        out[start : start + block, :width] = codes[start : start + block]
    out[:, width:] = 0
    return out


def aligned_empty(shape, dtype, alignment=CODE_ALIGNMENT):
    """An uninitialised C array whose data starts on an ``alignment`` boundary."""
    n_bytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    buffer = np.empty(n_bytes + alignment, dtype=np.uint8)
    offset = -buffer.ctypes.data % alignment
    return buffer[offset : offset + n_bytes].view(dtype).reshape(shape)


def _is_codes(codes):
    return isinstance(codes, types.Array) and codes.ndim == 2 and codes.dtype == types.uint8


def _is_query(query):
    return isinstance(query, types.Array) and query.ndim == 2 and query.dtype == types.int8


def _row_pointer(context, builder, array_type, array_value, row_value, row_type):
    array = context.make_array(array_type)(context, builder, array_value)
    row = context.cast(builder, row_value, row_type, types.intp)
    zero = context.get_constant(types.intp, 0)
    pointer = cgutils.get_item_pointer(
        context, builder, array_type, array, [row, zero], wraparound=False
    )
    return builder.bitcast(pointer, _I8.as_pointer())


def _load(builder, base, offset, vector_type):
    pointer = builder.bitcast(builder.gep(base, [offset]), vector_type.as_pointer())
    return builder.load(pointer, align=1)


def _nibbles(builder, chunk, vector_type, word_type, n_bytes):
    """(low, high) nibbles of each byte of ``chunk``."""
    mask = ir.Constant(vector_type, [15] * n_bytes)
    shift = ir.Constant(word_type, [4] * (n_bytes // 2))
    low = builder.and_(chunk, mask)
    high = builder.and_(
        builder.bitcast(builder.lshr(builder.bitcast(chunk, word_type), shift), vector_type),
        mask,
    )
    return low, high


class _Accumulator:
    """A running ``sum_j c_j * w_j`` over 64-byte chunks (c unsigned, w signed),
    for the "vnni" and "generic" kernel families."""

    def __init__(self, builder, mode):
        self.builder = builder
        self.vnni = mode == "vnni"
        if self.vnni:
            fnty = ir.FunctionType(_V16I32, [_V16I32, _V16I32, _V16I32])
            self.dpbusd = cgutils.get_or_insert_function(
                builder.module, fnty, "llvm.x86.avx512.vpdpbusd.512"
            )
            self.slot = cgutils.alloca_once_value(builder, ir.Constant(_V16I32, None))
        else:
            fnty = ir.FunctionType(_I32, [_V64I32])
            self.reduce = cgutils.get_or_insert_function(
                builder.module, fnty, "llvm.vector.reduce.add.v64i32"
            )
            self.slot = cgutils.alloca_once_value(builder, ir.Constant(_I32, 0))

    def add(self, codes, weights):
        builder = self.builder
        if self.vnni:
            value = builder.call(
                self.dpbusd,
                [
                    builder.load(self.slot),
                    builder.bitcast(codes, _V16I32),
                    builder.bitcast(weights, _V16I32),
                ],
            )
        else:
            products = builder.mul(
                builder.zext(codes, _V64I32), builder.sext(weights, _V64I32)
            )
            value = builder.add(builder.load(self.slot), builder.call(self.reduce, [products]))
        builder.store(value, self.slot)

    def total(self):
        value = self.builder.load(self.slot)
        if self.vnni:
            fnty = ir.FunctionType(_I32, [_V16I32])
            reduce = cgutils.get_or_insert_function(
                self.builder.module, fnty, "llvm.vector.reduce.add.v16i32"
            )
            return self.builder.call(reduce, [value])
        return value


def _setup(context, builder, sig, args, n_rows, nibbles):
    codes_type, query_type = sig.args[0], sig.args[-1]
    row_pointers = [
        _row_pointer(context, builder, codes_type, args[0], args[1 + r], sig.args[1 + r])
        for r in range(n_rows)
    ]
    query = context.make_array(query_type)(context, builder, args[-1])
    width = builder.extract_value(query.shape, 1)
    query_rows = [
        _row_pointer(
            context,
            builder,
            query_type,
            args[-1],
            context.get_constant(types.intp, h),
            types.intp,
        )
        for h in range(2 if nibbles else 1)
    ]
    return row_pointers, query_rows, width


def _emit_dots_wide(context, builder, sig, args, n_rows, nibbles, mode):
    """vnni / generic: 64-byte vectors per step."""
    row_pointers, query_rows, width = _setup(context, builder, sig, args, n_rows, nibbles)
    halves = 2 if nibbles else 1
    accumulators = [[_Accumulator(builder, mode) for _ in range(halves)] for _ in range(n_rows)]
    n_chunks = builder.lshr(width, ir.Constant(width.type, 6))
    with cgutils.for_range(builder, n_chunks) as loop:
        offset = builder.shl(loop.index, ir.Constant(width.type, 6))
        weights = [_load(builder, q, offset, _V64I8) for q in query_rows]
        for r in range(n_rows):
            chunk = _load(builder, row_pointers[r], offset, _V64I8)
            parts = _nibbles(builder, chunk, _V64I8, _V32I16, 64) if nibbles else (chunk,)
            for h in range(halves):
                accumulators[r][h].add(parts[h], weights[h])
    totals = []
    for r in range(n_rows):
        total = accumulators[r][0].total()
        if nibbles:
            total = builder.add(total, accumulators[r][1].total())
        totals.append(total)
    return totals


# Independent NEON accumulators per row: one per 16-byte quarter of a chunk,
# so consecutive dot instructions do not wait on each other.
_NEON_LANES = 4


def _emit_dots_neon(context, builder, sig, args, n_rows, nibbles, mode):
    """i8mm: ``usdot`` (u8 x s8 into 4 x i32 per 16 bytes). dotprod: ``sdot``
    on the codes shifted to signed (c - 128, by flipping the top bit), plus
    ``128 * sum(w)`` (summed with ``sdot`` against ones, once per weight row
    and shared by the rows); 4-bit codes need no shift."""
    row_pointers, query_rows, width = _setup(context, builder, sig, args, n_rows, nibbles)
    halves = 2 if nibbles else 1
    name = "usdot" if mode == "i8mm" else "sdot"
    dot = cgutils.get_or_insert_function(
        builder.module,
        ir.FunctionType(_V4I32, [_V4I32, _V16I8, _V16I8]),
        f"llvm.aarch64.neon.{name}.v4i32.v16i8",
    )
    zero = ir.Constant(_V4I32, None)
    # One accumulator per row and lane: both nibbles of 4-bit codes add into
    # it (two dependent dots per chunk), so dot4_u4 keeps 16 accumulators
    # rather than 32, which with the weights and chunks would not fit in the
    # 32 NEON registers.
    slots = [
        [cgutils.alloca_once_value(builder, zero) for _ in range(_NEON_LANES)]
        for _ in range(n_rows)
    ]
    nibble_mask = ir.Constant(_V16I8, [15] * 16)
    nibble_shift = ir.Constant(_V16I8, [4] * 16)
    # dotprod's sdot needs signed codes: 8-bit codes are shifted by -128 and
    # corrected with 128 * sum(w); nibbles (0..15) are already valid int8.
    signed = mode == "dotprod" and not nibbles
    if signed:
        weight_sums = [
            [cgutils.alloca_once_value(builder, zero) for _ in range(_NEON_LANES)]
            for _ in range(halves)
        ]
        flip = ir.Constant(_V16I8, [-128] * 16)
        ones = ir.Constant(_V16I8, [1] * 16)
    n_chunks = builder.lshr(width, ir.Constant(width.type, 6))
    with cgutils.for_range(builder, n_chunks) as loop:
        base = builder.shl(loop.index, ir.Constant(width.type, 6))
        for lane in range(_NEON_LANES):
            offset = builder.add(base, ir.Constant(width.type, 16 * lane))
            weights = [_load(builder, q, offset, _V16I8) for q in query_rows]
            if signed:
                for h in range(halves):
                    slot = weight_sums[h][lane]
                    builder.store(
                        builder.call(dot, [builder.load(slot), weights[h], ones]), slot
                    )
            for r in range(n_rows):
                chunk = _load(builder, row_pointers[r], offset, _V16I8)
                if nibbles:
                    # Byte-wise shift (one ushr): the high nibble needs no mask
                    parts = (
                        builder.and_(chunk, nibble_mask),
                        builder.lshr(chunk, nibble_shift),
                    )
                else:
                    parts = (chunk,)
                slot = slots[r][lane]
                value = builder.load(slot)
                for h in range(halves):
                    codes = builder.xor(parts[h], flip) if signed else parts[h]
                    value = builder.call(dot, [value, codes, weights[h]])
                builder.store(value, slot)
    reduce = cgutils.get_or_insert_function(
        builder.module, ir.FunctionType(_I32, [_V4I32]), "llvm.vector.reduce.add.v4i32"
    )

    def reduced(lane_slots):
        value = builder.load(lane_slots[0])
        for slot in lane_slots[1:]:
            value = builder.add(value, builder.load(slot))
        return builder.call(reduce, [value])

    correction = None
    if signed:
        correction = ir.Constant(_I32, 0)
        for h in range(halves):
            correction = builder.add(correction, reduced(weight_sums[h]))
        correction = builder.shl(correction, ir.Constant(_I32, 7))
    totals = []
    for r in range(n_rows):
        total = reduced(slots[r])
        if signed:
            total = builder.add(total, correction)
        totals.append(total)
    return totals


def _typer(n_rows, nibbles, mode):
    emit = _emit_dots_neon if mode in ("i8mm", "dotprod") else _emit_dots_wide

    def typer(typingctx, codes, *rest):
        rows, query = rest[:-1], rest[-1]
        if len(rows) != n_rows or not _is_codes(codes) or not _is_query(query):
            return None
        if not all(isinstance(r, types.Integer) for r in rows):
            return None
        return_type = types.int32 if n_rows == 1 else types.UniTuple(types.int32, n_rows)
        sig = return_type(codes, *rows, query)

        def codegen(context, builder, sig, args):
            totals = emit(context, builder, sig, args, n_rows, nibbles, mode)
            if n_rows == 1:
                return totals[0]
            return context.make_tuple(builder, sig.return_type, totals)

        return sig, codegen

    return typer


def kernels_for(mode):
    """``(dot_u8, dot4_u8, dot_u4, dot4_u4)`` of one kernel family ("vnni",
    "i8mm", "dotprod" or "generic"); only families in :func:`available_modes`
    compile on this target. The module-level kernels are those of
    ``INTEGER_DOT_MODE``."""
    if mode not in ("vnni", "i8mm", "dotprod", "generic"):
        raise ValueError(f"unknown integer dot mode {mode!r}")

    @intrinsic
    def dot_u8(typingctx, codes, row, query):
        """``sum_j codes[row, j] * query[0, j]`` as int32 (rows padded to 64 bytes)."""
        return _typer(1, False, mode)(typingctx, codes, row, query)

    @intrinsic
    def dot4_u8(typingctx, codes, row0, row1, row2, row3, query):
        """``dot_u8`` for four rows at once (sharing the query loads)."""
        return _typer(4, False, mode)(typingctx, codes, row0, row1, row2, row3, query)

    @intrinsic
    def dot_u4(typingctx, codes, row, query):
        """``sum_t low(codes[row, t]) * query[0, t] + high(codes[row, t]) * query[1, t]``."""
        return _typer(1, True, mode)(typingctx, codes, row, query)

    @intrinsic
    def dot4_u4(typingctx, codes, row0, row1, row2, row3, query):
        """``dot_u4`` for four rows at once (sharing the query loads)."""
        return _typer(4, True, mode)(typingctx, codes, row0, row1, row2, row3, query)

    return dot_u8, dot4_u8, dot_u4, dot4_u4


dot_u8, dot4_u8, dot_u4, dot4_u4 = kernels_for(INTEGER_DOT_MODE)


# --------------------------------------------------------------------------
# Signed x signed: exact dot products of int8 data rows
# --------------------------------------------------------------------------
#
# ``dot_s8(data, row, query)`` is ``sum_j data[row, j] * query[j]`` for int8
# ``data`` (2-D, C order) and an int8 ``query`` vector (1-D, C order), with
# ``query.shape[0]`` the row width; ``dot4_s8`` does four rows at once, sharing
# the query loads. Rows need no padding or alignment: whole 64-byte chunks
# first, then 16-byte chunks, then single bytes.
#
# The sums are exact: every product is at most 128 * 128 in magnitude, so rows
# of up to ``MAX_S8_BYTES`` bytes cannot overflow int32. (The "vnni" family's
# intermediate sums can wrap, but wrap-around int32 arithmetic is exact modulo
# 2**32, so the result is still exact whenever it fits.)
MAX_S8_BYTES = (2**31 - 1) // (128 * 128)

_V32I8 = ir.VectorType(_I8, 32)
_V8I32 = ir.VectorType(_I32, 8)
_V16I16 = ir.VectorType(ir.IntType(16), 16)
_V8I64 = ir.VectorType(ir.IntType(64), 8)


def _x86_feature(name):
    """Whether numba compiles for an x86 CPU with LLVM feature ``name``."""
    try:
        _, features, _ = _target_cpu()
    except Exception:
        return False
    return "+" + name in features


TARGET_HAS_AVXVNNIINT8 = _x86_feature("avxvnniint8")
TARGET_HAS_AVX2 = _x86_feature("avx2")

S8_MODES = ("vnni_int8", "vnni", "avx2", "i8mm", "dotprod", "generic")


def _s8_modes_from_flags(vnni_int8=False, vnni=False, avx2=False, i8mm=False, dotprod=False):
    """Signed-dot families a target with these features compiles, best first.
    I8MM adds nothing for s8 x s8 (``sdot`` is the DotProd instruction), so
    "i8mm" only appears as the u8 family; its CPUs use "dotprod" here."""
    modes = []
    if vnni_int8:
        modes.append("vnni_int8")
    if vnni:
        modes.append("vnni")
    if avx2:
        modes.append("avx2")
    if dotprod or i8mm:
        modes.append("dotprod")
    modes.append("generic")
    return modes


def available_s8_modes():
    """Signed integer dot kernel families this target can compile, best first."""
    return _s8_modes_from_flags(
        vnni_int8=TARGET_HAS_AVXVNNIINT8,
        vnni=TARGET_HAS_VNNI,
        avx2=TARGET_HAS_AVX2,
        i8mm=TARGET_HAS_I8MM,
        dotprod=TARGET_HAS_DOTPROD,
    )


def _default_s8_mode():
    """The best available signed family, or ``EVOC_INTEGER_DOT`` if set to an
    available one ("i8mm" maps to "dotprod")."""
    import os

    requested = os.environ.get("EVOC_INTEGER_DOT", "").strip().lower()
    if requested == "i8mm":
        requested = "dotprod"
    if requested in available_s8_modes():
        return requested
    return available_s8_modes()[0]


# The kernel family the default dot_s8 / dot4_s8 use
S8_DOT_MODE = _default_s8_mode()


def _is_s8_rows(data):
    return (
        isinstance(data, types.Array)
        and data.ndim == 2
        and data.dtype == types.int8
        and data.layout == "C"
    )


def _is_s8_vector(query):
    return (
        isinstance(query, types.Array)
        and query.ndim == 1
        and query.dtype == types.int8
        and query.layout == "C"
    )


def _vector_pointer(context, builder, array_type, array_value):
    array = context.make_array(array_type)(context, builder, array_value)
    return builder.bitcast(array.data, _I8.as_pointer())


def _sum_lanes(builder, value, vector_type):
    reduce = cgutils.get_or_insert_function(
        builder.module,
        ir.FunctionType(vector_type.element, [vector_type]),
        f"llvm.vector.reduce.add.v{vector_type.count}i{vector_type.element.width}",
    )
    return builder.call(reduce, [value])


def _generic_s8_dot(builder, x, q, n_bytes):
    """``sum(sext(x) * sext(q))`` of two ``n_bytes`` int8 vectors, as int32."""
    wide = ir.VectorType(_I32, n_bytes)
    return _sum_lanes(builder, builder.mul(builder.sext(x, wide), builder.sext(q, wide)), wide)


def _emit_s8_tail(builder, row_pointers, query_pointer, start, width, totals, chunk_dot=None):
    """Add bytes ``start:width`` of each row's dot product to ``totals``: whole
    16-byte chunks as vectors (``chunk_dot(x, q)``, generic IR by default),
    then single bytes."""
    if chunk_dot is None:
        chunk_dot = lambda x, q: _generic_s8_dot(builder, x, q, 16)
    one = ir.Constant(width.type, 1)
    n16 = builder.lshr(width, ir.Constant(width.type, 4))
    slots = [cgutils.alloca_once_value(builder, total) for total in totals]
    with cgutils.for_range_slice(
        builder, builder.lshr(start, ir.Constant(width.type, 4)), n16, one
    ) as (index, _):
        offset = builder.shl(index, ir.Constant(width.type, 4))
        q = _load(builder, query_pointer, offset, _V16I8)
        for r, pointer in enumerate(row_pointers):
            x = _load(builder, pointer, offset, _V16I8)
            slot = slots[r]
            builder.store(builder.add(builder.load(slot), chunk_dot(x, q)), slot)
    with cgutils.for_range_slice(
        builder, builder.shl(n16, ir.Constant(width.type, 4)), width, one
    ) as (index, _):
        q = builder.sext(builder.load(builder.gep(query_pointer, [index])), _I32)
        for r, pointer in enumerate(row_pointers):
            x = builder.sext(builder.load(builder.gep(pointer, [index])), _I32)
            slot = slots[r]
            builder.store(builder.add(builder.load(slot), builder.mul(x, q)), slot)
    return [builder.load(slot) for slot in slots]


def _emit_s8_neon(builder, row_pointers, query_pointer, width, mode):
    """dotprod / i8mm: ``sdot`` (s8 x s8 into 4 x i32 per 16 bytes), with one
    accumulator per row and 16-byte quarter of each 64-byte chunk."""
    dot = cgutils.get_or_insert_function(
        builder.module,
        ir.FunctionType(_V4I32, [_V4I32, _V16I8, _V16I8]),
        "llvm.aarch64.neon.sdot.v4i32.v16i8",
    )
    zero = ir.Constant(_V4I32, None)
    n_rows = len(row_pointers)
    slots = [
        [cgutils.alloca_once_value(builder, zero) for _ in range(_NEON_LANES)]
        for _ in range(n_rows)
    ]
    n_chunks = builder.lshr(width, ir.Constant(width.type, 6))
    with cgutils.for_range(builder, n_chunks) as loop:
        base = builder.shl(loop.index, ir.Constant(width.type, 6))
        for lane in range(_NEON_LANES):
            offset = builder.add(base, ir.Constant(width.type, 16 * lane))
            q = _load(builder, query_pointer, offset, _V16I8)
            for r in range(n_rows):
                x = _load(builder, row_pointers[r], offset, _V16I8)
                slot = slots[r][lane]
                builder.store(builder.call(dot, [builder.load(slot), x, q]), slot)
    # The 16-byte tail chunks go to lane 0 with sdot, then single bytes
    one = ir.Constant(width.type, 1)
    n16 = builder.lshr(width, ir.Constant(width.type, 4))
    with cgutils.for_range_slice(
        builder, builder.shl(n_chunks, ir.Constant(width.type, 2)), n16, one
    ) as (index, _):
        offset = builder.shl(index, ir.Constant(width.type, 4))
        q = _load(builder, query_pointer, offset, _V16I8)
        for r in range(n_rows):
            x = _load(builder, row_pointers[r], offset, _V16I8)
            slot = slots[r][0]
            builder.store(builder.call(dot, [builder.load(slot), x, q]), slot)
    totals = []
    for r in range(n_rows):
        value = builder.load(slots[r][0])
        for slot in slots[r][1:]:
            value = builder.add(value, builder.load(slot))
        totals.append(_sum_lanes(builder, value, _V4I32))
    return _emit_s8_tail(
        builder, row_pointers, query_pointer, builder.shl(n16, ir.Constant(width.type, 4)),
        width, totals,
    )


def _slice_mask(start, n):
    """shufflevector mask selecting lanes ``start:start + n``."""
    return ir.Constant(ir.VectorType(_I32, n), list(range(start, start + n)))


def _pmaddwd_emulated(builder, a, b):
    """Generic IR with ``vpmaddwd``'s semantics (v16i16 x v16i16 -> v8i32:
    lane i is ``a[2i] * b[2i] + a[2i + 1] * b[2i + 1]``)."""
    lanes = []
    for parity in range(2):
        mask = ir.Constant(ir.VectorType(_I32, 8), list(range(parity, 16, 2)))
        lanes.append(
            builder.mul(
                builder.sext(builder.shuffle_vector(a, a, mask), _V8I32),
                builder.sext(builder.shuffle_vector(b, b, mask), _V8I32),
            )
        )
    return builder.add(lanes[0], lanes[1])


def _emit_s8_wide(builder, row_pointers, query_pointer, width, mode):
    """The x86 and generic families, 64-byte chunks per step:

    * vnni_int8: AVX-VNNI-INT8 ``vpdpbssd`` (s8 x s8, 32 bytes per instruction);
    * vnni: AVX-512 ``vpdpbusd`` is u8 x s8, so each data chunk has its sign
      bits flipped (``x ^ 0x80`` read as u8 is ``x + 128``) and the sums are
      corrected by ``128 * sum(q)``. ``sum(q)`` comes from ``vpsadbw`` of the
      flipped query (``sum(q + 128)``), once per chunk and shared by the rows;
    * avx2: bytes sign-extended to i16 and multiplied with ``vpmaddwd``
      (LLVM lowers the generic IR of four rows to 32-bit multiplies);
    * generic: ``sext(x) * sext(q)`` reduced with ``llvm.vector.reduce.add``
      (``sdot`` on AArch64 DotProd CPUs, widening multiplies elsewhere).

    "vnni_emulated" and "avx2_emulated" (tests only) emit the same algebra
    with the x86 instructions replaced by generic IR, so it runs on any CPU.
    """
    n_rows = len(row_pointers)
    n_chunks = builder.lshr(width, ir.Constant(width.type, 6))
    vnni = mode in ("vnni", "vnni_emulated")
    avx2 = mode in ("avx2", "avx2_emulated")
    native = not mode.endswith("_emulated")
    if mode == "vnni_int8":
        accumulator_type = _V8I32
        dpbssd = cgutils.get_or_insert_function(
            builder.module,
            ir.FunctionType(_V8I32, [_V8I32, _V8I32, _V8I32]),
            "llvm.x86.avx2.vpdpbssd.256",
        )
    elif vnni:
        accumulator_type = _V16I32
        q_sum = cgutils.alloca_once_value(builder, ir.Constant(_V8I64, None))
        flip = ir.Constant(_V64I8, [-128] * 64)
        if native:
            dpbusd = cgutils.get_or_insert_function(
                builder.module,
                ir.FunctionType(_V16I32, [_V16I32, _V16I32, _V16I32]),
                "llvm.x86.avx512.vpdpbusd.512",
            )
            psadbw = cgutils.get_or_insert_function(
                builder.module,
                ir.FunctionType(_V8I64, [_V64I8, _V64I8]),
                "llvm.x86.avx512.psad.bw.512",
            )
    elif avx2:
        accumulator_type = _V8I32
    else:
        accumulator_type = _I32
    # Every x86 family here implies AVX2: vpmaddwd for the 16-byte tail chunks
    pmaddwd = None
    if mode in ("vnni_int8", "vnni", "avx2"):
        pmaddwd = cgutils.get_or_insert_function(
            builder.module,
            ir.FunctionType(_V8I32, [_V16I16, _V16I16]),
            "llvm.x86.avx2.pmadd.wd",
        )
    slots = [
        cgutils.alloca_once_value(builder, ir.Constant(accumulator_type, 0 if accumulator_type is _I32 else None))
        for _ in range(n_rows)
    ]

    def madd(a, b):
        if pmaddwd is not None:
            return builder.call(pmaddwd, [a, b])
        return _pmaddwd_emulated(builder, a, b)

    def tail_dot(x, q):
        product = madd(builder.sext(x, _V16I16), builder.sext(q, _V16I16))
        return _sum_lanes(builder, product, _V8I32)

    with cgutils.for_range(builder, n_chunks) as loop:
        offset = builder.shl(loop.index, ir.Constant(width.type, 6))
        q = _load(builder, query_pointer, offset, _V64I8)
        if mode == "vnni_int8":
            q_parts = [
                builder.bitcast(builder.shuffle_vector(q, q, _slice_mask(32 * h, 32)), _V8I32)
                for h in range(2)
            ]
        elif vnni:
            q_flipped = builder.xor(q, flip)
            if native:
                sad = builder.call(psadbw, [q_flipped, ir.Constant(_V64I8, None)])
            else:
                total = _sum_lanes(builder, builder.zext(q_flipped, _V64I32), _V64I32)
                sad = builder.insert_element(
                    ir.Constant(_V8I64, None),
                    builder.zext(total, ir.IntType(64)),
                    ir.Constant(_I32, 0),
                )
            builder.store(builder.add(builder.load(q_sum), sad), q_sum)
            q_words = builder.bitcast(q, _V16I32)
        elif avx2:
            q_wide = builder.sext(q, ir.VectorType(ir.IntType(16), 64))
            q_parts = [
                builder.shuffle_vector(q_wide, q_wide, _slice_mask(16 * h, 16)) for h in range(4)
            ]
        for r in range(n_rows):
            x = _load(builder, row_pointers[r], offset, _V64I8)
            slot = slots[r]
            value = builder.load(slot)
            if mode == "vnni_int8":
                for h in range(2):
                    x_part = builder.bitcast(
                        builder.shuffle_vector(x, x, _slice_mask(32 * h, 32)), _V8I32
                    )
                    value = builder.call(dpbssd, [value, x_part, q_parts[h]])
            elif vnni:
                x_unsigned = builder.xor(x, flip)
                if native:
                    value = builder.call(
                        dpbusd, [value, builder.bitcast(x_unsigned, _V16I32), q_words]
                    )
                else:
                    # Lane placement does not matter: only the lane sum is used
                    products = builder.mul(
                        builder.zext(x_unsigned, _V64I32), builder.sext(q, _V64I32)
                    )
                    value = builder.add(
                        value,
                        builder.insert_element(
                            ir.Constant(_V16I32, None),
                            _sum_lanes(builder, products, _V64I32),
                            ir.Constant(_I32, 0),
                        ),
                    )
            elif avx2:
                x_wide = builder.sext(x, ir.VectorType(ir.IntType(16), 64))
                parts = [
                    madd(builder.shuffle_vector(x_wide, x_wide, _slice_mask(16 * h, 16)), q_parts[h])
                    for h in range(4)
                ]
                value = builder.add(
                    value, builder.add(builder.add(parts[0], parts[1]), builder.add(parts[2], parts[3]))
                )
            else:
                value = builder.add(value, _generic_s8_dot(builder, x, q, 64))
            builder.store(value, slot)

    if vnni:
        # sum(q) over the chunks = sum(q + 128) - 128 * 64 * n_chunks; the
        # correction is 128 * sum(q), all modulo 2**32
        flipped_sum = builder.trunc(_sum_lanes(builder, builder.load(q_sum), _V8I64), _I32)
        n_bytes = builder.trunc(builder.shl(n_chunks, ir.Constant(width.type, 6)), _I32)
        q_total = builder.sub(flipped_sum, builder.shl(n_bytes, ir.Constant(_I32, 7)))
        correction = builder.shl(q_total, ir.Constant(_I32, 7))
    totals = []
    for r in range(n_rows):
        total = builder.load(slots[r])
        if accumulator_type is not _I32:
            total = _sum_lanes(builder, total, accumulator_type)
        if vnni:
            total = builder.sub(total, correction)
        totals.append(total)
    return _emit_s8_tail(
        builder, row_pointers, query_pointer, builder.shl(n_chunks, ir.Constant(width.type, 6)),
        width, totals, tail_dot if (vnni or avx2 or mode == "vnni_int8") else None,
    )


def emit_s8_dots(builder, row_pointers, query_pointer, width, mode):
    """IR for ``sum_j row[j] * query[j]`` (int32) of each ``row_pointers`` row
    (i8 pointers) against ``query_pointer``, ``width`` bytes each (an integer
    value), with the ``mode`` kernel family."""
    if mode in ("i8mm", "dotprod"):
        return _emit_s8_neon(builder, row_pointers, query_pointer, width, mode)
    return _emit_s8_wide(builder, row_pointers, query_pointer, width, mode)


def _typer_s8(n_rows, mode):
    def typer(typingctx, data, *rest):
        rows, query = rest[:-1], rest[-1]
        if len(rows) != n_rows or not _is_s8_rows(data) or not _is_s8_vector(query):
            return None
        if not all(isinstance(r, types.Integer) for r in rows):
            return None
        return_type = types.int32 if n_rows == 1 else types.UniTuple(types.int32, n_rows)
        sig = return_type(data, *rows, query)

        def codegen(context, builder, sig, args):
            data_type, query_type = sig.args[0], sig.args[-1]
            row_pointers = [
                _row_pointer(context, builder, data_type, args[0], args[1 + r], sig.args[1 + r])
                for r in range(n_rows)
            ]
            query_pointer = _vector_pointer(context, builder, query_type, args[-1])
            query = context.make_array(query_type)(context, builder, args[-1])
            width = builder.extract_value(query.shape, 0)
            totals = emit_s8_dots(builder, row_pointers, query_pointer, width, mode)
            if n_rows == 1:
                return totals[0]
            return context.make_tuple(builder, sig.return_type, totals)

        return sig, codegen

    return typer


def s8_kernels_for(mode):
    """``(dot_s8, dot4_s8)`` of one signed kernel family ("vnni_int8",
    "vnni", "avx2", "i8mm", "dotprod" or "generic"); only families in
    :func:`available_s8_modes` (plus "i8mm" where "dotprod" is) compile on
    this target. The module-level kernels are those of ``S8_DOT_MODE``."""
    if mode not in S8_MODES + ("vnni_emulated", "avx2_emulated"):
        raise ValueError(f"unknown signed integer dot mode {mode!r}")

    @intrinsic
    def dot_s8(typingctx, data, row, query):
        """``sum_j data[row, j] * query[j]`` as int32 (int8 data, C order)."""
        return _typer_s8(1, mode)(typingctx, data, row, query)

    @intrinsic
    def dot4_s8(typingctx, data, row0, row1, row2, row3, query):
        """``dot_s8`` for four rows at once (sharing the query loads)."""
        return _typer_s8(4, mode)(typingctx, data, row0, row1, row2, row3, query)

    return dot_s8, dot4_s8


dot_s8, dot4_s8 = s8_kernels_for(S8_DOT_MODE)


# --------------------------------------------------------------------------
# Prefetch hints
# --------------------------------------------------------------------------


def _emit_prefetch(builder, pointer):
    byte_pointer = _I8.as_pointer()
    function_type = ir.FunctionType(ir.VoidType(), [byte_pointer, _I32, _I32, _I32])
    prefetch = cgutils.get_or_insert_function(
        builder.module, function_type, "llvm.prefetch.p0"
    )
    # read access, high temporal locality, data cache
    builder.call(
        prefetch,
        [builder.bitcast(pointer, byte_pointer), _I32(0), _I32(3), _I32(1)],
    )


@intrinsic
def prefetch_element(typingctx, data, row, col):
    """Hint the CPU to fetch the cache line holding ``data[row, col]`` (2-D C array)."""
    if not isinstance(data, types.Array) or data.ndim != 2:
        return None

    def codegen(context, builder, sig, args):
        array_type = sig.args[0]
        array = context.make_array(array_type)(context, builder, args[0])
        r = context.cast(builder, args[1], sig.args[1], types.intp)
        c = context.cast(builder, args[2], sig.args[2], types.intp)
        pointer = cgutils.get_item_pointer(
            context, builder, array_type, array, [r, c], wraparound=False
        )
        _emit_prefetch(builder, pointer)
        return context.get_dummy_value()

    return types.void(data, row, col), codegen


@numba.njit(inline="always")
def prefetch_row(data, row, n_lines):
    """Prefetch up to ``n_lines`` cache lines (``CACHE_LINE_BYTES`` each) of ``data[row]``."""
    step = max(1, CACHE_LINE_BYTES // data.itemsize)
    n_columns = data.shape[1]
    end = min(n_columns, n_lines * step)
    for col in range(0, end, step):
        prefetch_element(data, row, col)
    if end == n_columns and n_columns > 0:
        # Rows need not start on a cache line, so the last element may sit on
        # one more line than the stride covers.
        prefetch_element(data, row, n_columns - 1)


def default_prefetch_lines(data):
    """Cache lines to prefetch per candidate row: whole rows up to 1 KB, for
    longer rows only the first 512 bytes (the hardware prefetcher follows the
    rest; upstream measured whole long rows 4-8% slower)."""
    row_bytes = data.shape[1] * data.itemsize
    lines = -(-row_bytes // CACHE_LINE_BYTES)
    if row_bytes <= 1024:
        return lines
    return 512 // CACHE_LINE_BYTES


# --------------------------------------------------------------------------
# Float rounding order
# --------------------------------------------------------------------------

# Register class of a float32 in inline assembly, per architecture
_FLOAT_REGISTER = {"arm64": "w", "aarch64": "w", "x86_64": "x", "amd64": "x"}.get(
    platform.machine().lower()
)


@intrinsic
def float32_barrier(typingctx, x):
    """``x`` unchanged, but opaque to the optimiser: fastmath reassociation
    cannot move a multiplication across it, so ``float32_barrier(a * b) * c``
    always rounds ``a * b`` first. (numba applies a caller's fastmath flags to
    the code it inlines, so a callee without fastmath does not fix the order.)
    An empty inline assembly statement that keeps ``x`` in its register; on
    architectures without a known float register class it is a no-op."""
    if not isinstance(x, types.Float) or x.bitwidth != 32:
        return None

    def codegen(context, builder, sig, args):
        if _FLOAT_REGISTER is None:
            return args[0]
        asm = ir.InlineAsm(
            ir.FunctionType(ir.FloatType(), [ir.FloatType()]),
            "",
            f"={_FLOAT_REGISTER},0",
            side_effect=False,
        )
        return builder.call(asm, [args[0]])

    return types.float32(x), codegen
