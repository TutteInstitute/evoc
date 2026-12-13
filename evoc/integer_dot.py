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
