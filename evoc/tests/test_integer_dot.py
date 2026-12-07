import numba
import numpy as np
import pytest

from evoc.integer_dot import (
    CODE_ALIGNMENT,
    INTEGER_DOT_MODE,
    _apple_cpu_features,
    aligned_padded_codes,
    available_modes,
    default_prefetch_lines,
    kernels_for,
    prefetch_row,
)


def _make_runners(mode):
    dot_u8, dot4_u8, dot_u4, dot4_u4 = kernels_for(mode)

    @numba.njit
    def all_dot_u8(codes, weights):
        n = codes.shape[0]
        out = np.empty(n, dtype=np.int64)
        for i in range(n):
            out[i] = dot_u8(codes, i, weights)
        return out

    @numba.njit
    def all_dot4_u8(codes, weights):
        n = codes.shape[0]
        out = np.zeros(n, dtype=np.int64)
        for i in range(0, n - 3, 4):
            a, b, c, d = dot4_u8(codes, i, i + 1, i + 2, i + 3, weights)
            out[i] = a
            out[i + 1] = b
            out[i + 2] = c
            out[i + 3] = d
        return out

    @numba.njit
    def all_dot_u4(codes, weights):
        n = codes.shape[0]
        out = np.empty(n, dtype=np.int64)
        for i in range(n):
            out[i] = dot_u4(codes, i, weights)
        return out

    @numba.njit
    def all_dot4_u4(codes, weights):
        n = codes.shape[0]
        out = np.zeros(n, dtype=np.int64)
        for i in range(0, n - 3, 4):
            a, b, c, d = dot4_u4(codes, i, i + 1, i + 2, i + 3, weights)
            out[i] = a
            out[i + 1] = b
            out[i + 2] = c
            out[i + 3] = d
        return out

    return all_dot_u8, all_dot4_u8, all_dot_u4, all_dot4_u4


RUNNERS = {mode: _make_runners(mode) for mode in available_modes()}
MODES = list(RUNNERS)


@numba.njit
def _prefetch_all(data, lines):
    for i in range(data.shape[0]):
        prefetch_row(data, i, lines)


def _padded_weights(weights):
    halves, width = weights.shape
    padded = -(-width // CODE_ALIGNMENT) * CODE_ALIGNMENT
    out = np.zeros((halves, padded), dtype=np.int8)
    out[:, :width] = weights
    return out


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dim", [1, 15, 17, 63, 64, 100, 384, 768, 1536])
def test_dot_u8_matches_numpy(mode, dim):
    _all_dot_u8, _all_dot4_u8, _, _ = RUNNERS[mode]
    rng = np.random.default_rng(dim)
    codes = rng.integers(0, 256, (37, dim), dtype=np.uint8)
    weights = rng.integers(-128, 128, (1, dim), dtype=np.int8)
    expected = codes.astype(np.int64) @ weights[0].astype(np.int64)
    padded = aligned_padded_codes(codes)
    assert padded.shape[1] % CODE_ALIGNMENT == 0
    assert padded.ctypes.data % CODE_ALIGNMENT == 0
    w = _padded_weights(weights)
    np.testing.assert_array_equal(_all_dot_u8(padded, w), expected)
    np.testing.assert_array_equal(_all_dot4_u8(padded, w)[:36], expected[:36])


@pytest.mark.parametrize("mode", MODES)
def test_dot_u8_extremes_do_not_overflow(mode):
    _all_dot_u8, _all_dot4_u8, _, _ = RUNNERS[mode]
    dim = 4096
    codes = np.full((4, dim), 255, dtype=np.uint8)
    weights = np.full((1, dim), -128, dtype=np.int8)
    expected = np.full(4, 255 * -128 * dim, dtype=np.int64)
    np.testing.assert_array_equal(_all_dot_u8(aligned_padded_codes(codes), weights), expected)
    np.testing.assert_array_equal(_all_dot4_u8(aligned_padded_codes(codes), weights), expected)
    # and the other signs: zero codes, and largest positive weights
    weights[:] = 127
    expected = np.full(4, 255 * 127 * dim, dtype=np.int64)
    np.testing.assert_array_equal(_all_dot_u8(aligned_padded_codes(codes), weights), expected)
    codes[:] = 0
    np.testing.assert_array_equal(
        _all_dot4_u8(aligned_padded_codes(codes), weights), np.zeros(4, np.int64)
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dim", [3, 31, 64, 129, 768])
def test_dot_u4_matches_numpy(mode, dim):
    _, _, _all_dot_u4, _all_dot4_u4 = RUNNERS[mode]
    rng = np.random.default_rng(dim)
    nibbles = rng.integers(0, 16, (21, dim), dtype=np.uint8)
    if dim % 2:
        nibbles = np.hstack([nibbles, np.zeros((21, 1), dtype=np.uint8)])
    packed = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).astype(np.uint8)
    weights = rng.integers(-128, 128, (nibbles.shape[1],), dtype=np.int8)
    if dim % 2:
        weights[-1] = 0
    expected = nibbles.astype(np.int64) @ weights.astype(np.int64)
    split = np.vstack([weights[0::2], weights[1::2]])
    padded = aligned_padded_codes(packed)
    w = _padded_weights(split)
    np.testing.assert_array_equal(_all_dot_u4(padded, w), expected)
    np.testing.assert_array_equal(_all_dot4_u4(padded, w)[:20], expected[:20])


def test_prefetch_row_runs():
    data = np.random.default_rng(0).standard_normal((10, 700)).astype(np.float32)
    _prefetch_all(data, default_prefetch_lines(data))
    _prefetch_all(aligned_padded_codes(np.zeros((10, 3000), np.uint8)), 4)


def test_default_mode_is_the_best_available():
    assert INTEGER_DOT_MODE == available_modes()[0]
    assert available_modes()[-1] == "generic"


def test_apple_cpu_names():
    assert _apple_cpu_features("apple-m1") == (True, False)
    assert _apple_cpu_features("apple-m2") == (True, True)
    assert _apple_cpu_features("apple-m4") == (True, True)
    assert _apple_cpu_features("skylake-avx512") == (False, False)


@pytest.mark.parametrize("mode", MODES)
def test_dot_u4_extremes(mode):
    # Both nibbles at 15 against the most negative and most positive weights
    # (the NEON kernels add both nibbles into one accumulator)
    _, _, _all_dot_u4, _all_dot4_u4 = RUNNERS[mode]
    n_bytes = 4096
    codes = aligned_padded_codes(np.full((4, n_bytes), 0xFF, dtype=np.uint8))
    for value in (-128, 127):
        weights = np.full((2, n_bytes), value, dtype=np.int8)
        expected = np.full(4, 15 * value * 2 * n_bytes, dtype=np.int64)
        np.testing.assert_array_equal(_all_dot_u4(codes, weights), expected)
        np.testing.assert_array_equal(_all_dot4_u4(codes, weights), expected)


# ---------------------------------------------------------------- signed dots
import evoc.integer_dot as integer_dot  # noqa: E402
from evoc.integer_dot import (  # noqa: E402
    MAX_S8_BYTES,
    S8_DOT_MODE,
    _s8_modes_from_flags,
    available_s8_modes,
    emit_s8_dots,
    s8_kernels_for,
)


def _make_s8_runners(mode):
    dot_s8, dot4_s8 = s8_kernels_for(mode)

    @numba.njit
    def all_dot_s8(data, query, rows):
        out = np.empty(rows.shape[0], dtype=np.int64)
        for i in range(rows.shape[0]):
            out[i] = dot_s8(data, rows[i], query)
        return out

    @numba.njit
    def all_dot4_s8(data, query, rows):
        out = np.zeros(rows.shape[0], dtype=np.int64)
        for i in range(0, rows.shape[0] - 3, 4):
            a, b, c, d = dot4_s8(data, rows[i], rows[i + 1], rows[i + 2], rows[i + 3], query)
            out[i] = a
            out[i + 1] = b
            out[i + 2] = c
            out[i + 3] = d
        return out

    return all_dot_s8, all_dot4_s8


# Every family that runs here, plus the x86 families' algebra emulated in
# generic IR (vpdpbusd's sign flip and correction, vpmaddwd's pairing)
S8_MODES = list(dict.fromkeys(
    available_s8_modes()
    + (["i8mm"] if "dotprod" in available_s8_modes() else [])
    + ["vnni_emulated", "avx2_emulated"]
))
S8_RUNNERS = {mode: _make_s8_runners(mode) for mode in S8_MODES}


def _check_s8(mode, data, query):
    all_dot_s8, all_dot4_s8 = S8_RUNNERS[mode]
    expected = data.astype(np.int64) @ query.astype(np.int64)
    rows = np.arange(data.shape[0], dtype=np.int64)
    np.testing.assert_array_equal(all_dot_s8(data, query, rows), expected)
    rows4 = rows[: data.shape[0] // 4 * 4]
    np.testing.assert_array_equal(all_dot4_s8(data, query, rows4), expected[rows4])
    # Rows in another order, with repeats (each row pointer is independent)
    shuffled = np.random.default_rng(1).integers(0, data.shape[0], 12)
    np.testing.assert_array_equal(all_dot4_s8(data, query, shuffled), expected[shuffled])


@pytest.mark.parametrize("mode", S8_MODES)
@pytest.mark.parametrize(
    "dim", [0, 1, 3, 15, 16, 17, 31, 48, 63, 64, 65, 79, 100, 128, 200, 384, 784, 1280, 3072]
)
def test_dot_s8_matches_numpy(mode, dim):
    rng = np.random.default_rng(dim)
    data = rng.integers(-128, 128, (9, dim), dtype=np.int8)
    _check_s8(mode, data, data[2].copy())
    _check_s8(mode, data, rng.integers(-128, 128, dim, dtype=np.int8))


@pytest.mark.parametrize("mode", S8_MODES)
@pytest.mark.parametrize("dim", [79, 1024, MAX_S8_BYTES])
def test_dot_s8_extremes(mode, dim):
    # -128 * -128 runs reach the int32 bound at MAX_S8_BYTES; mixed signs and
    # the most positive value as well
    rng = np.random.default_rng(0)
    data = np.empty((4, dim), dtype=np.int8)
    data[0] = -128
    data[1] = 127
    data[2] = np.where(rng.random(dim) < 0.5, -128, 127)
    data[3] = -128
    data[3, ::2] = 127
    for query in (np.full(dim, -128, np.int8), np.full(dim, 127, np.int8), data[2].copy()):
        _check_s8(mode, data, query)
    assert MAX_S8_BYTES * 128 * 128 <= 2**31 - 1


@pytest.mark.parametrize("mode", S8_MODES)
def test_dot_s8_readonly_and_row_views(mode):
    rng = np.random.default_rng(3)
    data = rng.integers(-128, 128, (8, 300), dtype=np.int8)
    data.setflags(write=False)
    # the query is a row view of the same (read-only) array
    _check_s8(mode, data, data[5])


def test_s8_mode_dispatch_from_flags():
    assert _s8_modes_from_flags() == ["generic"]
    assert _s8_modes_from_flags(dotprod=True) == ["dotprod", "generic"]
    assert _s8_modes_from_flags(i8mm=True, dotprod=True) == ["dotprod", "generic"]
    assert _s8_modes_from_flags(avx2=True) == ["avx2", "generic"]
    assert _s8_modes_from_flags(vnni=True, avx2=True) == ["vnni", "avx2", "generic"]
    assert _s8_modes_from_flags(vnni_int8=True, vnni=True, avx2=True) == [
        "vnni_int8", "vnni", "avx2", "generic"
    ]
    assert S8_DOT_MODE in available_s8_modes()
    assert available_s8_modes()[-1] == "generic"


def test_s8_feature_detection_from_mocked_cpus(monkeypatch):
    def target(name, features, is_host=False):
        monkeypatch.setattr(integer_dot, "_target_cpu", lambda: (name, features, is_host))

    target("sapphirerapids", ["+avx2", "+avx512bw", "+avx512vnni", "+avx512f"])
    assert integer_dot._target_has_vnni()
    assert integer_dot._x86_feature("avx2")
    assert not integer_dot._x86_feature("avxvnniint8")
    assert integer_dot._aarch64_features() == (False, False)

    target("arrowlake", ["+avx2", "+avxvnni", "+avxvnniint8"])
    assert not integer_dot._target_has_vnni()
    assert integer_dot._x86_feature("avxvnniint8")

    target("znver3", ["+avx2", "+fma"])
    assert integer_dot._x86_feature("avx2") and not integer_dot._target_has_vnni()

    target("neoverse-n1", ["+neon", "+dotprod"])
    assert integer_dot._aarch64_features() == (True, False)
    target("neoverse-v2", ["+neon", "+dotprod", "+i8mm"])
    assert integer_dot._aarch64_features() == (True, True)
    # No features reported: the CPU name decides
    target("apple-m1", [])
    assert integer_dot._aarch64_features() == (True, False)

    # macOS hosts report no LLVM features: the sysctl flags decide
    monkeypatch.setattr(integer_dot.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(integer_dot.sys, "platform", "darwin")
    target("apple-m2", [], is_host=True)
    flags = {"hw.optional.arm.FEAT_DotProd": True, "hw.optional.arm.FEAT_I8MM": False}
    monkeypatch.setattr(integer_dot, "_darwin_sysctl_flag", lambda name: flags[name])
    assert integer_dot._aarch64_features() == (True, False)


def _x86_assembly(mode, n_rows, cpu):
    import llvmlite.binding as llvm_binding
    from llvmlite import ir

    llvm_binding.initialize_all_targets()
    llvm_binding.initialize_all_asmprinters()
    triple = "x86_64-unknown-linux-gnu"
    module = ir.Module()
    module.triple = triple
    i8p = ir.IntType(8).as_pointer()
    function = ir.Function(
        module,
        ir.FunctionType(ir.IntType(32), [i8p] * (n_rows + 1) + [ir.IntType(64)]),
        name="dots",
    )
    builder = ir.IRBuilder(function.append_basic_block("entry"))
    totals = emit_s8_dots(
        builder, list(function.args[:n_rows]), function.args[n_rows], function.args[-1], mode
    )
    value = totals[0]
    for total in totals[1:]:
        value = builder.add(value, total)
    builder.ret(value)
    parsed = llvm_binding.parse_assembly(str(module))
    parsed.verify()
    machine = llvm_binding.Target.from_triple(triple).create_target_machine(cpu=cpu, opt=3)
    return machine.emit_assembly(parsed)


@pytest.mark.parametrize(
    "mode, cpu, instruction",
    [
        ("vnni", "icelake-server", "vpdpbusd"),
        ("vnni_int8", "sierraforest", "vpdpbssd"),
        ("avx2", "x86-64-v3", "vpmaddwd"),
    ],
)
def test_x86_families_select_their_instructions(mode, cpu, instruction):
    # Nothing here can run x86 code: check the instruction selection instead
    try:
        assembly = _x86_assembly(mode, 4, cpu)
    except RuntimeError as error:  # an LLVM build without the X86 target
        pytest.skip(str(error))
    assert instruction in assembly
    if mode == "vnni":
        assert "vpsadbw" in assembly
