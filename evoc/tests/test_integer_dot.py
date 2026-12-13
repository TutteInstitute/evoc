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
