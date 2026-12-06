import numba
import numpy as np
import pytest

from evoc.integer_dot import (
    CODE_ALIGNMENT,
    aligned_padded_codes,
    default_prefetch_lines,
    dot4_u4,
    dot4_u8,
    dot_u4,
    dot_u8,
    prefetch_row,
)


@numba.njit
def _all_dot_u8(codes, weights):
    n = codes.shape[0]
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = dot_u8(codes, i, weights)
    return out


@numba.njit
def _all_dot4_u8(codes, weights):
    n = codes.shape[0]
    out = np.empty(n, dtype=np.int64)
    for i in range(0, n - 3, 4):
        a, b, c, d = dot4_u8(codes, i, i + 1, i + 2, i + 3, weights)
        out[i] = a
        out[i + 1] = b
        out[i + 2] = c
        out[i + 3] = d
    return out


@numba.njit
def _all_dot_u4(codes, weights):
    n = codes.shape[0]
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = dot_u4(codes, i, weights)
    return out


@numba.njit
def _all_dot4_u4(codes, weights):
    n = codes.shape[0]
    out = np.empty(n, dtype=np.int64)
    for i in range(0, n - 3, 4):
        a, b, c, d = dot4_u4(codes, i, i + 1, i + 2, i + 3, weights)
        out[i] = a
        out[i + 1] = b
        out[i + 2] = c
        out[i + 3] = d
    return out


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


@pytest.mark.parametrize("dim", [1, 63, 64, 100, 384, 768, 1536])
def test_dot_u8_matches_numpy(dim):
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


def test_dot_u8_extremes_do_not_overflow():
    dim = 4096
    codes = np.full((4, dim), 255, dtype=np.uint8)
    weights = np.full((1, dim), -128, dtype=np.int8)
    expected = np.full(4, 255 * -128 * dim, dtype=np.int64)
    np.testing.assert_array_equal(_all_dot_u8(aligned_padded_codes(codes), weights), expected)
    np.testing.assert_array_equal(_all_dot4_u8(aligned_padded_codes(codes), weights), expected)


@pytest.mark.parametrize("dim", [3, 64, 129, 768])
def test_dot_u4_matches_numpy(dim):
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
