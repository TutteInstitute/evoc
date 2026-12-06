import numba
import numpy as np
import pytest

from evoc.integer_dot import dot_u4, dot_u8
from evoc.quantization import (
    _clipped_column_ranges,
    _code_statistics,
    code_layout_scales,
    dot_distance_to_internal,
    encode,
    encode_sq8_build,
    fit_scalar_quantizer,
    integer_dot_query,
    sq8_build_codes,
)


def _unit_rows(n, dim, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((10, dim)).astype(np.float32)
    data = centres[rng.integers(0, 10, n)] + 0.7 * rng.standard_normal((n, dim))
    data = data.astype(np.float32)
    return data / np.linalg.norm(data, axis=1, keepdims=True)


@numba.njit
def _code_distances(codes, weights, offset, scale, bits):
    n = codes.shape[0]
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        if bits == 8:
            s = dot_u8(codes, i, weights)
        else:
            s = dot_u4(codes, i, weights)
        out[i] = offset + scale * np.float32(s)
    return out


@numba.njit
def _build_distances(codes, weights, meta, p):
    n = codes.shape[0]
    out = np.empty(n, dtype=np.float32)
    for q in range(n):
        out[q] = meta[p, 1] + meta[p, 2] * np.float32(dot_u8(codes, q, weights[p]))
    return out


@numba.njit
def _to_internal(d):
    out = np.empty_like(d)
    for i in range(d.shape[0]):
        out[i] = dot_distance_to_internal(d[i])
    return out


def _query(query, bits, lo, scales, codes):
    layout = code_layout_scales(scales, bits, codes.shape[1])
    means, _ = _code_statistics(codes, layout, False)
    weights = np.zeros(means.shape, dtype=np.int8)
    offset, scale = integer_dot_query(query, bits, lo, scales, means, weights)
    return weights, offset, scale, means


@pytest.mark.parametrize("dim", [96, 384, 768])
def test_sq8_code_distance_within_bound(dim):
    # Few rows: the code ranges are the full ranges, so no value is clamped
    # and the error obeys a deterministic bound.
    data = _unit_rows(800, dim)
    lo, scales = fit_scalar_quantizer(data, 8)
    codes = encode(data, lo, scales, 8)
    unpadded = codes[:, :dim].astype(np.float64)
    for p in (0, 17, 400):
        q = data[p]
        weights, offset, scale, means = _query(q, 8, lo, scales, codes)
        approx = _code_distances(codes, weights, offset, scale, 8)
        exact = 1.0 - data.astype(np.float64) @ q.astype(np.float64)
        step = -scale
        # Code rounding moves each x_j by at most scale_j / 2; weight rounding
        # moves each u_j by at most step / 2, weighted by the code's distance
        # from its mean (the mean part is corrected for).
        bound = 0.5 * np.sum(np.abs(q) * scales) + 0.5 * step * np.abs(
            unpadded - means[0, :dim]
        ).sum(axis=1)
        assert np.all(np.abs(approx - exact) <= bound + 1e-4)
        # In practice the errors are far smaller than the bound
        assert np.mean(np.abs(approx - exact)) < 0.01
        assert np.corrcoef(approx, exact)[0, 1] > 0.995


def test_sq8_code_distances_rank_neighbours():
    data = _unit_rows(5000, 512)
    codes, weights, meta = encode_sq8_build(data)
    k = 15
    recalls = []
    for p in range(0, 5000, 250):
        exact = -(data @ data[p])
        approx = _to_internal(_build_distances(codes, weights, meta, p))
        true = set(np.argsort(exact)[:k])
        found = set(np.argsort(approx)[: int(round(1.25 * k))])
        recalls.append(len(true & found) / k)
        # Internal distances are -similarity; check the units against exact
        close = np.argsort(exact)[:50]
        np.testing.assert_allclose(approx[close], exact[close], atol=0.02)
    assert np.mean(recalls) > 0.97


def test_dot_distance_to_internal_matches_fast_cosine_convention():
    tiny = np.finfo(np.float32).tiny
    d = np.array([0.0, 0.25, 1.0, 1.5], dtype=np.float32)
    out = _to_internal(d)
    np.testing.assert_array_equal(out, np.array([-1.0, -0.75, -tiny, -tiny], np.float32))


@pytest.mark.parametrize("dim", [65, 384])
def test_sq4_code_distance_correlates(dim):
    data = _unit_rows(2000, dim)
    lo, scales = fit_scalar_quantizer(data, 4, clip_quantile=3e-3, random_state=0)
    codes = encode(data, lo, scales, 4)
    assert codes.shape[1] % 64 == 0
    q = data[3]
    weights, offset, scale, _ = _query(q, 4, lo, scales, codes)
    assert weights.shape[0] == 2
    approx = _code_distances(codes, weights, offset, scale, 4)
    exact = 1.0 - data @ q
    assert np.corrcoef(approx, exact)[0, 1] > 0.95
    assert np.mean(np.abs(approx - exact)) < 0.05


def test_sq8_encoding_round_trips_within_half_a_step():
    data = _unit_rows(600, 130)
    lo, scales = fit_scalar_quantizer(data, 8)
    codes = encode(data, lo, scales, 8)
    assert codes.shape == (600, 192)
    assert np.all(codes[:, 130:] == 0)
    decoded = lo + scales * codes[:, :130].astype(np.float32)
    assert np.all(np.abs(decoded - data) <= 0.5 * scales + 1e-6)


def test_clipped_ranges_ignore_outliers():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((20000, 8)).astype(np.float32)
    data[5, 2] = 1000.0
    lo, hi = _clipped_column_ranges(data)
    assert hi[2] < 10.0
    # Features without outliers keep their full range
    np.testing.assert_allclose(hi[0], data[:, 0].max())
    codes, lo2, scales, hi2 = sq8_build_codes(data)
    assert codes[5, 2] == 255
    assert codes.ctypes.data % 64 == 0


def test_constant_features_get_finite_scales():
    data = np.ones((50, 70), dtype=np.float32)
    data[:, :3] = np.random.default_rng(0).standard_normal((50, 3))
    lo, scales = fit_scalar_quantizer(data, 8)
    assert np.all(np.isfinite(1.0 / scales))
    codes, weights, meta = encode_sq8_build(data / np.linalg.norm(data, axis=1, keepdims=True))
    assert np.all(np.isfinite(meta))
