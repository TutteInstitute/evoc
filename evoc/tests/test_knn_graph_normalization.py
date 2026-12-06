"""Tests for the parallel unit-norm check and row normalisation used by
``knn_graph`` on float data."""

import numpy as np
import pytest

from evoc.knn_graph import (
    UNIT_NORM_TOLERANCE,
    knn_graph,
    l2_normalize_rows_into,
    rows_are_unit_norm,
)


def _normalised(X):
    X = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (X / norms).astype(np.float32)


def test_rows_are_unit_norm():
    rng = np.random.RandomState(0)
    X = _normalised(rng.normal(size=(1000, 37)))
    assert rows_are_unit_norm(X)
    # zero rows count as normalised
    X[17] = 0.0
    assert rows_are_unit_norm(X)
    assert rows_are_unit_norm(np.empty((0, 5), dtype=np.float32))

    # a single row outside the tolerance, anywhere, fails the check
    for row in [0, 499, 999]:
        Y = X.copy()
        Y[row] *= 1.0 + 4 * UNIT_NORM_TOLERANCE
        assert not rows_are_unit_norm(Y)
        Y = X.copy()
        Y[row] *= 1.0 + 0.2 * UNIT_NORM_TOLERANCE
        assert rows_are_unit_norm(Y)
    assert not rows_are_unit_norm(rng.normal(size=(1000, 37)).astype(np.float32))


def test_l2_normalize_rows_into():
    rng = np.random.RandomState(1)
    X = rng.normal(size=(500, 20)).astype(np.float32) * 10
    X[3] = 0.0
    out = np.empty_like(X)
    l2_normalize_rows_into(X, out)
    np.testing.assert_allclose(out, _normalised(X), rtol=1e-6, atol=1e-7)
    assert np.all(out[3] == 0.0)
    assert rows_are_unit_norm(out)
    # in place
    Y = X.copy()
    l2_normalize_rows_into(Y, Y)
    np.testing.assert_array_equal(Y, out)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_knn_graph_normalises_without_modifying_input(dtype):
    rng = np.random.RandomState(2)
    centers = rng.normal(size=(5, 16))
    X = (centers[rng.randint(0, 5, 600)] + 0.1 * rng.normal(size=(600, 16))) * 3.0
    X = X.astype(dtype)
    X_before = X.copy()

    indices, distances = knn_graph(X, n_neighbors=10, random_state=0, n_jobs=2)
    np.testing.assert_array_equal(X, X_before)

    # Same graph as from the normalised rows
    normalised = np.empty(X.shape, dtype=np.float32)
    l2_normalize_rows_into(np.ascontiguousarray(X, dtype=np.float32), normalised)
    ref_indices, ref_distances = knn_graph(
        normalised, n_neighbors=10, random_state=0, n_jobs=2
    )
    np.testing.assert_array_equal(indices, ref_indices)
    np.testing.assert_array_equal(distances, ref_distances)


def test_knn_graph_accepts_non_contiguous_float_input():
    rng = np.random.RandomState(3)
    X = rng.normal(size=(400, 24))
    view = X[:, ::2]
    indices, distances = knn_graph(view, n_neighbors=8, random_state=0, n_jobs=2)
    ref = knn_graph(
        np.ascontiguousarray(view, dtype=np.float32),
        n_neighbors=8,
        random_state=0,
        n_jobs=2,
    )
    np.testing.assert_array_equal(indices, ref[0])
