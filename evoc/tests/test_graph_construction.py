import numpy as np

from evoc.graph_construction import (
    compute_membership_strengths,
    finite_mean_distance,
    neighbor_graph_matrix,
    smooth_knn_dist,
    smooth_knn_dist_serial,
)


def _row_membership_sum(distances, sigma, rho):
    d = distances[1:] - rho
    return np.sum(np.where(d > 0, np.exp(-d / sigma), 1.0))


def test_sigma_finite_for_distances_beyond_one():
    # Rows whose neighbours lie more than ~1 beyond rho need sigma > 1. The
    # bandwidth search doubles sigma until it finds an upper bound; that must
    # not be lost to fastmath folding the "no upper bound yet" test.
    distances = np.array(
        [[0, 5, 10, 20, 30, 40, 50, 60], [0, 0.5, 1.5, 3.0, 4.0, 6.0, 9.0, 12.0]],
        dtype=np.float32,
    )
    k = distances.shape[1]
    for function in (smooth_knn_dist, smooth_knn_dist_serial):
        sigma, rho = function(distances, float(k))
        assert np.all(np.isfinite(sigma))
        assert np.all(sigma > 1.0)
        for i in range(distances.shape[0]):
            assert np.isclose(
                _row_membership_sum(distances[i], sigma[i], rho[i]), np.log2(k), atol=1e-3
            )


def test_infinite_neighbour_distances_are_ignored():
    # Missing neighbours carry infinite distances (unfilled heap slots, or
    # Jaccard similarity 0 for bit-packed data).
    rng = np.random.RandomState(0)
    distances = np.sort(rng.uniform(0.1, 1.0, size=(50, 16)).astype(np.float32), axis=1)
    distances[:, 0] = 0.0
    with_inf = distances.copy()
    with_inf[::5, -1] = np.inf
    k = distances.shape[1]

    sigma, rho = smooth_knn_dist(with_inf, float(k))
    assert np.all(np.isfinite(sigma)) and np.all(np.isfinite(rho))

    # Rows without an infinite distance are unaffected by others that have one
    clean_rows = np.ones(50, dtype=bool)
    clean_rows[::5] = False
    ref_sigma, ref_rho = smooth_knn_dist(distances, float(k))
    np.testing.assert_allclose(sigma[clean_rows], ref_sigma[clean_rows], rtol=1e-5)
    np.testing.assert_array_equal(rho, ref_rho)

    # Edges to missing neighbours get zero weight; the rest are not saturated
    indices = np.tile(np.arange(k, dtype=np.int32), (50, 1))
    _, _, vals = compute_membership_strengths(indices, with_inf, sigma, rho)
    vals = vals.reshape(50, k)
    assert np.all(vals[::5, -1] == 0.0)
    assert np.all(vals[::5, 1:-1].min(axis=1) < 1.0)


def test_rows_without_nonzero_distances_use_finite_mean():
    distances = np.array([[0, 0.5, 0.6, 0.8], [0, 0, 0, np.inf]], dtype=np.float32)
    sigma, rho = smooth_knn_dist(distances, 4.0)
    assert np.all(np.isfinite(sigma))
    assert finite_mean_distance(distances) == np.mean(distances[np.isfinite(distances)])
    assert finite_mean_distance(np.full((2, 2), np.inf, dtype=np.float32)) == 0.0


def test_neighbor_graph_matrix_with_missing_neighbours():
    rng = np.random.RandomState(1)
    n, k = 200, 10
    indices = np.empty((n, k), dtype=np.int32)
    indices[:, 0] = np.arange(n)
    for i in range(n):
        others = np.delete(np.arange(n), i)
        indices[i, 1:] = rng.choice(others, size=k - 1, replace=False)
    distances = np.sort(rng.uniform(0.1, 2.0, size=(n, k)).astype(np.float32), axis=1)
    distances[:, 0] = 0.0
    distances[:3, -1] = np.inf
    indices[:3, -1] = -1
    graph = neighbor_graph_matrix(k, indices, distances)
    assert np.all(np.isfinite(graph.data))
    assert np.all((graph.data > 0) & (graph.data <= 1.0 + 1e-6))
