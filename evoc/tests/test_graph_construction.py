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


def _scipy_neighbor_graph(n_neighbors, knn_indices, knn_dists, symmetrize=True):
    """The previous serial scipy implementation of neighbor_graph_matrix."""
    from scipy.sparse import coo_array

    knn_dists = knn_dists.astype(np.float32)
    sigmas, rhos = smooth_knn_dist(knn_dists, float(n_neighbors))
    rows, cols, vals = compute_membership_strengths(knn_indices, knn_dists, sigmas, rhos)
    result = coo_array(
        (vals, (rows, cols)),
        shape=(knn_indices.shape[0], knn_indices.shape[0]),
        dtype=np.float32,
    )
    result.eliminate_zeros()
    if symmetrize:
        transpose = result.transpose()
        result = result + transpose - result.multiply(transpose)
    else:
        result = result.tocsr()
    result.eliminate_zeros()
    return result


def _random_knn(rng, n, k):
    indices = np.empty((n, k), dtype=np.int32)
    indices[:, 0] = np.arange(n)
    for i in range(n):
        others = np.delete(np.arange(n), i)
        # Neighbours near i, so many edges are reciprocal
        near = others[np.argsort(np.abs(others - i) + rng.randint(0, 20, size=n - 1))]
        indices[i, 1:] = near[: k - 1]
    distances = np.sort(rng.uniform(0.1, 2.0, size=(n, k)).astype(np.float32), axis=1)
    distances[:, 0] = 0.0
    return indices, distances


def test_neighbor_graph_matrix_matches_scipy_union():
    from scipy.sparse import csr_array

    rng = np.random.RandomState(3)
    n, k = 1000, 12
    indices, distances = _random_knn(rng, n, k)
    # missing neighbours, infinite distances, duplicate rows
    indices[5, -3:] = -1
    distances[5, -3:] = np.inf
    distances[17, -1] = np.inf
    distances[40, 1:4] = distances[40, 1]
    distances[41] = 0.0
    for symmetrize in (True, False):
        graph = neighbor_graph_matrix(k, indices, distances, symmetrize)
        reference = _scipy_neighbor_graph(k, indices, distances, symmetrize)
        assert isinstance(graph, csr_array)
        assert graph.dtype == np.float32
        assert graph.has_sorted_indices
        reference.sort_indices()
        np.testing.assert_array_equal(graph.indptr, reference.indptr)
        np.testing.assert_array_equal(graph.indices, reference.indices)
        np.testing.assert_allclose(graph.data, reference.data, rtol=0, atol=1e-6)
        if symmetrize:
            assert abs(graph - graph.T).max() == 0.0


def test_neighbor_graph_matrix_sums_duplicate_neighbours():
    # A neighbour listed twice in a row: scipy's COO to CSR conversion sums them
    rng = np.random.RandomState(4)
    n, k = 200, 8
    indices, distances = _random_knn(rng, n, k)
    indices[7, 3] = indices[7, 2]
    for symmetrize in (True, False):
        graph = neighbor_graph_matrix(k, indices, distances, symmetrize)
        reference = _scipy_neighbor_graph(k, indices, distances, symmetrize)
        reference.sort_indices()
        np.testing.assert_array_equal(graph.indices, reference.indices)
        np.testing.assert_allclose(graph.data, reference.data, rtol=0, atol=1e-6)


def _bisection_reference(distances, k, n_iter=64):
    """sigma and rho from the previous bisection search (in float32)."""
    target = np.float32(np.log2(k))
    n = distances.shape[0]
    sigma = np.zeros(n, dtype=np.float32)
    rho = np.zeros(n, dtype=np.float32)
    finite_all = distances[np.isfinite(distances)]
    mean_distances = finite_all.mean() if finite_all.size else 0.0
    big = np.float32(np.finfo(np.float32).max)
    for i in range(n):
        row = distances[i]
        finite = row[np.isfinite(row)]
        nonzero = finite[finite > 0]
        if nonzero.size:
            rho[i] = nonzero[0]
        lo, hi, mid = np.float32(0), big, np.float32(1)
        x = row[1:] - rho[i]
        for _ in range(n_iter):
            with np.errstate(invalid="ignore", over="ignore"):
                terms = np.where(x > 0, np.exp(-(x / mid)), np.float32(1))
            psum = np.float32(terms.sum(dtype=np.float32))
            if abs(psum - target) < 1e-5:
                break
            if psum > target:
                hi = mid
                mid = (lo + hi) / np.float32(2)
            else:
                lo = mid
                mid = mid * 2 if hi == big else (lo + hi) / np.float32(2)
        sigma[i] = mid
        floor = finite.mean() if rho[i] > 0 else mean_distances
        sigma[i] = max(sigma[i], np.float32(1e-3 * floor))
    return sigma, rho


def _bandwidth_test_rows(rng, n_rows, k):
    rows = []
    # typical, wide (distances far beyond 1) and narrow (all within 1e-3)
    rows.append(np.sort(rng.uniform(0.05, 1.0, (n_rows, k)), axis=1))
    rows.append(np.sort(rng.exponential(50.0, (n_rows, k)), axis=1))
    rows.append(np.sort(0.02 + rng.uniform(0, 1e-3, (n_rows, k)), axis=1))
    # missing neighbours at the end of the row
    with_inf = np.sort(rng.uniform(0.05, 1.0, (n_rows, k)), axis=1)
    with_inf[:, -3:] = np.inf
    rows.append(with_inf)
    # duplicates: exact copies of the point and ties at rho
    dup = np.sort(rng.uniform(0.05, 1.0, (n_rows, k)), axis=1)
    dup[:, 1:3] = 0.0
    dup[:, 3:6] = dup[:, 3:4]
    rows.append(np.sort(dup, axis=1))
    distances = np.vstack(rows).astype(np.float32)
    distances[:, 0] = 0.0
    return distances


def test_smooth_knn_dist_hits_target_and_matches_bisection():
    rng = np.random.RandomState(7)
    k = 16
    distances = _bandwidth_test_rows(rng, 40, k)
    ref_sigma, ref_rho = _bisection_reference(distances, k)
    for function in (smooth_knn_dist, smooth_knn_dist_serial):
        sigma, rho = function(distances, float(k))
        np.testing.assert_array_equal(rho, ref_rho)
        np.testing.assert_allclose(sigma, ref_sigma, rtol=1e-4)
        for i in range(distances.shape[0]):
            row = distances[i]
            finite = np.isfinite(row)
            assert sigma[i] > 1e-3 * row[finite].mean()  # not floored
            total = _row_membership_sum(row[finite], sigma[i], rho[i])
            assert abs(total - np.log2(k)) < 1e-4, (i, total)


def test_smooth_knn_dist_rows_without_a_root_match_bisection():
    # Rows whose membership sum cannot reach log2(k) for any bandwidth: all
    # neighbours at rho (sum is constant), or too few finite neighbours. They
    # keep the bisection's limiting bandwidth and the floors.
    k = 8
    distances = np.array(
        [
            [0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0.2, 0.4, np.inf, np.inf, np.inf, np.inf, np.inf],
            [0, 0, 0, np.inf, np.inf, np.inf, np.inf, np.inf],
            [0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.4],
            # a root exists, but sigma is raised to the MIN_K_DIST_SCALE floor
            [0, 1.0, 1.0001, 1.0002, 1.0003, 1.0004, 1.0005, 1.0006],
        ],
        dtype=np.float32,
    )
    ref_sigma, ref_rho = _bisection_reference(distances, k)
    sigma, rho = smooth_knn_dist(distances, float(k))
    np.testing.assert_array_equal(rho, ref_rho)
    np.testing.assert_allclose(sigma, ref_sigma, rtol=1e-4)
