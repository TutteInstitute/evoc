import numpy as np
import numba

from scipy.sparse import coo_array

from ._numba_flags import FASTMATH_FLAGS

INT32_MIN = np.iinfo(np.int32).min + 1
INT32_MAX = np.iinfo(np.int32).max - 1
SMOOTH_K_TOLERANCE = 1e-5
MIN_K_DIST_SCALE = 1e-3
# Upper end of the bandwidth search before an upper bound has been found. A
# finite sentinel, so the "no upper bound yet" test cannot be folded away.
FLOAT32_MAX = np.float32(np.finfo(np.float32).max)


def finite_mean_distance(distances):
    """Mean of the finite entries of ``distances`` (0.0 if there are none).

    Missing neighbours carry infinite distances; they must not make the mean,
    used as a fallback bandwidth scale, infinite.
    """
    distances = np.asarray(distances, dtype=np.float32)
    finite = np.isfinite(distances)
    if finite.all():
        return float(np.mean(distances))
    if not finite.any():
        return 0.0
    return float(np.mean(distances[finite]))


@numba.njit(
    locals={
        "psum": numba.types.float32,
        "lo": numba.types.float32,
        "mid": numba.types.float32,
        "hi": numba.types.float32,
    },
    fastmath=FASTMATH_FLAGS,
    inline="always",
)
def _smooth_knn_dist_row(distances, i, target, n_iter, mean_distances, rho, sigma):
    lo = 0.0
    hi = FLOAT32_MAX
    mid = 1.0

    # Infinite distances (missing neighbours) are excluded from rho and from
    # the mean used as a floor for sigma; in the search they contribute 0.
    ith_distances = distances[i]
    finite_ith_distances = ith_distances[np.isfinite(ith_distances)]
    non_zero_dists = finite_ith_distances[finite_ith_distances > 0.0]
    if non_zero_dists.shape[0] >= 1:
        rho[i] = non_zero_dists[0]

    for n in range(n_iter):

        psum = 0.0
        for j in range(1, distances.shape[1]):
            d = distances[i, j] - rho[i]
            if d > 0:
                psum += np.exp(-(d / mid))
            else:
                psum += 1.0

        if np.fabs(psum - target) < SMOOTH_K_TOLERANCE:
            break

        if psum > target:
            hi = mid
            mid = (lo + hi) / 2.0
        else:
            lo = mid
            if hi == FLOAT32_MAX:
                mid *= 2
            else:
                mid = (lo + hi) / 2.0

    sigma[i] = mid

    if rho[i] > 0.0:
        mean_ith_distances = np.mean(finite_ith_distances)
        if sigma[i] < MIN_K_DIST_SCALE * mean_ith_distances:
            sigma[i] = MIN_K_DIST_SCALE * mean_ith_distances
    else:
        if sigma[i] < MIN_K_DIST_SCALE * mean_distances:
            sigma[i] = MIN_K_DIST_SCALE * mean_distances


@numba.njit(fastmath=FASTMATH_FLAGS, inline="always")
def _finite_mean(distances):
    total = 0.0
    count = 0
    for i in range(distances.shape[0]):
        for j in range(distances.shape[1]):
            if np.isfinite(distances[i, j]):
                total += distances[i, j]
                count += 1
    if count == 0:
        return 0.0
    return total / count


@numba.njit(fastmath=FASTMATH_FLAGS, parallel=True, cache=True)
def smooth_knn_dist(distances, k, n_iter=64, bandwidth=1.0, mean_distance=-1.0):
    """Per-row bandwidths (sigma) and local connectivity offsets (rho).

    Column 0 of ``distances`` is each point itself (distance 0). Rows with no
    non-zero distance fall back to a scale based on the mean of all
    finite ``distances``, or on ``mean_distance`` if that is non-negative (used
    to reproduce the training scale for new samples). Infinite distances
    (missing neighbours) get zero membership and do not affect rho or the
    bandwidth floors.
    """
    target = np.log2(k) * bandwidth
    rho = np.zeros(distances.shape[0], dtype=np.float32)
    sigma = np.zeros(distances.shape[0], dtype=np.float32)

    if mean_distance >= 0.0:
        mean_distances = mean_distance
    else:
        mean_distances = _finite_mean(distances)

    for i in numba.prange(distances.shape[0]):
        _smooth_knn_dist_row(distances, i, target, n_iter, mean_distances, rho, sigma)

    return sigma, rho


@numba.njit(fastmath=FASTMATH_FLAGS, cache=True)
def smooth_knn_dist_serial(
    distances, k, n_iter=64, bandwidth=1.0, mean_distance=-1.0
):
    """Single-threaded :func:`smooth_knn_dist`, for small batches."""
    target = np.log2(k) * bandwidth
    rho = np.zeros(distances.shape[0], dtype=np.float32)
    sigma = np.zeros(distances.shape[0], dtype=np.float32)

    if mean_distance >= 0.0:
        mean_distances = mean_distance
    else:
        mean_distances = _finite_mean(distances)

    for i in range(distances.shape[0]):
        _smooth_knn_dist_row(distances, i, target, n_iter, mean_distances, rho, sigma)

    return sigma, rho


@numba.njit(
    locals={
        "knn_dists": numba.types.float32[:, ::1],
        "sigmas": numba.types.float32[::1],
        "rhos": numba.types.float32[::1],
        "sigma": numba.types.float32,
        "rho": numba.types.float32,
        "val": numba.types.float32,
    },
    parallel=True,
    fastmath=FASTMATH_FLAGS,
    cache=True,
)
def compute_membership_strengths(
    knn_indices,
    knn_dists,
    sigmas,
    rhos,
):
    n_samples = knn_indices.shape[0]
    n_neighbors = knn_indices.shape[1]

    rows = np.zeros(knn_indices.size, dtype=np.int32)
    cols = np.zeros(knn_indices.size, dtype=np.int32)
    vals = np.zeros(knn_indices.size, dtype=np.float32)

    for i in range(n_samples):
        rho = rhos[i]
        sigma = sigmas[i]
        for j in range(n_neighbors):
            idx = knn_indices[i, j]
            if idx == -1:
                continue  # We didn't get the full knn for i
            elif idx == i:
                val = 0.0
            elif (knn_dists[i, j] - rho) <= 0.0 or sigma == 0.0:
                val = 1.0
            else:
                val = np.exp(-((knn_dists[i, j] - rhos[i]) / (sigma)))

            rows[i * n_neighbors + j] = i
            cols[i * n_neighbors + j] = idx
            vals[i * n_neighbors + j] = val

    return rows, cols, vals


def neighbor_graph_matrix(
    n_neighbors,
    knn_indices,
    knn_dists,
    symmetrize=True,
    return_bandwidths=False,
):
    """Construct a sparse graph from k-nearest neighbor distances.

    Converts k-nearest neighbor indices and distances into a weighted sparse graph
    matrix using Gaussian kernel weights. Optionally symmetrizes the graph to
    create an undirected graph.

    Parameters
    ----------
    n_neighbors : float
        The effective number of neighbors. Used in the kernel width (sigma)
        computation via the smooth_knn_dist function.

    knn_indices : array-like of shape (n_samples, k)
        The indices of the k-nearest neighbors for each sample.

    knn_dists : array-like of shape (n_samples, k)
        The distances from each sample to its k-nearest neighbors.

    symmetrize : bool, default=True
        If True, the graph is symmetrized using the formula:
        A_sym = A + A^T - A * A^T (union of forward and reverse edges).
        If False, the graph remains directed (asymmetric).

    return_bandwidths : bool, default=False
        If True, also return the per-sample ``sigmas`` and ``rhos`` computed by
        ``smooth_knn_dist``.

    Returns
    -------
    graph : scipy.sparse._csr_matrix or scipy.sparse._coo_matrix
        A sparse matrix representing the weighted nearest neighbor graph.
        The (i, j) entry contains the Gaussian kernel weight from sample i to
        sample j, or 0 if j is not in the k-nearest neighbors of i.
        If symmetrize=True, the matrix is symmetric and in CSR format.
        If symmetrize=False, returns a CSR matrix (asymmetric).

    sigmas, rhos : arrays of shape (n_samples,)
        Only returned if ``return_bandwidths`` is True.
    """
    knn_dists = knn_dists.astype(np.float32)

    sigmas, rhos = smooth_knn_dist(
        knn_dists,
        float(n_neighbors),
    )

    rows, cols, vals = compute_membership_strengths(
        knn_indices, knn_dists, sigmas, rhos
    )

    result = coo_array(
        (vals, (rows, cols)),
        shape=(knn_indices.shape[0], knn_indices.shape[0]),
        dtype=np.float32,
    )
    result.eliminate_zeros()

    if symmetrize:
        transpose = result.transpose()

        prod_matrix = result.multiply(transpose)
        result = result + transpose - prod_matrix
    else:
        result = result.tocsr()

    result.eliminate_zeros()

    if return_bandwidths:
        return result, sigmas, rhos
    return result
