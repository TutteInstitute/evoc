import numpy as np
import numba

from scipy.sparse import csr_array

from ._numba_flags import FASTMATH_FLAGS
from .search.search_graph import _transpose_csr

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
def _bisection_sigma(distances, i, rho, target, n_iter):
    """Bandwidth by bisection on sigma. Only used for rows that have no
    bandwidth hitting ``target`` (see :func:`_smooth_knn_dist_row`), where it
    gives the limiting value the search runs to."""
    lo = 0.0
    hi = FLOAT32_MAX
    mid = 1.0

    for n in range(n_iter):

        psum = 0.0
        for j in range(1, distances.shape[1]):
            d = distances[i, j] - rho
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

    return mid


@numba.njit(fastmath=FASTMATH_FLAGS, inline="always")
def _smooth_knn_dist_row(distances, i, target, n_iter, mean_distances, rho, sigma):
    """Bandwidth sigma and offset rho of row ``i``.

    sigma solves sum_j exp(-max(d_j - rho, 0) / sigma) = target over the
    finite d_j, j >= 1. With beta = 1 / sigma and x_j = max(d_j - rho, 0),
    g(beta) = sum_j exp(-beta * x_j) is decreasing and convex, so Newton's
    method on g(beta) = target started left of the root climbs to it
    monotonically (Newton in sigma would not: its curvature changes sign).
    The start and the bracket come from Jensen's inequality and the smallest
    x_j; steps leaving the bracket fall back to bisection.
    """
    n_cols = distances.shape[1]

    # rho is the first finite non-zero distance; infinite distances (missing
    # neighbours) are excluded from rho, the mean and the membership sum.
    rho_i = np.float32(0.0)
    found = False
    row_total = 0.0
    row_count = 0
    for j in range(n_cols):
        d = distances[i, j]
        if np.isfinite(d):
            row_total += d
            row_count += 1
            if not found and d > 0.0:
                rho_i = d
                found = True
    rho[i] = rho_i

    # x_j > 0 terms, and the count of x_j == 0 terms (which contribute 1)
    n_zero = 0
    n_pos = 0
    sum_x = 0.0
    min_x = np.inf
    for j in range(1, n_cols):
        d = distances[i, j]
        if np.isfinite(d):
            x = np.float64(d - rho_i)
            if x > 0.0:
                n_pos += 1
                sum_x += x
                if x < min_x:
                    min_x = x
            else:
                n_zero += 1

    # g runs from n_zero + n_pos (beta = 0) down to n_zero (beta -> inf). A
    # root exists only strictly between; other rows keep the bisection's
    # limiting bandwidth.
    if n_zero < target and target < n_zero + n_pos:
        log_ratio = np.log(n_pos / (target - n_zero))
        # Jensen: g(beta) >= n_zero + n_pos * exp(-beta * mean_x), so g >= target
        # at beta_lo; and g(beta) <= n_zero + n_pos * exp(-beta * min_x).
        beta_lo = log_ratio * n_pos / sum_x
        beta_hi = log_ratio / min_x
        beta = beta_lo
        for n in range(n_iter):
            g = np.float64(n_zero)
            dg = 0.0
            for j in range(1, n_cols):
                d = distances[i, j]
                if np.isfinite(d):
                    x = np.float64(d - rho_i)
                    if x > 0.0:
                        e = np.exp(-beta * x)
                        g += e
                        dg -= x * e
            f = g - target
            if np.fabs(f) < SMOOTH_K_TOLERANCE:
                break
            if f > 0.0:
                beta_lo = beta
            else:
                beta_hi = beta
            if dg < 0.0:
                step = beta - f / dg
            else:
                step = beta_lo
            if not (step > beta_lo and step < beta_hi):
                step = 0.5 * (beta_lo + beta_hi)
            beta = step
        sigma_i = np.float32(1.0 / beta)
    else:
        sigma_i = _bisection_sigma(distances, i, rho_i, target, n_iter)

    sigma[i] = sigma_i

    if rho_i > 0.0:
        mean_ith_distances = row_total / row_count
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
def membership_values(
    knn_indices,
    knn_dists,
    sigmas,
    rhos,
):
    """Membership strength of each kNN edge, flattened row-major (zero for
    missing neighbours and self edges)."""
    n_samples = knn_indices.shape[0]
    n_neighbors = knn_indices.shape[1]

    vals = np.zeros(knn_indices.size, dtype=np.float32)

    for i in numba.prange(n_samples):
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

            vals[i * n_neighbors + j] = val

    return vals


def compute_membership_strengths(knn_indices, knn_dists, sigmas, rhos):
    """COO triples (rows, cols, vals) of the directed membership graph; missing
    neighbours give (0, 0, 0). ``neighbor_graph_matrix`` only needs the values
    (:func:`membership_values`)."""
    knn_indices = np.asarray(knn_indices)
    vals = membership_values(knn_indices, knn_dists, sigmas, rhos)
    n_samples, n_neighbors = knn_indices.shape
    present = (knn_indices != -1).ravel()
    rows = np.where(
        present, np.repeat(np.arange(n_samples, dtype=np.int32), n_neighbors), 0
    ).astype(np.int32)
    cols = np.where(present, knn_indices.ravel(), 0).astype(np.int32)
    return rows, cols, vals


@numba.njit(parallel=True, cache=True)
def _knn_rows_to_csr(knn_indices, vals, n_threads):
    """CSR arrays of the directed membership graph.

    Row i holds the non-zero memberships of i's neighbours with columns sorted
    and duplicate columns summed, as scipy's COO to CSR conversion gives.
    """
    n_samples = knn_indices.shape[0]
    n_neighbors = knn_indices.shape[1]
    counts = np.zeros(n_samples, dtype=np.int64)
    columns = np.empty((n_samples, n_neighbors), dtype=np.int32)
    weights = np.empty((n_samples, n_neighbors), dtype=np.float32)

    chunk = (n_samples + n_threads - 1) // n_threads
    for t in numba.prange(n_threads):
        for i in range(t * chunk, min(n_samples, (t + 1) * chunk)):
            # insertion sort of the non-zero entries by column
            c = 0
            for j in range(n_neighbors):
                v = vals[i * n_neighbors + j]
                if v == 0.0:
                    continue
                col = knn_indices[i, j]
                pos = c
                while pos > 0 and columns[i, pos - 1] > col:
                    columns[i, pos] = columns[i, pos - 1]
                    weights[i, pos] = weights[i, pos - 1]
                    pos -= 1
                columns[i, pos] = col
                weights[i, pos] = v
                c += 1
            # merge duplicate columns
            out = 0
            for j in range(c):
                if out > 0 and columns[i, out - 1] == columns[i, j]:
                    weights[i, out - 1] += weights[i, j]
                else:
                    columns[i, out] = columns[i, j]
                    weights[i, out] = weights[i, j]
                    out += 1
            counts[i] = out

    indptr = np.zeros(n_samples + 1, dtype=np.int64)
    for i in range(n_samples):
        indptr[i + 1] = indptr[i] + counts[i]
    indices = np.empty(indptr[n_samples], dtype=np.int32)
    data = np.empty(indptr[n_samples], dtype=np.float32)
    for i in numba.prange(n_samples):
        start = indptr[i]
        for j in range(counts[i]):
            indices[start + j] = columns[i, j]
            data[start + j] = weights[i, j]
    return indptr, indices, data


@numba.njit(parallel=True, cache=True)
def _fuzzy_union_counts(indptr, indices, t_indptr, t_indices):
    """Number of entries in each row of the union of a CSR graph and its
    transpose (both with sorted columns)."""
    n_rows = indptr.shape[0] - 1
    counts = np.zeros(n_rows, dtype=np.int64)
    for row in numba.prange(n_rows):
        left = indptr[row]
        left_end = indptr[row + 1]
        right = t_indptr[row]
        right_end = t_indptr[row + 1]
        count = 0
        while left < left_end and right < right_end:
            left_column = indices[left]
            right_column = t_indices[right]
            if left_column <= right_column:
                left += 1
            if right_column <= left_column:
                right += 1
            count += 1
        counts[row] = count + (left_end - left) + (right_end - right)
    return counts


@numba.njit(parallel=True, cache=True)
def _fuzzy_union_fill(
    indptr, indices, data, t_indptr, t_indices, t_data, result_indptr
):
    """Fill the union a + b - a * b of a CSR graph (a) and its transpose (b),
    row by row in parallel. Entries in only one of them keep their value."""
    result_indices = np.empty(result_indptr[-1], dtype=np.int32)
    result_data = np.empty(result_indptr[-1], dtype=np.float32)
    for row in numba.prange(indptr.shape[0] - 1):
        left = indptr[row]
        left_end = indptr[row + 1]
        right = t_indptr[row]
        right_end = t_indptr[row + 1]
        output = result_indptr[row]
        while left < left_end and right < right_end:
            left_column = indices[left]
            right_column = t_indices[right]
            if left_column == right_column:
                a = data[left]
                b = t_data[right]
                # Same float32 operations and order as scipy's a + b - a * b
                result_indices[output] = left_column
                result_data[output] = (a + b) - a * b
                left += 1
                right += 1
            elif left_column < right_column:
                result_indices[output] = left_column
                result_data[output] = data[left]
                left += 1
            else:
                result_indices[output] = right_column
                result_data[output] = t_data[right]
                right += 1
            output += 1
        while left < left_end:
            result_indices[output] = indices[left]
            result_data[output] = data[left]
            output += 1
            left += 1
        while right < right_end:
            result_indices[output] = t_indices[right]
            result_data[output] = t_data[right]
            output += 1
            right += 1
    return result_indices, result_data


def fuzzy_union(indptr, indices, data, n_samples):
    """CSR arrays of the fuzzy union A + A^T - A * A^T of a square CSR graph
    with sorted columns, computed with a two-pass parallel merge of each row of
    A with the same row of A^T (ported from UMAP 0.6, mix ratio 1)."""
    # Square graph: the parallel bucketed transpose of the search graph
    # (sources ascend within each row, as the union merge needs)
    t_indptr, t_indices, t_data = _transpose_csr(
        indptr, indices, data, numba.get_num_threads()
    )
    counts = _fuzzy_union_counts(indptr, indices, t_indptr, t_indices)
    result_indptr = np.zeros(n_samples + 1, dtype=np.int64)
    np.cumsum(counts, out=result_indptr[1:])
    result_indices, result_data = _fuzzy_union_fill(
        indptr, indices, data, t_indptr, t_indices, t_data, result_indptr
    )
    return result_indptr, result_indices, result_data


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
    graph : scipy.sparse.csr_array of float32
        A sparse matrix representing the weighted nearest neighbor graph.
        The (i, j) entry contains the Gaussian kernel weight from sample i to
        sample j, or 0 if j is not in the k-nearest neighbors of i.
        Columns are sorted within each row. If symmetrize=True, the matrix is
        symmetric; otherwise it is the directed graph.

    sigmas, rhos : arrays of shape (n_samples,)
        Only returned if ``return_bandwidths`` is True.
    """
    knn_dists = knn_dists.astype(np.float32)

    sigmas, rhos = smooth_knn_dist(
        knn_dists,
        float(n_neighbors),
    )

    vals = membership_values(knn_indices, knn_dists, sigmas, rhos)

    # Directed graph in CSR form (sorted columns, zeros dropped), then its
    # fuzzy union with its transpose, A + A^T - A * A^T, merged row by row in
    # parallel. This matches scipy's sparse arithmetic.
    n_samples = knn_indices.shape[0]
    indptr, indices, data = _knn_rows_to_csr(
        knn_indices, vals, numba.get_num_threads()
    )
    if symmetrize:
        indptr, indices, data = fuzzy_union(indptr, indices, data, n_samples)

    index_dtype = np.int32 if indptr[-1] <= np.iinfo(np.int32).max else np.int64
    result = csr_array(
        (
            data,
            indices.astype(index_dtype, copy=False),
            indptr.astype(index_dtype, copy=False),
        ),
        shape=(n_samples, n_samples),
    )
    # Columns are sorted and unique in every row
    result.has_canonical_format = True

    if return_bandwidths:
        return result, sigmas, rhos
    return result
