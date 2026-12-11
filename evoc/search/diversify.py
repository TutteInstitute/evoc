"""Relative-neighbourhood pruning (diversification) of a k-NN graph.

Mirrors ``pynndescent.pynndescent_.diversify`` (pynndescent 1f460b2) with the
EVoC distance kernels from :mod:`evoc.search.kernels`, in output units.
"""
import numba
import numpy as np
from numba.extending import overload

from ..integer_dot import prefetch_row
from ._pynnd_utils import hash_uniform
from .kernels import (
    FLOAT32_EPS,
    closer_than,
    four_similarities_to,
    similarity_band,
    similarity_to,
)


@numba.njit(inline="always")
def _prune_edge(prune_probability, seed, i, j, m):
    if prune_probability >= 1.0:
        return True
    return hash_uniform(seed, i, j, m) < prune_probability


def _batch_size(data):
    """How many retained neighbours to score at once against a candidate."""
    raise NotImplementedError


@overload(_batch_size)
def _ov_batch_size(data):
    # int8 rows have an exact four-row integer dot (dot4_s8) that is faster
    # than four single ones; float rows are scored one at a time (a four-row
    # float dot can round differently), as are bit-packed rows (batched
    # popcounts measured slower)
    if data.dtype == numba.types.int8 and data.layout == "C":
        return lambda data: 4
    return lambda data: 1


@numba.njit(inline="always")
def _occluded(
    indices, distances, data, inv_norms, i, j, u, inv_u, n_retained, d_iu, low,
    high, seed, prune_probability, batch_m, batch_c, sims,
):
    """Whether a retained neighbour of row ``i`` occludes candidate ``u`` (and
    the edge is pruned), scanning the retained neighbours in order."""
    batch = _batch_size(data)
    query = data[u]
    m = 0
    while m < n_retained:
        if batch == 1:
            if distances[i, m] > FLOAT32_EPS:
                s = similarity_to(query, inv_u, data, inv_norms, indices[i, m])
                if closer_than(s, data, d_iu, low, high):
                    if _prune_edge(prune_probability, seed, i, j, m):
                        return True
            m += 1
        else:
            count = 0
            while m < n_retained and count < batch:
                if distances[i, m] > FLOAT32_EPS:
                    batch_m[count] = m
                    batch_c[count] = indices[i, m]
                    count += 1
                m += 1
            if count == batch:
                four_similarities_to(query, inv_u, data, inv_norms, batch_c, sims)
            else:
                for q in range(count):
                    sims[q] = similarity_to(query, inv_u, data, inv_norms, batch_c[q])
            for q in range(count):
                if closer_than(sims[q], data, d_iu, low, high):
                    if _prune_edge(prune_probability, seed, i, j, batch_m[q]):
                        return True
    return False


def diversify(
    indices, distances, data, inv_norms, seed, prune_probability=1.0,
    prefetch_lines=None,
):
    """Relative-neighbourhood pruning of each row of a k-NN graph, in place.

    Each row (without self, sorted by increasing distance) is scanned in order;
    a candidate u is dropped if some already retained neighbour c (other than
    an exact duplicate of the row's point) is closer to u than the row's point
    is, with probability ``prune_probability`` per such c. Retained neighbours
    keep their order and the row is padded with (-1, inf).

    "Closer" compares output-unit distances, but is decided on similarities:
    the similarity of (u, c) is checked against a narrow band around the
    similarity of the edge (i, u) and only converted to a distance (a
    logarithm) inside the band, so the result is exactly that of comparing
    distances (see :func:`evoc.search.kernels.closer_than`).

    While a candidate is tested, the row of the next one is prefetched
    (``prefetch_lines`` cache lines of it; None uses the search's default,
    :func:`evoc.search.cached_search.default_prefetch_lines`): the candidates
    are scattered rows, and waiting for them dominated the time.
    """
    if prefetch_lines is None:
        from .cached_search import default_prefetch_lines

        prefetch_lines = default_prefetch_lines(data)
    # Rows go in chunks (scratch is allocated per chunk); the chunk count is
    # an argument because a numba function that calls get_num_threads
    # cannot be cached
    n_chunks = min(indices.shape[0], 8 * numba.get_num_threads())
    return _diversify(
        indices, distances, data, inv_norms, seed, np.float64(prune_probability),
        np.int64(prefetch_lines), np.int64(max(n_chunks, 1)),
    )


@numba.njit(parallel=True, fastmath=True, cache=True)
def _diversify(
    indices, distances, data, inv_norms, seed, prune_probability, prefetch_lines,
    n_chunks,
):
    n, k = indices.shape
    chunk = (n + n_chunks - 1) // n_chunks
    for c in numba.prange(n_chunks):
        batch_m = np.empty(4, dtype=np.int64)
        batch_c = np.empty(4, dtype=indices.dtype)
        sims = np.empty(4, dtype=np.float32)
        end = min(n, (c + 1) * chunk)
        for i in range(c * chunk, end):
            n_retained = 1
            for j in range(1, k):
                u = indices[i, j]
                if u < 0:
                    break
                # The next candidate's row, or the first one of this chunk's
                # next row (rows of other chunks are being rewritten)
                if j + 1 < k:
                    upcoming = indices[i, j + 1]
                elif i + 1 < end:
                    upcoming = indices[i + 1, 1]
                else:
                    upcoming = -1
                if upcoming >= 0:
                    prefetch_row(data, upcoming, prefetch_lines)
                d_iu = distances[i, j]
                if inv_norms.shape[0] > 0:
                    inv_u = inv_norms[u]
                else:
                    inv_u = np.float32(1.0)
                low, high = similarity_band(d_iu)
                if not _occluded(
                    indices, distances, data, inv_norms, i, j, u, inv_u,
                    n_retained, d_iu, low, high, seed, prune_probability,
                    batch_m, batch_c, sims,
                ):
                    indices[i, n_retained] = u
                    distances[i, n_retained] = d_iu
                    n_retained += 1
            for j in range(n_retained, k):
                indices[i, j] = -1
                distances[i, j] = np.inf

    return indices, distances
