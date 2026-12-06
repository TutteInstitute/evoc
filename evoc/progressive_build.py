"""Progressive-precision NN-descent for wide float data (SQ8, then float32).

Ported from PyNNDescent 0.8's ``progressive_build``. Most of the cost of a
float kNN build on wide data is distance evaluations in the RP-tree leaf join
and the first NN-descent iterations. Those phases only need to find roughly
the right neighbours, so they run on 8-bit scalar-quantized codes
(``evoc.quantization``), scored with the integer dot kernels of
``evoc.integer_dot``. The approximate phase keeps a wider heap
(``APPROX_WIDTH * n_neighbors``): pairs compared under the codes are not
compared again, so the true neighbours have to survive the approximate phase
somewhere in the heap. When the code phase meets EVoC's stopping rule (the
update count meets ``delta`` or, see ``SWITCH_ON_IMPROVEMENT``, the relative
improvement of the heaps' code distances drops below ``delta_improv``), or
the iteration budget runs out, every heap entry is re-scored exactly with
``fast_cosine``, the heaps are cut to the best ``n_neighbors`` (keeping their
new/old flags), the codes are freed, and float NN-descent runs to convergence
from there, sharing the ``n_iters`` budget. Meeting the rule on the codes
only switches to exact distances; the build itself only stops on exact
distances.

Each point ``p`` acts as a query with its own int8 weights, so its code
distance to ``q`` is ``meta[p, 1] + meta[p, 2] * dot_u8(codes, q,
weights[p])`` (~ ``1 - <p, q>``), mapped to EVoC's internal ``-<p, q>`` units
(:func:`evoc.quantization.dot_distance_to_internal`), so code and exact
distances can share a heap.

Updates are emitted one-sided where only one heap can take them and bucketed
by owning thread, as in ``float_nndescent.generate_sorted_graph_update_array_float``.

The returned graph has exact distances.
"""
import numba
import numpy as np

from ._numba_flags import FASTMATH_FLAGS
from .common_nndescent import (
    CANDIDATE_CAP_MULTIPLIER,
    apply_sorted_graph_updates,
    build_candidates_owner,
    deheap_sort,
    emit_sorted_update,
    make_heap,
)
from .float_nndescent import (
    fast_cosine,
    generate_sorted_graph_update_array_float,
    init_random_float,
)
from .integer_dot import (
    MAX_CODE_BYTES,
    default_prefetch_lines,
    dot4_u8,
    dot_u8,
    prefetch_element,
    prefetch_row,
)
from .quantization import dot_distance_to_internal, encode_sq8_build

# Below this many features the faster SQ8 distances do not pay for the wider
# approximate heaps (upstream measured 256 features 11-15% slower).
MIN_DIMENSION = 512
APPROX_WIDTH = 1.25
INF = np.float32(np.inf)

# The initialisation forest of wide data may be built on a Gaussian random
# projection to TREE_DIMENSION features, with TREE_MULTIPLIER times the trees
# (only when the forest does not split on SQ8 codes; see knn_graph).
TREE_PROJECTION_MIN_DIMENSION = 1024
TREE_DIMENSION = 128
TREE_MULTIPLIER = 1.5

# Leaves joined per thread per leaf-join pass.
LEAVES_PER_THREAD = 64

# Also switch to exact distances once the code phase's relative distance
# improvement drops below delta_improv. Upstream (which has no delta_improv)
# switches on the update count alone; in EVoC, whose plain build stops on
# delta_improv after ~3 iterations, the count alone kept MNIST and Fashion on
# the codes for 5 iterations, making Fashion's build 46% slower than plain.
SWITCH_ON_IMPROVEMENT = True


def progressive_build_applies(data):
    """Whether "auto" uses a progressive build for this (float32) data."""
    return (
        data.ndim == 2
        and data.shape[0] > 1
        and MIN_DIMENSION <= data.shape[1] <= MAX_CODE_BYTES
    )


def project_for_trees(data, seed, n_threads, dims=TREE_DIMENSION):
    """``data`` times a Gaussian (n_features, dims) matrix, to build the
    initialisation forest on.

    The leaf join only needs leaves of roughly nearby points, and splits of a
    random low-dimensional projection give those about as well as splits of
    the data itself (Johnson-Lindenstrauss), at a fraction of the memory
    traffic of splitting the wide rows.
    """
    from threadpoolctl import threadpool_limits

    basis = np.random.default_rng(seed).standard_normal(
        (data.shape[1], dims), dtype=np.float32
    )
    out = np.empty((data.shape[0], dims), dtype=np.float32)
    with threadpool_limits(limits=n_threads, user_api="blas"):
        for start in range(0, data.shape[0], 65536):
            np.matmul(data[start : start + 65536], basis, out=out[start : start + 65536])
    return out


# --------------------------------------------------------------------------
# Approximate local joins
# --------------------------------------------------------------------------


@numba.njit(inline="always")
def _prefetch_point(codes, weights, meta, q, lines, with_weights):
    prefetch_row(codes, q, lines)
    prefetch_element(meta, q, 0)
    if with_weights:
        prefetch_row(weights[q], 0, lines)


@numba.njit(inline="always")
def _code_distance(meta, p, s):
    return dot_distance_to_internal(meta[p, 1] + meta[p, 2] * np.float32(s))


@numba.njit(inline="always")
def _score_partners(codes, meta, w, p, partners, n_found, out):
    """Internal distances of p (weights ``w``) to ``partners[:n_found]``."""
    if n_found == 4:
        s0, s1, s2, s3 = dot4_u8(codes, partners[0], partners[1], partners[2], partners[3], w)
        out[0] = _code_distance(meta, p, s0)
        out[1] = _code_distance(meta, p, s1)
        out[2] = _code_distance(meta, p, s2)
        out[3] = _code_distance(meta, p, s3)
    else:
        for r in range(n_found):
            out[r] = _code_distance(meta, p, dot_u8(codes, partners[r], w))


@numba.njit(
    parallel=True,
    fastmath=FASTMATH_FLAGS,
    boundscheck=False,
    cache=True,
    locals={"p": numba.int32, "q": numba.int32, "d": numba.float32},
)
def sq8_sorted_leaf_updates(
    update_array, n_updates_per_block, leaf_block, dist_thresholds, codes, weights, meta,
    lines, n_threads,
):
    """Leaf join on the codes: every pair within each leaf of ``leaf_block``,
    emitted bucketed by owning thread (see ``emit_sorted_update``)."""
    n_leaves = leaf_block.shape[0]
    leaves_per_thread = (n_leaves + n_threads - 1) // n_threads
    max_per_src = update_array.shape[1] // n_threads

    for b in numba.prange(n_threads):
        for t in range(n_threads + 1):
            n_updates_per_block[b, t] = 0

    for t in numba.prange(n_threads):
        local_counts = np.zeros(n_threads, dtype=np.int32)
        partners = np.empty(4, dtype=np.int32)
        dists = np.empty(4, dtype=np.float32)
        for leaf in range(t * leaves_per_thread, min(n_leaves, (t + 1) * leaves_per_thread)):
            row = leaf_block[leaf]
            length = row.shape[0]
            for i in range(row.shape[0]):
                if row[i] < 0:
                    length = i
                    break
            # Every point of the leaf is joined with every other: fetch them
            # all up front.
            for i in range(length):
                _prefetch_point(codes, weights, meta, row[i], lines, True)
            for i in range(length - 1):
                p = row[i]
                w = weights[p]
                thresh_p = dist_thresholds[p]
                c = i + 1
                while c < length:
                    n_found = 0
                    while c < length and n_found < 4:
                        partners[n_found] = row[c]
                        n_found += 1
                        c += 1
                    _score_partners(codes, meta, w, p, partners, n_found, dists)
                    for r in range(n_found):
                        q = partners[r]
                        emit_sorted_update(
                            update_array, local_counts, t, max_per_src, p, q, dists[r],
                            thresh_p, dist_thresholds[q], n_threads,
                        )
        for b in range(n_threads):
            n_updates_per_block[b, t + 1] = local_counts[b]


@numba.njit(
    parallel=True,
    fastmath=FASTMATH_FLAGS,
    boundscheck=False,
    cache=True,
    locals={"p": numba.int32, "q": numba.int32, "d": numba.float32},
)
def sq8_sorted_candidate_updates(
    update_array, n_updates_per_block, new_candidate_block, old_candidate_block,
    dist_thresholds, codes, weights, meta, lines, n_threads,
):
    """The NN-descent local join of ``generate_sorted_graph_update_array_float``
    on the codes: each new candidate p against the later new candidates, then
    the old candidates, four at a time."""
    block_size = new_candidate_block.shape[0]
    max_new = new_candidate_block.shape[1]
    max_old = old_candidate_block.shape[1]
    rows_per_thread = (block_size // n_threads) + 1
    max_per_src = update_array.shape[1] // n_threads

    for b in numba.prange(n_threads):
        for t in range(n_threads + 1):
            n_updates_per_block[b, t] = 0

    for t in numba.prange(n_threads):
        local_counts = np.zeros(n_threads, dtype=np.int32)
        partners = np.empty(4, dtype=np.int32)
        dists = np.empty(4, dtype=np.float32)
        for r in range(rows_per_thread):
            i = t * rows_per_thread + r
            if i >= block_size:
                break
            # Row i's candidates are joined all-pairs: fetch them once up front.
            for j in range(max_new):
                q = new_candidate_block[i, j]
                if q >= 0:
                    _prefetch_point(codes, weights, meta, q, lines, True)
            for j in range(max_old):
                q = old_candidate_block[i, j]
                if q >= 0:
                    _prefetch_point(codes, weights, meta, q, lines, False)

            for j in range(max_new):
                p = new_candidate_block[i, j]
                if p < 0:
                    continue
                w = weights[p]
                thresh_p = dist_thresholds[p]
                n_new_after = max_new - j - 1
                n_partners = n_new_after + max_old
                c = 0
                while c < n_partners:
                    n_found = 0
                    while c < n_partners and n_found < 4:
                        if c < n_new_after:
                            q = new_candidate_block[i, j + 1 + c]
                        else:
                            q = old_candidate_block[i, c - n_new_after]
                        c += 1
                        if q >= 0 and q != p:
                            partners[n_found] = q
                            n_found += 1
                    _score_partners(codes, meta, w, p, partners, n_found, dists)
                    for rr in range(n_found):
                        q = partners[rr]
                        emit_sorted_update(
                            update_array, local_counts, t, max_per_src, p, q, dists[rr],
                            thresh_p, dist_thresholds[q], n_threads,
                        )
        for b in range(n_threads):
            n_updates_per_block[b, t + 1] = local_counts[b]


# --------------------------------------------------------------------------
# Switch to exact distances
# --------------------------------------------------------------------------


@numba.njit(parallel=True, fastmath=FASTMATH_FLAGS, boundscheck=False, cache=True)
def rescore_heap(indices, flags, data, k_out, order, out_i, out_d, out_f, n_threads):
    """Re-score every heap entry exactly and keep the best ``k_out`` of each
    row as a valid max-heap (descending distances), with their flags.

    Rows are visited in ``order`` (leaf order: re-scoring is memory bound, and
    the rows of a point's neighbours, mostly in the same leaves, then stay in
    cache).
    """
    n, k_in = indices.shape
    rows_per_thread = n // n_threads + 1
    for t in numba.prange(n_threads):
        d = np.empty(k_in, dtype=np.float32)
        rank = np.empty(k_in, dtype=np.int64)
        for r in range(t * rows_per_thread, min(n, (t + 1) * rows_per_thread)):
            i = order[r]
            x = data[i]
            for j in range(k_in):
                q = indices[i, j]
                if q < 0:
                    d[j] = INF
                else:
                    d[j] = fast_cosine(x, data[q])
            # Insertion sort of the (short) row by distance
            for j in range(k_in):
                v = d[j]
                m = j
                while m > 0 and d[rank[m - 1]] > v:
                    rank[m] = rank[m - 1]
                    m -= 1
                rank[m] = j
            for s in range(k_out):
                src = rank[k_out - 1 - s]
                out_i[i, s] = indices[i, src]
                out_d[i, s] = d[src]
                out_f[i, s] = flags[i, src]


@numba.njit(cache=True)
def leaf_order(leaf_array, n):
    """Points in order of first appearance in the leaves (a permutation of range(n))."""
    seen = np.zeros(n, dtype=np.uint8)
    order = np.empty(n, dtype=np.int64)
    m = 0
    for i in range(leaf_array.shape[0]):
        for j in range(leaf_array.shape[1]):
            q = leaf_array[i, j]
            if q < 0:
                break
            if not seen[q]:
                seen[q] = 1
                order[m] = q
                m += 1
    for q in range(n):
        if not seen[q]:
            order[m] = q
            m += 1
    return order


def _rescore(heap, data, k, order, n_threads):
    n = data.shape[0]
    out_i = np.empty((n, k), dtype=np.int32)
    out_d = np.empty((n, k), dtype=np.float32)
    out_f = np.empty((n, k), dtype=np.uint8)
    rescore_heap(heap[0], heap[2], data, k, order, out_i, out_d, out_f, n_threads)
    return (out_i, out_d, out_f)


def _finite_sum(distances):
    return np.sum(distances[distances < np.inf])


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def nn_descent_float_progressive(
    data,
    n_neighbors,
    rng_state,
    max_candidates=50,
    n_iters=10,
    delta=0.001,
    delta_improv=None,
    leaf_array=None,
    verbose=False,
    codes=None,
    approx_width=APPROX_WIDTH,
):
    """NN-descent on L2-normalised float32 ``data`` with the leaf join and the
    early iterations on SQ8 codes (heaps ``approx_width`` times wider), then
    float32 to convergence. Same arguments and result as
    ``nn_descent_float_sorted`` (a deheap-sorted graph in internal distance
    units, exact), except that ``leaf_array`` is required and there is no
    ``init_graph``.

    ``codes`` may be a ``quantization.sq8_build_codes`` result for ``data``
    (e.g. the codes the SQ8 forest was built on), which is then reused.
    """
    n = data.shape[0]
    k = n_neighbors
    width = max(k, min(n - 1, int(round(approx_width * k))))
    n_threads = numba.get_num_threads()

    codes, weights, meta = encode_sq8_build(data, codes)
    lines = default_prefetch_lines(codes)
    heap = make_heap(n, width)
    n_updates_per_block = np.zeros((n_threads, n_threads + 1), dtype=np.int32)

    # Leaf join on the codes
    leaf_block_size = n_threads * LEAVES_PER_THREAD
    max_leaf = leaf_array.shape[1]
    per_src = LEAVES_PER_THREAD * max_leaf * (max_leaf - 1) // 2 + 1
    leaf_updates = np.empty((n_threads, n_threads * per_src, 3), dtype=np.float32)
    for b in range(leaf_array.shape[0] // leaf_block_size + 1):
        block = leaf_array[b * leaf_block_size : (b + 1) * leaf_block_size]
        if block.shape[0] == 0:
            continue
        sq8_sorted_leaf_updates(
            leaf_updates, n_updates_per_block, block, heap[1][:, 0], codes, weights, meta,
            lines, n_threads,
        )
        apply_sorted_graph_updates(heap, leaf_updates, n_updates_per_block, n_threads)
    del leaf_updates
    init_random_float(width, data, heap, rng_state)

    block_size = 65536 // n_threads
    n_blocks = n // block_size
    max_updates_per_thread = int(
        ((max_candidates**2 + max_candidates * (max_candidates - 1) / 2) * block_size)
    )
    sorted_update_array = np.empty(
        (n_threads, max_updates_per_thread, 3), dtype=np.float32
    )

    # Candidate workspace, sized for the wider approximate heap
    new_candidate_indices = np.full((n, max_candidates), -1, dtype=np.int32)
    new_candidate_priority = np.full((n, max_candidates), np.inf, dtype=np.float32)
    old_candidate_indices = np.full((n, max_candidates), -1, dtype=np.int32)
    old_candidate_priority = np.full((n, max_candidates), np.inf, dtype=np.float32)
    candidate_active = np.ones(n, dtype=np.uint8)
    reverse_dst = np.empty(n * width, dtype=np.int32)
    reverse_src = np.empty(n * width, dtype=np.int32)
    bucket_bounds = np.zeros((n_threads, n_threads + 1), dtype=np.int64)

    approximate = True
    switch = False
    prev_sum_dist = None
    for it in range(n_iters):
        if switch:
            if verbose:
                print("\t Switching to exact distances")
            heap = _rescore(heap, data, k, leaf_order(leaf_array, n), n_threads)
            approximate = False
            switch = False
            del codes, weights, meta
            prev_sum_dist = _finite_sum(heap[1]) if delta_improv is not None else None
        if verbose:
            print("\t", it + 1, " / ", n_iters, "(sq8)" if approximate else "")

        new_candidates, old_candidates = build_candidates_owner(
            heap,
            max_candidates,
            rng_state,
            n_threads,
            new_candidate_indices,
            new_candidate_priority,
            old_candidate_indices,
            old_candidate_priority,
            candidate_active,
            reverse_dst,
            reverse_src,
            bucket_bounds,
            CANDIDATE_CAP_MULTIPLIER * max_candidates,
            np.int64(it + 1) * np.int64(7919) + rng_state[0],
        )

        c = 0
        for i in range(n_blocks + 1):
            block_start = i * block_size
            block_end = min(n, (i + 1) * block_size)
            new_block = new_candidates[block_start:block_end]
            old_block = old_candidates[block_start:block_end]
            dist_thresholds = heap[1][:, 0]
            if approximate:
                sq8_sorted_candidate_updates(
                    sorted_update_array, n_updates_per_block, new_block, old_block,
                    dist_thresholds, codes, weights, meta, lines, n_threads,
                )
            else:
                n_updates_per_block.fill(0)
                generate_sorted_graph_update_array_float(
                    sorted_update_array, n_updates_per_block, new_block, old_block,
                    dist_thresholds, data, n_threads,
                )
            c += apply_sorted_graph_updates(
                heap, sorted_update_array, n_updates_per_block, n_threads
            )

        block_size = min(n, 2 * block_size)
        n_blocks = n // block_size

        # Update counts on the codes do not reflect exact convergence: meeting
        # the threshold there only switches to exact distances.
        if c <= delta * k * n:
            if approximate:
                switch = True
                continue
            if verbose:
                print("\tStopping threshold met -- exiting after", it + 1, "iterations")
            break
        if delta_improv is None or (approximate and not SWITCH_ON_IMPROVEMENT):
            continue
        # Relative improvement of the total distance: of the (wider) code
        # heaps in the code phase, of the exact heaps (starting from the
        # re-scored graph) in the exact phase.
        sum_dist = _finite_sum(heap[1])
        if prev_sum_dist is None:
            prev_sum_dist = sum_dist
            continue
        rel_improv = abs(sum_dist - prev_sum_dist) / abs(prev_sum_dist)
        prev_sum_dist = sum_dist
        if rel_improv < delta_improv:
            if approximate:
                switch = True
                continue
            if verbose:
                print(
                    f"\tDistance improvement threshold met ({rel_improv:.4%} < "
                    f"{delta_improv:.4%}) -- exiting after {it + 1} iterations"
                )
            break

    if approximate:
        heap = _rescore(heap, data, k, leaf_order(leaf_array, n), n_threads)
    return deheap_sort(heap[0], heap[1])
