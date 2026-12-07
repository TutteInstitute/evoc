import numba
import numpy as np

from .common_nndescent import (
    int32_bits_as_float32,
    float32_bits_as_int32,
    tau_rand_int,
    make_heap,
    deheap_sort,
    flagged_heap_push,
    build_candidates,
    build_candidates_owner,
    CANDIDATE_CAP_MULTIPLIER,
    apply_graph_update_array,
    apply_sorted_graph_updates,
    apply_update_for_owner,
    emit_update,
    emit_sorted_update,
)
from .integer_dot import dot_s8, dot4_s8, float32_barrier
from .nested_parallelism import ENABLE_NESTED_PARALLELISM

# Used for a floating point "nearly zero" comparison
EPS = 1e-8
INT32_MIN = np.iinfo(np.int32).min + 1
INT32_MAX = np.iinfo(np.int32).max - 1
INF = np.float32(np.inf)
EXP_NEG_INF = np.float32(np.finfo(np.float32).tiny)


@numba.njit(
    [
        "f4(i1[::1],i1[::1])",
        numba.types.float32(
            numba.types.Array(numba.types.int8, 1, "C", readonly=True),
            numba.types.Array(numba.types.int8, 1, "C", readonly=True),
        ),
    ],
    fastmath=True,
    boundscheck=False,
    nogil=True,
    locals={
        "result": numba.types.int32,
        "dim": numba.types.intp,
    },
    cache=True,
)
def fast_int_inner_product_dissimilarity(x, y):
    result = np.int32(0)
    dim = x.shape[0]

    for i in range(dim):
        result += np.int32(x[i]) * np.int32(y[i])

    return -np.float32(result)


# The int8 cosine similarity is ``dot * inv_nx * inv_ny`` in float32, and the
# order of the two products changes the last bit. The plain int8 loops left
# it to LLVM's fastmath reassociation, which settled on norms first in
# ``fast_int_cosine_dissimilarity`` (and the search's single distances) and on
# the dot first where four distances were computed at a time. The helpers
# below fix those orders with ``float32_barrier``, so the integer dot kernels
# left every distance, and so every graph, unchanged.
@numba.njit(inline="always", cache=True)
def int8_similarity_norms_first(dot, inv_nx, inv_ny):
    """``(inv_nx * inv_ny) * dot``, in that order in any caller."""
    return float32_barrier(np.float32(inv_nx * inv_ny)) * np.float32(dot)


@numba.njit(inline="always", cache=True)
def int8_similarity_dot_first(dot, inv_nx, inv_ny):
    """``(dot * inv_nx) * inv_ny``, in that order in any caller."""
    return float32_barrier(np.float32(np.float32(dot) * inv_nx)) * inv_ny


@numba.njit(fastmath=True, nogil=True, inline="always", cache=True)
def int_dot_to_cosine_dissimilarity(dot, inv_nx, inv_ny):
    """Turn an int32 inner product into the negated cosine similarity, with the
    same convention as ``fast_cosine`` for non-positive similarities. Rounds
    as ``int8_similarity_dot_first``."""
    s = int8_similarity_dot_first(dot, inv_nx, inv_ny)
    if s > 0.0:
        return -s
    else:
        return -EXP_NEG_INF


@numba.njit(fastmath=True, nogil=True, inline="always", cache=True)
def int_dot_to_cosine_dissimilarity_norms_first(dot, inv_nx, inv_ny):
    """``fast_int_cosine_dissimilarity`` given the int32 inner product: the
    same value, rounded the same way (``int8_similarity_norms_first``)."""
    s = int8_similarity_norms_first(dot, inv_nx, inv_ny)
    if s > 0.0:
        return -s
    else:
        return -EXP_NEG_INF


@numba.njit(
    [
        "f4(i1[::1],i1[::1],f4,f4)",
        numba.types.float32(
            numba.types.Array(numba.types.int8, 1, "C", readonly=True),
            numba.types.Array(numba.types.int8, 1, "C", readonly=True),
            numba.types.float32,
            numba.types.float32,
        ),
    ],
    fastmath=True,
    boundscheck=False,
    nogil=True,
    locals={
        "result": numba.types.int32,
        "dim": numba.types.intp,
    },
    cache=True,
)
def fast_int_cosine_dissimilarity(x, y, inv_nx, inv_ny):
    """Negated cosine similarity of two int8 vectors, given the inverse L2 norms
    of each. Non-positive similarities map to ``-EXP_NEG_INF`` as in
    ``fast_cosine``."""
    result = np.int32(0)
    dim = x.shape[0]

    for i in range(dim):
        result += np.int32(x[i]) * np.int32(y[i])

    s = np.float32(result) * inv_nx * inv_ny
    if s > 0.0:
        return -s
    else:
        return -EXP_NEG_INF


def int8_inverse_norms(data):
    """Inverse L2 norms of the rows of int8 data as float32 (0 for zero rows)."""
    norms = np.sqrt(np.einsum("ij,ij->i", data, data, dtype=np.int64).astype(np.float64))
    result = np.zeros(data.shape[0], dtype=np.float32)
    nonzero = norms > 0
    result[nonzero] = (1.0 / norms[nonzero]).astype(np.float32)
    return result


@numba.njit(
    numba.types.Tuple((numba.int32[::1], numba.int32[::1]))(
        numba.types.Array(numba.types.int8, 2, "C", readonly=True),
        numba.int32[::1],
        numba.int64[::1],
    ),
    locals={
        "n_left": numba.uint32,
        "n_right": numba.uint32,
        "left_data": numba.types.Array(numba.types.int8, 1, "C", readonly=True),
        "right_data": numba.types.Array(numba.types.int8, 1, "C", readonly=True),
        "test_data": numba.types.Array(numba.types.int8, 1, "C", readonly=True),
        "hyperplane_vector": numba.float32[::1],
        "margin": numba.float32,
        "d": numba.uint32,
        "i": numba.uint32,
        "left_index": numba.uint32,
        "right_index": numba.uint32,
    },
    fastmath=True,
    nogil=True,
    cache=True,
)
def int8_random_projection_split(data, indices, rng_state):
    """Given a set of ``graph_indices`` for graph_data points from ``graph_data``, create
    a random hyperplane to split the graph_data, returning two arrays graph_indices
    that fall on either side of the hyperplane. This is the basis for a
    random projection tree, which simply uses this splitting recursively.
    This particular split uses cosine distance to determine the hyperplane
    and which side each graph_data sample falls on.
    Parameters
    ----------
    data: array of shape (n_samples, n_features)
        The original graph_data to be split
    indices: array of shape (tree_node_size,)
        The graph_indices of the elements in the ``graph_data`` array that are to
        be split in the current operation.
    rng_state: array of int64, shape (3,)
        The internal state of the rng
    Returns
    -------
    indices_left: array
        The elements of ``graph_indices`` that fall on the "left" side of the
        random hyperplane.
    indices_right: array
        The elements of ``graph_indices`` that fall on the "left" side of the
        random hyperplane.
    """
    dim = data.shape[1]

    # Select two random points, set the hyperplane between them
    left_index = tau_rand_int(rng_state) % indices.shape[0]
    right_index = tau_rand_int(rng_state) % indices.shape[0]
    right_index += left_index == right_index
    right_index = right_index % indices.shape[0]
    left = indices[left_index]
    right = indices[right_index]

    left_data = data[left]
    right_data = data[right]

    left_norm = 0.0
    right_norm = 0.0
    for d in range(dim):
        left_norm += left_data[d] * left_data[d]
        right_norm += right_data[d] * right_data[d]

    left_norm = np.sqrt(left_norm)
    right_norm = np.sqrt(right_norm)

    # Compute the normal vector to the hyperplane (the vector between
    # the two points)
    hyperplane_vector = np.empty(dim, dtype=np.float32)
    hyperplane_norm = 0.0

    for d in range(dim):
        hyperplane_vector[d] = (left_data[d] / left_norm) - (right_data[d] / right_norm)
        hyperplane_norm += hyperplane_vector[d] * hyperplane_vector[d]
    hyperplane_norm = np.sqrt(hyperplane_norm)

    # hyperplane_norm = norm(hyperplane_vector)
    if abs(hyperplane_norm) < EPS:
        hyperplane_norm = 1.0

    for d in range(dim):
        hyperplane_vector[d] /= hyperplane_norm

    # For each point compute the margin (project into normal vector)
    # If we are on lower side of the hyperplane put in one pile, otherwise
    # put it in the other pile (if we hit hyperplane on the nose, flip a coin)
    n_left = 0
    n_right = 0
    side = np.empty(indices.shape[0], np.bool_)
    for i in range(indices.shape[0]):
        margin = 0.0
        local_rng_state = rng_state + np.int64(i)
        test_data = data[indices[i]]
        for d in range(dim):
            margin += hyperplane_vector[d] * test_data[d]

        if abs(margin) < EPS:
            side[i] = np.bool_(tau_rand_int(local_rng_state) % 2)
            if side[i] == 0:
                n_left += 1
            else:
                n_right += 1
        elif margin > 0:
            side[i] = 0
            n_left += 1
        else:
            side[i] = 1
            n_right += 1

    # If all points end up on one side, something went wrong numerically
    # In this case, assign points randomly; they are likely very close anyway
    if n_left == 0 or n_right == 0:
        n_left = 0
        n_right = 0
        for i in range(indices.shape[0]):
            side[i] = tau_rand_int(rng_state) % 2
            if side[i] == 0:
                n_left += 1
            else:
                n_right += 1

    # Now that we have the counts allocate arrays
    indices_left = np.empty(n_left, dtype=np.int32)
    indices_right = np.empty(n_right, dtype=np.int32)

    # Populate the arrays with graph_indices according to which side they fell on
    n_left = 0
    n_right = 0
    for i in range(side.shape[0]):
        if side[i] == 0:
            indices_left[n_left] = indices[i]
            n_left += 1
        else:
            indices_right[n_right] = indices[i]
            n_right += 1

    return indices_left, indices_right


@numba.njit(
    numba.void(
        numba.types.Array(numba.types.int8, 2, "C", readonly=True),
        numba.int32[::1],
        numba.types.ListType(numba.int32[::1]),
        numba.int64[::1],
        numba.int64,
        numba.int64,
    ),
    nogil=True,
    cache=True,
)
def make_int8_tree(
    data,
    indices,
    point_indices,
    rng_state,
    leaf_size=30,
    max_depth=200,
):
    if indices.shape[0] > leaf_size and max_depth > 0:
        (
            left_indices,
            right_indices,
        ) = int8_random_projection_split(data, indices, rng_state)

        make_int8_tree(
            data,
            left_indices,
            point_indices,
            rng_state,
            leaf_size,
            max_depth - 1,
        )

        make_int8_tree(
            data,
            right_indices,
            point_indices,
            rng_state,
            leaf_size,
            max_depth - 1,
        )
    else:
        point_indices.append(indices)

    return


@numba.njit(
    numba.int32[:, ::1](
        numba.types.Array(numba.types.int8, 2, "C", readonly=True),
        numba.int64[::1],
        numba.int64,
        numba.int64,
    ),
    nogil=True,
    locals={"n_leaves": numba.int64, "i": numba.int64},
    parallel=True,
    cache=True,
)
def make_int8_leaf_array_parallel(data, rng_state, leaf_size=30, max_depth=200):
    indices = np.arange(data.shape[0]).astype(np.int32)

    point_indices = numba.typed.List.empty_list(numba.int32[::1])

    make_int8_tree(
        data,
        indices,
        point_indices,
        rng_state,
        leaf_size,
        max_depth=max_depth,
    )

    n_leaves = numba.int64(len(point_indices))

    max_leaf_size = leaf_size
    for i in numba.prange(n_leaves):
        points = point_indices[numba.int64(i)]
        max_leaf_size = max(max_leaf_size, numba.int32(len(points)))

    result = np.full((n_leaves, max_leaf_size), -1, dtype=np.int32)
    for i in numba.prange(n_leaves):
        points = point_indices[numba.int64(i)]
        leaf_size = numba.int32(len(points))
        result[i, :leaf_size] = points

    return result


@numba.njit(
    numba.int32[:, ::1](
        numba.types.Array(numba.types.int8, 2, "C", readonly=True),
        numba.int64[::1],
        numba.int64,
        numba.int64,
    ),
    nogil=True,
    locals={"n_leaves": numba.int64, "i": numba.int64},
    parallel=False,
    cache=True,
)
def make_int8_leaf_array_serial(data, rng_state, leaf_size=30, max_depth=200):
    indices = np.arange(data.shape[0]).astype(np.int32)

    point_indices = numba.typed.List.empty_list(numba.int32[::1])

    make_int8_tree(
        data,
        indices,
        point_indices,
        rng_state,
        leaf_size,
        max_depth=max_depth,
    )

    n_leaves = numba.int64(len(point_indices))

    max_leaf_size = leaf_size
    for i in numba.prange(n_leaves):
        points = point_indices[numba.int64(i)]
        max_leaf_size = max(max_leaf_size, numba.int32(len(points)))

    result = np.full((n_leaves, max_leaf_size), -1, dtype=np.int32)
    for i in numba.prange(n_leaves):
        points = point_indices[numba.int64(i)]
        leaf_size = numba.int32(len(points))
        result[i, :leaf_size] = points

    return result


@numba.njit(
    numba.types.List(numba.int32[:, ::1])(
        numba.types.Array(numba.types.int8, 2, "C", readonly=True),
        numba.int64[:, ::1],
        numba.int64,
        numba.int64,
    ),
    parallel=True,
    cache=True,
)
def make_int8_forest_no_nested_parallelism(data, rng_states, leaf_size, max_depth):
    result = [np.empty((1, 1), dtype=np.int32)] * rng_states.shape[0]
    for i in numba.prange(len(result)):
        result[i] = make_int8_leaf_array_serial(
            data, rng_states[i], leaf_size, max_depth=max_depth
        )
    return result


@numba.njit(
    numba.types.List(numba.int32[:, ::1])(
        numba.types.Array(numba.types.int8, 2, "C", readonly=True),
        numba.int64[:, ::1],
        numba.int64,
        numba.int64,
    ),
    parallel=True,
    cache=True,
)
def make_int8_forest_with_nested_parallelism(data, rng_states, leaf_size, max_depth):
    result = [np.empty((1, 1), dtype=np.int32)] * rng_states.shape[0]
    for i in numba.prange(len(result)):
        result[i] = make_int8_leaf_array_parallel(
            data, rng_states[i], leaf_size, max_depth=max_depth
        )
    return result


def make_int8_forest(data, rng_states, leaf_size=30, max_depth=200):
    if ENABLE_NESTED_PARALLELISM:
        return make_int8_forest_with_nested_parallelism(
            data, rng_states, leaf_size, max_depth
        )
    else:
        return make_int8_forest_no_nested_parallelism(
            data, rng_states, leaf_size, max_depth
        )


@numba.njit(
    numba.float32[:, :, ::1](
        numba.float32[:, :, ::1],
        numba.int32[::1],
        numba.types.Array(numba.types.int32, 2, "C", readonly=True),
        numba.float32[:],
        numba.types.Array(numba.types.int8, 2, "C", readonly=True),
        numba.types.Array(numba.types.float32, 1, "C", readonly=True),
        numba.int64,
    ),
    parallel=True,
    locals={
        "d": numba.float32,
        "p": numba.int32,
        "q": numba.int32,
        "t": numba.uint16,
        "r": numba.uint32,
        "n": numba.uint32,
        "idx": numba.uint32,
        "data_p": numba.types.Array(numba.types.int8, 1, "C", readonly=True),
    },
    cache=True,
)
def generate_leaf_updates_int8(
    updates, n_updates_per_thread, leaf_block, dist_thresholds, data, inv_norms, n_threads
):

    block_size = leaf_block.shape[0]
    # Ceiling division: the update buffer holds block_size / n_threads leaves'
    # worth of pairs per thread, so a thread must not be given one more.
    rows_per_thread = (block_size + n_threads - 1) // n_threads

    max_updates = updates.shape[1]
    leaf_width = leaf_block.shape[1]
    for t in numba.prange(n_threads):
        idx = 0
        partners = np.empty(4, dtype=np.int32)
        partner_dists = np.empty(4, dtype=np.float32)
        for r in range(rows_per_thread):
            n = t * rows_per_thread + r
            if n >= block_size:
                break

            for i in range(leaf_width):
                p = leaf_block[n, i]
                if p < 0:
                    break
                data_p = data[p]
                inv_norm_p = inv_norms[p]

                # The later points of the leaf (rows are -1 padded), four
                # distances at a time; updates are emitted in the same order
                # as comparing one at a time.
                j = i + 1
                while j < leaf_width:
                    n_found = 0
                    while j < leaf_width and n_found < 4:
                        q = leaf_block[n, j]
                        if q < 0:
                            j = leaf_width
                            break
                        partners[n_found] = q
                        n_found += 1
                        j += 1

                    if n_found == 4:
                        s0, s1, s2, s3 = dot4_s8(
                            data, partners[0], partners[1], partners[2], partners[3], data_p
                        )
                        partner_dists[0] = int_dot_to_cosine_dissimilarity_norms_first(
                            s0, inv_norm_p, inv_norms[partners[0]]
                        )
                        partner_dists[1] = int_dot_to_cosine_dissimilarity_norms_first(
                            s1, inv_norm_p, inv_norms[partners[1]]
                        )
                        partner_dists[2] = int_dot_to_cosine_dissimilarity_norms_first(
                            s2, inv_norm_p, inv_norms[partners[2]]
                        )
                        partner_dists[3] = int_dot_to_cosine_dissimilarity_norms_first(
                            s3, inv_norm_p, inv_norms[partners[3]]
                        )
                    else:
                        for rr in range(n_found):
                            partner_dists[rr] = int_dot_to_cosine_dissimilarity_norms_first(
                                dot_s8(data, partners[rr], data_p),
                                inv_norm_p,
                                inv_norms[partners[rr]],
                            )

                    for rr in range(n_found):
                        q = partners[rr]
                        # One-sided where only one heap can take it (see emit_update)
                        if idx < max_updates:
                            idx = emit_update(
                                updates, t, idx, p, q, partner_dists[rr],
                                dist_thresholds[p], dist_thresholds[q],
                            )

        n_updates_per_thread[t] = idx

    return updates


@numba.njit(
    [
        numba.void(
            numba.types.Array(numba.types.int8, 2, "C", readonly=True),
            numba.types.Array(numba.types.float32, 1, "C", readonly=True),
            numba.types.Tuple(
                (numba.int32[:, ::1], numba.float32[:, ::1], numba.uint8[:, ::1])
            ),
            numba.types.optional(
                numba.types.Array(numba.types.int32, 2, "C", readonly=True)
            ),
            numba.types.int32,
        ),
    ],
    locals={
        "d": numba.float32,
        "p": numba.int32,
        "q": numba.int32,
        "i": numba.uint16,
        "updates": numba.float32[:, :, ::1],
        "n_updates_per_thread": numba.int32[::1],
    },
    parallel=True,
    cache=True,
)
def init_rp_tree_int8(data, inv_norms, current_graph, leaf_array, n_threads):

    n_leaves = leaf_array.shape[0]
    block_size = n_threads * 64
    n_blocks = n_leaves // block_size

    max_leaf_size = leaf_array.shape[1]
    updates_per_thread = (
        int(block_size * max_leaf_size * (max_leaf_size - 1) / (2 * n_threads)) + 1
    )
    updates = np.zeros((n_threads, updates_per_thread, 3), dtype=np.float32)
    n_updates_per_thread = np.zeros(n_threads, dtype=np.int32)

    for i in range(n_blocks + 1):
        block_start = i * block_size
        block_end = min(n_leaves, (i + 1) * block_size)

        leaf_block = leaf_array[block_start:block_end]
        dist_thresholds = current_graph[1][:, 0]

        updates = generate_leaf_updates_int8(
            updates,
            n_updates_per_thread,
            leaf_block,
            dist_thresholds,
            data,
            inv_norms,
            n_threads,
        )


        for t in numba.prange(n_threads):
            for j in range(n_threads):
                for k in range(n_updates_per_thread[j]):
                    apply_update_for_owner(
                        current_graph[1],
                        current_graph[0],
                        current_graph[2],
                        updates[j, k, 0],
                        updates[j, k, 1],
                        np.float32(updates[j, k, 2]),
                        t,
                        n_threads,
                    )


@numba.njit(
    numba.types.void(
        numba.int32,
        numba.types.Array(numba.types.int8, 2, "C", readonly=True),
        numba.types.Array(numba.types.float32, 1, "C", readonly=True),
        numba.types.Tuple(
            (numba.int32[:, ::1], numba.float32[:, ::1], numba.uint8[:, ::1])
        ),
        numba.int64[::1],
    ),
    fastmath=True,
    locals={"d": numba.float32, "idx": numba.int32, "i": numba.int32},
    cache=True,
)
def init_random_int8(n_neighbors, data, inv_norms, heap, rng_state):
    for i in range(data.shape[0]):
        if heap[0][i, 0] < 0.0:
            for j in range(n_neighbors - np.sum(heap[0][i] >= 0.0)):
                idx = np.abs(tau_rand_int(rng_state)) % data.shape[0]
                if idx == i or idx in heap[0][i]:
                    continue
                d = int_dot_to_cosine_dissimilarity_norms_first(
                    dot_s8(data, idx, data[i]), inv_norms[idx], inv_norms[i]
                )
                flagged_heap_push(heap[1][i], heap[0][i], heap[2][i], d, idx)

    return


@numba.njit(
    numba.types.void(
        numba.float32[:, :, ::1],
        numba.int32[::1],
        numba.int32[:, ::1],
        numba.int32[:, ::1],
        numba.float32[:],
        numba.types.Array(numba.types.int8, 2, "C", readonly=True),
        numba.types.Array(numba.types.float32, 1, "C", readonly=True),
        numba.int64,
    ),
    locals={
        "data_p": numba.types.Array(numba.types.int8, 1, "C", readonly=True),
    },
    parallel=True,
    cache=True,
)
def generate_graph_update_array_int8(
    update_array,
    n_updates_per_thread,
    new_candidate_block,
    old_candidate_block,
    dist_thresholds,
    data,
    inv_norms,
    n_threads,
):

    block_size = new_candidate_block.shape[0]
    max_new_candidates = new_candidate_block.shape[1]
    max_old_candidates = old_candidate_block.shape[1]
    rows_per_thread = (block_size // n_threads) + 1

    for t in numba.prange(n_threads):
        idx = 0
        updates_are_full = False
        for r in range(rows_per_thread):
            i = t * rows_per_thread + r
            if i >= block_size:
                break

            for j in range(max_new_candidates):
                p = int(new_candidate_block[i, j])
                if p < 0:
                    continue
                data_p = data[p]

                for k in range(j + 1, max_new_candidates):
                    q = int(new_candidate_block[i, k])
                    if q < 0 or q == p:
                        continue

                    d = int_dot_to_cosine_dissimilarity_norms_first(
                        dot_s8(data, q, data_p), inv_norms[p], inv_norms[q]
                    )
                    idx = emit_update(
                        update_array, t, idx, p, q, d, dist_thresholds[p], dist_thresholds[q]
                    )
                    if idx >= update_array.shape[1]:
                        updates_are_full = True
                        break

                if updates_are_full:
                    break

                for k in range(max_old_candidates):
                    q = int(old_candidate_block[i, k])
                    if q < 0 or q == p:
                        continue

                    d = int_dot_to_cosine_dissimilarity_norms_first(
                        dot_s8(data, q, data_p), inv_norms[p], inv_norms[q]
                    )
                    idx = emit_update(
                        update_array, t, idx, p, q, d, dist_thresholds[p], dist_thresholds[q]
                    )
                    if idx >= update_array.shape[1]:
                        updates_are_full = True
                        break

                if updates_are_full:
                    break

            if updates_are_full:
                break

        n_updates_per_thread[t] = idx


@numba.njit(
    numba.void(
        numba.float32[:, :, ::1],
        numba.int32[:, ::1],
        numba.int32[:, ::1],
        numba.int32[:, ::1],
        numba.float32[:],
        numba.types.Array(numba.types.int8, 2, "C", readonly=True),
        numba.types.Array(numba.types.float32, 1, "C", readonly=True),
        numba.int64,
    ),
    locals={
        "data_p": numba.types.Array(numba.types.int8, 1, "C", readonly=True),
        "dist_thresh_p": numba.float32,
        "inv_norm_p": numba.float32,
        "p": numba.int32,
        "q": numba.int32,
        "d": numba.float32,
        "max_updates": numba.intp,
    },
    parallel=True,
    cache=True,
    boundscheck=False,
)
def generate_sorted_graph_update_array_int8(
    update_array,
    n_updates_per_block,
    new_candidate_block,
    old_candidate_block,
    dist_thresholds,
    data,
    inv_norms,
    n_threads,
):
    """Generate graph updates pre-sorted by the thread that will apply them.

    Updates are bucketed by the thread owning their target vertex (see
    vertex_owner) so that apply_sorted_graph_updates can process each bucket
    with perfect data locality. Each update (p, q, d) is placed in the buckets
    of the endpoints whose heaps can take it (see emit_sorted_update).
    update_array has shape (n_threads, max_updates_per_block, 3); each source
    thread writes its own segment of every bucket.

    Each new candidate p is compared with the later new candidates and then the
    old candidates, in that order. Distances are computed four at a time,
    sharing the loads of p, and the updates are then emitted in the same order
    as comparing one at a time.
    """
    block_size_candidates = new_candidate_block.shape[0]
    max_new_candidates = new_candidate_block.shape[1]
    max_old_candidates = old_candidate_block.shape[1]
    rows_per_thread = (block_size_candidates // n_threads) + 1
    max_updates = update_array.shape[1]
    max_updates_per_src_thread = max_updates // n_threads
    for b in numba.prange(n_threads):
        for t in range(n_threads + 1):
            n_updates_per_block[b, t] = 0

    for t in numba.prange(n_threads):
        local_counts = np.zeros(n_threads, dtype=np.int32)
        partners = np.empty(4, dtype=np.int32)
        partner_dists = np.empty(4, dtype=np.float32)

        for r in range(rows_per_thread):
            i = t * rows_per_thread + r
            if i >= block_size_candidates:
                break

            for j in range(max_new_candidates):
                p = new_candidate_block[i, j]
                if p < 0:
                    continue

                data_p = data[p]
                inv_norm_p = inv_norms[p]
                dist_thresh_p = dist_thresholds[p]

                # Partners: later new candidates, then old candidates
                n_new_after = max_new_candidates - j - 1
                n_partners = n_new_after + max_old_candidates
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

                    if n_found == 4:
                        s0, s1, s2, s3 = dot4_s8(
                            data, partners[0], partners[1], partners[2], partners[3], data_p
                        )
                        partner_dists[0] = int_dot_to_cosine_dissimilarity(
                            s0, inv_norm_p, inv_norms[partners[0]]
                        )
                        partner_dists[1] = int_dot_to_cosine_dissimilarity(
                            s1, inv_norm_p, inv_norms[partners[1]]
                        )
                        partner_dists[2] = int_dot_to_cosine_dissimilarity(
                            s2, inv_norm_p, inv_norms[partners[2]]
                        )
                        partner_dists[3] = int_dot_to_cosine_dissimilarity(
                            s3, inv_norm_p, inv_norms[partners[3]]
                        )
                    else:
                        for rr in range(n_found):
                            partner_dists[rr] = int_dot_to_cosine_dissimilarity_norms_first(
                                dot_s8(data, partners[rr], data_p),
                                inv_norm_p,
                                inv_norms[partners[rr]],
                            )

                    for rr in range(n_found):
                        q = partners[rr]
                        d = partner_dists[rr]
                        emit_sorted_update(
                            update_array,
                            local_counts,
                            t,
                            max_updates_per_src_thread,
                            p,
                            q,
                            d,
                            dist_thresh_p,
                            dist_thresholds[q],
                            n_threads,
                        )

        # Record total updates generated by this thread for each bucket
        for b in range(n_threads):
            n_updates_per_block[b, t + 1] = local_counts[b]


def nn_descent_int8(
    data,
    n_neighbors,
    rng_state,
    max_candidates=50,
    n_iters=10,
    delta=0.001,
    delta_improv=None,
    leaf_array=None,
    verbose=False,
    inv_norms=None,
    init_graph=None,
):
    """
    Perform approximate nearest neighbor descent algorithm using int8 data.

    Parameters:
    - data: The input data array.
    - n_neighbors: The number of nearest neighbors to search for.
    - rng_state: The random number generator state.
    - max_candidates: The maximum number of candidates to consider during the search. Default is 50.
    - n_iters: The number of iterations to perform. Default is 10.
    - delta: The stopping threshold based on update count. Default is 0.001.
    - delta_improv: Optional stopping threshold based on relative improvement in total
        graph distance. When set (e.g., 0.001 for 0.1%), the algorithm will also
        terminate when the relative improvement in sum of all distances drops below
        this threshold. This can provide earlier termination on data with good
        structure, adapting to the intrinsic difficulty of the dataset. Default is None
        (disabled).
    - leaf_array: The array representing the leaf structure of the RP-tree. Default is None.
    - verbose: Whether to print progress information. Default is False.
    - inv_norms: Inverse L2 norms of the rows of data (float32). Computed from the
        data if None. Distances are negated cosine similarities.
    - init_graph: Optional (indices, distances, flags) heap to start from, as
        made by make_heap, in internal distance units and without self
        neighbours. It is updated in place. Rows that are not full are topped up
        with random neighbours; no RP-tree initialisation is done.

    Returns:
    - The sorted nearest neighbor graph.
    """
    if inv_norms is None:
        inv_norms = int8_inverse_norms(data)
    n_threads = numba.get_num_threads()
    if init_graph is None:
        current_graph = make_heap(data.shape[0], n_neighbors)
        init_rp_tree_int8(data, inv_norms, current_graph, leaf_array, n_threads)
    else:
        current_graph = init_graph
    init_random_int8(n_neighbors, data, inv_norms, current_graph, rng_state)

    n_vertices = data.shape[0]
    n_threads = numba.get_num_threads()
    block_size = 65536 // n_threads
    n_blocks = n_vertices // block_size

    max_updates_per_thread = int(
        ((max_candidates**2 + max_candidates * (max_candidates - 1) / 2) * block_size)
    )
    update_array = np.empty((n_threads, max_updates_per_thread, 3), dtype=np.float32)
    n_updates_per_thread = np.zeros(n_threads, dtype=np.int32)

    # For distance-based termination
    prev_sum_dist = None

    # Candidate workspace, reused across iterations; build_candidates_owner only
    # resets the rows it wrote on the previous iteration.
    _n_vertices = current_graph[0].shape[0]
    _n_neighbors = current_graph[0].shape[1]
    new_candidate_indices = np.full((_n_vertices, max_candidates), -1, dtype=np.int32)
    new_candidate_priority = np.full(
        (_n_vertices, max_candidates), np.inf, dtype=np.float32
    )
    old_candidate_indices = np.full((_n_vertices, max_candidates), -1, dtype=np.int32)
    old_candidate_priority = np.full(
        (_n_vertices, max_candidates), np.inf, dtype=np.float32
    )
    candidate_active = np.ones(_n_vertices, dtype=np.uint8)
    # Cross-block reverse edges, bucketed by owning thread (at most one per edge)
    reverse_dst = np.empty(_n_vertices * _n_neighbors, dtype=np.int32)
    reverse_src = np.empty(_n_vertices * _n_neighbors, dtype=np.int32)
    bucket_bounds = np.zeros((n_threads, n_threads + 1), dtype=np.int64)
    for n in range(n_iters):
        if verbose:
            print("\t", n + 1, " / ", n_iters)

        (new_candidate_neighbors, old_candidate_neighbors) = build_candidates_owner(
            current_graph,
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
            np.int64(n + 1) * np.int64(7919) + rng_state[0],
        )

        c = 0
        n_vertices = new_candidate_neighbors.shape[0]
        for i in range(n_blocks + 1):
            block_start = i * block_size
            block_end = min(n_vertices, (i + 1) * block_size)

            new_candidate_block = new_candidate_neighbors[block_start:block_end]
            old_candidate_block = old_candidate_neighbors[block_start:block_end]

            dist_thresholds = current_graph[1][:, 0]

            generate_graph_update_array_int8(
                update_array,
                n_updates_per_thread,
                new_candidate_block,
                old_candidate_block,
                dist_thresholds,
                data,
                inv_norms,
                n_threads,
            )

            c += apply_graph_update_array(
                current_graph, update_array, n_updates_per_thread, n_threads
            )

        # Check update count termination
        if c <= delta * n_neighbors * data.shape[0]:
            if verbose:
                print("\tStopping threshold met -- exiting after", n + 1, "iterations")
            return deheap_sort(current_graph[0], current_graph[1])

        # Check distance improvement termination (if enabled)
        if delta_improv is not None:
            all_distances = current_graph[1]
            valid_mask = all_distances < INF
            sum_dist = np.sum(all_distances[valid_mask])

            if prev_sum_dist is not None:
                rel_improv = abs(sum_dist - prev_sum_dist) / abs(prev_sum_dist)
                if rel_improv < delta_improv:
                    if verbose:
                        print(
                            f"\tDistance improvement threshold met ({rel_improv:.4%} < {delta_improv:.4%})"
                            f" -- exiting after {n + 1} iterations"
                        )
                    return deheap_sort(current_graph[0], current_graph[1])

            prev_sum_dist = sum_dist

        block_size = min(n_vertices, 2 * block_size)
        n_blocks = n_vertices // block_size

    return deheap_sort(current_graph[0], current_graph[1])


def nn_descent_int8_sorted(
    data,
    n_neighbors,
    rng_state,
    max_candidates=50,
    n_iters=10,
    delta=0.001,
    delta_improv=None,
    leaf_array=None,
    verbose=False,
    inv_norms=None,
    init_graph=None,
):
    """
    Perform approximate nearest neighbor descent algorithm using int8 data.

    This version uses pre-sorted updates bucketed by owning thread for potentially
    better performance when n_threads is large.

    Parameters:
    - data: The input data array.
    - n_neighbors: The number of nearest neighbors to search for.
    - rng_state: The random number generator state.
    - max_candidates: The maximum number of candidates to consider during the search. Default is 50.
    - n_iters: The number of iterations to perform. Default is 10.
    - delta: The stopping threshold based on update count. Default is 0.001.
    - delta_improv: Optional stopping threshold based on relative improvement in total
        graph distance. When set (e.g., 0.001 for 0.1%), the algorithm will also
        terminate when the relative improvement in sum of all distances drops below
        this threshold. This can provide earlier termination on data with good
        structure, adapting to the intrinsic difficulty of the dataset. Default is None
        (disabled).
    - leaf_array: The array representing the leaf structure of the RP-tree. Default is None.
    - verbose: Whether to print progress information. Default is False.
    - inv_norms: Inverse L2 norms of the rows of data (float32). Computed from the
        data if None. Distances are negated cosine similarities.
    - init_graph: Optional (indices, distances, flags) heap to start from, as
        made by make_heap, in internal distance units and without self
        neighbours. It is updated in place. Rows that are not full are topped up
        with random neighbours; no RP-tree initialisation is done.

    Returns:
    - The sorted nearest neighbor graph.
    """
    if inv_norms is None:
        inv_norms = int8_inverse_norms(data)
    n_threads = numba.get_num_threads()
    if init_graph is None:
        current_graph = make_heap(data.shape[0], n_neighbors)
        init_rp_tree_int8(data, inv_norms, current_graph, leaf_array, n_threads)
    else:
        current_graph = init_graph
    init_random_int8(n_neighbors, data, inv_norms, current_graph, rng_state)

    n_vertices = data.shape[0]
    n_threads = numba.get_num_threads()
    block_size = 65536 // n_threads
    n_blocks = n_vertices // block_size

    max_updates_per_thread = int(
        ((max_candidates**2 + max_candidates * (max_candidates - 1) / 2) * block_size)
    )
    sorted_update_array = np.empty(
        (n_threads, max_updates_per_thread, 3), dtype=np.float32
    )
    n_updates_per_block = np.zeros((n_threads, n_threads + 1), dtype=np.int32)

    # For distance-based termination
    prev_sum_dist = None

    # Candidate workspace, reused across iterations; build_candidates_owner only
    # resets the rows it wrote on the previous iteration.
    _n_vertices = current_graph[0].shape[0]
    _n_neighbors = current_graph[0].shape[1]
    new_candidate_indices = np.full((_n_vertices, max_candidates), -1, dtype=np.int32)
    new_candidate_priority = np.full(
        (_n_vertices, max_candidates), np.inf, dtype=np.float32
    )
    old_candidate_indices = np.full((_n_vertices, max_candidates), -1, dtype=np.int32)
    old_candidate_priority = np.full(
        (_n_vertices, max_candidates), np.inf, dtype=np.float32
    )
    candidate_active = np.ones(_n_vertices, dtype=np.uint8)
    # Cross-block reverse edges, bucketed by owning thread (at most one per edge)
    reverse_dst = np.empty(_n_vertices * _n_neighbors, dtype=np.int32)
    reverse_src = np.empty(_n_vertices * _n_neighbors, dtype=np.int32)
    bucket_bounds = np.zeros((n_threads, n_threads + 1), dtype=np.int64)
    for n in range(n_iters):
        if verbose:
            print("\t", n + 1, " / ", n_iters)

        (new_candidate_neighbors, old_candidate_neighbors) = build_candidates_owner(
            current_graph,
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
            np.int64(n + 1) * np.int64(7919) + rng_state[0],
        )

        c = 0
        n_vertices = new_candidate_neighbors.shape[0]
        for i in range(n_blocks + 1):
            block_start = i * block_size
            block_end = min(n_vertices, (i + 1) * block_size)

            new_candidate_block = new_candidate_neighbors[block_start:block_end]
            old_candidate_block = old_candidate_neighbors[block_start:block_end]

            dist_thresholds = current_graph[1][:, 0]

            n_updates_per_block.fill(0)

            generate_sorted_graph_update_array_int8(
                sorted_update_array,
                n_updates_per_block,
                new_candidate_block,
                old_candidate_block,
                dist_thresholds,
                data,
                inv_norms,
                n_threads,
            )

            c += apply_sorted_graph_updates(
                current_graph, sorted_update_array, n_updates_per_block, n_threads
            )

        # Check update count termination
        if c <= delta * n_neighbors * data.shape[0]:
            if verbose:
                print("\tStopping threshold met -- exiting after", n + 1, "iterations")
            return deheap_sort(current_graph[0], current_graph[1])

        # Check distance improvement termination (if enabled)
        if delta_improv is not None:
            all_distances = current_graph[1]
            valid_mask = all_distances < INF
            sum_dist = np.sum(all_distances[valid_mask])

            if prev_sum_dist is not None:
                rel_improv = abs(sum_dist - prev_sum_dist) / abs(prev_sum_dist)
                if rel_improv < delta_improv:
                    if verbose:
                        print(
                            f"\tDistance improvement threshold met ({rel_improv:.4%} < {delta_improv:.4%})"
                            f" -- exiting after {n + 1} iterations"
                        )
                    return deheap_sort(current_graph[0], current_graph[1])

            prev_sum_dist = sum_dist

        block_size = min(n_vertices, 2 * block_size)
        n_blocks = n_vertices // block_size

    return deheap_sort(current_graph[0], current_graph[1])
