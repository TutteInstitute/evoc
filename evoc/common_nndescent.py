import mmap

import numpy as np
import numba



# ---------------------------------------------------------------------------
# Graph update buffers are float32 arrays of (p, q, d) records. The vertex ids p
# and q are stored as the raw bits of an int32 rather than converted to float32
# values, which cannot represent ids above 2**24 exactly. These intrinsics
# reinterpret the bits (an LLVM bitcast, which costs nothing). Never perform
# arithmetic or comparisons on the float32 form of an id.
# ---------------------------------------------------------------------------
from numba import types as _nb_types
from numba.extending import intrinsic as _nb_intrinsic
from llvmlite import ir as _llvm_ir


@_nb_intrinsic
def int32_bits_as_float32(typingctx, x):
    """Store an integer vertex id in a float32 slot without changing its bits."""
    if not isinstance(x, _nb_types.Integer):
        return None

    def codegen(context, builder, sig, args):
        val = context.cast(builder, args[0], sig.args[0], _nb_types.int32)
        return builder.bitcast(val, _llvm_ir.FloatType())

    return _nb_types.float32(x), codegen


@_nb_intrinsic
def float32_bits_as_int32(typingctx, x):
    """Recover a vertex id stored with int32_bits_as_float32."""
    if not isinstance(x, _nb_types.Float) or x.bitwidth != 32:
        return None

    def codegen(context, builder, sig, args):
        return builder.bitcast(args[0], _llvm_ir.IntType(32))

    return _nb_types.int32(x), codegen


@numba.njit("void(i8[:], i8)", cache=True)
def seed(rng_state, seed):
    """Seed the random number generator with a given seed."""
    rng_state.fill(seed + 0xFFFF)


@numba.njit("i4(i8[:])", cache=True)
def tau_rand_int(state):
    """A fast (pseudo)-random number generator.

    Parameters
    ----------
    state: array of int64, shape (3,)
        The internal state of the rng

    Returns
    -------
    A (pseudo)-random int32 value
    """
    state[0] = (((state[0] & 4294967294) << 12) & 0xFFFFFFFF) ^ (
        (((state[0] << 13) & 0xFFFFFFFF) ^ state[0]) >> 19
    )
    state[1] = (((state[1] & 4294967288) << 4) & 0xFFFFFFFF) ^ (
        (((state[1] << 2) & 0xFFFFFFFF) ^ state[1]) >> 25
    )
    state[2] = (((state[2] & 4294967280) << 17) & 0xFFFFFFFF) ^ (
        (((state[2] << 3) & 0xFFFFFFFF) ^ state[2]) >> 11
    )

    return state[0] ^ state[1] ^ state[2]


@numba.njit("f4(i8[:])", cache=True)
def tau_rand(state):
    """A fast (pseudo)-random number generator for floats in the range [0,1]

    Parameters
    ----------
    state: array of int64, shape (3,)
        The internal state of the rng

    Returns
    -------
    A (pseudo)-random float32 in the interval [0, 1]
    """
    integer = tau_rand_int(state)
    return abs(float(integer) / 0x7FFFFFFF)


# @numba.njit(cache=True)
def make_heap(n_points, size):
    indices = np.full((int(n_points), int(size)), -1, dtype=np.int32)
    distances = np.full((int(n_points), int(size)), np.inf, dtype=np.float32)
    flags = np.zeros((int(n_points), int(size)), dtype=np.uint8)
    result = (indices, distances, flags)

    return result


@numba.njit(cache=True)
def siftdown(heap1, heap2, elt):
    """Restore the heap property for a heap with an out of place element
    at position ``elt``. This works with a heap pair where heap1 carries
    the weights and heap2 holds the corresponding elements."""
    while elt * 2 + 1 < heap1.shape[0]:
        left_child = elt * 2 + 1
        right_child = left_child + 1
        swap = elt

        if heap1[swap] < heap1[left_child]:
            swap = left_child

        if right_child < heap1.shape[0] and heap1[swap] < heap1[right_child]:
            swap = right_child

        if swap == elt:
            break
        else:
            heap1[elt], heap1[swap] = heap1[swap], heap1[elt]
            heap2[elt], heap2[swap] = heap2[swap], heap2[elt]
            elt = swap


@numba.njit(parallel=True, cache=True)
def deheap_sort(indices, distances):
    """Given two arrays representing a heap (indices and distances), reorder the
     arrays by increasing distance. This is effectively just the second half of
     heap sort (the first half not being required since we already have the
     graph_data in a heap).

     Note that this is done in-place.

    Parameters
    ----------
    indices : array of shape (n_samples, n_neighbors)
        The graph indices to sort by distance.
    distances : array of shape (n_samples, n_neighbors)
        The corresponding edge distance.

    Returns
    -------
    indices, distances: arrays of shape (n_samples, n_neighbors)
        The indices and distances sorted by increasing distance.
    """
    for i in numba.prange(indices.shape[0]):
        # starting from the end of the array and moving back
        for j in range(indices.shape[1] - 1, 0, -1):
            indices[i, 0], indices[i, j] = indices[i, j], indices[i, 0]
            distances[i, 0], distances[i, j] = distances[i, j], distances[i, 0]

            siftdown(distances[i, :j], indices[i, :j], 0)

    return indices, distances


@numba.njit(
    "i4(f4[::1],i4[::1],f4,i4)",
    fastmath=True,
    locals={
        "size": numba.types.intp,
        "i": numba.types.uint16,
        "ic1": numba.types.uint16,
        "ic2": numba.types.uint16,
        "i_swap": numba.types.uint16,
    },
    cache=True,
)
def build_candidates_heap_push(priorities, indices, p, n):
    if p >= priorities[0]:
        return 0

    size = priorities.shape[0]

    # break if we already have this element.
    # Duplicate check. For wider heaps a branch-free reduction (no early exit)
    # lets LLVM vectorise the scan.
    if size >= 16:
        found = False
        for j in range(size):
            found |= indices[j] == n
        if found:
            return 0
    else:
        for j in range(size):
            if n == indices[j]:
                return 0

    # insert val at position zero
    priorities[0] = p
    indices[0] = n

    # descend the heap, swapping values until the max heap criterion is met
    i = 0
    while True:
        ic1 = 2 * i + 1
        ic2 = ic1 + 1

        if ic1 >= size:
            break
        elif ic2 >= size:
            if priorities[ic1] > p:
                i_swap = ic1
            else:
                break
        elif priorities[ic1] >= priorities[ic2]:
            if p < priorities[ic1]:
                i_swap = ic1
            else:
                break
        else:
            if p < priorities[ic2]:
                i_swap = ic2
            else:
                break

        priorities[i] = priorities[i_swap]
        indices[i] = indices[i_swap]

        i = i_swap

    priorities[i] = p
    indices[i] = n

    return 1


@numba.njit(parallel=True, locals={"idx": numba.types.int64}, cache=True)
def build_candidates(current_graph, max_candidates, rng_state, n_threads):
    """Build a heap of candidate neighbors for nearest neighbor descent. For
    each vertex the candidate neighbors are any current neighbors, and any
    vertices that have the vertex as one of their nearest neighbors.

    Parameters
    ----------
    current_graph: heap
        The current state of the graph for nearest neighbor descent.

    max_candidates: int
        The maximum number of new candidate neighbors.

    rng_state: array of int64, shape (3,)
        The internal state of the rng

    Returns
    -------
    candidate_neighbors: A heap with an array of (randomly sorted) candidate
    neighbors for each vertex in the graph.
    """
    current_indices = current_graph[0]
    current_flags = current_graph[2]

    n_vertices = current_indices.shape[0]
    n_neighbors = current_indices.shape[1]

    new_candidate_indices = np.full((n_vertices, max_candidates), -1, dtype=np.int32)
    new_candidate_priority = np.full(
        (n_vertices, max_candidates), np.inf, dtype=np.float32
    )

    old_candidate_indices = np.full((n_vertices, max_candidates), -1, dtype=np.int32)
    old_candidate_priority = np.full(
        (n_vertices, max_candidates), np.inf, dtype=np.float32
    )

    block_size = n_vertices // n_threads + 1

    for n in numba.prange(n_threads):
        local_rng_state = rng_state + n
        block_start = n * block_size
        block_end = min(block_start + block_size, n_vertices)

        for i in range(n_vertices):
            for j in range(n_neighbors):
                idx = current_indices[i, j]

                if idx >= 0 and (
                    (i >= block_start and i < block_end)
                    or (idx >= block_start and idx < block_end)
                ):
                    isn = current_flags[i, j]
                    d = tau_rand(local_rng_state)

                    if isn:
                        if i >= block_start and i < block_end:
                            build_candidates_heap_push(
                                new_candidate_priority[i],
                                new_candidate_indices[i],
                                d,
                                idx,
                            )
                        if idx >= block_start and idx < block_end:
                            build_candidates_heap_push(
                                new_candidate_priority[idx],
                                new_candidate_indices[idx],
                                d,
                                i,
                            )
                    else:
                        if i >= block_start and i < block_end:
                            build_candidates_heap_push(
                                old_candidate_priority[i],
                                old_candidate_indices[i],
                                d,
                                idx,
                            )
                        if idx >= block_start and idx < block_end:
                            build_candidates_heap_push(
                                old_candidate_priority[idx],
                                old_candidate_indices[idx],
                                d,
                                i,
                            )

    indices = current_graph[0]
    flags = current_graph[2]

    for i in numba.prange(n_vertices):
        for j in range(n_neighbors):
            idx = indices[i, j]

            for k in range(max_candidates):
                if new_candidate_indices[i, k] == idx:
                    flags[i, j] = 0
                    break

    return new_candidate_indices, old_candidate_indices


@numba.njit(
    "i4(f4[::1],i4[::1],u1[::1],f4,i4)",
    fastmath=True,
    locals={
        "size": numba.types.intp,
        "i": numba.types.uint16,
        "ic1": numba.types.uint16,
        "ic2": numba.types.uint16,
        "i_swap": numba.types.uint16,
    },
    cache=True,
)
def flagged_heap_push(priorities, indices, flags, p, n):
    if p >= priorities[0]:
        return 0

    size = priorities.shape[0]

    # break if we already have this element.
    # Duplicate check. For wider heaps a branch-free reduction (no early exit)
    # lets LLVM vectorise the scan.
    if size >= 16:
        found = False
        for j in range(size):
            found |= indices[j] == n
        if found:
            return 0
    else:
        for j in range(size):
            if n == indices[j]:
                return 0

    # insert val at position zero
    priorities[0] = p
    indices[0] = n

    # descend the heap, swapping values until the max heap criterion is met
    i = 0
    while True:
        ic1 = 2 * i + 1
        ic2 = ic1 + 1

        if ic1 >= size:
            break
        elif ic2 >= size:
            if priorities[ic1] > p:
                i_swap = ic1
            else:
                break
        elif priorities[ic1] >= priorities[ic2]:
            if p < priorities[ic1]:
                i_swap = ic1
            else:
                break
        else:
            if p < priorities[ic2]:
                i_swap = ic2
            else:
                break

        priorities[i] = priorities[i_swap]
        indices[i] = indices[i_swap]
        flags[i] = flags[i_swap]

        i = i_swap

    priorities[i] = p
    indices[i] = n
    flags[i] = 1

    return 1


# Graph updates are applied by the thread that owns the destination vertex.
# Ownership is dealt out in stripes of 2**OWNER_STRIPE_SHIFT consecutive
# vertices, hashed to threads, rather than one contiguous block per thread: on
# data whose order groups similar points (sorted by class, source or time)
# neighbours have nearby ids, and contiguous blocks would send most of a block
# of updates to one or two threads. Each vertex's updates are still applied in
# producer order, so the resulting graph does not depend on the ownership
# scheme.
OWNER_STRIPE_SHIFT = 6


@numba.njit(inline="always")
def vertex_owner(v, n_threads):
    """The thread that applies graph updates to vertex ``v``.

    Stripes are mapped to threads by a multiplicative hash and a
    multiply-shift range reduction, avoiding an integer division per update.
    """
    stripe = np.uint64(v) >> np.uint64(OWNER_STRIPE_SHIFT)
    h = (stripe * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
    return np.intp((h * np.uint64(n_threads)) >> np.uint64(32))


# ---------------------------------------------------------------------------
# Graph updates. An update row (p, q, d) is two-sided: d is pushed into the
# heaps of both p and q. Heap thresholds (the largest distance in a heap) only
# fall between emitting an update and applying it, so a side whose threshold
# d does not beat at emission is certain to reject it later. Most updates can
# only enter one heap; those are written one-sided as (target, ~other, d) (a
# negative second id), which only the target's owner reads. The pushes each
# heap receives, and their order, are unchanged, so graphs are identical.
# ---------------------------------------------------------------------------


@numba.njit(inline="always")
def decode_update(p_bits, q_bits):
    """(p, q, two_sided) of an update row; see :func:`emit_update`.

    A two-sided update ``(p, q, d)`` is pushed into both heaps; a one-sided
    update is stored as ``(p, ~q, d)`` and only goes into p's heap.
    """
    p = float32_bits_as_int32(p_bits)
    q = float32_bits_as_int32(q_bits)
    if q < 0:
        return p, ~q, False
    return p, q, True


@numba.njit(inline="always")
def emit_update(update_array, t, idx, p, q, d, dist_thresh_p, dist_thresh_q):
    """Write the update (p, q, d) at ``update_array[t, idx]`` for the endpoints
    whose heaps it can enter, and return the next free index.

    Branch-free: the slot at ``idx`` is always written (callers guarantee
    room) and only kept, by advancing the index, when some side can take it.
    """
    to_p = d < dist_thresh_p
    to_q = d < dist_thresh_q
    target = p if to_p else q
    other = q if to_p else p
    other = other if (to_p and to_q) else ~other
    update_array[t, idx, 0] = int32_bits_as_float32(target)
    update_array[t, idx, 1] = int32_bits_as_float32(other)
    update_array[t, idx, 2] = d
    return idx + (1 if (to_p or to_q) else 0)


# ---------------------------------------------------------------------------
# Bucketed updates. Producer thread t writes the updates for vertices owned by
# thread b (see vertex_owner) to its own segment (b, t) of a flat
# (rows, 3) buffer; segments[b, t] holds that segment's (start, end).
# Segments are laid out bucket by bucket, in producer order, and each is sized
# from an upper bound counted before any distance is computed (see
# count_leaf_segments, count_candidate_segments and UpdateBuffer), so no
# update is ever dropped for lack of room.
# ---------------------------------------------------------------------------


@numba.njit(inline="always")
def _write_bucket(update_array, cursor, bucket, a, b, d):
    w = cursor[bucket]
    update_array[w, 0] = int32_bits_as_float32(a)
    update_array[w, 1] = int32_bits_as_float32(b)
    update_array[w, 2] = d
    cursor[bucket] = w + 1


@numba.njit(inline="always")
def emit_sorted_update(
    update_array,
    cursor,
    p,
    q,
    d,
    dist_thresh_p,
    dist_thresh_q,
    n_threads,
):
    """Bucket the update (p, q, d) by the thread owning each endpoint whose
    heap it can enter (see :func:`vertex_owner`).

    ``cursor[b]`` is the next free row of this producer's segment of bucket
    ``b`` in the flat ``update_array`` (see :func:`layout_segments`). A
    two-sided update goes to the buckets of both owners (once if they are the
    same); a one-sided one (see :func:`decode_update`) only to its target's.
    """
    to_p = d < dist_thresh_p
    to_q = d < dist_thresh_q
    if to_p:
        bp = vertex_owner(p, n_threads)
        if to_q:
            _write_bucket(update_array, cursor, bp, p, q, d)
            bq = vertex_owner(q, n_threads)
            if bq != bp:
                _write_bucket(update_array, cursor, bq, p, q, d)
        else:
            _write_bucket(update_array, cursor, bp, p, ~q, d)
    elif to_q:
        bq = vertex_owner(q, n_threads)
        _write_bucket(update_array, cursor, bq, q, ~p, d)


def make_segments(n_threads):
    """A (n_threads, n_threads, 2) segment table for bucketed updates."""
    return np.zeros((n_threads, n_threads, 2), dtype=np.int64)


@numba.njit(inline="always")
def _pairs_touching(n_a, n_b, own_a, own_b):
    """Upper bound on the writes to one bucket from all pairs within ``n_a``
    points (``own_a`` of them owned by the bucket) plus all ``n_a * n_b``
    cross pairs with another ``n_b`` points (``own_b`` owned): every pair with
    an endpoint in the bucket, i.e. all pairs minus those with neither."""
    a = n_a - own_a
    b = n_b - own_b
    return (n_a * (n_a - 1) - a * (a - 1)) // 2 + n_a * n_b - a * b


@numba.njit(parallel=True, cache=True, locals={"length": numba.int64})
def count_leaf_segments(leaf_block, n_threads, segments):
    """Store in ``segments[b, t, 1]`` an upper bound on the updates producer
    ``t`` writes to bucket ``b`` in a leaf join of ``leaf_block`` (all pairs
    within each -1 padded leaf; leaves dealt out in ceil(n / n_threads)
    runs)."""
    n_leaves = leaf_block.shape[0]
    leaves_per_thread = (n_leaves + n_threads - 1) // n_threads
    for t in numba.prange(n_threads):
        owned = np.zeros(n_threads, dtype=np.int64)
        total = np.zeros(n_threads, dtype=np.int64)
        for leaf in range(
            t * leaves_per_thread, min(n_leaves, (t + 1) * leaves_per_thread)
        ):
            for b in range(n_threads):
                owned[b] = 0
            length = 0
            for i in range(leaf_block.shape[1]):
                v = leaf_block[leaf, i]
                if v < 0:
                    break
                owned[vertex_owner(v, n_threads)] += 1
                length += 1
            for b in range(n_threads):
                total[b] += _pairs_touching(length, 0, owned[b], 0)
        for b in range(n_threads):
            segments[b, t, 1] = total[b]


@numba.njit(
    parallel=True, cache=True, locals={"n_new": numba.int64, "n_old": numba.int64}
)
def count_candidate_segments(new_candidate_block, old_candidate_block, n_threads, segments):
    """Store in ``segments[b, t, 1]`` an upper bound on the updates producer
    ``t`` writes to bucket ``b`` in an NN-descent local join of the block
    (each row's new candidates paired with each other and with its old
    candidates; rows dealt out in runs of n // n_threads + 1)."""
    block_size = new_candidate_block.shape[0]
    rows_per_thread = (block_size // n_threads) + 1
    for t in numba.prange(n_threads):
        own_new = np.zeros(n_threads, dtype=np.int64)
        own_old = np.zeros(n_threads, dtype=np.int64)
        total = np.zeros(n_threads, dtype=np.int64)
        for r in range(rows_per_thread):
            i = t * rows_per_thread + r
            if i >= block_size:
                break
            for b in range(n_threads):
                own_new[b] = 0
                own_old[b] = 0
            n_new = 0
            for j in range(new_candidate_block.shape[1]):
                v = new_candidate_block[i, j]
                if v >= 0:
                    own_new[vertex_owner(v, n_threads)] += 1
                    n_new += 1
            if n_new == 0:
                continue
            n_old = 0
            for j in range(old_candidate_block.shape[1]):
                v = old_candidate_block[i, j]
                if v >= 0:
                    own_old[vertex_owner(v, n_threads)] += 1
                    n_old += 1
            for b in range(n_threads):
                total[b] += _pairs_touching(n_new, n_old, own_new[b], own_old[b])
        for b in range(n_threads):
            segments[b, t, 1] = total[b]


@numba.njit(cache=True)
def layout_segments(segments):
    """Turn the counts in ``segments[:, :, 1]`` into consecutive segments,
    bucket by bucket in producer order: ``segments[b, t] = (start, start)``
    (empty until a producer records its end). Returns the rows needed."""
    total = 0
    for b in range(segments.shape[0]):
        for t in range(segments.shape[1]):
            count = segments[b, t, 1]
            segments[b, t, 0] = total
            segments[b, t, 1] = total
            total += count
    return total


def mapped_empty(shape, dtype):
    """An uninitialised array in its own anonymous memory mapping.

    Pages are committed only when written and go back to the system as soon
    as the array is freed. Update buffers are sized from upper bounds far
    above what is written and replaced when they grow; from malloc, a freed
    buffer's written pages can stay resident (macOS keeps freed large blocks
    for reuse), which made each regrowth add to the peak RSS.
    """
    n = int(np.prod(shape))
    buf = mmap.mmap(-1, max(n * np.dtype(dtype).itemsize, 1))
    return np.frombuffer(buf, dtype=dtype, count=n).reshape(shape)


class UpdateBuffer:
    """A flat bucketed update buffer reused across blocks, and its segment
    table.

    Each segment (b, t) keeps a grow-only capacity, so it keeps its offset
    from block to block until some block's counted upper bound outgrows it.
    The bounds are far above the updates actually written (most pairs do
    not beat a heap threshold), and only the pages written are resident:
    fixed offsets make every block reuse the pages earlier blocks wrote,
    where offsets laid out afresh per block would, over a build, touch most
    of the (upper-bound sized) buffer.
    """

    def __init__(self, n_threads):
        self.segments = make_segments(n_threads)
        self.capacity = np.zeros((n_threads, n_threads), dtype=np.int64)
        self.starts = np.zeros((n_threads, n_threads), dtype=np.int64)
        self.update_array = None

    def reserve(self):
        """Lay out the segments counted in ``segments[:, :, 1]`` (see
        count_leaf_segments, count_candidate_segments) and return a buffer
        with room for them."""
        counts = self.segments[:, :, 1]
        if self.update_array is None or np.any(counts > self.capacity):
            self.grow(counts + counts // 4)
        self.segments[:, :, 0] = self.starts
        self.segments[:, :, 1] = self.starts
        return self.update_array

    def grow(self, capacity):
        """Make every segment's capacity at least ``capacity`` (n_threads,
        n_threads), in a new buffer."""
        self.update_array = None  # free the old buffer first
        self.capacity = np.maximum(self.capacity, capacity)
        ends = np.cumsum(self.capacity.ravel())
        self.starts = (ends - self.capacity.ravel()).reshape(self.capacity.shape)
        self.update_array = mapped_empty((max(int(ends[-1]), 1), 3), np.float32)


@numba.njit(inline="always")
def apply_update_for_owner(
    priorities, indices, flags, p_bits, q_bits, d, owner, n_threads
):
    """Push an update row into the heaps of its endpoints owned by ``owner``;
    returns the number of heaps changed. Pushes go p first, then q."""
    p, q, two_sided = decode_update(p_bits, q_bits)
    added = 0
    if vertex_owner(p, n_threads) == owner:
        added += flagged_heap_push(priorities[p], indices[p], flags[p], d, q)
    if two_sided and vertex_owner(q, n_threads) == owner:
        added += flagged_heap_push(priorities[q], indices[q], flags[q], d, p)
    return added


@numba.njit(
    numba.uint32(
        numba.types.Tuple(
            (numba.int32[:, ::1], numba.float32[:, ::1], numba.uint8[:, ::1])
        ),
        numba.float32[:, :, ::1],
        numba.int32[::1],
        numba.int64,
    ),
    parallel=True,
    locals={
        "n": numba.uint32,
        "i": numba.uint32,
        "j": numba.uint32,
        "priorities": numba.float32[:, ::1],
        "indices": numba.int32[:, ::1],
        "flags": numba.uint8[:, ::1],
    },
    cache=True,
)
def apply_graph_update_array(
    current_graph, update_array, n_updates_per_thread, n_threads
):
    """Apply the updates every producer thread wrote to ``update_array``.

    Each thread scans all updates but only pushes into the heaps of vertices
    it owns (see :func:`vertex_owner`), so no locking is needed.
    """
    n_changes = 0
    priorities = current_graph[1]
    indices = current_graph[0]
    flags = current_graph[2]


    for n in numba.prange(n_threads):
        for i in range(update_array.shape[0]):
            for j in range(n_updates_per_thread[i]):
                n_changes += apply_update_for_owner(
                    priorities,
                    indices,
                    flags,
                    update_array[i, j, 0],
                    update_array[i, j, 1],
                    np.float32(update_array[i, j, 2]),
                    n,
                    n_threads,
                )

    return n_changes


@numba.njit(
    numba.uint32(
        numba.types.Tuple(
            (numba.int32[:, ::1], numba.float32[:, ::1], numba.uint8[:, ::1])
        ),
        numba.float32[:, ::1],
        numba.int64[:, :, ::1],
        numba.int64,
    ),
    parallel=True,
    cache=True,
    locals={
        "n": numba.uint32,
        "t": numba.uint32,
        "priorities": numba.float32[:, ::1],
        "indices": numba.int32[:, ::1],
        "flags": numba.uint8[:, ::1],
    },
)
def apply_sorted_graph_updates(current_graph, update_array, segments, n_threads):
    """
    Apply graph updates bucketed by owning thread (see :func:`emit_sorted_update`).

    Each thread reads only its own bucket, ``segments[n, t]`` for every
    producer t: O(updates for its vertices) work per thread, rather than a
    scan of every update. Within a bucket the updates are read in producer
    order, so each heap receives its pushes in the same order as with
    :func:`apply_graph_update_array`.
    """
    n_changes = 0
    priorities = current_graph[1]
    indices = current_graph[0]
    flags = current_graph[2]

    for n in numba.prange(n_threads):
        for t in range(n_threads):
            for idx in range(segments[n, t, 0], segments[n, t, 1]):
                n_changes += apply_update_for_owner(
                    priorities,
                    indices,
                    flags,
                    update_array[idx, 0],
                    update_array[idx, 1],
                    np.float32(update_array[idx, 2]),
                    n,
                    n_threads,
                )

    return n_changes


def unsorted_updates_per_thread(n_vertices, block_size, max_candidates, n_threads):
    """Rows per thread of the unbucketed update buffer (``use_sorted_updates=
    False``): every pair of the candidate rows one thread joins in a block of
    ``block_size`` rows, but never more rows than a thread can get from
    ``n_vertices``, so small (e.g. ``update()``) builds do not reserve room for
    65536 rows."""
    rows = min(block_size, n_vertices // n_threads + 1)
    return int(
        (max_candidates**2 + max_candidates * (max_candidates - 1) / 2) * rows
    )


# Leaves joined per thread per leaf-join pass.
LEAVES_PER_THREAD = 64


def bucketed_leaf_join(current_graph, leaf_array, n_threads, generate, *data_args):
    """RP-tree leaf join into ``current_graph``, ``n_threads *
    LEAVES_PER_THREAD`` leaves at a time.

    ``generate(update_array, segments, leaf_block, dist_thresholds,
    *data_args, n_threads)`` emits each block's pairs with
    :func:`emit_sorted_update`, producer t taking ceil(n / n_threads) leaves;
    each owner then applies its own bucket.
    """
    if leaf_array is None or leaf_array.ndim != 2 or leaf_array.shape[0] == 0:
        return
    buffer = UpdateBuffer(n_threads)
    segments = buffer.segments
    block_size = n_threads * LEAVES_PER_THREAD
    # Size every segment for the largest count over all blocks up front (the
    # counts are cheap), so the buffer is allocated once
    capacity = np.zeros((n_threads, n_threads), dtype=np.int64)
    for start in range(0, leaf_array.shape[0], block_size):
        count_leaf_segments(leaf_array[start : start + block_size], n_threads, segments)
        np.maximum(capacity, segments[:, :, 1], out=capacity)
    buffer.grow(capacity)
    for start in range(0, leaf_array.shape[0], block_size):
        leaf_block = leaf_array[start : start + block_size]
        count_leaf_segments(leaf_block, n_threads, segments)
        update_array = buffer.reserve()
        generate(
            update_array, segments, leaf_block, current_graph[1][:, 0], *data_args,
            n_threads,
        )
        apply_sorted_graph_updates(current_graph, update_array, segments, n_threads)


class BucketedJoin:
    """Workspace for bucketed NN-descent local joins: an :class:`UpdateBuffer`
    sized from :func:`count_candidate_segments`."""

    def __init__(self, n_threads):
        self.n_threads = n_threads
        self.buffer = UpdateBuffer(n_threads)
        self.segments = self.buffer.segments

    def reserve_iteration(self, new_candidates, old_candidates, block_size):
        """Count every block of an iteration first and grow the buffer once
        for the largest (later blocks then fit): reallocating whenever one
        block outgrows the last one churns memory (freed large blocks can
        stay resident on macOS)."""
        capacity = np.zeros_like(self.buffer.capacity)
        for start in range(0, new_candidates.shape[0], block_size):
            count_candidate_segments(
                new_candidates[start : start + block_size],
                old_candidates[start : start + block_size],
                self.n_threads,
                self.segments,
            )
            np.maximum(capacity, self.segments[:, :, 1], out=capacity)
        if np.any(capacity > self.buffer.capacity):
            self.buffer.grow(capacity + capacity // 4)

    def __call__(self, current_graph, new_block, old_block, generate, *data_args):
        """Join one block of candidates with ``generate(update_array,
        segments, new_block, old_block, dist_thresholds, *data_args,
        n_threads)`` and apply the updates; returns the number of heap
        changes."""
        count_candidate_segments(new_block, old_block, self.n_threads, self.segments)
        update_array = self.buffer.reserve()
        generate(
            update_array, self.segments, new_block, old_block,
            current_graph[1][:, 0], *data_args, self.n_threads,
        )
        return apply_sorted_graph_updates(
            current_graph, update_array, self.segments, self.n_threads
        )


@numba.njit(inline="always")
def _push_candidate(priorities, indices, row, d, n):
    build_candidates_heap_push(priorities[row], indices[row], d, n)


# A point can be a new candidate of many vertices in one iteration (it was
# just inserted into many heaps: hubs, dense clusters). Each local join it is
# in then pairs it with much the same points, so many of those distance
# computations repeat pairs joined elsewhere in the same iteration, which the
# new/old flags cannot prevent. Candidate building therefore keeps each
# new-candidate occurrence of point b with probability
# min(1, cap / occurrences[b]), with cap = CANDIDATE_CAP_MULTIPLIER *
# max_candidates; the freed reservoir slots go to other candidates, which
# diversifies the joins. Dropped occurrences lose their new flag like sampled
# ones (deferring them instead only stretches convergence over more
# iterations). Ported from PyNNDescent 0.8.
CANDIDATE_CAP_MULTIPLIER = 1.5


@numba.njit(inline="always")
def _keep_candidate(a, b, occurrences, cap, seed):
    """Whether point b enters vertex a's new candidates under the cap (hashed)."""
    occ = occurrences[b]
    if occ <= cap:
        return True
    x = (
        (np.uint64(a) * np.uint64(0x9E3779B97F4A7C15))
        ^ (np.uint64(b) * np.uint64(0xC2B2AE3D27D4EB4F))
        ^ np.uint64(seed)
    )
    x ^= x >> np.uint64(31)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(29)
    u = np.float64(x >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return u * occ < cap


@numba.njit(
    parallel=True,
    cache=True,
    locals={"idx": numba.types.int64, "owner": numba.types.int64},
)
def count_new_occurrences(
    current_indices, current_flags, n_threads, occurrences, reverse_dst, bucket_bounds
):
    """occurrences[b]: how many new-candidate lists b could enter this
    iteration, i.e. new entries listing b (forward) plus new entries in b's own
    row (reverse). Cross-block counts go through the same owner buckets as
    :func:`build_candidates_owner`'s reverse edges; ``reverse_dst`` is a
    workspace, replaced by a new one of the size counted if it is too small.
    Returns the workspace used."""
    n_vertices = current_indices.shape[0]
    n_neighbors = current_indices.shape[1]
    block_size = n_vertices // n_threads + 1
    for t in numba.prange(n_threads):
        for b in range(n_threads + 1):
            bucket_bounds[t, b] = 0
        for i in range(t * block_size, min((t + 1) * block_size, n_vertices)):
            c = 0
            for j in range(n_neighbors):
                idx = current_indices[i, j]
                if idx >= 0 and current_flags[i, j] == 1:
                    c += 1
                    owner = idx // block_size
                    if owner != t:
                        bucket_bounds[t, owner + 1] += 1
            occurrences[i] = c
    total = 0
    for t in range(n_threads):
        for b in range(n_threads):
            count = bucket_bounds[t, b + 1]
            bucket_bounds[t, b] = total
            total += count
        bucket_bounds[t, n_threads] = total
    if reverse_dst.shape[0] < total:
        reverse_dst = np.empty(total, dtype=reverse_dst.dtype)
    for t in numba.prange(n_threads):
        cursor = bucket_bounds[t, :n_threads].copy()
        for i in range(t * block_size, min((t + 1) * block_size, n_vertices)):
            for j in range(n_neighbors):
                idx = current_indices[i, j]
                if idx >= 0 and current_flags[i, j] == 1:
                    owner = idx // block_size
                    if owner != t:
                        k = cursor[owner]
                        reverse_dst[k] = idx
                        cursor[owner] = k + 1
    # owners add the forward counts: local ones by a scan of their own rows,
    # cross-block ones from their buckets
    for b in numba.prange(n_threads):
        lo = b * block_size
        hi = min((b + 1) * block_size, n_vertices)
        for i in range(lo, hi):
            for j in range(n_neighbors):
                idx = current_indices[i, j]
                if idx >= lo and idx < hi and current_flags[i, j] == 1:
                    occurrences[idx] += 1
        for t in range(n_threads):
            for k in range(bucket_bounds[t, b], bucket_bounds[t, b + 1]):
                occurrences[reverse_dst[k]] += 1
    return reverse_dst


@numba.njit(
    parallel=True,
    cache=True,
    locals={"idx": numba.types.int64, "owner": numba.types.int64, "k": numba.types.int64},
)
def build_candidates_owner(
    current_graph,
    max_candidates,
    rng_state,
    n_threads,
    new_candidate_indices,
    new_candidate_priority,
    old_candidate_indices,
    old_candidate_priority,
    active,
    reverse_dst,
    reverse_src,
    bucket_bounds,
    cap=0.0,
    seed=0,
):
    """Owner-computes candidate construction with an active set.

    Each thread scans only the rows of its own vertex block. Forward edges and
    reverse edges whose endpoint is in the same block are pushed directly;
    other reverse edges are counting-sorted into buckets addressed to the
    owning thread, which drains them in a second parallel pass. Per-thread work
    is therefore O(n_vertices * n_neighbors / n_threads), rather than a scan of
    the whole graph per thread.

    New candidates are built first. Old candidates are then built only for
    vertices that received at least one new candidate, since the local join
    never reads the old list of a vertex with no new candidates. The candidate
    arrays are a workspace reused across calls; only rows written by the
    previous call (``active``) are reset. On the first call the workspace must
    be (-1, inf) and ``active`` all ones.

    ``reverse_dst`` and ``reverse_src`` are workspaces for the cross-block
    reverse edges: if they are smaller than a phase's count of those (at most
    n_vertices * n_neighbors), new ones of that size are made, so callers may
    pass empty arrays. They are returned, after the candidate arrays, for
    the caller to pass to the next call. ``bucket_bounds`` has shape
    (n_threads, n_threads + 1).

    With ``cap > 0`` each new-candidate occurrence is subject to
    :func:`_keep_candidate` (see ``CANDIDATE_CAP_MULTIPLIER``), hashed with
    ``seed``, which callers should vary between iterations.
    """
    current_indices = current_graph[0]
    current_flags = current_graph[2]
    n_vertices = current_indices.shape[0]
    n_neighbors = current_indices.shape[1]
    block_size = n_vertices // n_threads + 1
    capped = cap > 0.0
    occurrences = np.zeros(n_vertices if capped else 1, dtype=np.int32)
    if capped:
        reverse_dst = count_new_occurrences(
            current_indices,
            current_flags,
            n_threads,
            occurrences,
            reverse_dst,
            bucket_bounds,
        )

    for i in numba.prange(n_vertices):
        if active[i]:
            for k in range(max_candidates):
                new_candidate_indices[i, k] = -1
                new_candidate_priority[i, k] = np.inf
                old_candidate_indices[i, k] = -1
                old_candidate_priority[i, k] = np.inf

    for phase in range(2):
        # phase 0 gathers new candidates (flag 1); phase 1 gathers old ones (flag 0)
        # for active vertices only.
        want_flag = 1 - phase
        if phase == 0:
            cand_idx = new_candidate_indices
            cand_pri = new_candidate_priority
        else:
            cand_idx = old_candidate_indices
            cand_pri = old_candidate_priority

        # 1. count cross-block reverse edges per destination block
        for t in numba.prange(n_threads):
            for b in range(n_threads + 1):
                bucket_bounds[t, b] = 0
            row_start = t * block_size
            row_end = min(row_start + block_size, n_vertices)
            for i in range(row_start, row_end):
                for j in range(n_neighbors):
                    idx = current_indices[i, j]
                    if idx >= 0 and current_flags[i, j] == want_flag:
                        owner = idx // block_size
                        if owner != t and (phase == 0 or active[idx]):
                            if (
                                phase == 1
                                or not capped
                                or _keep_candidate(idx, i, occurrences, cap, seed)
                            ):
                                bucket_bounds[t, owner + 1] += 1

        # 2. prefix sum: bucket (t, b) occupies bucket_bounds[t, b]:bucket_bounds[t, b + 1]
        total = 0
        for t in range(n_threads):
            for b in range(n_threads):
                count = bucket_bounds[t, b + 1]
                bucket_bounds[t, b] = total
                total += count
            bucket_bounds[t, n_threads] = total
        if total > reverse_dst.shape[0]:
            reverse_dst = np.empty(total, dtype=np.int32)
        if total > reverse_src.shape[0]:
            reverse_src = np.empty(total, dtype=np.int32)

        # 3. scan own rows: push local edges, scatter cross-block reverse edges
        for t in numba.prange(n_threads):
            local_rng_state = rng_state + (phase * n_threads + t)
            cursor = bucket_bounds[t, :n_threads].copy()
            row_start = t * block_size
            row_end = min(row_start + block_size, n_vertices)
            for i in range(row_start, row_end):
                for j in range(n_neighbors):
                    idx = current_indices[i, j]
                    if idx < 0 or current_flags[i, j] != want_flag:
                        continue
                    if phase == 1:
                        if active[i]:
                            d = tau_rand(local_rng_state)
                            _push_candidate(cand_pri, cand_idx, i, d, idx)
                    elif not capped or _keep_candidate(i, idx, occurrences, cap, seed):
                        d = tau_rand(local_rng_state)
                        _push_candidate(cand_pri, cand_idx, i, d, idx)
                    if (
                        phase == 0
                        and capped
                        and not _keep_candidate(idx, i, occurrences, cap, seed)
                    ):
                        continue
                    if phase == 0 or active[idx]:
                        owner = idx // block_size
                        if owner == t:
                            d = tau_rand(local_rng_state)
                            _push_candidate(cand_pri, cand_idx, idx, d, i)
                        else:
                            k = cursor[owner]
                            reverse_dst[k] = idx
                            reverse_src[k] = i
                            cursor[owner] = k + 1

        # 4. each owner drains the buckets addressed to it, in producer order
        for b in numba.prange(n_threads):
            local_rng_state = rng_state + ((2 + phase) * n_threads + b)
            for t in range(n_threads):
                end = bucket_bounds[t, b + 1]
                for k in range(bucket_bounds[t, b], end):
                    d = tau_rand(local_rng_state)
                    _push_candidate(cand_pri, cand_idx, reverse_dst[k], d, reverse_src[k])

        if phase == 0:
            for i in numba.prange(n_vertices):
                has_new = 0
                for k in range(max_candidates):
                    if new_candidate_indices[i, k] >= 0:
                        has_new = 1
                active[i] = has_new

    for i in numba.prange(n_vertices):
        if active[i]:
            for j in range(n_neighbors):
                idx = current_indices[i, j]
                for k in range(max_candidates):
                    if new_candidate_indices[i, k] == idx:
                        current_flags[i, j] = 0
                        break
        if capped:
            # occurrences dropped by the cap are not retried later
            for j in range(n_neighbors):
                idx = current_indices[i, j]
                if (
                    idx >= 0
                    and current_flags[i, j] == 1
                    and not _keep_candidate(i, idx, occurrences, cap, seed)
                ):
                    current_flags[i, j] = 0

    return new_candidate_indices, old_candidate_indices, reverse_dst, reverse_src
