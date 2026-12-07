"""Disk-cached graph search over a fitted EVoC model's training data.

Adapted from pynndescent's ``search.py`` (pynndescent 1f460b2,
https://github.com/lmcinnes/pynndescent). The design is the same:

* the index's arrays and settings travel as a single structref, typed
  read-only, so that a call converts one pointer rather than every array, and
  LLVM can assume the result heaps and visited bitset never alias them;
* the search functions are compiled once per argument types and cached on
  disk, so building an index compiles nothing after the first-ever use;
* queries call the compiled entry point for the one exact signature directly,
  skipping the dispatcher's per-call type resolution;
* the seed (frontier) heap is a pair of arrays rather than a list of tuples,
  so pushes and pops involve no reference counting.

Differences from pynndescent:

* distances are EVoC's output units, dispatched on the data dtype at compile
  time (:mod:`evoc.search.kernels`) rather than by a kernel id, so float32,
  int8 and bit-packed uint8 data share one search function;
* there is a single search tree and one leaf per query (no leaf spill);
* queries arrive already prepared (float queries normalised) and come with a
  separate array for descending the tree (float32 for float and int8 data,
  uint8 for bit-packed data) and their inverse norms (int8 only).
"""
import functools

import numba
import numpy as np
from numba import types
from numba.experimental import structref
from numba.extending import overload

from .._numba_flags import FASTMATH_FLAGS
from ..integer_dot import CACHE_LINE_BYTES, prefetch_row
from ..integer_dot import default_prefetch_lines as _default_prefetch_lines
from ._pynnd_utils import (
    check_and_mark_visited,
    select_side,
    select_side_bit,
    simple_heap_push,
    siftdown,
    tau_rand_int,
)
from .kernels import distance_to, four_distances_to


def _array(dtype, ndim, readonly=False):
    return types.Array(dtype, ndim, "C", readonly=readonly)



@structref.register
class SearchStructType(types.StructRef):
    def preprocess_fields(self, fields):
        return tuple((name, types.unliteral(typ)) for name, typ in fields)


class SearchStruct(structref.StructRefProxy):
    pass


_SEARCH_STRUCT_FIELDS = [
    "data",
    "inv_norms",
    "adjacency",
    "tree_hyperplanes",
    "tree_offsets",
    "tree_children",
    "tree_indices",
    "n_neighbors",
    "min_distance",
    "prefetch_lines",
    "adjacency_lines",
    "vertex_order",
    # Scalar-quantized codes for quantized search (evoc.search.quantized_search);
    # empty arrays on an exact index, so both kinds share one struct type.
    "codes",
    "q_offsets",
    "q_scales",
    "code_means",
    "code_prefetch_lines",
    "rotation_signs",
]
structref.define_proxy(SearchStruct, SearchStructType, _SEARCH_STRUCT_FIELDS)


def _select_side_any(hyperplane, offset, point, rng_state):
    raise NotImplementedError("only available in numba code")


@overload(_select_side_any)
def _ov_select_side_any(hyperplane, offset, point, rng_state):
    if hyperplane.dtype == types.uint8:

        def impl(hyperplane, offset, point, rng_state):
            return select_side_bit(hyperplane, offset, point, rng_state)

    else:

        def impl(hyperplane, offset, point, rng_state):
            return select_side(hyperplane, offset, point, rng_state)

    return impl


@numba.njit(inline="always", locals={"node": types.uint32})
def _tree_leaf(point, tree_hyperplanes, tree_offsets, tree_children, rng_state):
    node = 0
    while tree_children[node, 0] > 0:
        side = _select_side_any(
            tree_hyperplanes[node], tree_offsets[node], point, rng_state
        )
        if side == 0:
            node = tree_children[node, 0]
        else:
            node = tree_children[node, 1]
    return -tree_children[node, 0], -tree_children[node, 1]


# The seed (frontier) min-heap is held in a pair of arrays, ordered by
# (distance, index) as heapq orders tuples, so the search visits vertices in
# the same order heapq would; it avoids the reflected list's per-item overhead.
SEED_CAPACITY = 1024


@numba.njit(inline="always")
def _seed_push(seed_d, seed_i, n_seeds, d, candidate):
    """Push (d, candidate) onto the heap ``seed_d/seed_i[:n_seeds]``; return its size."""
    j = n_seeds
    while j > 0:
        parent = (j - 1) >> 1
        parent_d = seed_d[parent]
        if parent_d < d or (parent_d == d and seed_i[parent] < candidate):
            break
        seed_d[j] = parent_d
        seed_i[j] = seed_i[parent]
        j = parent
    seed_d[j] = d
    seed_i[j] = candidate
    return n_seeds + 1


@numba.njit(inline="always")
def _seed_pop(seed_d, seed_i, n_seeds):
    """Remove the heap's root; return its new size.

    As heapq does, the hole left at the root moves down to a leaf along the
    smaller children, and the last entry is then sifted up from there.
    """
    n_seeds -= 1
    d = seed_d[n_seeds]
    candidate = seed_i[n_seeds]
    j = 0
    child = 1
    while child < n_seeds:
        right = child + 1
        if right < n_seeds and (
            seed_d[right] < seed_d[child]
            or (seed_d[right] == seed_d[child] and seed_i[right] < seed_i[child])
        ):
            child = right
        seed_d[j] = seed_d[child]
        seed_i[j] = seed_i[child]
        j = child
        child = 2 * j + 1
    while j > 0:
        parent = (j - 1) >> 1
        parent_d = seed_d[parent]
        if parent_d < d or (parent_d == d and seed_i[parent] < candidate):
            break
        seed_d[j] = parent_d
        seed_i[j] = seed_i[parent]
        j = parent
    seed_d[j] = d
    seed_i[j] = candidate
    return n_seeds


@numba.njit(cache=True)
def _grow_seeds(seed_d, seed_i, n_seeds, needed):
    capacity = seed_d.shape[0]
    while capacity < needed:
        capacity *= 2
    new_d = np.empty(capacity, dtype=np.float32)
    new_i = np.empty(capacity, dtype=np.int32)
    new_d[:n_seeds] = seed_d[:n_seeds]
    new_i[:n_seeds] = seed_i[:n_seeds]
    return new_d, new_i


@numba.njit(inline="always", fastmath=FASTMATH_FLAGS)
def _distance_bound(heap_priorities, heap_indices, epsilon, min_distance):
    """Search bound ``top + epsilon * (top - min_distance)``.

    While the result heap still has an empty slot its root priority is
    infinite, and ``inf + 0 * inf`` is NaN when ``epsilon`` is 0, which would
    end the search at once; return the (infinite) root priority instead.
    """
    top = heap_priorities[0]
    if heap_indices[0] < 0:
        return top
    return top + epsilon * (top - min_distance)


@numba.njit(
    inline="always",
    fastmath=FASTMATH_FLAGS,
    locals={
        "candidate": types.int32,
        "vertex": types.int32,
        "d": types.float32,
        "d_vertex": types.float32,
        "distance_bound": types.float32,
    },
)
def _search_one(
    current_query,
    tree_current_query,
    query_inv_norm,
    heap_priorities,
    heap_indices,
    k,
    epsilon,
    visited,
    rng_state,
    data,
    inv_norms,
    adjacency,
    tree_hyperplanes,
    tree_offsets,
    tree_children,
    tree_indices,
    n_neighbors,
    min_distance,
    prefetch_lines,
    adjacency_lines,
):
    seed_d = np.empty(SEED_CAPACITY, dtype=np.float32)
    seed_i = np.empty(SEED_CAPACITY, dtype=np.int32)
    n_seeds = 0

    # Initialise from the search tree leaf containing the query
    n_initial_points = 0
    leaf_start, leaf_end = _tree_leaf(
        tree_current_query, tree_hyperplanes, tree_offsets, tree_children, rng_state
    )
    for j in range(leaf_start, leaf_end):
        candidate = tree_indices[j]
        if check_and_mark_visited(visited, candidate) == 0:
            d = np.float32(
                distance_to(current_query, query_inv_norm, data, inv_norms, candidate)
            )
            simple_heap_push(heap_priorities, heap_indices, d, candidate)
            if n_seeds == seed_d.shape[0]:
                seed_d, seed_i = _grow_seeds(seed_d, seed_i, n_seeds, n_seeds + 1)
            n_seeds = _seed_push(seed_d, seed_i, n_seeds, d, candidate)
            n_initial_points += 1

    # Random samples if needed
    n_random_samples = min(k, n_neighbors) - n_initial_points
    if n_random_samples > 0:
        for j in range(n_random_samples):
            candidate = np.int32(np.abs(tau_rand_int(rng_state)) % data.shape[0])
            if check_and_mark_visited(visited, candidate) == 0:
                d = np.float32(
                    distance_to(
                        current_query, query_inv_norm, data, inv_norms, candidate
                    )
                )
                simple_heap_push(heap_priorities, heap_indices, d, candidate)
                if n_seeds == seed_d.shape[0]:
                    seed_d, seed_i = _grow_seeds(seed_d, seed_i, n_seeds, n_seeds + 1)
                n_seeds = _seed_push(seed_d, seed_i, n_seeds, d, candidate)

    if n_seeds == 0:
        return

    # Graph search
    distance_bound = _distance_bound(
        heap_priorities, heap_indices, epsilon, min_distance
    )
    d_vertex = seed_d[0]
    vertex = seed_i[0]
    n_seeds = _seed_pop(seed_d, seed_i, n_seeds)
    pending = np.empty(adjacency.shape[1] + 4, dtype=np.int32)
    pending_d = np.empty(4, dtype=np.float32)

    while d_vertex < distance_bound:
        # Every neighbour may be pushed: make room first
        if n_seeds + adjacency.shape[1] > seed_d.shape[0]:
            seed_d, seed_i = _grow_seeds(
                seed_d, seed_i, n_seeds, n_seeds + adjacency.shape[1]
            )
        if adjacency_lines > 0 and n_seeds > 0:
            # The closest remaining candidate is likely expanded next: fetch
            # its adjacency row (at a fixed, cache-aligned offset) while this
            # vertex is processed.
            prefetch_row(adjacency, seed_i[0], adjacency_lines)
        # Gather the unvisited neighbours first, prefetching their rows, then
        # compare them four at a time. They are considered in their original
        # order, so the search path is unchanged.
        n_pending = 0
        row = adjacency[vertex]
        for j in range(row.shape[0]):
            candidate = row[j]
            if candidate < 0:
                break
            if check_and_mark_visited(visited, candidate) == 0:
                pending[n_pending] = candidate
                n_pending += 1
                if prefetch_lines > 0:
                    prefetch_row(data, candidate, prefetch_lines)

        r = 0
        while r + 4 <= n_pending:
            four_distances_to(
                current_query, query_inv_norm, data, inv_norms, pending, r, pending_d
            )
            for s in range(4):
                d = pending_d[s]
                if d < distance_bound:
                    candidate = pending[r + s]
                    simple_heap_push(heap_priorities, heap_indices, d, candidate)
                    n_seeds = _seed_push(seed_d, seed_i, n_seeds, d, candidate)
                    distance_bound = _distance_bound(
                        heap_priorities, heap_indices, epsilon, min_distance
                    )
            r += 4
        while r < n_pending:
            candidate = pending[r]
            d = np.float32(
                distance_to(current_query, query_inv_norm, data, inv_norms, candidate)
            )
            if d < distance_bound:
                simple_heap_push(heap_priorities, heap_indices, d, candidate)
                n_seeds = _seed_push(seed_d, seed_i, n_seeds, d, candidate)
                distance_bound = _distance_bound(
                    heap_priorities, heap_indices, epsilon, min_distance
                )
            r += 1

        if n_seeds == 0:
            break
        d_vertex = seed_d[0]
        vertex = seed_i[0]
        n_seeds = _seed_pop(seed_d, seed_i, n_seeds)


@numba.njit(inline="always")
def _query_inv_norm(query_inv_norms, i):
    if query_inv_norms.shape[0] > 0:
        return query_inv_norms[i]
    return np.float32(1.0)


@numba.njit(inline="always")
def _finish_row(heap_indices, heap_priorities, vertex_order):
    """Sort a result heap row nearest first (as ``deheap_sort``) and map its
    indices to the original training order (-1 stays -1)."""
    for j in range(heap_indices.shape[0] - 1, 0, -1):
        heap_indices[0], heap_indices[j] = heap_indices[j], heap_indices[0]
        heap_priorities[0], heap_priorities[j] = heap_priorities[j], heap_priorities[0]
        siftdown(heap_priorities[:j], heap_indices[:j], 0)
    for j in range(heap_indices.shape[0]):
        if heap_indices[j] >= 0:
            heap_indices[j] = vertex_order[heap_indices[j]]


# Arguments are in the order SearchIndex.query passes them, after the index
# struct, so that functools.partial(entry_point, struct) can be called directly.
# Each call searches, sorts each row's results and maps them to the original
# training order, returning (indices, distances): calls from Python cost
# microseconds, so everything happens in one.
@numba.njit(fastmath=FASTMATH_FLAGS, cache=True)
def search_serial(
    index, query_points, tree_query_points, query_inv_norms, k, epsilon, visited,
    rng_state,
):
    data = index.data
    inv_norms = index.inv_norms
    adjacency = index.adjacency
    tree_hyperplanes = index.tree_hyperplanes
    tree_offsets = index.tree_offsets
    tree_children = index.tree_children
    tree_indices = index.tree_indices
    n_neighbors = index.n_neighbors
    min_distance = index.min_distance
    prefetch_lines = index.prefetch_lines
    adjacency_lines = index.adjacency_lines
    vertex_order = index.vertex_order
    n_queries = query_points.shape[0]
    indices = np.empty((n_queries, k), dtype=np.int32)
    distances = np.empty((n_queries, k), dtype=np.float32)
    internal_rng_state = np.copy(rng_state)
    for i in range(n_queries):
        visited[:] = 0
        heap_priorities = distances[i]
        heap_indices = indices[i]
        heap_priorities[:] = np.inf
        heap_indices[:] = -1
        _search_one(
            query_points[i], tree_query_points[i],
            _query_inv_norm(query_inv_norms, i), heap_priorities, heap_indices, k,
            epsilon, visited, internal_rng_state, data, inv_norms, adjacency,
            tree_hyperplanes, tree_offsets, tree_children, tree_indices,
            n_neighbors, min_distance, prefetch_lines, adjacency_lines,
        )
        _finish_row(heap_indices, heap_priorities, vertex_order)
    return indices, distances


@numba.njit(fastmath=FASTMATH_FLAGS, cache=True, parallel=True)
def search_parallel(
    index, query_points, tree_query_points, query_inv_norms, k, epsilon, visited,
    rng_state,
):
    data = index.data
    inv_norms = index.inv_norms
    adjacency = index.adjacency
    tree_hyperplanes = index.tree_hyperplanes
    tree_offsets = index.tree_offsets
    tree_children = index.tree_children
    tree_indices = index.tree_indices
    n_neighbors = index.n_neighbors
    min_distance = index.min_distance
    prefetch_lines = index.prefetch_lines
    adjacency_lines = index.adjacency_lines
    vertex_order = index.vertex_order
    n_queries = query_points.shape[0]
    indices = np.empty((n_queries, k), dtype=np.int32)
    distances = np.empty((n_queries, k), dtype=np.float32)
    for i in numba.prange(n_queries):
        # Each query needs its own visited set and rng state in parallel
        visited_nodes = np.zeros_like(visited)
        query_rng_state = np.copy(rng_state)
        query_rng_state[0] += i
        heap_priorities = distances[i]
        heap_indices = indices[i]
        heap_priorities[:] = np.inf
        heap_indices[:] = -1
        _search_one(
            query_points[i], tree_query_points[i],
            _query_inv_norm(query_inv_norms, i), heap_priorities, heap_indices, k,
            epsilon, visited_nodes, query_rng_state, data, inv_norms, adjacency,
            tree_hyperplanes, tree_offsets, tree_children, tree_indices,
            n_neighbors, min_distance, prefetch_lines, adjacency_lines,
        )
        _finish_row(heap_indices, heap_priorities, vertex_order)
    return indices, distances


@numba.njit(cache=True)
def _new_search_struct(
    data, inv_norms, adjacency, tree_hyperplanes, tree_offsets,
    tree_children, tree_indices, n_neighbors, min_distance, prefetch_lines,
    adjacency_lines, vertex_order, codes, q_offsets, q_scales, code_means,
    code_prefetch_lines, rotation_signs,
):
    # Constructing the structref in a cached function avoids compiling its
    # constructor in every process.
    return SearchStruct(
        data, inv_norms, adjacency, tree_hyperplanes, tree_offsets,
        tree_children, tree_indices, n_neighbors, min_distance, prefetch_lines,
        adjacency_lines, vertex_order, codes, q_offsets, q_scales, code_means,
        code_prefetch_lines, rotation_signs,
    )


def _readonly(array, dtype):
    view = np.ascontiguousarray(array, dtype=dtype).view()
    view.flags.writeable = False
    return view


@numba.njit(cache=True)
def _fill_padded_adjacency(indptr, indices, out):
    for i in range(out.shape[0]):
        start = indptr[i]
        degree = indptr[i + 1] - start
        for j in range(degree):
            out[i, j] = indices[start + j]
        for j in range(degree, out.shape[1]):
            out[i, j] = -1


def padded_adjacency(indptr, indices, alignment=CACHE_LINE_BYTES):
    """The CSR graph as fixed-width int32 rows, -1 padded, each row starting
    on an ``alignment``-byte boundary (a cache line).

    Row ``v`` lives at a fixed offset, so the search can locate (and prefetch)
    a vertex's neighbours without first reading ``indptr[v]``; the search
    stops reading a row at its first -1.
    """
    n = indptr.shape[0] - 1
    per_line = alignment // 4
    max_degree = int(np.max(np.diff(indptr))) if n > 0 else 0
    slots = max(per_line, -(-max_degree // per_line) * per_line)
    buffer = np.empty(n * slots + per_line, dtype=np.int32)
    offset = (-buffer.ctypes.data % alignment) // 4
    adjacency = buffer[offset : offset + n * slots].reshape(n, slots)
    _fill_padded_adjacency(
        np.ascontiguousarray(indptr), np.ascontiguousarray(indices), adjacency
    )
    return adjacency


def _readonly_view(array):
    view = array.view()
    view.flags.writeable = False
    return view


def default_prefetch_lines(data):
    """Cache lines to prefetch per candidate row of ``data``.

    With 128-byte cache lines (Apple silicon) whole rows: on an M2 Max that
    beat every shorter prefix for float rows of 512 to 1280 features (2-5 KB;
    12-30% less time per query than no prefetch, against 5-12% for the first
    512 bytes), int8 rows of 784 bytes and 98-byte bit-packed rows.
    Elsewhere PyNNDescent's rule (:func:`evoc.integer_dot.default_prefetch_lines`:
    whole rows up to 1 KB, else the first 512 bytes), measured on x86.
    """
    if CACHE_LINE_BYTES >= 128:
        return -(-data.shape[1] * data.itemsize // CACHE_LINE_BYTES)
    return _default_prefetch_lines(data)


def default_adjacency_lines(adjacency):
    """Cache lines of the next vertex's adjacency row to prefetch (at most 2)."""
    return min(2, adjacency.shape[1] * adjacency.itemsize // CACHE_LINE_BYTES)


def make_search_struct(
    data, inv_norms, adjacency, tree, n_neighbors, min_distance, vertex_order,
    prefetch_lines=None, adjacency_lines=None, codes=None,
):
    """Build the structref holding an index's arrays (all read-only).

    ``adjacency`` is the search graph from :func:`padded_adjacency`; it is
    used as is (a copy would lose its row alignment). ``prefetch_lines``
    (cache lines prefetched per candidate row of ``data``) and
    ``adjacency_lines`` default to :func:`default_prefetch_lines` and
    :func:`default_adjacency_lines`; 0 disables either prefetch.
    ``vertex_order[i]`` is the original training row of stored row ``i``.

    ``codes``, for quantized search, is a :class:`~evoc.search.quantized_search.SearchCodes`
    (codes used as is, as they are aligned).
    """
    if prefetch_lines is None:
        prefetch_lines = default_prefetch_lines(data)
    if adjacency_lines is None:
        adjacency_lines = default_adjacency_lines(adjacency)
    if codes is None:
        code_array = np.zeros((0, 64), dtype=np.uint8)
        q_offsets = np.zeros(0, dtype=np.float32)
        q_scales = np.zeros(0, dtype=np.float32)
        code_means = np.zeros((1, 64), dtype=np.float32)
        code_prefetch_lines = 0
        rotation_signs = np.zeros(0, dtype=np.float32)
    else:
        code_array = codes.codes
        q_offsets = codes.offsets
        q_scales = codes.scales
        code_means = codes.means
        code_prefetch_lines = default_prefetch_lines(code_array)
        rotation_signs = codes.signs
    return _new_search_struct(
        _readonly(data, data.dtype),
        _readonly(inv_norms, np.float32),
        _readonly_view(adjacency),
        _readonly(tree.hyperplanes, tree.hyperplanes.dtype),
        _readonly(tree.offsets, np.float32),
        _readonly(tree.children, np.int32),
        _readonly(tree.indices, np.int32),
        np.int64(n_neighbors),
        np.float32(min_distance),
        np.int64(prefetch_lines),
        np.int64(adjacency_lines),
        _readonly(vertex_order, np.int32),
        _readonly_view(code_array),
        _readonly(q_offsets, np.float32),
        _readonly(q_scales, np.float32),
        _readonly(code_means, np.float32),
        np.int64(code_prefetch_lines),
        _readonly(rotation_signs, np.float32),
    )


def make_cached_search_function(struct, query_dtype, tree_query_dtype, parallel):
    """Bind an index struct to the cached search function.

    Returns a callable ``search(query_points, tree_query_points,
    query_inv_norms, k, epsilon, visited, rng_state) -> (indices, distances)``,
    each row nearest first, with indices in the original training order. When
    the compiled entry point is available it is called directly; it only
    checks dtypes, so callers must pass C-contiguous 2-D queries of the right
    dtypes (``SearchIndex.query`` does).
    """
    dispatcher = search_parallel if parallel else search_serial
    signature = (
        numba.typeof(struct),
        _array(numba.from_dtype(np.dtype(query_dtype)), 2),
        _array(numba.from_dtype(np.dtype(tree_query_dtype)), 2),
        _array(types.float32, 1),
        types.int64,
        types.float32,
        _array(types.uint8, 1),
        _array(types.int64, 1),
    )

    entry_point = None
    try:
        dispatcher.compile(signature)
        entry_point = dispatcher.overloads[signature].entry_point
    except (AttributeError, KeyError, TypeError):
        entry_point = None

    if entry_point is not None:
        return functools.partial(entry_point, struct)

    def search(
        query_points, tree_query_points, query_inv_norms, k, epsilon, visited,
        rng_state,
    ):
        return dispatcher(
            struct, query_points, tree_query_points, query_inv_norms,
            np.int64(k), np.float32(epsilon), visited, rng_state,
        )

    return search
