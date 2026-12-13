"""Parallel Boruvka minimum spanning tree of the mutual reachability graph.

The tree is the same for any number of threads, so there is no separate
"reproducible" code path:

- the first round joins each point to a neighbour from the core-distance kNN
  query, which is deterministic per point, and merges in point order;
- every later round compares edges on the key ``(weight, min(i, j),
  max(i, j))``, a strict total order. The shared per-component bounds used for
  pruning only discard edges strictly heavier than one already found, so each
  component's minimum edge under that key is always found by the point it
  leaves from, however the threads interleave.

Node indices are kept as int32 throughout (float32, used before, rounds
indices above 2**24).
"""

import numba
import numpy as np

from ._numba_flags import FASTMATH_FLAGS
from .disjoint_set import RankDisjointSetType, ds_rank_create, ds_find, ds_union_by_rank
from .numba_kdtree import (
    NumbaKDTreeType,
    parallel_tree_query,
    rdist,
    point_to_node_lower_bound_rdist,
    NumbaKDTree,
)


@numba.njit(inline="always")
def _edge_precedes(d, a, b, best_d, best_a, best_b):
    """Whether edge (a, b) of weight d comes before (best_a, best_b) of weight
    best_d in the order (weight, min endpoint, max endpoint)."""
    if d < best_d:
        return True
    if d > best_d:
        return False
    lo = min(a, b)
    best_lo = min(best_a, best_b)
    if lo != best_lo:
        return lo < best_lo
    return max(a, b) < max(best_a, best_b)


@numba.njit(
    numba.types.Tuple((numba.int32[:, ::1], numba.float32[::1]))(
        RankDisjointSetType,
        numba.int32[::1],
        numba.types.Array(numba.float32, 1, "A"),
        numba.int64[::1],
    ),
    locals={"i": numba.types.int64, "c": numba.types.int64},
    cache=True,
)
def merge_components(
    disjoint_set, candidate_neighbors, candidate_neighbor_distances, point_components
):
    """Add each component's minimum outgoing edge and merge the components.

    ``point_components`` holds each point's component root (an index into the
    points), and ``candidate_neighbors[i]`` the other end of point ``i``'s best
    edge (-1 if it found none). Returns the added edges (int32 pairs) and their
    weights, in order of component root.
    """
    n = candidate_neighbors.shape[0]
    best_d = np.full(n, np.inf, dtype=np.float32)
    best_i = np.full(n, -1, dtype=np.int64)
    best_j = np.full(n, -1, dtype=np.int64)

    for i in range(n):
        j = np.int64(candidate_neighbors[i])
        if j < 0:
            continue
        c = point_components[i]
        if best_i[c] < 0 or _edge_precedes(
            candidate_neighbor_distances[i], i, j, best_d[c], best_i[c], best_j[c]
        ):
            best_d[c] = candidate_neighbor_distances[i]
            best_i[c] = i
            best_j[c] = j

    edges = np.empty((n, 2), dtype=np.int32)
    weights = np.empty(n, dtype=np.float32)
    n_edges = 0
    for c in range(n):
        if best_i[c] < 0:
            continue
        from_component = ds_find(disjoint_set, np.int32(best_i[c]))
        to_component = ds_find(disjoint_set, np.int32(best_j[c]))
        if from_component != to_component:
            edges[n_edges, 0] = best_i[c]
            edges[n_edges, 1] = best_j[c]
            weights[n_edges] = best_d[c]
            n_edges += 1
            ds_union_by_rank(disjoint_set, from_component, to_component)

    return edges[:n_edges].copy(), weights[:n_edges].copy()


@numba.njit(
    numba.void(
        NumbaKDTreeType,
        RankDisjointSetType,
        numba.int64[::1],
        numba.int64[::1],
    ),
    locals={
        "i": numba.types.int32,
        "j": numba.types.int32,
        "idx": numba.types.int32,
        "left": numba.types.int32,
        "right": numba.types.int32,
        "candidate_component": numba.types.int32,
    },
    parallel=True,
    cache=True,
    fastmath=FASTMATH_FLAGS,
)
def update_component_vectors(tree, disjoint_set, node_components, point_components):
    for i in numba.prange(point_components.shape[0]):
        point_components[i] = ds_find(disjoint_set, np.int32(i))

    for i in range(tree.idx_start.shape[0] - 1, -1, -1):
        # Access node information from the separate arrays
        is_leaf = tree.is_leaf[i]
        idx_start = tree.idx_start[i]
        idx_end = tree.idx_end[i]

        # Case 1:
        #    If the node is a leaf we need to check that every point
        #    in the node is of the same component
        if is_leaf:
            candidate_component = point_components[tree.idx_array[idx_start]]
            for j in range(idx_start + 1, idx_end):
                idx = tree.idx_array[j]
                if point_components[idx] != candidate_component:
                    break
            else:
                node_components[i] = candidate_component

        # Case 2:
        #    If the node is not a leaf we only need to check
        #    that both child nodes are in the same component
        else:
            left = 2 * i + 1
            right = left + 1

            if node_components[left] == node_components[right]:
                node_components[i] = node_components[left]


@numba.njit(
    numba.void(
        NumbaKDTreeType,
        numba.int32,
        numba.float32[::1],
        numba.float32[::1],
        numba.int32[::1],
        numba.float32,
        numba.types.Array(numba.float32, 1, "A"),
        numba.int64,
        numba.int64[::1],
        numba.int64[::1],
        numba.float32,
        numba.float32[::1],
    ),
    locals={
        "i": numba.types.int32,
        "idx": numba.types.int32,
        "left": numba.types.int32,
        "right": numba.types.int32,
        "d": numba.types.float32,
        "dist_lower_bound_left": numba.types.float32,
        "dist_lower_bound_right": numba.types.float32,
    },
    cache=True,
    fastmath=FASTMATH_FLAGS,
)
def component_aware_query_recursion(
    tree,
    node,
    point,
    heap_p,
    heap_i,
    current_core_distance,
    core_distances,
    current_component,
    node_components,
    point_components,
    dist_lower_bound,
    component_nearest_neighbor_dist,
):
    """Find the query point's minimum edge to another component.

    Ties in weight go to the lower neighbour index, which for a fixed query
    point is the order (weight, min endpoint, max endpoint). Only subtrees and
    points that cannot reach the component's best weight so far are pruned
    (strict comparisons), so the component's minimum edge in that order is
    always found by the point it leaves from, whatever the other threads have
    written to ``component_nearest_neighbor_dist``.
    """
    # Access node information from the separate arrays
    is_leaf = tree.is_leaf[node]
    idx_start = tree.idx_start[node]
    idx_end = tree.idx_end[node]

    # ------------------------------------------------------------
    # Case 1a: query point is outside node radius:
    #         trim it from the query
    if dist_lower_bound > heap_p[0]:
        return

    # ------------------------------------------------------------
    # Case 1b: we can't improve on the best distance for this component
    #         trim it from the query
    elif (
        dist_lower_bound > component_nearest_neighbor_dist[0]
        or current_core_distance > component_nearest_neighbor_dist[0]
    ):
        return

    # ------------------------------------------------------------
    # Case 1c: node contains only points in same component as query
    #         trim it from the query
    elif node_components[node] == current_component:
        return

    # ------------------------------------------------------------
    # Case 2: this is a leaf node.  Update set of nearby points
    elif is_leaf:
        for i in range(idx_start, idx_end):
            idx = tree.idx_array[i]
            if (
                point_components[idx] != current_component
                and core_distances[idx] <= component_nearest_neighbor_dist[0]
            ):
                d = max(
                    rdist(point, tree.data[idx]),
                    current_core_distance,
                    core_distances[idx],
                )
                if d < heap_p[0] or (d == heap_p[0] and idx < heap_i[0]):
                    heap_p[0] = d
                    heap_i[0] = idx
                    if d < component_nearest_neighbor_dist[0]:
                        component_nearest_neighbor_dist[0] = d

    # ------------------------------------------------------------
    # Case 3: Node is not a leaf.  Recursively query subnodes
    #         starting with the closest
    else:
        left = numba.int32(2 * node + 1)
        right = numba.int32(left + 1)
        dist_lower_bound_left = point_to_node_lower_bound_rdist(
            tree.node_bounds[0, left], tree.node_bounds[1, left], point
        )
        dist_lower_bound_right = point_to_node_lower_bound_rdist(
            tree.node_bounds[0, right], tree.node_bounds[1, right], point
        )

        # recursively query subnodes
        if dist_lower_bound_left <= dist_lower_bound_right:
            component_aware_query_recursion(
                tree,
                left,
                point,
                heap_p,
                heap_i,
                current_core_distance,
                core_distances,
                current_component,
                node_components,
                point_components,
                dist_lower_bound_left,
                component_nearest_neighbor_dist,
            )
            component_aware_query_recursion(
                tree,
                right,
                point,
                heap_p,
                heap_i,
                current_core_distance,
                core_distances,
                current_component,
                node_components,
                point_components,
                dist_lower_bound_right,
                component_nearest_neighbor_dist,
            )
        else:
            component_aware_query_recursion(
                tree,
                right,
                point,
                heap_p,
                heap_i,
                current_core_distance,
                core_distances,
                current_component,
                node_components,
                point_components,
                dist_lower_bound_right,
                component_nearest_neighbor_dist,
            )
            component_aware_query_recursion(
                tree,
                left,
                point,
                heap_p,
                heap_i,
                current_core_distance,
                core_distances,
                current_component,
                node_components,
                point_components,
                dist_lower_bound_left,
                component_nearest_neighbor_dist,
            )

    return


@numba.njit(
    numba.types.Tuple((numba.float32[::1], numba.int32[::1]))(
        NumbaKDTreeType,
        numba.int64[::1],
        numba.int64[::1],
        numba.types.Array(numba.float32, 1, "A"),
    ),
    locals={
        "i": numba.types.int32,
        "distance_lower_bound": numba.types.float32,
        "current_component": numba.types.int32,
    },
    parallel=True,
    cache=True,
    fastmath=FASTMATH_FLAGS,
)
def boruvka_tree_query(tree, node_components, point_components, core_distances):
    """Each point's minimum edge to another component (distance, index), with
    -1 where pruning shows it cannot be its component's minimum."""
    candidate_distances = np.full(tree.data.shape[0], np.inf, dtype=np.float32)
    candidate_indices = np.full(tree.data.shape[0], -1, dtype=np.int32)
    component_nearest_neighbor_dist = np.full(
        tree.data.shape[0], np.inf, dtype=np.float32
    )

    for i in numba.prange(tree.data.shape[0]):
        distance_lower_bound = point_to_node_lower_bound_rdist(
            tree.node_bounds[0, 0], tree.node_bounds[1, 0], tree.data[i]
        )
        heap_p, heap_i = candidate_distances[i : i + 1], candidate_indices[i : i + 1]
        component_aware_query_recursion(
            tree,
            numba.int32(0),
            tree.data[i],
            heap_p,
            heap_i,
            core_distances[i],
            core_distances,
            point_components[i],
            node_components,
            point_components,
            distance_lower_bound,
            component_nearest_neighbor_dist[
                point_components[i] : point_components[i] + 1
            ],
        )

    return candidate_distances, candidate_indices


@numba.njit(
    locals={
        "i": numba.types.int64,
        "j": numba.types.int64,
        "k": numba.types.int64,
    },
    parallel=True,
    cache=True,
)
def initialize_boruvka_from_knn(
    knn_indices, knn_distances, core_distances, disjoint_set
):
    """First Boruvka round from the core-distance kNN query.

    Each point is joined to its nearest neighbour whose core distance is no
    larger than its own, at weight ``max(core distance, distance)``. Returns
    the edges added (int32 pairs) and their weights.
    """
    n = knn_indices.shape[0]
    targets = np.full(n, -1, dtype=np.int64)
    target_weights = np.empty(n, dtype=np.float32)

    for i in numba.prange(n):
        for j in range(1, knn_indices.shape[1]):
            k = np.int64(knn_indices[i, j])
            if k < 0:
                continue
            if core_distances[i] >= core_distances[k]:
                # Use max of core distance and actual distance as edge weight
                targets[i] = k
                target_weights[i] = max(core_distances[i], knn_distances[i, j])
                break

    edges = np.empty((n, 2), dtype=np.int32)
    weights = np.empty(n, dtype=np.float32)
    n_edges = 0

    # Add the edges in point order and merge the relevant components
    for i in range(n):
        if targets[i] < 0:
            continue
        from_component = ds_find(disjoint_set, np.int32(i))
        to_component = ds_find(disjoint_set, np.int32(targets[i]))
        if from_component != to_component:
            edges[n_edges, 0] = i
            edges[n_edges, 1] = targets[i]
            weights[n_edges] = target_weights[i]
            n_edges += 1
            ds_union_by_rank(disjoint_set, from_component, to_component)

    return edges[:n_edges].copy(), weights[:n_edges].copy()


@numba.njit(cache=True)
def boruvka_mst_edges(tree, min_samples=10):
    """Minimum spanning tree of the mutual reachability graph of ``tree.data``.

    Returns ``(sources, targets, weights, core_rdist)``: int32 endpoints,
    float32 edge weights (Euclidean mutual reachability distances) in the order
    the edges were found, and the squared core distances.
    """
    n = tree.data.shape[0]
    disjoint_set = ds_rank_create(n)
    point_components = np.arange(n)
    node_components = np.full(tree.idx_start.shape[0], -1)

    if min_samples > 1:
        distances, neighbors = parallel_tree_query(
            tree, tree.data, k=numba.int64(min_samples + 1), output_rdist=True
        )
        core_distances = distances[:, -1].copy()
    else:
        core_distances = np.zeros(n, dtype=np.float32)
        distances, neighbors = parallel_tree_query(
            tree, tree.data, k=numba.int64(2), output_rdist=True
        )
    initial_edges, initial_weights = initialize_boruvka_from_knn(
        neighbors, distances, core_distances, disjoint_set
    )
    update_component_vectors(tree, disjoint_set, node_components, point_components)

    max_edges = max(n - 1, 0)
    sources = np.empty(max_edges, dtype=np.int32)
    targets = np.empty(max_edges, dtype=np.int32)
    weights = np.empty(max_edges, dtype=np.float32)
    n_edges = initial_edges.shape[0]
    sources[:n_edges] = initial_edges[:, 0]
    targets[:n_edges] = initial_edges[:, 1]
    weights[:n_edges] = initial_weights

    n_components = n - n_edges
    while n_components > 1:
        candidate_distances, candidate_indices = boruvka_tree_query(
            tree, node_components, point_components, core_distances
        )
        new_edges, new_weights = merge_components(
            disjoint_set,
            candidate_indices,
            candidate_distances,
            point_components,
        )
        n_new = new_edges.shape[0]
        if n_new == 0:
            # Linkage assumes a spanning tree. A partial forest is invalid.
            raise RuntimeError("Boruvka failed to connect all components")
        sources[n_edges : n_edges + n_new] = new_edges[:, 0]
        targets[n_edges : n_edges + n_new] = new_edges[:, 1]
        weights[n_edges : n_edges + n_new] = new_weights
        n_edges += n_new
        n_components -= n_new

        update_component_vectors(
            tree, disjoint_set, node_components, point_components
        )

    return (
        sources[:n_edges],
        targets[:n_edges],
        np.sqrt(weights[:n_edges]),
        core_distances,
    )


def boruvka_mst(tree, min_samples=10):
    """The minimum spanning tree, sorted for single linkage.

    Returns ``(left, right, weights, core_distances)``: int32 endpoints with
    ``left < right``, float32 weights, sorted by (weight, left, right), and
    the float32 Euclidean core distances of the points in ``tree.data``
    (zero if ``min_samples <= 1``). The result is the same for any number of
    threads.
    """
    sources, targets, weights, core_rdist = boruvka_mst_edges(
        tree, np.int64(min_samples)
    )
    left = np.minimum(sources, targets)
    right = np.maximum(sources, targets)
    order = np.lexsort((right, left, weights))
    return left[order], right[order], weights[order], np.sqrt(core_rdist)


@numba.njit(cache=True)
def parallel_boruvka(tree, n_threads=1, min_samples=10, reproducible=False):
    """Minimum spanning tree edges as a float32 ``(n - 1, 3)`` array of
    (source, target, weight), in the order they were found.

    Kept for compatibility: indices above 2**24 do not survive float32, so use
    :func:`boruvka_mst` instead. ``n_threads`` and ``reproducible`` are
    ignored; the tree is the same for any number of threads.
    """
    sources, targets, weights, _ = boruvka_mst_edges(tree, min_samples)
    result = np.empty((sources.shape[0], 3), dtype=np.float32)
    for i in range(sources.shape[0]):
        result[i, 0] = sources[i]
        result[i, 1] = targets[i]
        result[i, 2] = weights[i]
    return result
