"""Tests for the NN-descent machinery in ``common_nndescent``: one-sided
update emission, update ownership and bucketing, and the candidate cap."""

import numba
import numpy as np
import pytest

from evoc.common_nndescent import (
    apply_graph_update_array,
    build_candidates_owner,
    count_new_occurrences,
    apply_sorted_graph_updates,
    decode_update,
    emit_sorted_update,
    emit_update,
    int32_bits_as_float32,
    make_heap,
    seed,
    vertex_owner,
)


@numba.njit
def _emit_one(p, q, d, thr_p, thr_q):
    updates = np.zeros((1, 1, 3), dtype=np.float32)
    n = emit_update(updates, 0, 0, p, q, d, thr_p, thr_q)
    a, b, two_sided = decode_update(updates[0, 0, 0], updates[0, 0, 1])
    return n, a, b, two_sided


@pytest.mark.parametrize(
    "thr_p, thr_q, expected",
    [
        (1.0, 1.0, (1, 3, 7, True)),  # both heaps can take it
        (1.0, 0.1, (1, 3, 7, False)),  # only p's
        (0.1, 1.0, (1, 7, 3, False)),  # only q's: q becomes the target
        (0.1, 0.1, (0, None, None, None)),  # neither: not kept
        (0.5, 0.5, (0, None, None, None)),  # ties cannot enter a heap
    ],
)
def test_emit_update_sides(thr_p, thr_q, expected):
    n, a, b, two_sided = _emit_one(3, 7, np.float32(0.5), thr_p, thr_q)
    assert n == expected[0]
    if n:
        assert (a, b, two_sided) == expected[1:]


def test_emit_update_vertex_zero():
    # ~0 == -1: the other id 0 must still decode correctly
    n, a, b, two_sided = _emit_one(5, 0, np.float32(0.5), 1.0, 0.1)
    assert (n, a, b, two_sided) == (1, 5, 0, False)
    n, a, b, two_sided = _emit_one(0, 5, np.float32(0.5), 0.1, 1.0)
    assert (n, a, b, two_sided) == (1, 5, 0, False)


def test_vertex_owner_in_range_and_striped():
    for n_threads in [1, 2, 3, 8, 12]:
        owners = np.array([vertex_owner(v, n_threads) for v in range(100_000)])
        assert owners.min() >= 0
        assert owners.max() < n_threads
        # stripes of 64 consecutive ids share an owner
        stripes = owners[: 64 * (100_000 // 64)].reshape(-1, 64)
        assert np.all(stripes == stripes[:, :1])
        # a contiguous run of ids (class-sorted data) is spread over all threads
        counts = np.bincount(owners[:20_000], minlength=n_threads)
        assert counts.max() < 1.5 * counts.mean()


def _random_heap(n_vertices, n_neighbors, rng):
    heap = make_heap(n_vertices, n_neighbors)
    # Partially filled heaps with finite thresholds, so some updates are
    # rejected by one side, some by both
    for i in range(n_vertices):
        k = rng.randint(0, n_neighbors + 1)
        others = rng.choice(np.delete(np.arange(n_vertices), i), k, replace=False)
        dists = np.sort(rng.rand(k).astype(np.float32))[::-1]
        heap[0][i, n_neighbors - k :] = others
        heap[1][i, n_neighbors - k :] = dists
    # max-heap order: largest first, -1 / inf slots at the front
    order = np.argsort(-heap[1], axis=1, kind="stable")
    heap = tuple(np.ascontiguousarray(np.take_along_axis(h, order, 1)) for h in heap)
    return heap


@numba.njit
def _two_sided_updates(pairs, dists, thresholds, n_threads):
    """The previous emission: every pair either side might take, two-sided."""
    per_thread = pairs.shape[0] // n_threads + 1
    updates = np.zeros((n_threads, per_thread, 3), dtype=np.float32)
    counts = np.zeros(n_threads, dtype=np.int32)
    for k in range(pairs.shape[0]):
        t = k % n_threads
        p, q = pairs[k, 0], pairs[k, 1]
        if dists[k] < max(thresholds[p], thresholds[q]):
            updates[t, counts[t], 0] = int32_bits_as_float32(p)
            updates[t, counts[t], 1] = int32_bits_as_float32(q)
            updates[t, counts[t], 2] = dists[k]
            counts[t] += 1
    return updates, counts


@numba.njit
def _one_sided_updates(pairs, dists, thresholds, n_threads):
    per_thread = pairs.shape[0] // n_threads + 1
    updates = np.zeros((n_threads, per_thread, 3), dtype=np.float32)
    counts = np.zeros(n_threads, dtype=np.int32)
    for k in range(pairs.shape[0]):
        t = k % n_threads
        p, q = pairs[k, 0], pairs[k, 1]
        counts[t] = emit_update(
            updates, t, counts[t], p, q, dists[k], thresholds[p], thresholds[q]
        )
    return updates, counts


@numba.njit
def _bucketed_updates(pairs, dists, thresholds, n_threads):
    per_src = pairs.shape[0] // n_threads + 1
    updates = np.zeros((n_threads, n_threads * per_src, 3), dtype=np.float32)
    counts = np.zeros((n_threads, n_threads + 1), dtype=np.int32)
    local_counts = np.zeros((n_threads, n_threads), dtype=np.int32)
    for k in range(pairs.shape[0]):
        t = k % n_threads
        p, q = pairs[k, 0], pairs[k, 1]
        emit_sorted_update(
            updates,
            local_counts[t],
            t,
            per_src,
            p,
            q,
            dists[k],
            thresholds[p],
            thresholds[q],
            n_threads,
        )
    for t in range(n_threads):
        for b in range(n_threads):
            counts[b, t + 1] = local_counts[t, b]
    return updates, counts


@pytest.mark.parametrize("n_threads", [1, 3, 8])
def test_one_sided_emission_gives_identical_heaps(n_threads):
    rng = np.random.RandomState(n_threads)
    n_vertices, n_neighbors = 300, 10
    heap = _random_heap(n_vertices, n_neighbors, rng)
    pairs = rng.randint(0, n_vertices, size=(5000, 2)).astype(np.int32)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    dists = rng.rand(pairs.shape[0]).astype(np.float32)
    thresholds = heap[1][:, 0].copy()

    reference = tuple(h.copy() for h in heap)
    updates, counts = _two_sided_updates(pairs, dists, thresholds, n_threads)
    n_ref = apply_graph_update_array(reference, updates, counts, n_threads)

    one_sided = tuple(h.copy() for h in heap)
    updates, counts = _one_sided_updates(pairs, dists, thresholds, n_threads)
    n_one = apply_graph_update_array(one_sided, updates, counts, n_threads)

    bucketed = tuple(h.copy() for h in heap)
    updates, counts = _bucketed_updates(pairs, dists, thresholds, n_threads)
    n_bucketed = apply_sorted_graph_updates(bucketed, updates, counts, n_threads)

    assert n_ref > 0
    assert n_one == n_ref and n_bucketed == n_ref
    for a, b, c in zip(reference, one_sided, bucketed):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, c)


# ----------------------------------------------------------------- candidate cap
def _random_knn_graph(rs, n, k, flag_probability=0.5):
    indices = np.empty((n, k), dtype=np.int32)
    for i in range(n):
        indices[i] = rs.choice(np.delete(np.arange(n), i), k, replace=False)
    distances = rs.rand(n, k).astype(np.float32)
    flags = (rs.rand(n, k) < flag_probability).astype(np.uint8)
    return indices, distances, flags


def _reference_occurrences(indices, flags):
    occ = np.zeros(indices.shape[0], dtype=np.int64)
    for i in range(indices.shape[0]):
        for j in range(indices.shape[1]):
            b = indices[i, j]
            if b >= 0 and flags[i, j] == 1:
                occ[b] += 1  # b enters i's list
                occ[i] += 1  # i enters b's list
    return occ


def _new_state(seed_value):
    state = np.zeros(3, dtype=np.int64)
    seed(state, seed_value)
    return state


def _run_owner(graph, mc, rng_state, n_threads, *cap_and_seed):
    n, k = graph[0].shape
    return build_candidates_owner(
        graph,
        mc,
        rng_state,
        n_threads,
        np.full((n, mc), -1, dtype=np.int32),
        np.full((n, mc), np.inf, dtype=np.float32),
        np.full((n, mc), -1, dtype=np.int32),
        np.full((n, mc), np.inf, dtype=np.float32),
        np.ones(n, dtype=np.uint8),
        np.zeros(n * k, dtype=np.int32),
        np.zeros(n * k, dtype=np.int32),
        np.zeros((n_threads, n_threads + 1), dtype=np.int64),
        *cap_and_seed,
    )


@pytest.mark.parametrize("n_threads", [1, 3, 4])
def test_count_new_occurrences_matches_reference(n_threads):
    rs = np.random.RandomState(70 + n_threads)
    n, k = 57, 6
    indices, _, flags = _random_knn_graph(rs, n, k, flag_probability=0.6)
    indices[3, 2] = -1
    occ = np.zeros(n, dtype=np.int32)
    count_new_occurrences(
        indices,
        flags,
        n_threads,
        occ,
        np.zeros(n * k, dtype=np.int32),
        np.zeros((n_threads, n_threads + 1), dtype=np.int64),
    )
    np.testing.assert_array_equal(occ, _reference_occurrences(indices, flags))


@pytest.mark.parametrize("n_threads", [1, 4])
def test_candidate_cap_limits_new_list_membership(n_threads):
    """A point that could enter every new list is kept in about ``cap`` of
    them, and the occurrences it loses also lose their new flag."""
    rs = np.random.RandomState(5)
    n, k, mc, hub, cap = 400, 6, 30, 17, 15.0
    indices, distances, flags = _random_knn_graph(rs, n, k, flag_probability=1.0)
    for i in range(n):
        if i != hub and hub not in indices[i]:
            indices[i, 0] = hub
    assert _reference_occurrences(indices, flags)[hub] > 20 * cap

    graph = (indices.copy(), distances.copy(), flags.copy())
    new_c, _ = _run_owner(graph, mc, _new_state(3), n_threads, cap, 12345)
    assert 0.5 * cap <= int((new_c == hub).sum()) <= 2.0 * cap

    uncapped = (indices.copy(), distances.copy(), flags.copy())
    new_0, _ = _run_owner(uncapped, mc, _new_state(3), n_threads)
    assert int((new_0 == hub).sum()) > 0.9 * (n - 1)

    for i in range(n):
        if i == hub or hub in new_c[i]:
            continue
        j = int(np.flatnonzero(indices[i] == hub)[0])
        assert graph[2][i, j] == 0


def test_candidate_cap_zero_is_uncapped():
    rs = np.random.RandomState(9)
    n, k, mc = 80, 5, 8
    indices, distances, flags = _random_knn_graph(rs, n, k, flag_probability=0.5)
    runs = []
    for extra in ((), (0.0, 99)):
        graph = (indices.copy(), distances.copy(), flags.copy())
        new_c, old_c = _run_owner(graph, mc, _new_state(4), 2, *extra)
        runs.append((new_c.copy(), old_c.copy(), graph[2].copy()))
    for a, b in zip(*runs):
        np.testing.assert_array_equal(a, b)
