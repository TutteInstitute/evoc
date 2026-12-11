import pickle

import numba
import numpy as np
import pytest
from numba.extending import overload
from sklearn.datasets import make_blobs

from evoc.knn_graph import knn_graph
from evoc.search import SearchIndex, prepare_search
from evoc.search.diversify import diversify
from evoc.search.kernels import (
    internal_distances,
    internal_to_output,
    output_to_internal,
    closer_than,
    jaccard_to_output,
    pair_distances,
    prepare_data,
    query_distances,
    similarity_band,
    similarity_to_output,
)

N_TRAIN = 3000
N_TEST = 500
K = 15


def _blobs(seed=0):
    X, _ = make_blobs(
        n_samples=N_TRAIN + N_TEST,
        n_features=48,
        centers=12,
        cluster_std=3.0,
        random_state=seed,
    )
    return X


def _as_dtype(X, dtype):
    if dtype == "float":
        return X.astype(np.float32)
    if dtype == "uint8":
        # Sign of a fixed random projection: 256 bits per point
        projection = np.random.RandomState(0).normal(size=(X.shape[1], 256))
        return np.packbits(X @ projection > 0, axis=1)
    scaled = X / np.abs(X).max() * 127
    return np.clip(np.round(scaled), -127, 127).astype(np.int8)


@pytest.fixture(scope="module", params=["float", "uint8", "int8"])
def fitted(request):
    X = _as_dtype(_blobs(), request.param)
    train, test = X[:N_TRAIN], X[N_TRAIN:]
    nn_inds, nn_dists = knn_graph(train, n_neighbors=K, random_state=42)
    index = SearchIndex(train, nn_inds, nn_dists, random_state=42)
    return request.param, train, test, nn_inds, nn_dists, index


def _brute_force(train, queries, k):
    data, inv = prepare_data(train)
    qdata, qinv = prepare_data(queries)
    all_inds = np.tile(np.arange(train.shape[0], dtype=np.int32), (queries.shape[0], 1))
    dists = query_distances(qdata, qinv, data, inv, all_inds)
    order = np.argsort(dists, axis=1, kind="stable")[:, :k]
    return order, np.take_along_axis(dists, order, axis=1)


def test_kernels_match_knn_graph(fitted):
    _, train, _, nn_inds, nn_dists, _ = fitted
    data, inv = prepare_data(train)
    rows = np.repeat(np.arange(train.shape[0]), K - 1).astype(np.int32)
    cols = nn_inds[:, 1:].ravel().astype(np.int32)
    dists = pair_distances(data, inv, rows, cols).reshape(-1, K - 1)
    np.testing.assert_allclose(dists, nn_dists[:, 1:], rtol=1e-5, atol=1e-6)


def test_unit_conversions_round_trip(fitted):
    dtype, train, _, nn_inds, nn_dists, _ = fitted
    data, inv = prepare_data(train)
    rows = np.repeat(np.arange(200), K - 1).astype(np.int32)
    cols = nn_inds[:200, 1:].ravel().astype(np.int32)
    internal = internal_distances(data, inv, rows, cols)
    assert np.all(internal <= 0)
    np.testing.assert_allclose(
        internal_to_output(internal), nn_dists[:200, 1:].ravel(), rtol=1e-5, atol=1e-5
    )
    input_dtype = {"float": np.float32, "uint8": np.uint8, "int8": np.int8}[dtype]
    np.testing.assert_allclose(
        output_to_internal(nn_dists[:200, 1:].ravel(), input_dtype),
        internal,
        rtol=1e-5,
        atol=1e-6,
    )


def test_diversify_keeps_nearest(fitted):
    _, train, _, nn_inds, nn_dists, _ = fitted
    data, inv = prepare_data(train)
    rows = np.ascontiguousarray(nn_inds[:, 1:], dtype=np.int32)
    dists = np.ascontiguousarray(nn_dists[:, 1:], dtype=np.float32)
    new_rows, new_dists = diversify(rows.copy(), dists.copy(), data, inv, 0, 1.0)
    np.testing.assert_array_equal(new_rows[:, 0], rows[:, 0])
    kept = new_rows >= 0
    assert np.all(kept.sum(axis=1) >= 1)
    assert kept.sum() < 0.9 * kept.size
    # Retained neighbours keep their order and come from the original row
    for i in range(0, train.shape[0], 97):
        row = new_rows[i][kept[i]]
        positions = [list(rows[i]).index(r) for r in row]
        assert positions == sorted(positions)


def test_tree_leaves_contain_training_points(fitted):
    """Descending the tree with a training point reaches the leaf holding it,
    unless the point lies on a splitting hyperplane (ties are resolved by rank
    when building and at random when searching; common for bit data)."""
    dtype, train, _, _, _, index = fitted
    tree = index._tree
    data = index._data
    if dtype == "int8":
        tree_data = data.astype(np.float32) * index._inv_norms[:, None]
    else:
        tree_data = data
    n_bytes = tree_data.shape[1]
    checked = 0
    misses = 0
    for i in range(0, train.shape[0], 7):
        node = 0
        tied = False
        while tree.children[node, 0] > 0:
            plane = tree.hyperplanes[node]
            if dtype == "uint8":
                bits = np.unpackbits(tree_data[i])
                margin = tree.offsets[node] + float(
                    int(np.unpackbits(plane[:n_bytes])[bits == 1].sum())
                    - int(np.unpackbits(plane[n_bytes:])[bits == 1].sum())
                )
            else:
                margin = tree.offsets[node] + float(np.dot(plane, tree_data[i]))
            if abs(margin) < 1e-5:
                tied = True
                break
            node = tree.children[node, 0] if margin > 0 else tree.children[node, 1]
        if tied:
            continue
        checked += 1
        start, end = -tree.children[node, 0], -tree.children[node, 1]
        if i not in tree.indices[start:end]:
            misses += 1
    assert checked > 100
    # The builder may move a node's first point across the split to avoid an
    # empty side, so allow a few strays
    assert misses <= 0.02 * checked


def test_self_search_recall(fitted):
    _, train, _, nn_inds, nn_dists, index = fitted
    inds, dists = index.query(train, K, epsilon=0.1)
    assert inds.shape == (train.shape[0], K)
    # Found neighbours at least as close as knn_graph's K-th (tie-aware)
    recall = np.mean(dists <= nn_dists[:, -1:] + 1e-6)
    assert recall >= 0.95
    assert np.all(np.diff(dists, axis=1) >= 0)


def test_held_out_recall(fitted):
    dtype, train, test, _, _, index = fitted
    inds, dists = index.query(test, 10, epsilon=0.1, parallel=False)
    true_inds, true_dists = _brute_force(train, test, 10)
    # Count found neighbours at least as close as the true 10th (ties are common
    # for bit-packed and quantised data)
    recall = np.mean(dists <= true_dists[:, -1:] + 1e-6)
    assert recall >= (0.8 if dtype == "int8" else 0.9)


def test_distances_are_output_units(fitted):
    dtype, train, test, _, _, index = fitted
    inds, dists = index.query(test[:100], 5)
    data, inv = prepare_data(train)
    qdata, qinv = prepare_data(test[:100])
    expected = query_distances(qdata, qinv, data, inv, inds)
    np.testing.assert_allclose(dists, expected, rtol=1e-5, atol=1e-5)
    if dtype == "float":
        a = test[:100].astype(np.float64)
        b = train.astype(np.float64)[inds]
        cos = np.einsum("ij,ikj->ik", a, b) / (
            np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=2)
        )
        np.testing.assert_allclose(dists, np.maximum(-np.log2(cos), 0), atol=1e-5)


def test_pickle_round_trip(fitted):
    _, _, test, _, _, index = fitted
    inds, dists = index.query(test, 10)
    restored = pickle.loads(pickle.dumps(index))
    inds2, dists2 = restored.query(test, 10)
    np.testing.assert_array_equal(inds, inds2)
    np.testing.assert_array_equal(dists, dists2)


def test_parallel_matches_quality(fitted):
    dtype, train, test, nn_inds, nn_dists, _ = fitted
    index = prepare_search(
        train, nn_inds, nn_dists, random_state=42, parallel_batch_queries=True
    )
    inds, dists = index.query(test, 10)
    true_inds, true_dists = _brute_force(train, test, 10)
    recall = np.mean(dists <= true_dists[:, -1:] + 1e-6)
    assert recall >= (0.8 if dtype == "int8" else 0.9)


def test_input_validation(fitted):
    dtype, train, test, _, _, index = fitted
    with pytest.raises(ValueError):
        index.query(test[0], 5)
    with pytest.raises(ValueError):
        index.query(test[:, :-1], 5)
    wrong = test.astype(np.int16) if dtype != "float" else test.astype(np.int8)
    with pytest.raises(ValueError):
        index.query(wrong, 5)
    with pytest.raises(ValueError):
        index.query(test, 0)
    with pytest.raises(ValueError):
        index.query(test, train.shape[0] + 1)


def test_float_queries_any_float_dtype_and_zero_rows():
    X = _as_dtype(_blobs(1), "float")
    train, test = X[:N_TRAIN], X[N_TRAIN:]
    nn_inds, nn_dists = knn_graph(train, n_neighbors=K, random_state=0)
    index = SearchIndex(train, nn_inds, nn_dists, random_state=0)
    i32, d32 = index.query(test, 5)
    i64, d64 = index.query(test.astype(np.float64), 5)
    np.testing.assert_array_equal(i32, i64)
    test = test.copy()
    test[3] = 0.0
    inds, dists = index.query(test, 5)
    assert np.all(inds[3] == -1)
    assert np.all(np.isinf(dists[3]))
    assert np.all(inds[4] >= 0)


def test_epsilon_zero_finds_k_neighbours(fitted):
    # With k beyond the tree leaf and n_neighbors the result heap still has
    # empty (infinite) slots when the graph search starts; epsilon=0 must not
    # turn the search bound into NaN and stop the search.
    _, train, test, _, _, index = fitted
    k = 60
    for parallel in (False, True):
        inds, dists = index.query(test[:50], k, epsilon=0.0, parallel=parallel)
        assert np.all(inds >= 0)
        assert np.all(np.isfinite(dists))


def test_seed_heap_matches_heapq():
    # The array frontier heap must pop in exactly heapq's (distance, index)
    # order, ties included, or the search path would change.
    import heapq

    import numba

    from evoc.search.cached_search import _grow_seeds, _seed_pop, _seed_push

    @numba.njit
    def run(ds, ids, pops):
        seed_d = np.empty(4, dtype=np.float32)
        seed_i = np.empty(4, dtype=np.int32)
        n = 0
        out_d = np.empty(pops.shape[0], dtype=np.float32)
        out_i = np.empty(pops.shape[0], dtype=np.int32)
        n_out = 0
        for t in range(ds.shape[0]):
            if n == seed_d.shape[0]:
                seed_d, seed_i = _grow_seeds(seed_d, seed_i, n, n + 1)
            n = _seed_push(seed_d, seed_i, n, ds[t], ids[t])
            for _ in range(pops[t]):
                if n > 0:
                    out_d[n_out] = seed_d[0]
                    out_i[n_out] = seed_i[0]
                    n_out += 1
                    n = _seed_pop(seed_d, seed_i, n)
        while n > 0:
            out_d[n_out] = seed_d[0]
            out_i[n_out] = seed_i[0]
            n_out += 1
            n = _seed_pop(seed_d, seed_i, n)
        return out_d[:n_out], out_i[:n_out]

    rng = np.random.default_rng(0)
    n = 3000
    ds = rng.integers(0, 50, n).astype(np.float32)  # many ties
    ids = rng.integers(0, 500, n).astype(np.int32)
    pops = rng.integers(0, 2, n).astype(np.int64)
    got_d, got_i = run(ds, ids, np.minimum(pops, 1))
    heap = []
    expected = []
    for t in range(n):
        heapq.heappush(heap, (ds[t], ids[t]))
        for _ in range(min(pops[t], 1)):
            if heap:
                expected.append(heapq.heappop(heap))
    while heap:
        expected.append(heapq.heappop(heap))
    assert np.array_equal(got_d, np.array([e[0] for e in expected], np.float32))
    assert np.array_equal(got_i, np.array([e[1] for e in expected], np.int32))


def test_aligned_adjacency_survives_pickling(fitted):
    from evoc.integer_dot import CACHE_LINE_BYTES

    _, _, _, _, _, index = fitted
    restored = pickle.loads(pickle.dumps(index))
    assert "_adjacency" not in index.__getstate__()
    for ix in (index, restored):
        adjacency = ix._adjacency
        assert adjacency.dtype == np.int32
        assert adjacency.ctypes.data % CACHE_LINE_BYTES == 0
        assert (adjacency.shape[1] * 4) % CACHE_LINE_BYTES == 0
        degrees = np.diff(ix._indptr)
        assert adjacency.shape[1] >= degrees.max()
        for v in range(0, ix.n_samples, 97):
            row = adjacency[v]
            np.testing.assert_array_equal(
                row[: degrees[v]], ix._indices[ix._indptr[v] : ix._indptr[v + 1]]
            )
            assert np.all(row[degrees[v]:] == -1)
    np.testing.assert_array_equal(index._adjacency, restored._adjacency)


# ------------------------------------------------------------ quantized search
QUANTIZED_CASES = [
    ("float", "sq8"), ("float", "sq4"), ("int8", "sq4"), ("float", "rsq4"), ("int8", "rsq4"),
]


@pytest.fixture(scope="module", params=QUANTIZED_CASES, ids=lambda c: "-".join(c))
def quantized(request):
    dtype, mode = request.param
    X = _as_dtype(_blobs(), dtype)
    train, test = X[:N_TRAIN], X[N_TRAIN:]
    nn_inds, nn_dists = knn_graph(train, n_neighbors=K, random_state=42)
    index = SearchIndex(train, nn_inds, nn_dists, random_state=42, quantization=mode)
    return dtype, mode, train, test, nn_inds, nn_dists, index


def test_quantized_distances_are_exact(quantized):
    # Candidates are reranked with the exact distance, so returned distances
    # are exact distances (output units) of the returned ids (up to the
    # rounding of scoring four rows at once, as in the exact search)
    _, _, train, test, _, _, index = quantized
    inds, dists = index.query(test[:200], 10)
    assert np.all(inds >= 0)
    assert np.all(np.diff(dists, axis=1) >= 0)
    data, inv = prepare_data(train)
    qdata, qinv = prepare_data(test[:200])
    expected = query_distances(qdata, qinv, data, inv, inds)
    np.testing.assert_allclose(dists, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("parallel", [False, True])
def test_quantized_recall_at_default_width(quantized, parallel):
    dtype, mode, train, test, _, _, index = quantized
    inds, dists = index.query(test, 10, parallel=parallel)
    true_inds, true_dists = _brute_force(train, test, 10)
    recall = np.mean(dists <= true_dists[:, -1:] + 1e-6)
    # 4-bit codes of these 48-feature blobs are coarse; on 784-feature MNIST
    # the default width reaches 0.97 (sq4) and 0.98 (sq8)
    assert recall >= (0.9 if mode == "sq8" else 0.8)
    # A wider candidate list does not lose recall
    wide, wide_dists = index.query(test, 10, candidate_width=60, parallel=parallel)
    assert np.mean(wide_dists <= true_dists[:, -1:] + 1e-6) >= recall - 0.005


def test_quantized_is_deterministic(quantized):
    _, _, train, test, nn_inds, nn_dists, index = quantized
    for parallel in (False, True):
        a = index.query(test, 10, parallel=parallel)
        b = index.query(test, 10, parallel=parallel)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
    # The same seed builds the same index
    again = SearchIndex(
        train, nn_inds, nn_dists, random_state=42, quantization=index.quantization
    )
    c = again.query(test, 10, parallel=False)
    d = index.query(test, 10, parallel=False)
    np.testing.assert_array_equal(c[0], d[0])
    # Parallel searches each query with its own rng state; the queries that
    # need no random initialisation agree with the serial search
    p = index.query(test, 10, parallel=True)
    assert np.mean(np.all(p[0] == d[0], axis=1)) > 0.95


def test_quantized_pickle_round_trip(quantized):
    _, _, _, test, _, _, index = quantized
    state = index.__getstate__()
    assert "_codes" in state and "_quantizer" in state
    restored = pickle.loads(pickle.dumps(index))
    np.testing.assert_array_equal(restored._codes.codes, index._codes.codes)
    np.testing.assert_array_equal(restored._codes.means, index._codes.means)
    for parallel in (False, True):
        a = index.query(test, 10, candidate_width=25, parallel=parallel)
        b = restored.query(test, 10, candidate_width=25, parallel=parallel)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])


def test_quantized_widths_and_epsilon_zero(quantized):
    _, _, train, test, _, _, index = quantized
    # rerank_width below candidate_width reranks only the best candidates
    full = index.query(test[:100], 10, candidate_width=40)
    same = index.query(test[:100], 10, candidate_width=40, rerank_width=40)
    np.testing.assert_array_equal(full[0], same[0])
    part = index.query(test[:100], 10, candidate_width=40, rerank_width=15)
    assert np.all(part[0] >= 0)
    assert np.all(part[1][:, 0] >= full[1][:, 0])
    assert np.mean(part[1] <= full[1][:, -1:] + 1e-6) > 0.7
    # Widths below k are raised to k
    small = index.query(test[:100], 10, candidate_width=3, rerank_width=1)
    assert np.all(small[0] >= 0)
    # epsilon=0 still finds k neighbours beyond the leaf and graph degree
    for parallel in (False, True):
        inds, dists = index.query(test[:50], 60, epsilon=0.0, parallel=parallel)
        assert np.all(inds >= 0)
        assert np.all(np.isfinite(dists))


def test_quantized_zero_queries():
    X = _as_dtype(_blobs(1), "float")
    train, test = X[:N_TRAIN], X[N_TRAIN:].copy()
    nn_inds, nn_dists = knn_graph(train, n_neighbors=K, random_state=0)
    index = SearchIndex(train, nn_inds, nn_dists, random_state=0, quantization="sq4")
    test[3] = 0.0
    inds, dists = index.query(test, 5)
    assert np.all(inds[3] == -1)
    assert np.all(np.isinf(dists[3]))
    assert np.all(inds[4] >= 0)


def test_quantization_validation():
    X = _blobs()[:N_TRAIN]
    for dtype, mode in [
        ("uint8", "sq4"), ("uint8", "sq8"), ("uint8", "rsq4"), ("int8", "sq8"),
        ("int8", "rsq8"), ("float", "pq"),
    ]:
        data = _as_dtype(X, dtype)
        nn_inds, nn_dists = knn_graph(data[:500], n_neighbors=K, random_state=0)
        with pytest.raises(ValueError):
            SearchIndex(data[:500], nn_inds, nn_dists, quantization=mode)


def test_auto_quantization_resolves_by_dtype_and_width():
    from evoc.search.index import AUTO_QUANTIZATION_MIN_FEATURES, _check_quantization

    wide = AUTO_QUANTIZATION_MIN_FEATURES
    assert _check_quantization("auto", np.float32, wide) == "auto"
    assert _check_quantization("auto", np.float32, wide - 1) is None
    assert _check_quantization("auto", np.int8, wide) is None
    assert _check_quantization("auto", np.uint8, wide) is None
    X = _as_dtype(_blobs(), "float")[:N_TRAIN]
    nn_inds, nn_dists = knn_graph(X, n_neighbors=K, random_state=0)
    index = SearchIndex(X, nn_inds, nn_dists, quantization="auto")
    assert index.quantization is None and index.sq4_relative_error is None


@pytest.fixture(scope="module")
def wide_blobs():
    X, _ = make_blobs(
        n_samples=2500, n_features=160, centers=12, cluster_std=3.0, random_state=0
    )
    X = X.astype(np.float32)
    nn_inds, nn_dists = knn_graph(X, n_neighbors=K, random_state=0)
    return X, nn_inds, nn_dists


def test_auto_quantization_chooses_codes_by_sq4_error(wide_blobs, monkeypatch):
    import evoc.search.quantized_search as qs
    from evoc.search.kernels import prepare_data

    X, nn_inds, nn_dists = wide_blobs
    # Isotropic Gaussian blobs: neighbours are nearly equidistant, so 4-bit
    # code errors are large next to their spread and auto picks SQ8
    index = SearchIndex(X, nn_inds, nn_dists, random_state=0)
    assert index.quantization == "sq8"
    assert index.sq4_relative_error > qs.SQ4_MAX_RELATIVE_ERROR
    again = SearchIndex(X, nn_inds, nn_dists, random_state=0)
    assert again.sq4_relative_error == index.sq4_relative_error
    # The same measure is much smaller for 8-bit codes
    data, inv = prepare_data(X)
    rows = np.ascontiguousarray(nn_inds[:, 1:])
    q8 = qs.fit_search_quantizer(data, inv, 8, 0)
    assert qs.code_relative_error(data, inv, rows, 8, q8) < index.sq4_relative_error / 4
    # Below the threshold auto picks SQ4 (and searches it)
    monkeypatch.setattr(qs, "SQ4_MAX_RELATIVE_ERROR", 10.0)
    index = SearchIndex(X, nn_inds, nn_dists, random_state=0)
    assert index.quantization == "sq4"
    inds, dists = index.query(X[:50], 10)
    assert np.all(inds[:, 0] == np.arange(50))


def test_rotation_keeps_dot_products():
    from evoc.search.quantized_search import _rotate_rows, rotation_signs

    rng = np.random.default_rng(0)
    for dim in (5, 64, 100):
        rows = rng.normal(size=(30, dim)).astype(np.float32)
        signs = rotation_signs(dim, 3)
        assert signs.shape[0] == 1 << int(np.ceil(np.log2(dim)))
        assert set(np.unique(signs)) <= {-1.0, 1.0}
        rotated = _rotate_rows(rows, signs)
        np.testing.assert_allclose(rotated @ rotated.T, rows @ rows.T, rtol=1e-4, atol=1e-4)
        np.testing.assert_array_equal(signs, rotation_signs(dim, 3))


def test_rotation_lowers_sq4_error_on_skewed_features(wide_blobs):
    import evoc.search.quantized_search as qs
    from evoc.search.kernels import prepare_data

    X, _, _ = wide_blobs
    # A few features with most of the variance: rotation lowers the SQ4 error
    skewed = X * (0.9 ** np.arange(X.shape[1]))[None, :].astype(np.float32)
    nn_inds, nn_dists = knn_graph(skewed, n_neighbors=K, random_state=0)
    data, inv = prepare_data(skewed)
    rows = np.ascontiguousarray(nn_inds[:, 1:])
    plain = qs.code_relative_error(data, inv, rows, 4, qs.fit_search_quantizer(data, inv, 4, 0))
    signs = qs.rotation_signs(data.shape[1], 0)
    rotated = qs.code_relative_error(
        data, inv, rows, 4, qs.fit_search_quantizer(data, inv, 4, 0, signs)
    )
    assert rotated < 0.75 * plain
    index = SearchIndex(skewed, nn_inds, nn_dists, random_state=0, quantization="rsq4")
    assert index._codes.signs.shape[0] == 256
    assert index._codes.codes.shape[1] == 128
    inds, _ = index.query(skewed[:50], 10)
    assert np.mean(inds[:, 0] == np.arange(50)) > 0.95


# ------------------------------------------------------- stored data, in place
def test_permute_rows_inplace():
    from evoc.search.search_graph import inverse_permutation, permute_rows_inplace

    rng = np.random.default_rng(0)
    for n in (1, 2, 7, 500):
        data = rng.normal(size=(n, 5)).astype(np.float32)
        order = rng.permutation(n).astype(np.int32)
        expected = data[order]
        original = data.copy()
        permute_rows_inplace(data, order)
        np.testing.assert_array_equal(data, expected)
        permute_rows_inplace(data, inverse_permutation(order))
        np.testing.assert_array_equal(data, original)
    with pytest.raises(ValueError, match="not a permutation"):
        permute_rows_inplace(np.zeros((4, 2), dtype=np.float32), np.array([1, 2, 1, 0], dtype=np.int32))


@pytest.mark.parametrize("dtype", ["float", "uint8", "int8"])
def test_index_copy_false_reorders_data_in_place(dtype):
    X = _as_dtype(_blobs(), dtype)[:N_TRAIN]
    data, _ = prepare_data(X)
    data = data.copy()
    original = data.copy()
    nn_inds, nn_dists = knn_graph(data, n_neighbors=K, random_state=42)
    copied = SearchIndex(data, nn_inds, nn_dists, random_state=1)
    # The default leaves the caller's array alone
    np.testing.assert_array_equal(data, original)
    shared = SearchIndex(data, nn_inds, nn_dists, random_state=1, copy=False)
    assert shared._data is data
    np.testing.assert_array_equal(shared.order, copied.order)
    np.testing.assert_array_equal(data, original[shared.order])
    np.testing.assert_array_equal(copied._data, shared._data)
    queries = _as_dtype(_blobs(), dtype)[N_TRAIN:]
    for a, b in zip(copied.query(queries, 10), shared.query(queries, 10)):
        np.testing.assert_array_equal(a, b)


def test_index_pickle_keeps_codes(monkeypatch):
    import evoc.search.index as search_index

    X = _as_dtype(_blobs(), "float")
    train, test = X[:N_TRAIN], X[N_TRAIN:]
    nn_inds, nn_dists = knn_graph(train, n_neighbors=K, random_state=42)
    index = SearchIndex(train, nn_inds, nn_dists, random_state=3, quantization="sq8")
    expected = index.query(test, 10)
    state = index.__getstate__()
    assert "_codes" in state
    blob = pickle.dumps(index)

    def fail(*args, **kwargs):
        raise AssertionError("codes were re-encoded")

    monkeypatch.setattr(search_index, "encode_search_codes", fail)
    restored = pickle.loads(blob)
    from evoc.integer_dot import CODE_ALIGNMENT

    assert restored._codes.codes.ctypes.data % CODE_ALIGNMENT == 0
    np.testing.assert_array_equal(restored._codes.codes, index._codes.codes)
    for a, b in zip(restored.query(test, 10), expected):
        np.testing.assert_array_equal(a, b)
    monkeypatch.undo()
    # An index pickled before the codes were kept encodes them on loading
    del state["_codes"]
    old = SearchIndex.__new__(SearchIndex)
    old.__setstate__(state)
    np.testing.assert_array_equal(old._codes.codes, index._codes.codes)
    for a, b in zip(old.query(test, 10), expected):
        np.testing.assert_array_equal(a, b)


# ------------------------------------------------------------ diversify kernels
@numba.njit
def _closer_both(sims, distances, data):
    fast = np.empty((sims.shape[0], distances.shape[0]), dtype=np.bool_)
    slow = np.empty_like(fast)
    for a in range(sims.shape[0]):
        for b in range(distances.shape[0]):
            low, high = similarity_band(distances[b])
            fast[a, b] = closer_than(sims[a], data, distances[b], low, high)
            slow[a, b] = _output_of(sims[a], data) < distances[b]
    return fast, slow


def _output_of(s, data):
    raise NotImplementedError


@overload(_output_of, jit_options={"fastmath": True})
def _ov_output_of(s, data):
    if data.dtype == numba.types.uint8:
        return lambda s, data: jaccard_to_output(s)
    return lambda s, data: similarity_to_output(s)


@pytest.mark.parametrize("dtype", [np.float32, np.uint8])
def test_closer_than_matches_distance_comparison(dtype):
    from evoc.search.kernels import EXP_NEG_INF

    rng = np.random.default_rng(0)
    sims = np.concatenate([
        rng.random(2000), 1 - rng.random(500) * 1e-4, rng.random(200) * 1e-30,
        [0.0, -0.5, 1.0, 1.0 + 1e-6, 2.0, EXP_NEG_INF, np.nextafter(1, 0)],
    ]).astype(np.float32)
    # Distances of some of the similarities themselves (ties), nudged by an ulp
    data = np.zeros((1, 1), dtype=dtype)
    base = -np.log2(np.maximum(sims[::7], EXP_NEG_INF)).astype(np.float32)
    distances = np.concatenate([
        base, np.nextafter(base, np.float32(np.inf)), np.nextafter(base, np.float32(0)),
        [0.0, 126.0, 127.0, np.inf],
    ]).astype(np.float32)
    distances = np.maximum(distances, 0).astype(np.float32)
    fast, slow = _closer_both(sims, distances, data)
    np.testing.assert_array_equal(fast, slow)


@pytest.mark.parametrize("prune_probability", [1.0, 0.6])
def test_diversify_matches_distance_comparisons(fitted, prune_probability):
    """diversify decides on similarities; the result is the reference
    algorithm's, which compares output-unit distances."""
    from evoc.search.kernels import FLOAT32_EPS, pair_distances
    from evoc.search._pynnd_utils import hash_uniform

    _, train, _, nn_inds, nn_dists, _ = fitted
    data, inv = prepare_data(train)
    rows = np.ascontiguousarray(nn_inds[:, 1:], dtype=np.int32)
    dists = np.ascontiguousarray(nn_dists[:, 1:], dtype=np.float32)
    got_rows, got_dists = diversify(
        rows.copy(), dists.copy(), data, inv, np.int64(9), np.float64(prune_probability)
    )
    for i in range(0, rows.shape[0], 11):
        kept = [0]
        for j in range(1, rows.shape[1]):
            u = rows[i, j]
            occluders = [m for m in kept if dists[i, m] > FLOAT32_EPS]
            d_uc = pair_distances(
                data, inv, np.full(len(occluders), u, dtype=np.int32),
                rows[i, occluders].astype(np.int32),
            )
            # m (for the pruning hash) is the occluder's position among the
            # retained neighbours
            pruned = any(
                d < dists[i, j]
                and (
                    prune_probability >= 1.0
                    or hash_uniform(9, i, j, kept.index(m)) < prune_probability
                )
                for m, d in zip(occluders, d_uc)
            )
            if not pruned:
                kept.append(j)
        expected = np.full(rows.shape[1], -1, dtype=np.int32)
        expected[: len(kept)] = rows[i, kept]
        np.testing.assert_array_equal(got_rows[i], expected)
