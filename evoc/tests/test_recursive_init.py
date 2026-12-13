"""Tests of the recursive label-propagation initialization (ported from
UMAP's test_recursive_init_edge_cases.py, adapted to EVoC)."""
import numba
import numpy as np
import pytest
import scipy.sparse
from sklearn.datasets import make_blobs

from evoc import EVoC
from evoc import recursive_init as ri
from evoc.graph_construction import neighbor_graph_matrix
from evoc.knn_graph import knn_graph


def _graph(X, n_neighbors=15, seed=0):
    nn_inds, nn_dists = knn_graph(
        X, n_neighbors=n_neighbors, random_state=np.random.RandomState(seed)
    )
    return neighbor_graph_matrix(n_neighbors, nn_inds, nn_dists, True)


@pytest.fixture(scope="module")
def blobs():
    # Large enough to recurse through several levels with a low threshold
    X, y = make_blobs(6000, n_features=16, centers=8, random_state=0)
    return X.astype(np.float32), y


@pytest.fixture(scope="module")
def graph(blobs):
    return _graph(blobs[0])


def _init(graph, X, seed=3, **kwargs):
    kwargs.setdefault("base_init_threshold", 256)
    return ri.recursive_init(graph, X, 5, np.random.RandomState(seed), **kwargs)


# ----------------------------------------------------------- whole init
@pytest.mark.parametrize("ratio", [2, 3, 4])
@pytest.mark.parametrize("weights", ["transition", "fuzzy_union"])
def test_multi_level_recursive_init(blobs, graph, ratio, weights):
    X, _ = blobs
    init, stats = _init(
        graph, X, coarsening_ratio=ratio, coarse_layout_weights=weights,
        return_stats=True,
    )
    assert init.shape == (X.shape[0], 5) and init.dtype == np.float32
    assert np.all(np.isfinite(init))
    levels = stats["levels"]
    assert levels[0] == X.shape[0] and levels[-1] <= 256 and len(levels) >= 3
    assert all(a > b for a, b in zip(levels, levels[1:]))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(first_level="sqrt"),
        dict(procrustes=False),
        dict(hub_selection="random"),
        dict(use_lookup_table=True),
        dict(anchor_sample_size=500),
    ],
    ids=lambda k: ",".join(f"{a}={b}" for a, b in k.items()) or "default",
)
def test_recursive_init_reproducible(blobs, graph, kwargs):
    X, _ = blobs
    first, second = (_init(graph, X, **kwargs) for _ in range(2))
    assert np.all(np.isfinite(first))
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, _init(graph, X, seed=4, **kwargs))


def test_recursive_init_independent_of_thread_count(blobs, graph):
    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("needs more than one numba thread")
    X, _ = blobs
    previous = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        one = _init(graph, X)
        numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
        many = _init(graph, X)
    finally:
        numba.set_num_threads(previous)
    np.testing.assert_array_equal(one, many)


def test_recursive_init_separates_blobs(blobs, graph):
    # The init alone should already put the blobs apart: nearest centroid of
    # each point in the init recovers its blob
    X, y = blobs
    init = _init(graph, X)
    centroids = np.array([init[y == k].mean(axis=0) for k in range(8)])
    nearest = np.argmin(((init[:, None, :] - centroids[None]) ** 2).sum(-1), axis=1)
    assert np.mean(nearest == y) > 0.95


@pytest.mark.parametrize(
    "name, n_samples, n_features, n_components",
    [
        ("small", 300, 6, 4),
        ("more components than features", 400, 3, 6),
        ("tiny", 40, 8, 4),
    ],
)
def test_recursive_init_variants(name, n_samples, n_features, n_components):
    X, _ = make_blobs(n_samples, n_features=n_features, centers=3, random_state=1)
    X = X.astype(np.float32)
    graph = _graph(X, n_neighbors=min(15, n_samples - 1))
    init = ri.recursive_init(graph, X, n_components, np.random.RandomState(0))
    assert init.shape == (n_samples, n_components)
    assert np.all(np.isfinite(init))


@pytest.mark.parametrize("dtype", ["int8", "uint8"])
def test_recursive_init_quantized_data(blobs, graph, dtype):
    X, _ = blobs
    if dtype == "int8":
        Xq = np.round(X / np.abs(X).max() * 127).astype(np.int8)
    else:
        Xq = np.packbits(X > 0, axis=1)
    init = _init(graph, Xq)
    assert init.shape == (X.shape[0], 5)
    assert np.all(np.isfinite(init))


def test_recursive_init_identical_points():
    X = np.ones((300, 5), dtype=np.float32)
    X += np.random.RandomState(0).normal(scale=1e-6, size=X.shape).astype(np.float32)
    init = ri.recursive_init(_graph(X), X, 4, np.random.RandomState(0))
    assert np.all(np.isfinite(init))


def test_invalid_options(blobs, graph):
    X, _ = blobs
    for kwargs in (
        dict(first_level="log"),
        dict(hub_selection="diverse"),
        dict(coarse_layout_weights="bogus"),
        dict(coarsening_ratio=1),
    ):
        with pytest.raises(ValueError):
            _init(graph, X, **kwargs)


# ------------------------------------------------------------- EVoC wiring
def test_evoc_recursive_init(blobs):
    X, y = blobs
    labels = EVoC(random_state=0, node_embedding_init="recursive").fit_predict(X[:3000])
    again = EVoC(random_state=0, node_embedding_init="recursive").fit_predict(X[:3000])
    np.testing.assert_array_equal(labels, again)
    assert labels.max() + 1 >= 4
    model = EVoC(
        random_state=0,
        node_embedding_init="recursive",
        node_embedding_init_kwds={"coarsening_ratio": 2, "base_init_threshold": 256},
    )
    assert model.fit_predict(X[:3000]).shape == (3000,)


def test_evoc_rejects_bad_init_options(blobs):
    X, _ = blobs
    with pytest.raises(ValueError, match="node_embedding_init"):
        EVoC(node_embedding_init="spectral").fit(X[:300])
    with pytest.raises(ValueError, match="node_embedding_init_kwds"):
        EVoC(node_embedding_init_kwds={"coarsening_ratio": 2}).fit(X[:300])


# ---------------------------------------------- helpers on hand-built graphs
def _path_graph(n):
    rows = np.concatenate([np.arange(n - 1), np.arange(1, n)])
    cols = np.concatenate([np.arange(1, n), np.arange(n - 1)])
    graph = scipy.sparse.csr_matrix(
        (np.ones(rows.shape[0], dtype=np.float32), (rows, cols)), shape=(n, n)
    )
    graph.sort_indices()
    return graph


def _random_symmetric_graph(n, density, seed):
    graph = scipy.sparse.random(
        n, n, density=density, format="csr", random_state=seed, dtype=np.float32
    )
    graph = (graph + graph.T).tocsr()
    graph.sort_indices()
    return graph


def test_fill_unsampled_uses_weighted_sampled_neighbours():
    graph = _path_graph(4)
    subset_mask = np.array([True, False, True, False])
    data = np.array([[0.0, 0.0], [4.0, 2.0]], dtype=np.float32)
    result = ri._fill_unsampled(graph, data, subset_mask)
    np.testing.assert_allclose(result[1], [2.0, 1.0])
    np.testing.assert_allclose(result[3], [4.0, 2.0])


def test_label_prop_spreads_hub_labels():
    graph = _path_graph(5)
    graph.data[:] = 2.0
    labels = np.array([0, -1, -1, -1, 1], dtype=np.int32)
    rng_state = np.array([1, 2, 3], dtype=np.int64)
    for _ in range(4):
        labels = ri.label_prop_iteration_share(
            graph.indptr, graph.indices, graph.data, labels, rng_state, 0.1, 1.0
        )
    assert np.all(labels >= 0) and labels[0] == 0 and labels[4] == 1


def test_label_prop_share_rule():
    # With weights of 0.5 no label reaches the absolute threshold of 1, but
    # each holds half of the middle node's weight, above a share of 0.1
    graph = _path_graph(3)
    graph.data[:] = 0.5
    labels = np.array([0, -1, 1], dtype=np.int32)
    rng_state = np.array([1, 2, 3], dtype=np.int64)
    absolute = ri.label_prop_iteration_share(
        graph.indptr, graph.indices, graph.data, labels, rng_state, 0.1, 1.0
    )
    assert absolute[1] == -1
    share = ri.label_prop_iteration_share(
        graph.indptr, graph.indices, graph.data, labels, rng_state, 0.1, -1.0
    )
    assert share[1] in (0, 1)


@pytest.mark.parametrize("absolute", [1.0, -1.0])
def test_label_prop_reused_scratch_matches_fresh(absolute):
    # A run reusing one scratch and ping-ponging two label arrays gives the
    # same labels as fresh allocations every round
    graph = _random_symmetric_graph(500, 0.02, 3)
    labels = np.full(500, -1, dtype=np.int32)
    labels[np.random.RandomState(4).choice(500, 40, replace=False)] = np.arange(40)
    rng_state = np.array([5, 6, 7], dtype=np.int64)
    fresh = labels.copy()
    reused = labels.copy()
    scratch = ri.label_prop_scratch(graph.indptr, labels, graph.data.dtype)
    assert scratch[0].dtype == np.int32 and scratch[0].shape[0] == 64
    spare = np.empty_like(labels)
    for _ in range(6):
        fresh = ri.label_prop_iteration_share(
            graph.indptr, graph.indices, graph.data, fresh, rng_state, 0.1, absolute
        )
        reused, spare = ri.label_prop_iteration_share(
            graph.indptr, graph.indices, graph.data, reused, rng_state, 0.1,
            absolute, scratch, spare,
        ), reused
        np.testing.assert_array_equal(reused, fresh)
    assert np.all(scratch[0] == -1)


def test_part_means_match_add_at():
    rng = np.random.RandomState(0)
    labels = rng.randint(0, 30, 2000)
    labels[labels == 7] = 8  # an empty part
    data = rng.normal(size=(2000, 5)).astype(np.float32)
    means, nonempty = ri._part_means(labels.astype(np.int64), data, 30)
    counts = np.bincount(labels, minlength=30)
    sums = np.zeros((30, 5))
    np.add.at(sums, labels, data)
    np.testing.assert_array_equal(nonempty, counts > 0)
    np.testing.assert_array_equal(
        means, (sums[counts > 0] / counts[counts > 0, None]).astype(np.float32)
    )


def test_rotate_matches_matmul():
    rng = np.random.RandomState(0)
    result = rng.normal(size=(1000, 4)).astype(np.float32)
    rotation = rng.normal(size=(4, 4)).astype(np.float32)
    expected = (result.astype(np.float64) @ rotation.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(ri._rotate(result, rotation), expected, rtol=1e-6, atol=1e-6)


def test_coarse_graph_sums_weights_between_parts():
    graph = _path_graph(4)
    summed = ri.coarse_graph(graph, np.array([0, 0, 1, 1]))
    np.testing.assert_allclose(summed.toarray(), [[2.0, 1.0], [1.0, 2.0]])


def test_coarse_graph_matches_sparse_product():
    rng = np.random.RandomState(1)
    graph = _random_symmetric_graph(600, 0.03, 2)
    labels = rng.randint(0, 37, 600)
    labels[:37] = np.arange(37)
    reduction = scipy.sparse.csr_matrix(
        (np.ones(600), labels, np.arange(601)), shape=(600, 37)
    )
    expected = (reduction.T @ graph @ reduction).toarray()
    np.testing.assert_allclose(ri.coarse_graph(graph, labels).toarray(), expected, rtol=1e-12)
    # Fuzzy union: 1 - prod(1 - w)
    clipped = graph.copy()
    clipped.data = np.log1p(-np.clip(clipped.data.astype(np.float64), 0, 1 - 1e-16))
    fuzzy = 1.0 - np.exp((reduction.T @ clipped @ reduction).toarray())
    np.testing.assert_allclose(
        ri.coarse_graph(graph, labels, fuzzy=True).toarray(), fuzzy, rtol=1e-5, atol=1e-6
    )


def test_transition_edges_match_sparse_algebra():
    graph = _random_symmetric_graph(400, 0.05, 5)
    labels = np.random.RandomState(6).randint(0, 60, 400)
    labels[:60] = np.arange(60)
    summed = ri.coarse_graph(graph, labels)
    edges = ri.transition_layout_edges(summed).toarray()
    dense = summed.toarray()
    np.fill_diagonal(dense, 0.0)
    out = dense.sum(axis=1, keepdims=True)
    directed = dense / np.where(out > 0, out, 1.0)
    expected = directed + directed.T - directed * directed.T
    np.testing.assert_allclose(edges, expected, rtol=1e-5, atol=1e-6)
    assert np.all((edges >= 0) & (edges <= 1))


def test_expand_layout_on_empty_graph():
    graph = scipy.sparse.csr_matrix((4, 4), dtype=np.float32)
    labels = np.array([0, 0, 1, 1])
    coarse = np.arange(6, dtype=np.float32).reshape(2, 3)
    expanded = ri.expand_layout(graph.indptr, graph.indices, graph.data, labels, coarse)
    np.testing.assert_array_equal(expanded, 0.5 * coarse[labels])


def test_procrustes_align_recovers_rotation():
    e1 = np.random.RandomState(0).normal(size=(50, 4))
    q, _ = np.linalg.qr(np.random.RandomState(1).normal(size=(4, 4)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    aligned = (e1 @ q) @ ri.procrustes_align(e1, e1 @ q)
    np.testing.assert_allclose(aligned, e1, atol=1e-8)
    collapsed = ri.procrustes_align(e1.astype(np.float32), np.zeros((50, 4), np.float32))
    np.testing.assert_array_equal(collapsed, np.eye(4, dtype=np.float32))


def test_anchor_numba_and_blas_paths_agree(monkeypatch):
    X = np.random.RandomState(0).normal(size=(3000, 30)).astype(np.float32)
    results = {}
    for spins in (True, False):
        monkeypatch.setattr(ri, "blas_threads_spin", lambda: spins)
        random_state = np.random.RandomState(1)
        anchor, mask = ri.anchor_reference(X, 4, 1000, random_state)
        results[spins] = anchor, mask, random_state.randint(1 << 30)
    np.testing.assert_allclose(results[True][0], results[False][0], rtol=1e-3, atol=1e-3)
    np.testing.assert_array_equal(results[True][1], results[False][1])
    assert results[True][2] == results[False][2]
    assert results[True][1].sum() == 1000


def test_anchor_pads_missing_axes():
    X = np.random.RandomState(0).normal(size=(200, 3)).astype(np.float32)
    anchor, mask = ri.anchor_reference(X, 6, 16384, np.random.RandomState(0))
    assert anchor.shape == (200, 6) and mask.all()
    assert np.all((anchor >= 0) & (anchor <= 10))
