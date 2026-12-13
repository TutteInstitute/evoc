import numpy as np
import pytest
from sklearn.base import clone

from evoc import EVoC, evoc_clusters

import evoc.knn_graph as kg
import evoc.progressive_build as pb
from evoc.common_nndescent import make_heap
from evoc.knn_graph import knn_graph
from evoc.search import SearchIndex
from evoc.search.kernels import prepare_data
from evoc.update import update_knn_graph

TINY = np.finfo(np.float32).tiny


def _clustered(n, dim, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(40, dim)).astype(np.float32) * 3
    return (centers[rng.integers(0, 40, n)] + rng.normal(size=(n, dim))).astype(np.float32)


def _unit(data):
    return data / np.linalg.norm(data, axis=1, keepdims=True)


def _output_distances(unit, ind):
    """knn_graph's output transform of exact cosine similarities."""
    sims = np.einsum("id,ikd->ik", unit, unit[ind]).astype(np.float32)
    return np.maximum(-np.log2(np.maximum(sims, TINY)), 0.0)


def _recall(ind, true_ind, k):
    return np.mean([np.intersect1d(a, b).shape[0] / k for a, b in zip(ind, true_ind)])


@pytest.mark.parametrize("switch_on_improvement", [True, False])
def test_progressive_build_matches_exact_build(monkeypatch, switch_on_improvement):
    monkeypatch.setattr(pb, "SWITCH_ON_IMPROVEMENT", switch_on_improvement)
    data = _clustered(3000, 320)
    unit = _unit(data)
    k = 15
    true_ind = np.argsort(-(unit @ unit.T), axis=1)[:, :k]
    exact_ind, _ = knn_graph(data, n_neighbors=k, random_state=1, progressive_build=False)
    ind, dist = knn_graph(data, n_neighbors=k, random_state=1, progressive_build=True)
    assert _recall(ind, true_ind, k) > 0.95
    assert _recall(ind, true_ind, k) >= _recall(exact_ind, true_ind, k) - 0.005
    # The graph carries exact distances, not code distances
    assert np.all(ind[:, 0] == np.arange(3000))
    np.testing.assert_allclose(dist, _output_distances(unit, ind), rtol=1e-3, atol=1e-4)
    assert np.all(np.diff(dist, axis=1) >= 0)


def test_progressive_build_with_tiny_inputs():
    data = _clustered(12, 600)
    ind, dist = knn_graph(data, n_neighbors=15, random_state=0, progressive_build=True)
    assert ind.shape == (12, 15)
    ind, dist = knn_graph(data[:2], n_neighbors=2, random_state=0, progressive_build=True)
    np.testing.assert_array_equal(ind, [[0, 1], [1, 0]])


def test_progressive_build_is_the_default_for_wide_float_data(monkeypatch):
    calls = []
    original = kg.nn_descent_float_progressive

    def recording(data, *args, **kwargs):
        calls.append(data.shape)
        return original(data, *args, **kwargs)

    monkeypatch.setattr(kg, "nn_descent_float_progressive", recording)
    knn_graph(_clustered(600, 600), n_neighbors=10, random_state=0)
    knn_graph(_clustered(600, 100), n_neighbors=10, random_state=0)
    assert calls == [(600, 600)]


def test_progressive_build_auto_selection(monkeypatch):
    calls = []
    original = kg.nn_descent_float_progressive

    def recording(data, *args, **kwargs):
        calls.append(data.shape)
        return original(data, *args, **kwargs)

    monkeypatch.setattr(kg, "nn_descent_float_progressive", recording)
    wide = _clustered(1000, 600)
    narrow = _clustered(1000, 64)
    knn_graph(wide, n_neighbors=10, random_state=0, progressive_build="auto")
    knn_graph(narrow, n_neighbors=10, random_state=0, progressive_build="auto")
    knn_graph(wide, n_neighbors=10, random_state=0, progressive_build=False)
    int8 = np.clip(np.round(wide * 20), -127, 127).astype(np.int8)
    knn_graph(int8, n_neighbors=10, random_state=0, progressive_build=True)
    assert calls == [wide.shape]
    knn_graph(narrow, n_neighbors=10, random_state=0, progressive_build=True)
    assert calls == [wide.shape, narrow.shape]


@pytest.mark.parametrize("option", ["auto", True, False])
def test_estimator_progressive_build(monkeypatch, option):
    # Exercise both public entry points without running the layout three times.
    class GraphRequested(Exception):
        pass

    def record(data, **kwargs):
        assert kwargs["progressive_build"] == option
        raise GraphRequested

    monkeypatch.setattr("evoc.clustering.knn_graph", record)
    model = clone(EVoC(progressive_build=option))
    assert model.get_params()["progressive_build"] == option
    data = _clustered(200, 64)
    with pytest.raises(GraphRequested):
        model.fit(data)
    with pytest.raises(GraphRequested):
        evoc_clusters(data, progressive_build=option)


def test_plain_build_on_fit_and_update(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("progressive graph build requested")

    monkeypatch.setattr(kg, "nn_descent_float_progressive", fail)
    monkeypatch.setattr(kg, "sq8_build_codes", fail)
    data = _clustered(1200, 640)
    model = EVoC(
        progressive_build=False, prediction_data=True, random_state=1, n_epochs=10
    ).fit(data[:1000])
    assert model.prediction_data_.params["progressive_build"] is False
    model.update(data[1000:], random_state=1)
    assert model.nn_inds_.shape == (1200, model.n_neighbors)


def test_progressive_build_validation():
    with pytest.raises(ValueError, match="progressive_build"):
        knn_graph(_clustered(200, 300), n_neighbors=5, progressive_build="yes")


def test_progressive_false_never_touches_codes(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("SQ8 code path used")

    data = _clustered(1500, 1100)
    before = knn_graph(data, n_neighbors=10, random_state=3, progressive_build=False)
    monkeypatch.setattr(kg, "nn_descent_float_progressive", fail)
    monkeypatch.setattr(pb, "encode_sq8_build", fail)
    after = knn_graph(data, n_neighbors=10, random_state=3, progressive_build=False)
    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])
    # "auto" below the dimension threshold is the plain build too
    narrow = _clustered(1500, 200)
    plain = knn_graph(narrow, n_neighbors=10, random_state=3, progressive_build=False)
    auto = knn_graph(narrow, n_neighbors=10, random_state=3, progressive_build="auto")
    np.testing.assert_array_equal(plain[0], auto[0])
    np.testing.assert_array_equal(plain[1], auto[1])


def test_init_graph_path_never_uses_codes(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("SQ8 code path used")

    # update_knn_graph (the incremental-update path) builds from an init_graph;
    # its starting graph is a fresh (progressive) build
    X = _clustered(1200, 640)
    old, new = X[:1000], X[1000:]
    nn_inds, nn_dists = knn_graph(old, n_neighbors=10, random_state=0)
    index = SearchIndex(old, nn_inds, nn_dists, random_state=0)
    q_inds, q_dists = index.query(new, 9, epsilon=0.2)
    old_data, _ = prepare_data(old)
    new_data, _ = prepare_data(new)

    monkeypatch.setattr(kg, "nn_descent_float_progressive", fail)
    monkeypatch.setattr(pb, "encode_sq8_build", fail)
    data = _unit(_clustered(800, 640))
    heap = make_heap(800, 9)
    rng_state = np.array([1, 2, 3], dtype=np.int64)
    ind, dist = kg.nn_descent(
        data, 9, rng_state, 14, 8, 0.001, np.float32, verbose=False, init_graph=heap,
        progressive=True,
    )
    assert np.all(ind >= 0)

    # The update's own NN-descent starts from an init_graph. (With
    # seed_new_edges it would also run a fresh, legitimately progressive,
    # knn_graph of the new points, so that is turned off here.)
    data_all, inds, dists = update_knn_graph(
        old_data, new_data, nn_inds, nn_dists, q_inds, q_dists, np.float32,
        np.random.RandomState(0), seed_new_edges=False,
    )
    assert inds.shape == (1200, 10)


def test_rescore_heap_keeps_the_best_entries_as_a_max_heap():
    rng = np.random.default_rng(0)
    unit = _unit(rng.standard_normal((200, 64)).astype(np.float32))
    k_in, k_out = 12, 8
    indices = np.empty((200, k_in), dtype=np.int32)
    for i in range(200):
        indices[i] = rng.choice(np.delete(np.arange(200), i), k_in, replace=False)
    indices[5, 3:] = -1  # a row with missing entries
    flags = rng.integers(0, 2, (200, k_in)).astype(np.uint8)
    order = rng.permutation(200).astype(np.int64)
    out = pb._rescore((indices, None, flags), unit, k_out, order, 4)
    out_i, out_d, out_f = out
    for i in range(200):
        valid = indices[i] >= 0
        sims = unit[indices[i][valid]] @ unit[i]
        d = np.where(sims > 0, -sims, -TINY).astype(np.float32)
        best = np.argsort(d, kind="stable")[:k_out]
        expected = set(indices[i][valid][best])
        got = set(out_i[i][out_i[i] >= 0])
        assert got == expected or i == 5
        # descending distances: a valid max-heap
        assert np.all(out_d[i][:-1] >= out_d[i][1:])
        for s in range(k_out):
            if out_i[i, s] >= 0:
                src = np.where(indices[i] == out_i[i, s])[0][0]
                assert out_f[i, s] == flags[i, src]
                sim = float(unit[out_i[i, s]] @ unit[i])
                np.testing.assert_allclose(out_d[i, s], -max(sim, TINY), rtol=1e-5, atol=1e-6)
    # Row 5 keeps its 3 real neighbours and pads with missing entries
    assert np.sum(out_i[5] >= 0) == 3
    assert np.all(np.isinf(out_d[5][out_i[5] < 0]))


def test_leaf_order_is_a_permutation():
    leaves = np.array([[3, 1, -1], [1, 4, 0], [5, -1, -1]], dtype=np.int32)
    order = pb.leaf_order(leaves, 7)
    np.testing.assert_array_equal(order, [3, 1, 4, 0, 5, 2, 6])
