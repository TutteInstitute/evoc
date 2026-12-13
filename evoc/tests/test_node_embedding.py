"""Tests of the node embedding's optimizers and optional layout features."""
import numba
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.datasets import make_blobs

from evoc import EVoC, layout_preset
from evoc.graph_construction import neighbor_graph_matrix
from evoc.knn_graph import knn_graph
from evoc.node_embedding import (
    LOOKUP_BITS,
    LOOKUP_MAX_EXPONENT,
    LOOKUP_MIN_EXPONENT,
    _parallel_argsort_if_distinct,
    adam_alpha_schedule,
    init_target_radius,
    make_attraction_table,
    make_repulsion_table,
    node_embedding,
    projection_order_and_source_ranks,
    radial_lookup,
    rescale_to_radius,
    resolve_negative_selection_range,
)
from evoc.prediction import layout_options, refine_like_fit, refine_positions

N = 1500
DIM = 5


@pytest.fixture(scope="module")
def blobs():
    X, y = make_blobs(
        n_samples=N, n_features=32, centers=6, cluster_std=1.5, random_state=0
    )
    return X.astype(np.float32), y


@pytest.fixture(scope="module")
def graph(blobs):
    X, _ = blobs
    nn_inds, nn_dists = knn_graph(X, n_neighbors=15, random_state=np.random.RandomState(0))
    return neighbor_graph_matrix(15, nn_inds, nn_dists, True)


@pytest.fixture(scope="module")
def init(graph):
    return np.random.RandomState(1).normal(size=(graph.shape[0], DIM)).astype(np.float32)


def embed(graph, init, n_epochs=30, seed=7, **kwargs):
    return node_embedding(
        graph,
        DIM,
        n_epochs,
        initial_embedding=init.copy(),
        initial_alpha=0.1,
        random_state=np.random.RandomState(seed),
        **kwargs,
    )


def with_threads(n_threads, function, *args, **kwargs):
    previous = numba.get_num_threads()
    numba.set_num_threads(n_threads)
    try:
        return function(*args, **kwargs)
    finally:
        numba.set_num_threads(previous)


NEW_OPTIONS = [
    dict(gradient_cap="tanh"),
    dict(gradient_cap="tanh", repulsion_strength=16.0),
    dict(gradient_cap="tanh", use_lookup_table=True),
    dict(gradient_cap="tanh", negative_selection_range=0.25),
    dict(optimizer="adam"),
    dict(optimizer="adam", gradient_cap="tanh", repulsion_strength=8.0),
    dict(optimizer="adam", gradient_cap="tanh", use_lookup_table=True),
    dict(
        optimizer="adam",
        gradient_cap="tanh",
        repulsion_strength=4.0,
        negative_selection_range=0.25,
        exclude_graph_neighbors=True,
    ),
    dict(optimizer="adam", gradient_cap="tanh", negative_selection_range=300),
    dict(optimizer="adam", init_rescale="isotropic", init_scale_factor=0.5),
]


# ------------------------------------------------------------- default paths
def test_optimizer_follows_reproducible_flag(graph, init):
    np.testing.assert_array_equal(
        embed(graph, init), embed(graph, init, optimizer="momentum")
    )
    np.testing.assert_array_equal(
        embed(graph, init), embed(graph, init, repulsion_strength=1.0)
    )
    # legacy_hogwild races between threads, so compare single-threaded runs
    legacy = with_threads(1, embed, graph, init, reproducible_flag=False)
    explicit = with_threads(1, embed, graph, init, optimizer="legacy_hogwild")
    np.testing.assert_array_equal(legacy, explicit)


def test_never_sampled_edges_are_inert(graph, init):
    # Edges with weight below max / n_epochs are pruned from the layout; their
    # weights must not affect the result
    n_epochs = 30
    weak = graph.data < graph.data.max() / n_epochs
    assert weak.any()
    other = graph.copy()
    other.data = other.data.copy()
    other.data[weak] *= 0.5
    for kwargs in (dict(), dict(optimizer="adam", gradient_cap="tanh")):
        np.testing.assert_array_equal(
            embed(graph, init, n_epochs, **kwargs),
            embed(other, init, n_epochs, **kwargs),
        )


def test_repulsion_strength_changes_momentum_layout(graph, init):
    weak = embed(graph, init, repulsion_strength=0.5)
    strong = embed(graph, init, repulsion_strength=4.0)
    assert np.all(np.isfinite(strong))
    spread = lambda e: np.sqrt(((e - e.mean(0)) ** 2).sum(1).mean())
    assert spread(strong) > spread(weak)


# -------------------------------------------------- new options: determinism
@pytest.mark.parametrize("kwargs", NEW_OPTIONS, ids=lambda k: ",".join(map(str, k.values())))
def test_new_options_finite_and_deterministic(graph, init, kwargs):
    first = embed(graph, init, **kwargs)
    assert first.shape == (N, DIM)
    assert np.all(np.isfinite(first))
    np.testing.assert_array_equal(first, embed(graph, init, **kwargs))
    assert not np.array_equal(first, embed(graph, init, seed=8, **kwargs))


@pytest.mark.parametrize("kwargs", NEW_OPTIONS, ids=lambda k: ",".join(map(str, k.values())))
def test_new_options_independent_of_thread_count(graph, init, kwargs):
    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("needs more than one numba thread")
    many = with_threads(min(4, numba.config.NUMBA_NUM_THREADS), embed, graph, init, **kwargs)
    one = with_threads(1, embed, graph, init, **kwargs)
    np.testing.assert_array_equal(many, one)


def test_random_initialization_with_adam(graph):
    embedding = node_embedding(
        graph, DIM, 30, optimizer="adam", random_state=np.random.RandomState(0)
    )
    assert np.all(np.isfinite(embedding))


def test_exclude_graph_neighbors_with_unsorted_rows(graph, init):
    # The same graph with each row's indices reversed: excluding neighbours
    # must sort a copy and still run deterministically
    indptr, indices, data = graph.indptr, graph.indices.copy(), graph.data.copy()
    for row in range(graph.shape[0]):
        start, end = indptr[row], indptr[row + 1]
        indices[start:end] = indices[start:end][::-1]
        data[start:end] = data[start:end][::-1]
    unsorted = csr_matrix((data, indices, indptr.copy()), shape=graph.shape)
    unsorted.has_sorted_indices = False
    kwargs = dict(
        optimizer="adam", negative_selection_range=0.25, exclude_graph_neighbors=True
    )
    first = embed(unsorted, init, **kwargs)
    assert np.all(np.isfinite(first))
    np.testing.assert_array_equal(first, embed(unsorted, init, **kwargs))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(optimizer="sgd"),
        dict(gradient_cap="hard"),
        dict(repulsion_strength=0.0),
        dict(repulsion_strength=np.inf),
        dict(adam_alpha=-1.0),
        dict(init_rescale="per_axis"),
        dict(negative_selection_range=0.0),
        dict(optimizer="legacy_hogwild", gradient_cap="tanh"),
        dict(optimizer="legacy_hogwild", repulsion_strength=2.0),
        dict(optimizer="legacy_hogwild", negative_selection_range=0.1),
    ],
)
def test_invalid_options(graph, init, kwargs):
    with pytest.raises(ValueError):
        embed(graph, init, n_epochs=2, **kwargs)


# ------------------------------------------------------------- lookup tables
def test_repulsion_lookup_support_and_accuracy():
    gamma, scale = 1.3, 0.75
    table = make_repulsion_table(gamma, scale)
    n_exponents = LOOKUP_MAX_EXPONENT - LOOKUP_MIN_EXPONENT
    assert table.shape == (n_exponents * ((1 << LOOKUP_BITS) + 1),)
    assert np.all(np.isfinite(table))
    for value in (0.0, 2.0**-41, 2.0**20, np.inf):
        assert radial_lookup(np.float32(value), table) == -1.0
    for value in np.geomspace(2.0**-39, 2.0**19, 2000).astype(np.float32):
        t = float(value)
        radius = np.sqrt(t)
        c = scale * gamma * 4.0 / ((1.0 + 0.25 * t) * (0.001 + t))
        expected = min(gamma, 16.0) * np.tanh(c * radius / gamma) / radius
        assert radial_lookup(value, table) == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("gamma", [0.5, 8.0, 24.0])
def test_repulsion_lookup_caps_step(gamma):
    # The capped step |c| * d never exceeds min(gamma, 16)
    table = make_repulsion_table(gamma, 1.0)
    for value in np.geomspace(2.0**-39, 2.0**19, 500).astype(np.float32):
        step = radial_lookup(value, table) * np.sqrt(float(value))
        assert step <= min(gamma, 16.0) * (1 + 1e-5)


def test_attraction_lookup_accuracy():
    noise_level = 0.5
    table = make_attraction_table(noise_level)
    for value in np.geomspace(2.0**-39, 2.0**19, 2000).astype(np.float32):
        t = float(value)
        d = np.sqrt(t)
        expected = (2.0 * noise_level * d + 2.0) / (2.0 * t - 0.5 * d + 1.0)
        assert radial_lookup(value, table) == pytest.approx(expected, rel=1e-5)


def test_lookup_table_layout_close_to_direct(graph, init):
    # One epoch from the same start: only table interpolation differs
    kwargs = dict(optimizer="adam", gradient_cap="tanh", n_epochs=1)
    direct = embed(graph, init, **kwargs)
    table = embed(graph, init, use_lookup_table=True, **kwargs)
    np.testing.assert_allclose(table, direct, rtol=1e-4, atol=1e-4)


# ------------------------------------------------------------ hard negatives
def test_negative_selection_range_resolution():
    assert resolve_negative_selection_range(None, 5000) == 5000
    assert resolve_negative_selection_range(0.25, 5000) == 1250
    assert resolve_negative_selection_range(1.0, 5000) == 5000
    assert resolve_negative_selection_range(0.01, 5000) == 200
    assert resolve_negative_selection_range(700, 5000) == 700
    assert resolve_negative_selection_range(0.5, 150) == 150


def test_parallel_argsort_matches_argsort():
    values = np.random.RandomState(0).normal(size=100_003)
    order, distinct = _parallel_argsort_if_distinct(values, 7)
    assert distinct
    np.testing.assert_array_equal(order, np.argsort(values))
    _, distinct = _parallel_argsort_if_distinct(np.repeat(values[:10], 3), 2)
    assert not distinct


def test_projection_order_independent_of_threads():
    embedding = np.random.RandomState(0).normal(size=(40_000, 6)).astype(np.float32)

    def order(n_threads):
        return with_threads(
            n_threads,
            projection_order_and_source_ranks,
            embedding,
            np.random.RandomState(3),
        )

    many, one = order(min(4, numba.config.NUMBA_NUM_THREADS)), order(1)
    np.testing.assert_array_equal(many[0], one[0])
    np.testing.assert_array_equal(many[1], one[1])
    np.testing.assert_array_equal(many[0][many[1]], np.arange(40_000))


# ---------------------------------------------------- schedules and init size
def test_adam_alpha_schedule():
    schedule = adam_alpha_schedule(50)
    assert schedule.shape == (50,)
    assert schedule[0] == pytest.approx(0.5)
    assert schedule[6] == pytest.approx(0.2)  # 6 warm-up epochs at 50 epochs
    assert schedule[-1] == pytest.approx(0.05 + 0.15 / 44)
    np.testing.assert_allclose(adam_alpha_schedule(50, 2.0), 2 * schedule)
    assert adam_alpha_schedule(50, good_initialization=False)[0] == pytest.approx(2.0)
    assert adam_alpha_schedule(1).shape == (1,)


def test_init_target_radius_and_rescale():
    base = init_target_radius(10_000, 4, 50)
    assert 1.0 < base < 20.0
    assert init_target_radius(10_000, 4, 200) > base  # more budget, larger start
    assert init_target_radius(10_000, 4, 50, repulsion_strength=64.0) > base
    X = np.random.RandomState(0).normal(size=(5000, 4)) * [1, 2, 3, 4] + 7
    rescaled = rescale_to_radius(X, 3.0)
    np.testing.assert_allclose(rescaled.mean(0), 0, atol=1e-5)
    spread = np.quantile(rescaled, 0.95, axis=0) - np.quantile(rescaled, 0.05, axis=0)
    assert np.sqrt(np.sum((spread / 3.25) ** 2)) == pytest.approx(3.0, rel=1e-4)


# ------------------------------------------------- pipeline and prediction
def test_refine_like_fit_default_is_refine_positions(graph, init):
    rng = np.random.RandomState(0)
    indices = rng.randint(0, N, size=(50, 10)).astype(np.int32)
    weights = rng.uniform(0.1, 1, size=(50, 10)).astype(np.float32)
    positions = init[:50] + 0.1
    args = (indices, weights, init, 10, 0.1, 0.5, 1.0, np.uint64(5))
    expected = refine_positions(positions.copy(), *args)
    for layout in (None, {}, dict(optimizer="momentum", negative_selection_range=0.1)):
        np.testing.assert_array_equal(
            refine_like_fit(positions.copy(), *args, layout), expected
        )
    for layout in (
        dict(gradient_cap="tanh", repulsion_strength=4.0),
        dict(optimizer="adam", gradient_cap="tanh"),
    ):
        refined = refine_like_fit(positions.copy(), *args, layout)
        assert np.all(np.isfinite(refined))
        assert not np.array_equal(refined, expected)
        np.testing.assert_array_equal(
            refined,
            with_threads(1, refine_like_fit, positions.copy(), *args, layout),
        )

    # Only the explicit SGD policy changes Adam refinement. Full updates
    # still need the original optimizer and the stored options stay intact.
    params = {"node_embedding_kwds": {"optimizer": "adam"}}
    adam = layout_options(params, refinement=True)
    assert adam == {"optimizer": "adam"}
    assert not np.array_equal(refine_like_fit(positions.copy(), *args, adam), expected)
    params["refinement_optimizer"] = "sgd"
    sgd = layout_options(params, refinement=True)
    np.testing.assert_array_equal(refine_like_fit(positions.copy(), *args, sgd), expected)
    assert layout_options(params) == adam


@pytest.mark.parametrize("optimizer", ["legacy_hogwild", None, "momentum", "adam"])
def test_optimizer_only_keeps_its_defaults(blobs, optimizer):
    X, _ = blobs
    kwds = {"optimizer": optimizer}
    model = EVoC(node_embedding_kwds=kwds, prediction_data=True, n_epochs=10)
    with_threads(1, model.fit, X[:600])
    assert model.prediction_data_.params["node_embedding_kwds"] == kwds
    assert np.isfinite(model.prediction_data_.embedding).all()


def test_evoc_node_embedding_kwds(blobs):
    X, y = blobs
    kwds = dict(optimizer="adam", gradient_cap="tanh", repulsion_strength=2.0)
    model = EVoC(random_state=0, prediction_data=True, node_embedding_kwds=kwds)
    labels = model.fit_predict(X[:1200])
    assert labels.shape == (1200,)
    assert model.prediction_data_.params["node_embedding_kwds"] == kwds
    again = EVoC(random_state=0, node_embedding_kwds=kwds).fit_predict(X[:1200])
    np.testing.assert_array_equal(labels, again)
    assert model.predict(X[1200:1300]).shape == (100,)
    assert np.all(np.isfinite(model.embed(X[1200:1300])))
    model.update(X_new=X[1300:1400])
    assert np.all(np.isfinite(model.prediction_data_.embedding))
    model.update(X_new=X[1400:1450], recluster=True, optimize="all")
    assert model.labels_.shape == (1350,)
    assert np.all(np.isfinite(model.prediction_data_.embedding))


def test_evoc_rejects_unknown_node_embedding_kwds(blobs):
    X, _ = blobs
    with pytest.raises(ValueError, match="node_embedding_kwds"):
        EVoC(node_embedding_kwds={"n_epochs": 5}).fit(X[:300])


def test_quality_preset(blobs):
    X, _ = blobs
    options = layout_preset("quality")
    model = EVoC(random_state=0, prediction_data=True, **options).fit(X[:1200])
    params = model.prediction_data_.params
    assert params["n_epochs"] == 200
    assert params["persistence_weighting"] == "uniform"
    assert params["refinement_optimizer"] == "sgd"
    assert params["node_embedding_kwds"] == dict(
        optimizer="adam", gradient_cap="tanh", repulsion_strength=4.0, adam_alpha=2.0
    )
    options["node_embedding_kwds"]["repulsion_strength"] = 1.0
    assert layout_preset("quality")["node_embedding_kwds"]["repulsion_strength"] == 4.0
    assert layout_options(params, refinement=True) == dict(
        gradient_cap="tanh", repulsion_strength=4.0, adam_alpha=2.0
    )
    assert np.isfinite(model.embed(X[1200:1300])).all()
    model.update(X[1300:1400], n_epochs=5)
    assert model.labels_.shape == (1300,)


def test_legacy_preset_and_old_estimator(blobs):
    import pickle
    from sklearn.base import clone

    X, _ = blobs
    model = EVoC(random_state=0, prediction_data=True).fit(X[:1200])
    expected = model.labels_.copy()
    legacy = EVoC(random_state=0, prediction_data=True, **layout_preset("legacy"))
    assert legacy.get_params() == model.get_params()
    np.testing.assert_array_equal(legacy.fit_predict(X[:1200]), expected)
    for key in ("persistence_weighting", "refinement_optimizer", "node_embedding_kwds"):
        delattr(model, key)
        del model.prediction_data_.params[key]
    old = pickle.loads(pickle.dumps(model))
    assert clone(old).get_params() == legacy.get_params()
    old.update(X[1200:1300])
    assert old.labels_.shape == (1300,)
    np.testing.assert_array_equal(old.fit_predict(X[:1200]), expected)


def test_unknown_layout_options(blobs):
    with pytest.raises(ValueError, match="preset"):
        layout_preset("missing")
    with pytest.raises(ValueError, match="refinement_optimizer"):
        EVoC(refinement_optimizer="missing").fit(blobs[0][:300])
