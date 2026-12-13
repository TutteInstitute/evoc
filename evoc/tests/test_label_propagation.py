import numba
import numpy as np
import pytest
import scipy.sparse
from scipy.sparse import csr_matrix
from sklearn.datasets import make_blobs
from sklearn.preprocessing import normalize

from evoc import EVoC, label_propagation as lp
from evoc.common_nndescent import tau_rand, tau_rand_int
from evoc.graph_construction import neighbor_graph_matrix
from evoc.knn_graph import knn_graph
from evoc.label_propagation import label_outliers, remap_labels
from evoc.node_embedding import node_embedding


def test_remap_labels_with_no_labelled_nodes():
    labels = remap_labels(np.full(4, -1, dtype=np.int64))
    np.testing.assert_array_equal(labels, np.arange(4))


def test_remap_labels_appends_unlabelled_nodes():
    labels = remap_labels(np.array([5, -1, 2, 5, -1], dtype=np.int64))
    np.testing.assert_array_equal(labels, [1, 2, 0, 1, 3])


def test_label_outliers_keeps_label_found_on_last_step():
    # A directed chain 0 -> 1 -> ... -> 64 whose only labelled node is 64:
    # node 0 reaches it on the 64th (last allowed) step of its search.
    n_chain = 65
    n_other = 200
    n = n_chain + n_other
    rows = list(range(n_chain - 1))
    cols = list(range(1, n_chain))
    graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    labels = np.full(n, -1, dtype=np.int64)
    labels[n_chain - 1] = 7
    labels[n_chain:] = np.arange(n_other)  # many other labels to pick at random
    rng_state = np.array([12345, 67890, 13579], dtype=np.int64)
    result = label_outliers(graph.indptr, graph.indices, labels, rng_state)
    assert result[0] == 7


def test_node_embedding_more_than_255_epochs():
    rng = np.random.RandomState(0)
    n = 300
    rows = rng.randint(0, n, size=3000)
    cols = rng.randint(0, n, size=3000)
    graph = csr_matrix(
        (rng.uniform(0.1, 1.0, size=3000).astype(np.float32), (rows, cols)),
        shape=(n, n),
    )
    graph = graph.maximum(graph.T).tocsr()
    for reproducible in (True, False):
        embedding = node_embedding(
            graph,
            4,
            300,
            random_state=np.random.RandomState(1),
            reproducible_flag=reproducible,
            initial_alpha=0.1,
        )
        assert embedding.shape == (n, 4)
        assert np.all(np.isfinite(embedding))


# ------------------------------------------------- references for the kernels
# The kernels of earlier versions: a dict of votes per node, a list stack in
# label_outliers, and the scipy formulation of the coarse graph, the data
# reduction and the partition expander.

@numba.njit(fastmath=True, parallel=True)
def _dict_label_prop_iteration(indptr, indices, data, labels, rng_state):
    n_rows = indptr.shape[0] - 1
    result = labels.copy()
    for i in numba.prange(n_rows):
        current_l = labels[i]
        if current_l >= 0:
            continue
        local_rng_state = rng_state + i
        votes = {}
        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            l = labels[j]
            if l in votes:
                votes[l] += data[k]
            else:
                votes[l] = data[k]
        max_vote = 1
        tie_count = 1
        for l in votes:
            if l == -1:
                continue
            elif votes[l] > max_vote:
                max_vote = votes[l]
                result[i] = l
                tie_count = 1
            elif votes[l] == max_vote:
                tie_count += 1
                if current_l == -1:
                    result[i] = l
                elif tau_rand(local_rng_state) < 1.0 / tie_count:
                    result[i] = l
    return result


@numba.njit
def _list_label_outliers(indptr, indices, labels, rng_state):
    n_rows = indptr.shape[0] - 1
    num_labels = max(labels.max() + 1, 1)
    for i in range(n_rows):
        local_rng_state = rng_state + i
        if labels[i] < 0:
            node_queue = [i]
            unlabelled = True
            n_iter = 0
            while unlabelled and n_iter < 64 and len(node_queue) > 0:
                n_iter += 1
                current_node = node_queue.pop()
                for k in range(indptr[current_node], indptr[current_node + 1]):
                    j = indices[k]
                    if labels[j] >= 0:
                        labels[i] = labels[j]
                        unlabelled = False
                        break
                    else:
                        node_queue.append(j)
            if unlabelled:
                labels[i] = tau_rand_int(local_rng_state) % num_labels
    return labels


def _reference_loop(graph, random_state, n_iter, n_parts):
    labels = np.full(graph.shape[0], -1, dtype=np.int64)
    rng_state = random_state.randint(lp.INT32_MIN, lp.INT32_MAX, 3).astype(np.int64)
    for i in range(n_parts):
        labels[random_state.randint(labels.shape[0])] = i
    for _ in range(n_iter):
        labels = _dict_label_prop_iteration(
            graph.indptr, graph.indices, graph.data, labels, rng_state
        )
    labels = _list_label_outliers(graph.indptr, graph.indices, labels, rng_state)
    return lp.remap_labels(labels)


def _knn_like_graph(n, k, seed, integer_weights=False, symmetric=True):
    rng = np.random.RandomState(seed)
    rows = np.repeat(np.arange(n), k)
    cols = rng.randint(0, n, n * k)
    if integer_weights:  # many equal vote totals
        weights = rng.randint(1, 3, n * k).astype(np.float32) / 2.0
    else:
        weights = rng.uniform(0.05, 1.0, n * k).astype(np.float32)
    graph = scipy.sparse.csr_matrix((weights, (rows, cols)), shape=(n, n))
    graph.setdiag(0.0)
    graph.eliminate_zeros()
    if symmetric:
        graph = graph.maximum(graph.T)
    graph = graph.tocsr()
    graph.sort_indices()
    graph.data = graph.data.astype(np.float32)
    return graph


def _partition(n, n_parts, seed):
    labels = np.random.RandomState(seed).randint(0, n_parts, n)
    labels[:n_parts] = np.arange(n_parts)
    return labels.astype(np.int64)


def _indicator(partition):
    n = partition.shape[0]
    return scipy.sparse.csr_matrix(
        (np.ones(n), partition, np.arange(n + 1)), shape=(n, partition.max() + 1)
    )


# ---------------------------------------------------------------- kernels
@pytest.mark.parametrize("integer_weights", [False, True])
def test_label_prop_iteration_matches_dict_kernel(integer_weights):
    graph = _knn_like_graph(800, 6, 0, integer_weights)
    labels = np.full(800, -1, dtype=np.int64)
    labels[np.random.RandomState(1).choice(800, 30, replace=False)] = np.arange(30)
    rng_state = np.array([3, 4, 5], dtype=np.int64)
    expected = labels.copy()
    for _ in range(8):
        labels = lp.label_prop_iteration(
            graph.indptr, graph.indices, graph.data, labels, rng_state
        )
        expected = _dict_label_prop_iteration(
            graph.indptr, graph.indices, graph.data, expected, rng_state
        )
        np.testing.assert_array_equal(labels, expected)


def test_label_outliers_matches_list_kernel():
    graph = _knn_like_graph(1500, 2, 2, symmetric=False)
    rng = np.random.RandomState(3)
    labels = np.full(1500, -1, dtype=np.int64)
    labels[rng.choice(1500, 40, replace=False)] = rng.randint(0, 25, 40)
    rng_state = np.array([7, 8, 9], dtype=np.int64)
    result = lp.label_outliers(graph.indptr, graph.indices, labels.copy(), rng_state)
    expected = _list_label_outliers(graph.indptr, graph.indices, labels.copy(), rng_state)
    np.testing.assert_array_equal(result, expected)
    assert np.all(result >= 0)


@pytest.mark.parametrize("integer_weights", [False, True])
def test_label_prop_loop_matches_reference(integer_weights):
    graph = _knn_like_graph(3000, 5, 4, integer_weights)
    result = lp.label_prop_loop(
        graph.indptr, graph.indices, graph.data, np.full(3000, -1, dtype=np.int64),
        np.random.RandomState(5), 20, 60,
    )
    expected = _reference_loop(graph, np.random.RandomState(5), 20, 60)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("symmetric", [True, False])
def test_reduced_graph_matches_sparse_product(symmetric):
    graph = _knn_like_graph(700, 8, 6, symmetric=symmetric)
    partition = _partition(700, 45, 7)
    sizes = np.bincount(partition)
    base = _indicator(partition)
    normalized = normalize(base, axis=0, norm="l2")
    expected = normalized.T * graph * base
    expected.data = np.clip(expected.data, 0.0, 1.0)
    result = lp.reduced_graph(graph, partition, 1.0 / np.sqrt(sizes))
    assert result.dtype == np.float32 and result.has_sorted_indices
    np.testing.assert_allclose(result.toarray(), expected.toarray(), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("symmetric", [True, False])
def test_partition_expander_matches_sparse_formulation(symmetric):
    graph = _knn_like_graph(900, 7, 8, symmetric=symmetric)
    # an isolated node: its position is half its part's
    graph = graph.tolil()
    graph[5, :] = 0
    graph[:, 5] = 0
    graph = graph.tocsr()
    graph.eliminate_zeros()
    partition = _partition(900, 50, 9)
    sizes = np.bincount(partition)
    layout = np.random.RandomState(10).normal(size=(50, 4)).astype(np.float32)
    normalized = normalize(_indicator(partition), axis=0, norm="l2")
    expander = normalize(graph.multiply(graph.T) @ normalized, norm="l1")
    expected = (
        expander @ layout + normalize(normalized, norm="l1") @ layout
    ) / 2.0
    inv_sqrt = 1.0 / np.sqrt(sizes)
    result = lp.partition_expander(graph, partition, inv_sqrt, layout, symmetric)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(result[5], layout[partition[5]] / 2.0, rtol=1e-6)
    # Unsorted indices take the lookup path on a sorted copy
    if not symmetric:
        shuffled = graph.copy()
        for row in range(shuffled.shape[0]):
            span = slice(shuffled.indptr[row], shuffled.indptr[row + 1])
            order = np.random.RandomState(row).permutation(span.stop - span.start)
            shuffled.indices[span] = shuffled.indices[span][order]
            shuffled.data[span] = shuffled.data[span][order]
        shuffled.has_sorted_indices = False
        np.testing.assert_allclose(
            lp.partition_expander(shuffled, partition, inv_sqrt, layout),
            expected, rtol=1e-5, atol=1e-6,
        )


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int8, np.uint8])
def test_composed_data_map_matches_level_by_level_reduction(dtype):
    rng = np.random.RandomState(11)
    if np.issubdtype(dtype, np.floating):
        data = rng.normal(size=(2000, 37)).astype(dtype)
    else:
        info = np.iinfo(dtype)
        data = rng.randint(info.min, info.max + 1, size=(2000, 37)).astype(dtype)
    partitions = [_partition(2000, 300, 12), _partition(300, 40, 13), _partition(40, 9, 14)]
    reduced = data.astype(np.float64)
    data_map = None
    for partition in partitions:
        normalized = normalize(_indicator(partition), axis=0, norm="l2")
        reduced = normalize(normalized.T, norm="l1") @ reduced
        data_map = lp.compose_data_map(data_map, partition, np.bincount(partition))
    result = lp.reduce_data(data, data_map, 9)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, reduced, rtol=1e-10, atol=1e-10)
    # Sparse data goes through a sparse reducer
    np.testing.assert_allclose(
        lp.reduce_data(scipy.sparse.csr_matrix(data.astype(np.float64)), data_map, 9),
        reduced, rtol=1e-10, atol=1e-10,
    )


@pytest.mark.parametrize("dtype", [np.float16, np.dtype("f4").newbyteorder("S")])
def test_reduce_unsupported_dtype_in_batches(monkeypatch, dtype):
    data = np.arange(11 * 8).reshape(11, 8).astype(dtype)[:, ::2]
    data.flags.writeable = False
    parts = np.arange(len(data)) % 3
    weights = np.linspace(0.1, 1, len(data))
    # Four rows per batch with repeated parts and a short final batch.
    monkeypatch.setattr(lp, "_PART_SUM_SCRATCH", 4 * data.shape[1] * 8)
    expected = np.zeros((3, data.shape[1]))
    np.add.at(expected, parts, data.astype(np.float64) * weights[:, None])
    result = lp.reduce_data(data, (parts, weights), len(expected))
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_float16_fit_on_class_sorted_data():
    data, classes = make_blobs(4096, n_features=16, centers=8, random_state=11)
    data = data[np.argsort(classes)].astype(np.float16)
    model = EVoC(random_state=23, n_epochs=20)
    labels = model.fit_predict(data)
    assert labels.shape == (len(data),)
    assert np.unique(labels[labels >= 0]).size > 1
    np.testing.assert_array_equal(model.fit_predict(data), labels)


def test_seeded_coarse_ties_across_threads():
    graph = _knn_like_graph(2000, 15, 12, integer_weights=True)
    previous = numba.get_num_threads()
    results = []
    try:
        for threads in (1, previous):
            numba.set_num_threads(threads)
            results.append(lp.label_prop_loop(
                graph.indptr, graph.indices, graph.data,
                np.full(graph.shape[0], -1, dtype=np.int64),
                np.random.RandomState(19), approx_n_parts=100, random_ties=True,
            ))
    finally:
        numba.set_num_threads(previous)
    np.testing.assert_array_equal(*results)


def test_weighted_part_sums_independent_of_chunks():
    rng = np.random.RandomState(15)
    data = rng.normal(size=(5000, 20)).astype(np.float32)
    parts = rng.randint(0, 7, 5000)
    weights = rng.uniform(size=5000)
    one = lp._weighted_part_sums(data, parts, weights, 7, 1)
    many = lp._weighted_part_sums(data, parts, weights, 7, 32)
    np.testing.assert_allclose(one, many, rtol=1e-12)
    expected = np.zeros((7, 20))
    np.add.at(expected, parts, weights[:, None] * data)
    np.testing.assert_allclose(many, expected, rtol=1e-12)


# --------------------------------------------------------------- whole init
@pytest.fixture(scope="module")
def blob_graph():
    X, _ = make_blobs(6000, n_features=24, centers=6, random_state=0)
    X = X.astype(np.float32)
    nn_inds, nn_dists = knn_graph(X, n_neighbors=15, random_state=np.random.RandomState(0))
    return X, neighbor_graph_matrix(15, nn_inds, nn_dists, True)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(upscaling="jitter_expander"),
        dict(upscaling="node_embedding"),
        dict(base_init="random"),
        dict(recursive_init=False),
    ],
)
def test_label_propagation_init_runs_and_is_reproducible(blob_graph, kwargs):
    X, graph = blob_graph
    runs = [
        lp.label_propagation_init(
            graph, n_components=4, approx_n_parts=600, data=X,
            random_state=np.random.RandomState(3), **kwargs,
        )
        for _ in range(2)
    ]
    assert runs[0].shape == (6000, 4) and runs[0].dtype == np.float32
    assert np.all(np.isfinite(runs[0]))
    np.testing.assert_array_equal(runs[0], runs[1])


def test_label_propagation_init_symmetric_flag(blob_graph):
    X, graph = blob_graph
    looked_up, squared = (
        lp.label_propagation_init(
            graph, n_components=4, approx_n_parts=600, data=X,
            random_state=np.random.RandomState(3), symmetric_graph=symmetric,
        )
        for symmetric in (False, True)
    )
    np.testing.assert_allclose(looked_up, squared, rtol=1e-5, atol=1e-6)


def test_label_propagation_init_int8_data(blob_graph):
    X, graph = blob_graph
    X8 = np.clip(np.round(X * 4), -127, 127).astype(np.int8)
    init = lp.label_propagation_init(
        graph, n_components=4, approx_n_parts=600, data=X8,
        random_state=np.random.RandomState(3),
    )
    assert np.all(np.isfinite(init))


def test_random_ties_pick_any_tied_label_whatever_the_edge_order():
    # Node 0 has three neighbours with equal weight and different labels
    def star(order):
        cols = np.array(order)
        graph = csr_matrix(
            (np.full(3, 2.0, dtype=np.float32), cols, np.array([0, 3, 3, 3, 3])),
            shape=(4, 4),
        )
        return graph
    labels = np.array([-1, 0, 1, 2], dtype=np.int64)
    picked = {}
    for order in ([1, 2, 3], [3, 1, 2]):
        graph = star(order)
        for seed in range(60):
            rng_state = np.random.RandomState(seed).randint(
                lp.INT32_MIN, lp.INT32_MAX, 3
            ).astype(np.int64)
            result = lp.label_prop_iteration_share(
                graph.indptr, graph.indices, graph.data, labels, rng_state, 0.0, 1.0,
                random_ties=True,
            )
            picked.setdefault(tuple(order), set()).add(int(result[0]))
        # Without random ties the label met last wins
        last = lp.label_prop_iteration_share(
            graph.indptr, graph.indices, graph.data, labels, rng_state, 0.0, 1.0
        )
        assert last[0] == labels[order[-1]]
    assert all(p == {0, 1, 2} for p in picked.values())


def test_random_ties_accept_a_vote_at_the_threshold():
    graph = csr_matrix(
        (np.ones(1, dtype=np.float32), np.array([1]), np.array([0, 1, 1])), shape=(2, 2)
    )
    labels = np.array([-1, 5], dtype=np.int64)
    result = lp.label_prop_iteration_share(
        graph.indptr, graph.indices, graph.data, labels,
        np.array([1, 2, 3], dtype=np.int64), 0.0, 1.0, random_ties=True,
    )
    assert result[0] == 5
