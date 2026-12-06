import numpy as np
from scipy.sparse import csr_matrix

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
