import numpy as np
import numba

from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.manifold import SpectralEmbedding, MDS

from .node_embedding import node_embedding
from ._numba_flags import FASTMATH_FLAGS
from .common_nndescent import tau_rand, tau_rand_int

INT32_MIN = np.iinfo(np.int32).min + 1
INT32_MAX = np.iinfo(np.int32).max - 1


# ------------------------------------------- slot-table label propagation
_LABEL_PROP_CHUNKS = 64


@numba.njit(inline="always")
def _gather_votes(
    indptr, indices, data, labels, row, label_min, slot_of_label, vote_labels, vote_sums
):
    """Collect (label, total weight) for ``row`` in first-appearance order."""
    n_votes = 0
    for k in range(indptr[row], indptr[row + 1]):
        label = labels[indices[k]]
        slot = slot_of_label[label - label_min]
        if slot < 0:
            slot_of_label[label - label_min] = n_votes
            vote_labels[n_votes] = label
            vote_sums[n_votes] = data[k]
            n_votes += 1
        else:
            vote_sums[slot] += data[k]
    for v in range(n_votes):
        slot_of_label[vote_labels[v] - label_min] = -1
    return n_votes


def label_prop_scratch(indptr, labels, data_dtype):
    """Per-chunk scratch for :func:`label_prop_iteration_share`, allocated
    once per label propagation run: an int32 slot table over the label range
    (all -1 between rows) and vote buffers of the maximum degree. Label
    propagation only copies existing labels, so the range of ``labels`` (and
    the scratch) stays valid over the run."""
    n_rows = indptr.shape[0] - 1
    n_chunks = max(1, min(n_rows, _LABEL_PROP_CHUNKS))
    max_degree = int(np.max(np.diff(indptr))) if n_rows > 0 else 0
    label_min = min(int(labels.min()), -1) if n_rows > 0 else -1
    label_max = int(labels.max()) if n_rows > 0 else -1
    n_slots = label_max - label_min + 1
    return (
        np.full((n_chunks, n_slots), -1, dtype=np.int32),
        np.empty((n_chunks, max(max_degree, 1)), dtype=labels.dtype),
        np.empty((n_chunks, max(max_degree, 1)), dtype=data_dtype),
        label_min,
    )


@numba.njit(fastmath=FASTMATH_FLAGS, parallel=True, cache=True)
def label_prop_iteration_share_into(
    indptr,
    indices,
    data,
    labels,
    result,
    rng_state,
    share,
    absolute,
    slot_tables,
    vote_label_buffers,
    vote_sum_buffers,
    label_min,
):
    """:func:`label_prop_iteration_share` writing into ``result`` (which must
    not alias ``labels``) with the scratch of :func:`label_prop_scratch`."""
    n_rows = indptr.shape[0] - 1
    if n_rows == 0:
        return result
    n_chunks = min(n_rows, slot_tables.shape[0])
    chunk_size = (n_rows + n_chunks - 1) // n_chunks
    for chunk in numba.prange(n_chunks):
        slot_of_label = slot_tables[chunk]
        vote_labels = vote_label_buffers[chunk]
        vote_sums = vote_sum_buffers[chunk]
        local_rng_state = np.empty_like(rng_state)
        for i in range(chunk * chunk_size, min((chunk + 1) * chunk_size, n_rows)):
            current_l = labels[i]
            result[i] = current_l
            if current_l >= 0:
                continue
            n_votes = _gather_votes(
                indptr, indices, data, labels, i, label_min,
                slot_of_label, vote_labels, vote_sums,
            )
            if absolute >= 0.0:
                max_vote = absolute
            else:
                total = 0.0
                for k in range(indptr[i], indptr[i + 1]):
                    total += data[k]
                max_vote = share * total
            have_state = False
            tie_count = 1
            for v in range(n_votes):
                l = vote_labels[v]
                if l == -1:
                    continue
                elif vote_sums[v] > max_vote:
                    max_vote = vote_sums[v]
                    result[i] = l
                    tie_count = 1
                elif vote_sums[v] == max_vote:
                    tie_count += 1
                    if current_l == -1:
                        result[i] = l
                    else:
                        if not have_state:
                            for s in range(rng_state.shape[0]):
                                local_rng_state[s] = rng_state[s] + i
                            have_state = True
                        if tau_rand(local_rng_state) < 1.0 / tie_count:
                            result[i] = l
    return result


def label_prop_iteration_share(
    indptr, indices, data, labels, rng_state, share, absolute, scratch=None, out=None
):
    """One round of label propagation for the unlabelled nodes.

    A node joins the label whose neighbours hold the largest total weight if
    that exceeds ``absolute`` (UMAP's rule on the fuzzy graph, with
    ``absolute=1``) or, with ``absolute < 0``, ``share`` of the node's total
    edge weight (for transition-weighted coarse graphs, whose weights are
    normalised per part). Votes are gathered in a per-thread slot table
    rather than a dict per node (UMAP 7c9a592); pass ``scratch`` from
    :func:`label_prop_scratch` (and an ``out`` array other than ``labels``)
    to reuse them over a run."""
    if scratch is None:
        scratch = label_prop_scratch(indptr, labels, data.dtype)
    if out is None:
        out = np.empty_like(labels)
    return label_prop_iteration_share_into(
        indptr, indices, data, labels, out, rng_state, share, absolute, *scratch
    )


# --------------------------------------------------------- coarse graphs
@numba.njit(cache=True)
def _group_rows_by_label(labels, n_labels):
    label_indptr = np.zeros(n_labels + 1, dtype=np.int64)
    for row in range(labels.shape[0]):
        label_indptr[labels[row] + 1] += 1
    for label in range(n_labels):
        label_indptr[label + 1] += label_indptr[label]
    next_position = label_indptr[:-1].copy()
    rows = np.empty(labels.shape[0], dtype=np.int64)
    for row in range(labels.shape[0]):
        label = labels[row]
        rows[next_position[label]] = row
        next_position[label] += 1
    return label_indptr, rows


_COARSE_SUM_CHUNKS = 48


@numba.njit(parallel=True, cache=True)
def _sum_by_label_pairs(indptr, indices, weights, labels, label_indptr, rows, fuzzy):
    """Sorted CSR of the coarse graph between parts P and Q: the sum of the
    weights w_ij over i in P, j in Q, or with ``fuzzy`` their fuzzy union
    1 - prod(1 - w_ij)."""
    n_labels = label_indptr.shape[0] - 1
    n_chunks = max(1, min(n_labels, _COARSE_SUM_CHUNKS))
    chunk_size = (n_labels + n_chunks - 1) // n_chunks

    counts = np.zeros(n_labels, dtype=np.int64)
    for chunk in numba.prange(n_chunks):
        seen = np.full(n_labels, -1, dtype=np.int64)
        for label in range(chunk * chunk_size, min((chunk + 1) * chunk_size, n_labels)):
            count = 0
            for member in range(label_indptr[label], label_indptr[label + 1]):
                row = rows[member]
                for edge in range(indptr[row], indptr[row + 1]):
                    target = labels[indices[edge]]
                    if seen[target] != label:
                        seen[target] = label
                        count += 1
            counts[label] = count

    coarse_indptr = np.zeros(n_labels + 1, dtype=np.int64)
    max_count = 0
    for label in range(n_labels):
        coarse_indptr[label + 1] = coarse_indptr[label] + counts[label]
        max_count = max(max_count, counts[label])
    coarse_indices = np.empty(coarse_indptr[-1], dtype=np.int32)
    coarse_data = np.empty(coarse_indptr[-1], dtype=np.float64)

    for chunk in numba.prange(n_chunks):
        seen = np.full(n_labels, -1, dtype=np.int64)
        sums = np.zeros(n_labels, dtype=np.float64)
        touched = np.empty(max(max_count, 1), dtype=np.int64)
        for label in range(chunk * chunk_size, min((chunk + 1) * chunk_size, n_labels)):
            n_touched = 0
            for member in range(label_indptr[label], label_indptr[label + 1]):
                row = rows[member]
                for edge in range(indptr[row], indptr[row + 1]):
                    target = labels[indices[edge]]
                    weight = np.float64(weights[edge])
                    if fuzzy:
                        weight = np.log1p(-min(max(weight, 0.0), 1.0 - 1e-16))
                    if seen[target] != label:
                        seen[target] = label
                        touched[n_touched] = target
                        n_touched += 1
                        sums[target] = weight
                    else:
                        sums[target] += weight
            targets = np.sort(touched[:n_touched])
            output = coarse_indptr[label]
            for k in range(n_touched):
                coarse_indices[output + k] = targets[k]
                value = sums[targets[k]]
                if fuzzy:
                    value = 1.0 - np.exp(value)
                coarse_data[output + k] = value
    return coarse_indptr, coarse_indices, coarse_data


def coarse_graph(graph, labels, fuzzy=False):
    """Sum (or fuzzy union) of edge weights between the parts in ``labels``."""
    graph = graph.tocsr()
    n_parts = int(labels.max()) + 1
    label_indptr, rows = _group_rows_by_label(labels.astype(np.int64), n_parts)
    indptr, indices, data = _sum_by_label_pairs(
        graph.indptr, graph.indices, graph.data, labels.astype(np.int64),
        label_indptr, rows, fuzzy,
    )
    result = csr_matrix((data, indices, indptr), shape=(n_parts, n_parts))
    if fuzzy:
        result.eliminate_zeros()
        result = result.astype(np.float32)
    return result


@numba.njit(fastmath=True, parallel=True, cache=True)
def label_prop_iteration(
    indptr,
    indices,
    data,
    labels,
    rng_state,
):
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
            else:
                continue

    return result


@numba.njit(fastmath=True, parallel=True, cache=True)
def original_label_prop_iteration(
    indptr,
    indices,
    data,
    labels,
    rng_state,
):
    n_rows = indptr.shape[0] - 1
    result = labels.copy()

    for i in numba.prange(n_rows):
        current_l = labels[i]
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
            else:
                continue

    return result


@numba.njit(cache=True)
def label_outliers(indptr, indices, labels, rng_state):
    n_rows = indptr.shape[0] - 1
    num_labels = max(labels.max() + 1, 1)

    for i in numba.prange(n_rows):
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

            # Only fall back to a random label if the search found none: a
            # label found on the last allowed step must not be overwritten.
            if unlabelled:
                labels[i] = tau_rand_int(local_rng_state) % num_labels

    return labels


@numba.njit(cache=True)
def remap_labels(labels):
    mapping = {}
    unique_labels = np.unique(labels)
    if unique_labels[0] == -1:
        unique_labels = unique_labels[1:]
    for i, l in enumerate(unique_labels):
        mapping[l] = i
    next_label = unique_labels.shape[0]
    for i in range(labels.shape[0]):
        if labels[i] < 0:
            labels[i] = next_label
            next_label += 1
        else:
            labels[i] = mapping[labels[i]]

    return labels


def label_prop_loop(
    indptr, indices, data, labels, random_state, n_iter=20, approx_n_parts=2048
):
    rng_state = random_state.randint(INT32_MIN, INT32_MAX, 3).astype(np.int64)
    for i in range(approx_n_parts):  # range(int(1.25 * approx_n_parts)):
        labels[random_state.randint(labels.shape[0])] = i

    for i in range(n_iter):
        new_labels = label_prop_iteration(indptr, indices, data, labels, rng_state)
        labels = new_labels

    labels = label_outliers(indptr, indices, labels, rng_state)
    return remap_labels(labels)


def original_label_prop_loop(
    indptr, indices, data, labels, random_state, n_iter=20, approx_n_parts=2048
):
    rng_state = random_state.randint(INT32_MIN, INT32_MAX, 3).astype(np.int64)
    for i in range(int(1.25 * approx_n_parts)):
        labels[random_state.randint(labels.shape[0])] = i

    for i in range(n_iter):
        new_labels = original_label_prop_iteration(
            indptr, indices, data, labels, rng_state
        )
        labels = new_labels

    labels = label_outliers(indptr, indices, labels, rng_state)
    return remap_labels(labels)


def label_propagation_init(
    graph,
    n_label_prop_iter=20,
    n_embedding_epochs=50,
    approx_n_parts=512,
    n_components=2,
    scaling=0.1,
    random_scale=1.0,
    noise_level=0.5,
    random_state=None,
    data=None,
    recursive_init=True,
    base_init="pca",
    base_init_threshold=64,
    upscaling="partition_expander",
):
    """Initialize a node embedding using label propagation on a sparse graph.

    This function provides a high-quality initialization for node embeddings by
    combining graph-based label propagation with hierarchical partitioning. For
    large graphs, it recursively partitions the data and upscales the results.
    For small graphs, it uses direct methods (PCA, spectral embedding, or random).

    Parameters
    ----------
    graph : scipy.sparse matrix
        A sparse adjacency or weighted graph matrix representing connectivity.

    n_label_prop_iter : int, default=20
        Number of label propagation iterations to perform on the graph.

    n_embedding_epochs : int, default=50
        Number of epochs when using node embedding for upscaling.

    approx_n_parts : int, default=512
        Approximate number of partitions to create for recursive partitioning
        of large graphs. Useful for controlling memory and computation.

    n_components : int, default=2
        The number of dimensions in the output embedding.

    scaling : float, default=0.1
        Scaling factor applied to label propagation distances.

    random_scale : float, default=1.0
        Scaling factor for random noise in the initialization.

    noise_level : float, default=0.5
        The noise level parameter passed to node embedding algorithms.

    random_state : RandomState instance or None, default=None
        Controls the randomness of the algorithm. If None, uses system randomness.

    data : array-like of shape (n_samples, n_features) or None, default=None
        The original data array. Required if base_init='pca'. Used for direct
        initialization methods on small graphs.

    recursive_init : bool, default=True
        If True, uses recursive partitioning for large graphs. If False, applies
        the base initialization method directly.

    base_init : {'pca', 'random', 'spectral', 'mds'}, default='pca'
        The initialization method to use for small graphs (when graph size is below
        base_init_threshold). 'pca' requires the data parameter.

    base_init_threshold : int, default=64
        The size threshold below which the base_init method is used directly.
        Graphs larger than this use recursive partitioning.

    upscaling : {'partition_expander', 'node_embedding'}, default='partition_expander'
        The method to use when upscaling partitions back to the full graph.
        'partition_expander' uses a fast expansion method, 'node_embedding' uses
        full node embedding (slower but potentially better quality).

    Returns
    -------
    embedding : array-like of shape (n_vertices, n_components)
        The initialized node embedding based on label propagation and graph structure.
    """
    if random_state is None:
        random_state = np.random.RandomState()

    if graph.shape[0] < base_init_threshold:
        if base_init == "random":
            result = random_state.normal(
                loc=0.0, scale=1.0, size=(graph.shape[0], n_components)
            )
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            result = result / norms
            return result.astype(np.float32)
        elif base_init == "pca":
            result = (
                PCA(n_components=n_components, random_state=random_state)
                .fit_transform(data)
                .astype(np.float32, order="C")
            )
            result -= result.mean()
            result /= (result.max() - result.min()) / 2.0
            return result
        elif base_init == "spectral":
            result = (
                SpectralEmbedding(n_components=n_components, random_state=random_state)
                .fit_transform(data)
                .astype(np.float32, order="C")
            )
            result -= result.mean()
            result /= (result.max() - result.min()) / 2.0
            return result
        elif base_init == "mds":
            result = (
                MDS(
                    n_components=n_components,
                    random_state=random_state,
                    n_init=1,
                    max_iter=300,
                )
                .fit_transform(data)
                .astype(np.float32, order="C")
            )
            result -= result.mean()
            result /= (result.max() - result.min()) / 2.0
            return result
        else:
            raise ValueError(
                "Unknown base initialization method. Should be one of ['random', 'pca', 'spectral', 'mds']"
            )

    labels = np.full(graph.shape[0], -1, dtype=np.int64)
    partition = label_prop_loop(
        graph.indptr,
        graph.indices,
        graph.data,
        labels,
        random_state,
        n_label_prop_iter,
        approx_n_parts,
    )
    base_reduction_map = csr_matrix(
        (np.ones(partition.shape[0]), partition, np.arange(partition.shape[0] + 1)),
        shape=(partition.shape[0], partition.max() + 1),
    )
    normalized_reduction_map = normalize(base_reduction_map, axis=0, norm="l2")
    data_reducer = normalize(normalized_reduction_map.T, norm="l1")
    if data is not None:
        reduced_data = data_reducer @ data
    else:
        reduced_data = None

    reduced_graph = normalized_reduction_map.T * graph * base_reduction_map
    reduced_graph.data = np.clip(reduced_graph.data, 0.0, 1.0)

    if recursive_init:
        reduced_init = label_propagation_init(
            reduced_graph,
            n_label_prop_iter=n_label_prop_iter,
            n_embedding_epochs=min(255, n_embedding_epochs),
            approx_n_parts=approx_n_parts // 4,
            n_components=n_components,
            scaling=scaling,
            random_scale=random_scale,
            noise_level=noise_level,
            random_state=random_state,
            data=reduced_data,
            recursive_init=True,
            upscaling=upscaling,
            base_init=base_init,
            base_init_threshold=base_init_threshold,
        )
    else:
        reduced_init = None

    reduced_layout = node_embedding(
        reduced_graph,
        n_components,
        n_embedding_epochs,
        verbose=False,
        noise_level=noise_level,
        random_state=random_state,
        initial_embedding=reduced_init,
        initial_alpha=0.001 * n_embedding_epochs,
    )

    if upscaling == "partition_expander":
        data_expander = normalize(
            (graph.multiply(graph.T)) @ normalized_reduction_map, norm="l1"
        )
        result = (
            data_expander @ reduced_layout
            + normalize(normalized_reduction_map, norm="l1") @ reduced_layout
        ) / 2.0
    elif upscaling == "jitter_expander":
        data_expander = normalize(
            (graph.multiply(graph.T)) @ normalized_reduction_map, norm="l1"
        )
        expanded = (
            data_expander @ reduced_layout
            + normalize(normalized_reduction_map, norm="l1") @ reduced_layout
        ) / 2.0
        jittered = reduced_layout[partition]
        jittered += random_state.normal(
            scale=random_scale / 4.0, size=(partition.shape[0], reduced_layout.shape[1])
        )
        result = (expanded + jittered) / 2.0
    else:
        result = reduced_layout[partition]
        result += random_state.normal(
            scale=random_scale, size=(partition.shape[0], reduced_layout.shape[1])
        )

    result = (scaling * (result - result.mean(axis=0))).astype(np.float32)
    return result
