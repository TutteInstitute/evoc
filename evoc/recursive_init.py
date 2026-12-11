"""Recursive label-propagation initialization, ported from UMAP.

The k-NN fuzzy graph is coarsened by label propagation from high-degree hubs
into about ``1 / coarsening_ratio`` as many parts, recursively, until it has
at most ``base_init_threshold`` nodes. That coarsest graph is placed from a
PCA anchor of a sample of the data. Going back up, each level is laid out
with a short Adam optimization (EVoC's kernel, hard negatives on larger
levels), expanded onto the finer level, and Procrustes-aligned with the
anchor.

Compared with EVoC's ``label_propagation_init`` it

* averages only the ``n_components``-dimensional anchor coordinates down the
  levels instead of the full-dimensional data (which for bit-packed uint8
  data is not meaningful);
* seeds labels on graph hubs and stops label propagation early;
* coarsens gradually (by a factor 2-4 per level, or EVoC's ``8 sqrt(n)``
  first level with ``first_level="sqrt"``);
* lays out each coarse level on transition-weighted edges (the share of a
  part's connections that go to another part) rather than the saturating
  fuzzy union, and coarsens deeper levels on those weights;
* lays out coarse levels with Adam rather than momentum.

Ported from UMAP's ``umap/label_prop.py`` (branch perf/anchor_pca_blas_dispatch,
8af08a5) and the coarse Adam layout of ``umap/layouts.py``. UMAP's curve
parameters (a, b) and their per-level schedule have no counterpart in EVoC's
fixed kernel and are not ported.
"""
import numba
import numpy as np
from scipy.linalg import qr as scipy_qr
from scipy.linalg import svd as scipy_svd
from scipy.sparse import csr_matrix, diags
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd, svd_flip

from ._numba_flags import FASTMATH_FLAGS
from .common_nndescent import tau_rand, tau_rand_int
from .label_propagation import label_outliers, remap_labels
from .node_embedding import _umap_adam_alpha_schedule, node_embedding

INT32_MIN = np.iinfo(np.int32).min + 1
INT32_MAX = np.iinfo(np.int32).max - 1

# UMAP's small-layout policy: graphs with at most this many nodes are laid out
# with uniform negatives and half-strength attraction (forces accumulate over
# all of a node's edges before each Adam step).
SMALL_LAYOUT_SIZE = 1024
SMALL_LAYOUT_ATTRACTION_SCALE = 0.5
# Bound on the anchor sample matrix (rows x features), e.g. for wide bit data
ANCHOR_MAX_ENTRIES = 1 << 26

FIRST_LEVEL_SCHEDULES = ("gradual", "sqrt")
HUB_SELECTIONS = ("degree", "random")
COARSE_LAYOUT_WEIGHTS = ("transition", "fuzzy_union")


# ------------------------------------------------------------------- BLAS
_BLAS_CONTROLLER = None
_SPINNING_BLAS_APIS = ("openblas", "mkl", "blis")


def _blas_controller():
    global _BLAS_CONTROLLER
    if _BLAS_CONTROLLER is None:
        from threadpoolctl import ThreadpoolController

        _BLAS_CONTROLLER = ThreadpoolController()
    return _BLAS_CONTROLLER


def _single_threaded_blas():
    """Context limiting BLAS to one thread (idle OpenBLAS workers keep
    spinning after threaded calls and stall the numba regions that follow)."""
    return _blas_controller().limit(limits=1, user_api="blas")


def blas_threads_spin():
    """Whether a multi-threaded OpenBLAS, MKL or BLIS is loaded (UMAP 8af08a5).
    Apple Accelerate is invisible to threadpoolctl and does not spin."""
    try:
        infos = _blas_controller().info()
    except Exception:  # pragma: no cover - threadpoolctl failure
        return False
    return any(
        info.get("internal_api") in _SPINNING_BLAS_APIS
        and info.get("num_threads", 1) > 1
        for info in infos
    )


# ------------------------------------------------------------------ anchor
_ANCHOR_CHUNKS = 64
_ANCHOR_SCRATCH = 1 << 22


def _anchor_chunks(n_rows, width):
    return max(1, min(_ANCHOR_CHUNKS, n_rows, _ANCHOR_SCRATCH // max(width, 1)))


@numba.njit(parallel=True, cache=True)
def _sampled_mean_if_finite(data, rows, n_chunks):
    """Column means of ``data[rows]`` in float64, and whether all are finite."""
    n_rows = rows.shape[0]
    n_features = data.shape[1]
    chunk_size = (n_rows + n_chunks - 1) // n_chunks
    sums = np.zeros((n_chunks, n_features), dtype=np.float64)
    finite = np.ones(n_chunks, dtype=np.bool_)
    for chunk in numba.prange(n_chunks):
        for r in range(chunk * chunk_size, min((chunk + 1) * chunk_size, n_rows)):
            row = rows[r]
            for j in range(n_features):
                value = np.float64(data[row, j])
                if not np.isfinite(value):
                    finite[chunk] = False
                sums[chunk, j] += value
    mean = np.zeros(n_features, dtype=np.float64)
    for chunk in range(n_chunks):
        mean += sums[chunk]
    return mean / max(n_rows, 1), np.all(finite)


@numba.njit(parallel=True, cache=True)
def _centered_product(data, rows, mean, right):
    """``(data[rows] - mean) @ right`` in float64, with non-finite entries
    of ``data`` replaced by their column's mean (UMAP 4d80b8c)."""
    n_rows = rows.shape[0]
    n_features, width = right.shape
    shift = np.zeros(width, dtype=np.float64)
    for j in range(n_features):
        for t in range(width):
            shift[t] += mean[j] * right[j, t]
    result = np.empty((n_rows, width), dtype=np.float64)
    for r in numba.prange(n_rows):
        row = rows[r]
        acc = np.zeros(width, dtype=np.float64)
        for j in range(n_features):
            value = np.float64(data[row, j])
            if not np.isfinite(value):
                value = mean[j]
            for t in range(width):
                acc[t] += value * right[j, t]
        for t in range(width):
            result[r, t] = acc[t] - shift[t]
    return result


@numba.njit(parallel=True, cache=True)
def _centered_transpose_product(data, rows, mean, left, n_chunks):
    """``(data[rows] - mean).T @ left`` in float64, with non-finite entries
    of ``data`` replaced by their column's mean."""
    n_rows = rows.shape[0]
    n_features = data.shape[1]
    width = left.shape[1]
    chunk_size = (n_rows + n_chunks - 1) // n_chunks
    partial = np.zeros((n_chunks, n_features, width), dtype=np.float64)
    left_sums = np.zeros((n_chunks, width), dtype=np.float64)
    for chunk in numba.prange(n_chunks):
        for r in range(chunk * chunk_size, min((chunk + 1) * chunk_size, n_rows)):
            row = rows[r]
            for t in range(width):
                left_sums[chunk, t] += left[r, t]
            for j in range(n_features):
                value = np.float64(data[row, j])
                if not np.isfinite(value):
                    value = mean[j]
                for t in range(width):
                    partial[chunk, j, t] += value * left[r, t]
    result = np.zeros((n_features, width), dtype=np.float64)
    total = np.zeros(width, dtype=np.float64)
    for chunk in range(n_chunks):
        result += partial[chunk]
        total += left_sums[chunk]
    for j in range(n_features):
        for t in range(width):
            result[j, t] -= mean[j] * total[t]
    return result


def _dense_anchor_pca(data, n_components, random_state):
    """Randomized PCA of the rows of ``data`` with the products in numba
    (UMAP's ``_dense_anchor_pca``): sklearn's ``randomized_svd(n_iter=1,
    n_oversamples=8)`` with the same random draws. Returns ``u * s``, or None
    if the data has fewer rows than features or is not finite."""
    if data.shape[0] < data.shape[1]:
        return None
    rows = np.arange(data.shape[0])
    n_features = data.shape[1]
    n_random = n_components + 8
    mean, finite = _sampled_mean_if_finite(
        data, rows, _anchor_chunks(rows.shape[0], n_features)
    )
    if not finite:
        return None
    n_chunks = _anchor_chunks(rows.shape[0], n_features * n_random)
    q = random_state.normal(size=(n_features, n_random))
    q = _centered_product(data, rows, mean, q)
    q = _centered_transpose_product(data, rows, mean, q, n_chunks)
    with _single_threaded_blas():
        q, _ = scipy_qr(
            _centered_product(data, rows, mean, q), mode="economic", check_finite=False
        )
        q = np.ascontiguousarray(q)
        b = _centered_transpose_product(data, rows, mean, q, n_chunks).T
        u_hat, s, vt = scipy_svd(
            b, full_matrices=False, lapack_driver="gesdd", check_finite=False
        )
        u = q @ u_hat
    u, vt = svd_flip(u, vt)
    return u[:, :n_components] * s[:n_components]


def _anchor_features(data, rows):
    """The sampled rows as float features in the geometry EVoC clusters in:
    L2-normalised rows for float and int8 data (cosine), unpacked bits for
    bit-packed uint8 data (Jaccard)."""
    sample = np.asarray(data[rows])
    if sample.dtype == np.uint8:
        return np.unpackbits(sample, axis=1).astype(np.float32)
    sample = sample.astype(np.float32)
    norms = np.sqrt((sample.astype(np.float64) ** 2).sum(axis=1))
    norms[norms == 0.0] = 1.0
    return np.ascontiguousarray(sample / norms[:, None].astype(np.float32))


def _scale_anchor(anchor):
    """Scale each axis to [0, 10] (UMAP's anchor range)."""
    anchor = np.asarray(anchor, dtype=np.float32, order="C").copy()
    anchor -= anchor.min(axis=0)
    span = anchor.max(axis=0) - anchor.min(axis=0)
    span[span == 0.0] = 1.0
    anchor /= span
    anchor *= 10.0
    return anchor


def _pad_anchor(anchor, n_components, random_state):
    """Pad with uniform random axes in [0, 10] when PCA gives fewer axes than
    ``n_components`` (UMAP f64a423)."""
    n_missing = n_components - anchor.shape[1]
    if n_missing <= 0:
        return anchor
    padding = random_state.uniform(
        low=0.0, high=10.0, size=(anchor.shape[0], n_missing)
    ).astype(np.float32)
    return np.ascontiguousarray(np.hstack([anchor, padding]))


def anchor_reference(data, n_components, sample_size, random_state):
    """PCA coordinates of a sample of at most ``sample_size`` rows, scaled per
    axis to [0, 10], and the mask of sampled rows (UMAP's sampled-PCA anchor).

    Uses the numba PCA when a spinning threaded BLAS is loaded and sklearn's
    ``randomized_svd`` otherwise; both draw the same random numbers.
    """
    n_samples = data.shape[0]
    width = data.shape[1] * (8 if np.asarray(data[:1]).dtype == np.uint8 else 1)
    sample_size = int(min(sample_size, n_samples, max(ANCHOR_MAX_ENTRIES // width, 1)))
    if sample_size < n_samples:
        sample = np.sort(random_state.choice(n_samples, size=sample_size, replace=False))
        sample_mask = np.zeros(n_samples, dtype=np.bool_)
        sample_mask[sample] = True
    else:
        sample = np.arange(n_samples)
        sample_mask = np.ones(n_samples, dtype=np.bool_)
    features = _anchor_features(data, sample)
    n_axes = min(n_components, features.shape[0], features.shape[1])

    anchor = None
    if blas_threads_spin():
        anchor = _dense_anchor_pca(features, n_axes, random_state)
    if anchor is None:
        centered = features - features.mean(axis=0, dtype=np.float64).astype(np.float32)
        with _single_threaded_blas():
            u, s, _ = randomized_svd(
                centered,
                n_components=n_axes,
                n_iter=1,
                n_oversamples=8,
                random_state=random_state,
            )
        anchor = u * s
    anchor = _pad_anchor(_scale_anchor(anchor), n_components, random_state)
    return anchor, sample_mask


# -------------------------------------------------------- label propagation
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


@numba.njit(inline="always")
def _vote_scratch(indptr, labels):
    max_degree = 0
    for row in range(indptr.shape[0] - 1):
        max_degree = max(max_degree, indptr[row + 1] - indptr[row])
    label_min = min(labels.min(), -1)
    n_slots = labels.max() - label_min + 1
    return max_degree, label_min, n_slots


@numba.njit(fastmath=FASTMATH_FLAGS, parallel=True, cache=True)
def label_prop_iteration_share(indptr, indices, data, labels, rng_state, share, absolute):
    """One round of label propagation for the unlabelled nodes.

    A node joins the label whose neighbours hold the largest total weight if
    that exceeds ``absolute`` (UMAP's rule on the fuzzy graph, with
    ``absolute=1``) or, with ``absolute < 0``, ``share`` of the node's total
    edge weight (for transition-weighted coarse graphs, whose weights are
    normalised per part). Votes are gathered in a per-thread slot table
    rather than a dict per node (UMAP 7c9a592)."""
    n_rows = indptr.shape[0] - 1
    result = labels.copy()
    if n_rows == 0:
        return result
    max_degree, label_min, n_slots = _vote_scratch(indptr, labels)
    n_chunks = min(n_rows, _LABEL_PROP_CHUNKS)
    chunk_size = (n_rows + n_chunks - 1) // n_chunks
    for chunk in numba.prange(n_chunks):
        slot_of_label = np.full(n_slots, -1, dtype=np.int64)
        vote_labels = np.empty(max(max_degree, 1), dtype=labels.dtype)
        vote_sums = np.empty(max(max_degree, 1), dtype=data.dtype)
        local_rng_state = np.empty_like(rng_state)
        for i in range(chunk * chunk_size, min((chunk + 1) * chunk_size, n_rows)):
            current_l = labels[i]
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


@numba.njit(cache=True)
def _initialize_random_labels(labels, n_parts, rng_state):
    for i in range(n_parts):
        labels[tau_rand_int(rng_state) % labels.shape[0]] = i
    return labels


def initialize_labels_from_hubs(labels, n_parts, degrees):
    """Seed labels 0..n_parts-1 on the ``n_parts`` highest-degree nodes."""
    n_parts = min(n_parts, degrees.shape[0])
    if n_parts <= 0:
        return labels
    hubs = np.argpartition(degrees, degrees.shape[0] - n_parts)[-n_parts:]
    labels[hubs] = np.arange(n_parts, dtype=labels.dtype)
    return labels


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


@numba.njit(parallel=True, cache=True)
def _transition_edges(indptr, indices, data):
    """Fuzzy union of the row-normalised off-diagonal weights of a sorted CSR
    matrix with a symmetric sparsity pattern; ok is False if it isn't."""
    n_rows = indptr.shape[0] - 1
    inverse_out = np.empty(n_rows, dtype=np.float64)
    counts = np.zeros(n_rows, dtype=np.int64)
    for row in numba.prange(n_rows):
        total = 0.0
        count = 0
        for edge in range(indptr[row], indptr[row + 1]):
            if indices[edge] != row:
                total += data[edge]
                count += 1
        inverse_out[row] = 1.0 / (total if total > 0 else 1.0)
        counts[row] = count

    edge_indptr = np.zeros(n_rows + 1, dtype=np.int64)
    for row in range(n_rows):
        edge_indptr[row + 1] = edge_indptr[row] + counts[row]
    edge_indices = np.empty(edge_indptr[-1], dtype=np.int32)
    edge_data = np.empty(edge_indptr[-1], dtype=np.float32)
    misses = np.zeros(n_rows, dtype=np.int64)
    for row in numba.prange(n_rows):
        output = edge_indptr[row]
        for edge in range(indptr[row], indptr[row + 1]):
            col = indices[edge]
            if col == row:
                continue
            forward = inverse_out[row] * data[edge]
            lo = indptr[col]
            hi = indptr[col + 1]
            while lo < hi:
                mid = (lo + hi) // 2
                if indices[mid] < row:
                    lo = mid + 1
                else:
                    hi = mid
            backward = 0.0
            if lo < indptr[col + 1] and indices[lo] == row:
                backward = inverse_out[col] * data[lo]
            else:
                misses[row] += 1
            value = (forward + backward) - forward * backward
            edge_indices[output] = col
            edge_data[output] = min(max(value, 0.0), 1.0)
            output += 1
    return edge_indptr, edge_indices, edge_data, misses.sum() == 0


def transition_layout_edges(summed):
    """The coarse graph to lay out: each part's directed weight to another is
    the share of its external connection weight that goes there (the fine
    graph's random-walk transition probability between parts), and the two
    directions are combined by the fuzzy union f_PQ + f_QP - f_PQ f_QP.
    Unlike the fuzzy union of the fine weights, which saturates near 1 once
    parts hold more than a few points, these weights stay informative."""
    summed = summed.tocsr()
    if not summed.has_sorted_indices:
        summed = summed.copy()
        summed.sort_indices()
    indptr, indices, data, symmetric = _transition_edges(
        summed.indptr, summed.indices, summed.data.astype(np.float64, copy=False)
    )
    if symmetric:
        return csr_matrix((data, indices, indptr), shape=summed.shape)
    external = summed - diags(summed.diagonal())
    external.eliminate_zeros()
    external = external.tocsr()
    out_weight = np.asarray(external.sum(axis=1)).ravel()
    directed = diags(1.0 / np.where(out_weight > 0, out_weight, 1.0)) @ external
    edges = (directed + directed.T - directed.multiply(directed.T)).tocsr()
    edges.sort_indices()
    edges.data = np.clip(edges.data, 0.0, 1.0).astype(np.float32)
    return edges


# ---------------------------------------------------------------- layouts
@numba.njit(parallel=True, cache=True)
def expand_layout(indptr, indices, weights, labels, coarse_layout):
    """Each node's position on the finer level: the mean of its own part's
    position and the edge-weighted mean of its neighbours' parts' positions."""
    n_rows = indptr.shape[0] - 1
    n_components = coarse_layout.shape[1]
    result = np.zeros((n_rows, n_components), dtype=np.float64)
    for row in numba.prange(n_rows):
        total_weight = 0.0
        for edge in range(indptr[row], indptr[row + 1]):
            weight = weights[edge]
            total_weight += weight
            neighbor_label = labels[indices[edge]]
            for component in range(n_components):
                result[row, component] += weight * coarse_layout[neighbor_label, component]
        own_label = labels[row]
        for component in range(n_components):
            if total_weight > 0.0:
                result[row, component] /= total_weight
            result[row, component] = 0.5 * (
                result[row, component] + coarse_layout[own_label, component]
            )
    return result


@numba.njit(
    ["f4[:, ::1](f4[:, ::1], f4[:, ::1])", "f8[:, ::1](f8[:, ::1], f8[:, ::1])"],
    cache=True,
)
def procrustes_align(e1, e2):
    """Rotation aligning ``e2`` with ``e1`` (both centred and scaled)."""
    e1_shift = e1 - np.sum(e1, axis=0) / e1.shape[0]
    e2_shift = e2 - np.sum(e2, axis=0) / e2.shape[0]
    e1_scale = np.sqrt(np.mean(e1_shift ** 2))
    e2_scale = np.sqrt(np.mean(e2_shift ** 2))
    if e1_scale == 0.0 or e2_scale == 0.0:
        return np.eye(e1.shape[1], dtype=e1.dtype)
    covariance = (e2_shift / e2_scale).T @ (e1_shift / e1_scale)
    u, s, vh = np.linalg.svd(covariance)
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] *= -1
    return (u @ vh).astype(e1.dtype)


@numba.njit(cache=True)
def _rotate(result, rotation):
    """``result @ rotation`` without BLAS."""
    out = np.empty((result.shape[0], rotation.shape[1]), dtype=np.float32)
    for i in range(result.shape[0]):
        for j in range(rotation.shape[1]):
            value = 0.0
            for k in range(rotation.shape[0]):
                value += result[i, k] * rotation[k, j]
            out[i, j] = value
    return out


def _fill_unsampled(graph, data, subset_mask):
    """Anchor coordinates for nodes without any: the edge-weighted mean of
    their sampled neighbours, or the mean of all sampled nodes."""
    result = np.empty((graph.shape[0], data.shape[1]), dtype=np.float32)
    result[subset_mask] = data
    fallback = data.mean(axis=0)
    for i in np.flatnonzero(~subset_mask):
        row = slice(graph.indptr[i], graph.indptr[i + 1])
        neighbors, weights = graph.indices[row], graph.data[row]
        keep = subset_mask[neighbors]
        total_weight = weights[keep].sum()
        if total_weight > 0.0:
            result[i] = (weights[keep] @ result[neighbors[keep]]) / total_weight
        else:
            result[i] = fallback
    return result


def _base_case_layout(graph, data, subset_mask, depth):
    """The coarsest level placed from its anchor coordinates, centred, with a
    robust (5-95%) span of log10(n) * 3 * log2(depth + 1) per axis (UMAP's)."""
    if np.all(subset_mask):
        result = np.array(data, dtype=np.float32)
    else:
        result = _fill_unsampled(graph, data, subset_mask)
    scale = np.log10(max(result.shape[0], 2)) * 3 * np.log2(depth + 1)
    result -= np.mean(result, 0)
    spread = np.quantile(result, 0.95, 0) - np.quantile(result, 0.05, 0)
    spread[spread == 0.0] = 1.0
    result *= scale / spread
    return result.astype(np.float32)


def _coarse_layout(edges, init, n_epochs, good_initialization, options, random_state):
    """EVoC's Adam layout of a coarse level (UMAP's coarse layout policy)."""
    n_nodes = init.shape[0]
    small = n_nodes <= SMALL_LAYOUT_SIZE
    alphas = _umap_adam_alpha_schedule(
        n_epochs, options["adam_alpha"], good_initialization
    )
    return node_embedding(
        edges,
        init.shape[1],
        n_epochs,
        initial_embedding=np.ascontiguousarray(init, dtype=np.float32),
        noise_level=options["noise_level"],
        random_state=random_state,
        optimizer="adam",
        gradient_cap="tanh",
        repulsion_strength=options["repulsion_strength"],
        use_lookup_table=options["use_lookup_table"],
        negative_selection_range=None if small else options["negative_selection_range"],
        adam_alpha_schedule=alphas,
        attraction_scale=SMALL_LAYOUT_ATTRACTION_SCALE if small else 1.0,
    )


# -------------------------------------------------------------- recursion
def _recursive_level(
    graph,
    data,
    subset_mask,
    depth,
    approx_n_parts,
    layout_graph,
    n_embedding_epochs,
    options,
    random_state,
    stats,
):
    """Coordinates for the nodes of ``graph`` (UMAP's recursive worker)."""
    n_nodes = graph.shape[0]
    threshold = options["base_init_threshold"]
    ratio = options["coarsening_ratio"]
    stats["levels"].append(n_nodes)
    if n_nodes <= threshold:
        return _base_case_layout(graph, data, subset_mask, depth)

    if approx_n_parts is None:
        approx_n_parts = max(threshold, int(n_nodes // ratio))
    approx_n_parts = max(2, min(approx_n_parts, n_nodes // 2))

    rng_state = random_state.randint(INT32_MIN, INT32_MAX, 3).astype(np.int64)
    labels = np.full(n_nodes, -1, dtype=np.int32)
    if options["hub_selection"] == "degree":
        degrees = np.asarray(graph.sum(axis=1)).ravel()
        labels = initialize_labels_from_hubs(labels, approx_n_parts, degrees)
    else:
        labels = _initialize_random_labels(labels, approx_n_parts, rng_state)

    # The fine graph uses UMAP's absolute vote threshold of 1; coarse levels
    # carry transition weights, normalised per part, so they use a share
    on_transition_weights = (
        layout_graph is not None and options["coarse_layout_weights"] == "transition"
    )
    absolute = -1.0 if on_transition_weights else 1.0
    previous_unlabelled = np.sum(labels < 0)
    for i in range(options["n_iter"]):
        labels = label_prop_iteration_share(
            graph.indptr, graph.indices, graph.data, labels, rng_state,
            options["label_propagation_share"], absolute,
        )
        if i % 5 == 0:
            unlabelled = np.sum(labels < 0)
            if unlabelled == 0 or unlabelled == previous_unlabelled:
                break
            previous_unlabelled = unlabelled
    labels = label_outliers(graph.indptr, graph.indices, labels.astype(np.int64), rng_state)
    labels = remap_labels(labels)
    n_parts = int(labels.max()) + 1

    if options["coarse_layout_weights"] == "transition":
        summed = coarse_graph(graph if layout_graph is None else layout_graph, labels)
        edges = transition_layout_edges(summed)
    else:
        summed = None
        edges = coarse_graph(graph, labels, fuzzy=True)
        edges.setdiag(0.0)
        edges.eliminate_zeros()

    # Average the anchor coordinates of the sampled members of each part
    if not np.all(subset_mask):
        sampled_labels = labels[subset_mask]
        counts = np.bincount(sampled_labels, minlength=n_parts)
        reduced_subset_mask = counts > 0
        sums = np.zeros((n_parts, data.shape[1]), dtype=np.float64)
        np.add.at(sums, sampled_labels, data)
        reduced_data = (sums[reduced_subset_mask] / counts[reduced_subset_mask, None]).astype(np.float32)
    else:
        counts = np.bincount(labels, minlength=n_parts)
        sums = np.zeros((n_parts, data.shape[1]), dtype=np.float64)
        np.add.at(sums, labels, data)
        reduced_data = (sums / counts[:, None]).astype(np.float32)
        reduced_subset_mask = np.ones(n_parts, dtype=np.bool_)

    reduced_init = _recursive_level(
        edges,
        reduced_data,
        reduced_subset_mask,
        depth + 1,
        approx_n_parts // ratio,
        summed,
        int(n_embedding_epochs * np.sqrt(2.0)),
        options,
        random_state,
        stats,
    )
    # UMAP's "heuristic" policy: the warm-up for a good initialization is
    # used when the coarser level was itself laid out rather than placed
    # from the anchor
    good_initialization = approx_n_parts // ratio > threshold
    reduced_layout = _coarse_layout(
        edges, reduced_init, n_embedding_epochs, good_initialization, options, random_state
    )
    result = expand_layout(graph.indptr, graph.indices, graph.data, labels, reduced_layout)
    result = (result - result.mean(axis=0)).astype(np.float32)
    if options["procrustes"]:
        rotation = procrustes_align(
            np.ascontiguousarray(data, dtype=np.float32),
            np.ascontiguousarray(result[subset_mask]),
        )
        result = _rotate(result, rotation)
    return result


def recursive_init(
    graph,
    data,
    n_components,
    random_state=None,
    *,
    noise_level=0.5,
    coarsening_ratio=4,
    base_init_threshold=1024,
    first_level="gradual",
    n_iter=100,
    n_embedding_epochs=50,
    anchor_sample_size=16384,
    hub_selection="degree",
    label_propagation_share=0.1,
    coarse_layout_weights="transition",
    repulsion_strength=4.0,
    negative_selection_range=0.5,
    adam_alpha=0.5,
    use_lookup_table=None,
    procrustes=True,
    scaling=1.0,
    return_stats=False,
):
    """Initial node-embedding coordinates by recursive label-propagation
    coarsening of ``graph`` (UMAP's ``init="recursive"``, on EVoC's kernel).

    Parameters
    ----------
    graph : scipy.sparse.csr_matrix
        The symmetric fuzzy k-NN graph.
    data : array of shape (n_samples, n_features)
        The input data (float, int8 or bit-packed uint8), used for the PCA
        anchor of a sample of at most ``anchor_sample_size`` rows.
    n_components : int
        Embedding dimension.
    random_state : numpy RandomState or None
    noise_level : float, default=0.5
        EVoC's attraction parameter, used in the coarse layouts.
    coarsening_ratio : int, default=4
        Approximate size reduction per level (2, 3 or 4).
    base_init_threshold : int, default=1024
        Graphs with at most this many nodes are placed from the anchor.
    first_level : {'gradual', 'sqrt'}, default='gradual'
        'gradual' coarsens the fine graph by ``coarsening_ratio`` like every
        other level; 'sqrt' jumps to EVoC's ``clip(8 sqrt(n), 256, 16384)``
        parts first (fewer, cheaper levels).
    n_iter : int, default=100
        Maximum label propagation rounds per level (stops early).
    n_embedding_epochs : int, default=50
        Epochs of the finest coarse layout; each coarser level uses sqrt(2)
        times as many.
    hub_selection : {'degree', 'random'}, default='degree'
        Label propagation seeds: the highest-degree nodes, or random nodes.
    label_propagation_share : float, default=0.1
        Vote share a label needs on transition-weighted coarse levels.
    coarse_layout_weights : {'transition', 'fuzzy_union'}, default='transition'
        Edge weights of the coarse layouts (and of deeper coarsening).
    repulsion_strength : float, default=4.0
        Repulsion strength of the coarse Adam layouts (tanh cap).
    negative_selection_range : float, default=0.5
        Hard-negative window of coarse layouts with more than 1,024 nodes, as
        a fraction of the level's size.
    adam_alpha : float, default=0.5
        UMAP's initial learning rate of the coarse Adam layouts.
    use_lookup_table : bool or None, default=None
        Radial lookup tables in the coarse layouts (None: node_embedding's
        default, on for Adam).
    procrustes : bool, default=True
        Rotate each expanded level onto the anchor coordinates.
    scaling : float, default=1.0
        Multiplier on the final coordinates.
    return_stats : bool, default=False
        Also return a dict with the size of each level.

    Returns
    -------
    init : float32 array of shape (n_samples, n_components)
    """
    if random_state is None:
        random_state = np.random.RandomState()
    if first_level not in FIRST_LEVEL_SCHEDULES:
        raise ValueError(f"first_level should be one of {FIRST_LEVEL_SCHEDULES}")
    if hub_selection not in HUB_SELECTIONS:
        raise ValueError(f"hub_selection should be one of {HUB_SELECTIONS}")
    if coarse_layout_weights not in COARSE_LAYOUT_WEIGHTS:
        raise ValueError(f"coarse_layout_weights should be one of {COARSE_LAYOUT_WEIGHTS}")
    if coarsening_ratio < 2:
        raise ValueError("coarsening_ratio should be at least 2")
    graph = graph.tocsr()
    options = dict(
        noise_level=float(noise_level),
        coarsening_ratio=int(coarsening_ratio),
        base_init_threshold=int(base_init_threshold),
        n_iter=int(n_iter),
        hub_selection=hub_selection,
        label_propagation_share=float(label_propagation_share),
        coarse_layout_weights=coarse_layout_weights,
        repulsion_strength=float(repulsion_strength),
        negative_selection_range=float(negative_selection_range),
        adam_alpha=float(adam_alpha),
        use_lookup_table=None if use_lookup_table is None else bool(use_lookup_table),
        procrustes=bool(procrustes),
    )
    anchor, anchor_mask = anchor_reference(data, n_components, anchor_sample_size, random_state)
    n_samples = graph.shape[0]
    approx_n_parts = None
    if first_level == "sqrt":
        approx_n_parts = int(np.clip(int(8 * np.sqrt(n_samples)), 256, 16384))
    stats = {"levels": []}
    init = _recursive_level(
        graph,
        anchor,
        anchor_mask,
        1,
        approx_n_parts,
        None,
        int(n_embedding_epochs),
        options,
        random_state,
        stats,
    )
    init = (scaling * (init - init.mean(axis=0))).astype(np.float32, order="C")
    if return_stats:
        return init, stats
    return init
