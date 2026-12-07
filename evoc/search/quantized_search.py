"""Graph search over scalar-quantized codes with exact reranking.

Ported from PyNNDescent 0.8 (``pynndescent/quantized_search.py``), keeping the
dot-product algebra of EVoC's angular data and the integer-dot path only.

``SearchIndex(..., quantization="sq8")`` (or ``"sq4"``) stores, next to the
data, one code per feature of the L2-normalised rows: 8 bits, or 4 bits packed
two to a byte (:mod:`evoc.quantization`). Each query is folded once into int8
weights (:func:`evoc.quantization.integer_dot_query`) so that a candidate's
code distance ``offset + scale * <w, c>`` (an integer dot product,
:mod:`evoc.integer_dot`) approximates ``1 - cos``. The graph search keeps the
best ``candidate_width`` candidates by code distance; the best
``rerank_width`` of those are then scored with EVoC's exact distance (in output
units), and the best ``k`` are sorted and mapped to the original training
order, all in one compiled call, compiled once and cached on disk like the
exact search in :mod:`evoc.search.cached_search`.

"rsq8" / "rsq4" code the rows after a randomized Hadamard rotation (see
``rotation_signs``), for data whose variance sits in a few features.

Float data is coded directly. For int8 data the codes are of its normalised
float rows (``x * inv_norm``) and the query side uses the normalised float
query (the array that descends the search tree); reranking uses the exact int8
cosine. SQ8 codes of int8 data would carry no less information than the data
itself, so only SQ4 is offered there. Bit-packed data has no quantized search.

The code search uses the same ``epsilon`` bound as the exact search, on code
distances (``1 - cos`` units, with a minimum distance of 0, as upstream);
``candidate_width`` is the main accuracy control.
"""
import functools
from collections import namedtuple

import numba
import numpy as np
from numba import types

from .._numba_flags import FASTMATH_FLAGS
from ..integer_dot import (
    CODE_ALIGNMENT,
    MAX_CODE_BYTES,
    aligned_empty,
    dot4_u4,
    dot4_u8,
    dot_u4,
    dot_u8,
    prefetch_row,
)
from ..quantization import (
    _code_statistics,
    _column_ranges,
    _safe_scales,
    _encode_sq4,
    _encode_sq8,
    code_layout_scales,
    fit_scalar_quantizer,
    integer_dot_query,
)
from ._pynnd_utils import check_and_mark_visited, simple_heap_push, tau_rand_int
from .cached_search import (
    SEED_CAPACITY,
    _array,
    _distance_bound,
    _finish_row,
    _grow_seeds,
    _query_inv_norm,
    _seed_pop,
    _seed_push,
    _tree_leaf,
)
from .kernels import distance_to, four_distances_to

# "rsq8" / "rsq4" code the rows after a randomized Hadamard rotation (see
# rotation_signs)
QUANTIZATION_MODES = ("sq8", "sq4", "rsq8", "rsq4")
QUANTIZATION_BITS = {"sq8": 8, "sq4": 4, "rsq8": 8, "rsq4": 4}
ROTATED_MODES = ("rsq8", "rsq4")

# Each feature's code range runs between these quantiles of the data (None: its
# full range), by code bits, as in PyNNDescent 0.8: sixteen 4-bit levels are
# too few to spend on rare outliers.
CLIP_QUANTILES = {8: None, 4: 0.003}

SearchCodes = namedtuple(
    "SearchCodes", ["bits", "codes", "offsets", "scales", "means", "signs"]
)
NO_ROTATION = np.zeros(0, dtype=np.float32)

_ENCODE_BLOCK = 65536


QUANTIZER_SAMPLE = 100_000


# --------------------------------------------------------------------------
# Randomized Hadamard rotation
# --------------------------------------------------------------------------
#
# Per-feature codes spend the same number of levels on every feature. When a
# few features carry most of the variance (PCA output, for instance) their
# coarse steps dominate the code distance error. Rotating the rows first,
# ``y = H D x / sqrt(m)`` (x zero-padded to m, a power of two; D random signs;
# H the Walsh-Hadamard matrix), spreads every feature's variance over all m
# coordinates while keeping dot products, so the code distance still
# approximates 1 - cos. Queries are rotated once, in O(m log m).


def rotation_signs(n_features, seed):
    """Random +-1 signs of the rotation, padded length a power of two."""
    m = 1
    while m < n_features:
        m *= 2
    rng = np.random.default_rng(seed)
    return np.where(rng.random(m) < 0.5, -1.0, 1.0).astype(np.float32)


@numba.njit(inline="always", fastmath=FASTMATH_FLAGS)
def _fwht(x):
    """In-place unnormalised Walsh-Hadamard transform (length a power of two)."""
    n = x.shape[0]
    h = 1
    while h < n:
        for i in range(0, n, 2 * h):
            for j in range(i, i + h):
                a = x[j]
                b = x[j + h]
                x[j] = a + b
                x[j + h] = a - b
        h *= 2


@numba.njit(inline="always", fastmath=FASTMATH_FLAGS)
def rotate_row(row, signs, out):
    """``out = H D pad(row) / sqrt(m)`` with ``m = signs.shape[0]``."""
    n = row.shape[0]
    m = signs.shape[0]
    for t in range(n):
        out[t] = row[t] * signs[t]
    for t in range(n, m):
        out[t] = np.float32(0.0)
    _fwht(out)
    scale = np.float32(1.0) / np.sqrt(np.float32(m))
    for t in range(m):
        out[t] *= scale


@numba.njit(parallel=True, fastmath=FASTMATH_FLAGS, cache=True)
def _rotate_rows(rows, signs):
    out = np.empty((rows.shape[0], signs.shape[0]), dtype=np.float32)
    for i in numba.prange(rows.shape[0]):
        rotate_row(rows[i], signs, out[i])
    return out


def _coded_rows(rows, signs):
    """The float rows the codes are of: ``rows`` (normalised float32), rotated
    when ``signs`` is not empty."""
    if signs.shape[0] == 0:
        return rows
    return _rotate_rows(np.ascontiguousarray(rows, dtype=np.float32), signs)


def fit_search_quantizer(data, inv_norms, bits, seed=0, signs=NO_ROTATION):
    """``(offsets, scales, signs)`` for ``bits``-bit codes of the normalised
    (and, with ``signs``, rotated) rows of ``data`` (normalised float32, or
    int8 with inverse norms ``inv_norms``).

    Without clipping (8 bits) the ranges are the full ranges of the rows; with
    clipping they are quantiles of a sample of ``QUANTIZER_SAMPLE`` rows
    (drawn with ``seed``), as :func:`evoc.quantization.fit_scalar_quantizer`
    samples them.
    """
    clip = CLIP_QUANTILES[bits]
    n = data.shape[0]
    if clip is None:
        if inv_norms.shape[0] == 0 and signs.shape[0] == 0:
            offsets, scales = fit_scalar_quantizer(data, bits)
            return offsets, scales, signs
        lo = hi = None
        for start in range(0, n, _ENCODE_BLOCK):
            block = _coded_rows(
                _normalised_block(data, inv_norms, start, min(n, start + _ENCODE_BLOCK)),
                signs,
            )
            block_lo, block_hi = _column_ranges(block)
            lo = block_lo if lo is None else np.minimum(lo, block_lo)
            hi = block_hi if hi is None else np.maximum(hi, block_hi)
        return lo.astype(np.float32), _safe_scales(lo, hi, (1 << bits) - 1), signs
    if n > QUANTIZER_SAMPLE:
        rows = np.sort(
            np.random.default_rng(seed).choice(n, QUANTIZER_SAMPLE, replace=False)
        )
    else:
        rows = np.arange(n)
    sample = _coded_rows(_normalised_rows(data, inv_norms, rows), signs)
    offsets, scales = fit_scalar_quantizer(sample, bits, clip_quantile=clip)
    return offsets, scales, signs


def _normalised_block(data, inv_norms, start, end):
    """Rows ``start:end`` of ``data`` as L2-normalised float32."""
    if inv_norms.shape[0] == 0:
        return np.ascontiguousarray(data[start:end], dtype=np.float32)
    block = data[start:end].astype(np.float32)
    block *= inv_norms[start:end, None]
    return block


def _normalised_rows(data, inv_norms, rows):
    out = np.ascontiguousarray(data[rows], dtype=np.float32)
    if inv_norms.shape[0] > 0:
        out *= inv_norms[rows, None]
    return out


def encode_search_codes(data, inv_norms, bits, quantizer):
    """:class:`SearchCodes` of the (normalised, maybe rotated) rows of ``data``.

    ``data`` is the index's stored data (normalised float32, or int8 with its
    inverse norms ``inv_norms``); ``quantizer`` is ``(offsets, scales,
    signs)`` from :func:`fit_search_quantizer`. Rows are zero-padded to whole
    ``CODE_ALIGNMENT``-byte chunks and start on an aligned boundary, as the
    integer dot kernels need; rows are converted a block at a time.
    """
    offsets, scales, signs = quantizer
    n = data.shape[0]
    dim = offsets.shape[0]
    n_bytes = dim if bits == 8 else (dim + 1) // 2
    if n_bytes > MAX_CODE_BYTES:
        raise ValueError(
            f"Too many features ({dim}) for {bits}-bit codes (at most "
            f"{MAX_CODE_BYTES} code bytes per row)"
        )
    width = -(-n_bytes // CODE_ALIGNMENT) * CODE_ALIGNMENT
    codes = aligned_empty((n, width), np.uint8)
    codes[:, n_bytes:] = 0
    inv_scales = (np.float32(1.0) / scales).astype(np.float32)
    encoder = _encode_sq8 if bits == 8 else _encode_sq4
    for start in range(0, n, _ENCODE_BLOCK):
        end = min(n, start + _ENCODE_BLOCK)
        rows = _coded_rows(_normalised_block(data, inv_norms, start, end), signs)
        encoder(rows, offsets, inv_scales, codes[start:end])
    layout = code_layout_scales(scales, bits, width)
    means, _ = _code_statistics(codes, layout, False)
    return SearchCodes(bits, codes, offsets, scales, means, signs)


# --------------------------------------------------------------------------
# Choosing the codes ("auto")
# --------------------------------------------------------------------------

# "auto" uses SQ4 codes when their relative error on k-NN graph edges (see
# choose_quantization) is at most this, and SQ8 codes otherwise. Measured
# (median over 2,000 points): MNIST 0.065, CIFAR-100 CLIP 0.050, DBpedia
# MiniLM 0.056, where SQ4 search matched or beat SQ8; Fashion-MNIST 0.17 and
# Tabula Muris PCA-512 0.24 / 0.52, where SQ8 was faster at equal recall (and
# SQ4 on the PCA sets could not reach SQ8's recall).
SQ4_MAX_RELATIVE_ERROR = 0.1
FIDELITY_SAMPLE = 2000


@numba.njit(parallel=True, fastmath=FASTMATH_FLAGS, cache=True)
def _edge_relative_errors(rows, codes, offsets, scales, means, bits, sample, neighbours):
    """Per sampled point, the RMS error of its code distances to its graph
    neighbours (each point's mean error removed: a per-query constant does not
    change the order), relative to the spread of their exact ``1 - cos``
    distances; NaN where the neighbours are all equally far.

    ``rows`` holds the normalised float rows, ``codes`` their codes, both
    indexed by position in ``sample`` and ``neighbours`` (positions in
    ``rows``)."""
    n, k = neighbours.shape
    result = np.empty(n, dtype=np.float64)
    for i in numba.prange(n):
        weights = np.empty(means.shape, dtype=np.int8)
        offset, scale = integer_dot_query(rows[sample[i]], bits, offsets, scales, means, weights)
        errors = np.empty(k, dtype=np.float64)
        lo = np.inf
        hi = -np.inf
        for j in range(k):
            other = neighbours[i, j]
            dot = np.float32(0.0)
            for t in range(rows.shape[1]):
                dot += rows[sample[i], t] * rows[other, t]
            exact = 1.0 - dot
            lo = min(lo, exact)
            hi = max(hi, exact)
            if bits == 8:
                code = offset + scale * np.float32(dot_u8(codes, other, weights))
            else:
                code = offset + scale * np.float32(dot_u4(codes, other, weights))
            errors[j] = code - exact
        if hi - lo <= 0.0:
            result[i] = np.nan
            continue
        mean = errors.mean()
        total = 0.0
        for j in range(k):
            total += (errors[j] - mean) ** 2
        result[i] = np.sqrt(total / k) / (hi - lo)
    return result


def code_relative_error(data, inv_norms, neighbours, bits, quantizer, seed=0):
    """Median relative error of ``bits``-bit code distances on k-NN graph
    edges, over a sample of ``FIDELITY_SAMPLE`` points (see
    :func:`_edge_relative_errors`). ``neighbours`` are the k-NN graph's rows
    (self excluded, -1 for missing); ``quantizer`` is ``(offsets, scales,
    signs)``."""
    n = data.shape[0]
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(n, min(n, FIDELITY_SAMPLE), replace=False))
    neighbours = neighbours[sample]
    keep = np.all(neighbours >= 0, axis=1)
    sample, neighbours = sample[keep], neighbours[keep]
    if sample.shape[0] == 0 or neighbours.shape[1] < 2:
        return 0.0
    # Encode only the points involved, renumbered
    involved, positions = np.unique(
        np.concatenate([sample, neighbours.ravel()]), return_inverse=True
    )
    offsets, scales, signs = quantizer
    # Rotation keeps dot products, so the rotated rows give the exact
    # distances too
    rows = _coded_rows(_normalised_rows(data, inv_norms, involved), signs)
    codes = encode_search_codes(
        rows, np.zeros(0, np.float32), bits, (offsets, scales, NO_ROTATION)
    )
    local_sample = positions[: sample.shape[0]].astype(np.int64)
    local_neighbours = positions[sample.shape[0]:].reshape(neighbours.shape).astype(np.int64)
    errors = _edge_relative_errors(
        rows, codes.codes, offsets, scales, codes.means, bits, local_sample,
        local_neighbours,
    )
    errors = errors[np.isfinite(errors)]
    return float(np.median(errors)) if errors.shape[0] else 0.0


def choose_quantization(data, inv_norms, neighbours, seed=0):
    """``(mode, quantizer, sq4_error)`` for ``quantization="auto"``: SQ4 when
    the relative error of SQ4 code distances on the k-NN graph's edges
    (:func:`code_relative_error`) is at most ``SQ4_MAX_RELATIVE_ERROR``, else
    SQ8. ``quantizer`` is the chosen mode's ``(offsets, scales, signs)``.

    Rotated codes ("rsq4"/"rsq8") are not chosen: on the Tabula Muris PCA
    sets rotation brought SQ4 to SQ8's recall but not past SQ8's speed (M2
    Max), and on unrotated-friendly data the padding to a power of two and
    the per-query transform cost time.
    """
    quantizer = fit_search_quantizer(data, inv_norms, 4, seed)
    error = code_relative_error(data, inv_norms, neighbours, 4, quantizer, seed)
    if error <= SQ4_MAX_RELATIVE_ERROR:
        return "sq4", quantizer, error
    return "sq8", fit_search_quantizer(data, inv_norms, 8, seed), error


# --------------------------------------------------------------------------
# Code distances
# --------------------------------------------------------------------------


@numba.njit(inline="always", fastmath=FASTMATH_FLAGS)
def _code_distance(bits, codes, candidate, weights, offset, scale):
    """Code distance (``~ 1 - cos``) of ``codes[candidate]`` to the folded query."""
    if bits == 8:
        dot = dot_u8(codes, candidate, weights)
    else:
        dot = dot_u4(codes, candidate, weights)
    return offset + scale * np.float32(dot)


@numba.njit(inline="always", fastmath=FASTMATH_FLAGS)
def _four_code_distances(bits, codes, pending, r, weights, offset, scale, out):
    p0 = pending[r]
    p1 = pending[r + 1]
    p2 = pending[r + 2]
    p3 = pending[r + 3]
    if bits == 8:
        s0, s1, s2, s3 = dot4_u8(codes, p0, p1, p2, p3, weights)
    else:
        s0, s1, s2, s3 = dot4_u4(codes, p0, p1, p2, p3, weights)
    out[0] = offset + scale * np.float32(s0)
    out[1] = offset + scale * np.float32(s1)
    out[2] = offset + scale * np.float32(s2)
    out[3] = offset + scale * np.float32(s3)


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------


@numba.njit(
    inline="always",
    fastmath=FASTMATH_FLAGS,
    locals={
        "candidate": types.int32,
        "vertex": types.int32,
        "d": types.float32,
        "d_vertex": types.float32,
        "distance_bound": types.float32,
    },
)
def _search_codes(
    bits, weights, offset, scale, tree_current_query, heap_priorities, heap_indices,
    k, epsilon, visited, rng_state, codes, adjacency, tree_hyperplanes, tree_offsets,
    tree_children, tree_indices, n_neighbors, code_prefetch_lines, adjacency_lines,
    pending, pending_d,
):
    """The exact search's graph search (``cached_search._search_one``), scoring
    candidates by code distance into a heap of width ``k``."""
    seed_d = np.empty(SEED_CAPACITY, dtype=np.float32)
    seed_i = np.empty(SEED_CAPACITY, dtype=np.int32)
    n_seeds = 0
    n_points = codes.shape[0]

    n_initial_points = 0
    leaf_start, leaf_end = _tree_leaf(
        tree_current_query, tree_hyperplanes, tree_offsets, tree_children, rng_state
    )
    for j in range(leaf_start, leaf_end):
        candidate = tree_indices[j]
        if check_and_mark_visited(visited, candidate) == 0:
            d = _code_distance(bits, codes, candidate, weights, offset, scale)
            simple_heap_push(heap_priorities, heap_indices, d, candidate)
            if n_seeds == seed_d.shape[0]:
                seed_d, seed_i = _grow_seeds(seed_d, seed_i, n_seeds, n_seeds + 1)
            n_seeds = _seed_push(seed_d, seed_i, n_seeds, d, candidate)
            n_initial_points += 1

    n_random_samples = min(k, n_neighbors) - n_initial_points
    if n_random_samples > 0:
        for j in range(n_random_samples):
            candidate = np.int32(np.abs(tau_rand_int(rng_state)) % n_points)
            if check_and_mark_visited(visited, candidate) == 0:
                d = _code_distance(bits, codes, candidate, weights, offset, scale)
                simple_heap_push(heap_priorities, heap_indices, d, candidate)
                if n_seeds == seed_d.shape[0]:
                    seed_d, seed_i = _grow_seeds(seed_d, seed_i, n_seeds, n_seeds + 1)
                n_seeds = _seed_push(seed_d, seed_i, n_seeds, d, candidate)

    if n_seeds == 0:
        return

    min_distance = np.float32(0.0)
    distance_bound = _distance_bound(heap_priorities, heap_indices, epsilon, min_distance)
    d_vertex = seed_d[0]
    vertex = seed_i[0]
    n_seeds = _seed_pop(seed_d, seed_i, n_seeds)

    while d_vertex < distance_bound:
        if n_seeds + adjacency.shape[1] > seed_d.shape[0]:
            seed_d, seed_i = _grow_seeds(
                seed_d, seed_i, n_seeds, n_seeds + adjacency.shape[1]
            )
        if adjacency_lines > 0 and n_seeds > 0:
            prefetch_row(adjacency, seed_i[0], adjacency_lines)
        n_pending = 0
        row = adjacency[vertex]
        for j in range(row.shape[0]):
            candidate = row[j]
            if candidate < 0:
                break
            if check_and_mark_visited(visited, candidate) == 0:
                pending[n_pending] = candidate
                n_pending += 1
                if code_prefetch_lines > 0:
                    prefetch_row(codes, candidate, code_prefetch_lines)

        r = 0
        while r + 4 <= n_pending:
            _four_code_distances(bits, codes, pending, r, weights, offset, scale, pending_d)
            for s in range(4):
                d = pending_d[s]
                if d < distance_bound:
                    candidate = pending[r + s]
                    simple_heap_push(heap_priorities, heap_indices, d, candidate)
                    n_seeds = _seed_push(seed_d, seed_i, n_seeds, d, candidate)
                    distance_bound = _distance_bound(
                        heap_priorities, heap_indices, epsilon, min_distance
                    )
            r += 4
        while r < n_pending:
            candidate = pending[r]
            d = _code_distance(bits, codes, candidate, weights, offset, scale)
            if d < distance_bound:
                simple_heap_push(heap_priorities, heap_indices, d, candidate)
                n_seeds = _seed_push(seed_d, seed_i, n_seeds, d, candidate)
                distance_bound = _distance_bound(
                    heap_priorities, heap_indices, epsilon, min_distance
                )
            r += 1

        if n_seeds == 0:
            break
        d_vertex = seed_d[0]
        vertex = seed_i[0]
        n_seeds = _seed_pop(seed_d, seed_i, n_seeds)


@numba.njit(inline="always", fastmath=FASTMATH_FLAGS)
def _rerank(
    query, query_inv_norm, candidates, n_rerank, data, inv_norms, out_priorities,
    out_indices, prefetch_lines, pending_d,
):
    """Exact (output-unit) distances of ``candidates[:n_rerank]`` (all valid),
    kept in the k-heap ``out_priorities/out_indices``."""
    if prefetch_lines > 0:
        for j in range(n_rerank):
            prefetch_row(data, candidates[j], prefetch_lines)
    r = 0
    while r + 4 <= n_rerank:
        four_distances_to(query, query_inv_norm, data, inv_norms, candidates, r, pending_d)
        for s in range(4):
            simple_heap_push(out_priorities, out_indices, pending_d[s], candidates[r + s])
        r += 4
    while r < n_rerank:
        c = candidates[r]
        d = np.float32(distance_to(query, query_inv_norm, data, inv_norms, c))
        simple_heap_push(out_priorities, out_indices, d, c)
        r += 1


@numba.njit(inline="always", fastmath=FASTMATH_FLAGS)
def _search_quantized_one(
    index, bits, query, tree_query, query_inv_norm, out_indices, out_priorities,
    cand_indices, cand_priorities, rerank_width, epsilon, visited, rng_state,
    weights, rotated, pending, pending_d,
):
    """Search one query over the codes, then rerank and finish its result row."""
    cand_priorities[:] = np.inf
    cand_indices[:] = -1
    out_priorities[:] = np.inf
    out_indices[:] = -1
    # The query side of the code distance is the normalised float query (for
    # int8 data, the array that descends the tree), rotated as the codes are
    if index.rotation_signs.shape[0] > 0:
        rotate_row(tree_query, index.rotation_signs, rotated)
        offset, scale = integer_dot_query(
            rotated, bits, index.q_offsets, index.q_scales, index.code_means, weights
        )
    else:
        offset, scale = integer_dot_query(
            tree_query, bits, index.q_offsets, index.q_scales, index.code_means,
            weights,
        )
    n_candidates = cand_indices.shape[0]
    _search_codes(
        bits, weights, offset, scale, tree_query, cand_priorities, cand_indices,
        n_candidates, epsilon, visited, rng_state, index.codes, index.adjacency,
        index.tree_hyperplanes, index.tree_offsets, index.tree_children,
        index.tree_indices, index.n_neighbors, index.code_prefetch_lines,
        index.adjacency_lines, pending, pending_d,
    )
    # Keep the best rerank_width candidates (by code distance), then rerank.
    n_valid = 0
    for j in range(n_candidates):
        if cand_indices[j] >= 0:
            cand_indices[n_valid] = cand_indices[j]
            cand_priorities[n_valid] = cand_priorities[j]
            n_valid += 1
    n_rerank = n_valid
    if rerank_width < n_valid:
        order = np.argsort(cand_priorities[:n_valid], kind="mergesort")
        best = cand_indices[:n_valid][order[:rerank_width]].copy()
        cand_indices[:rerank_width] = best
        n_rerank = rerank_width
    _rerank(
        query, query_inv_norm, cand_indices, n_rerank, index.data, index.inv_norms,
        out_priorities, out_indices, index.prefetch_lines, pending_d,
    )
    _finish_row(out_indices, out_priorities, index.vertex_order)


@numba.njit(inline="always", fastmath=FASTMATH_FLAGS)
def _search_quantized_serial(
    index, query_points, tree_query_points, query_inv_norms, k, candidate_width,
    rerank_width, epsilon, visited, rng_state, bits,
):
    n_queries = query_points.shape[0]
    indices = np.empty((n_queries, k), dtype=np.int32)
    distances = np.empty((n_queries, k), dtype=np.float32)
    cand_indices = np.empty(candidate_width, dtype=np.int32)
    cand_priorities = np.empty(candidate_width, dtype=np.float32)
    weights = np.empty(index.code_means.shape, dtype=np.int8)
    rotated = np.empty(index.rotation_signs.shape[0], dtype=np.float32)
    pending = np.empty(index.adjacency.shape[1] + 4, dtype=np.int32)
    pending_d = np.empty(4, dtype=np.float32)
    internal_rng_state = np.copy(rng_state)
    for i in range(n_queries):
        visited[:] = 0
        _search_quantized_one(
            index, bits, query_points[i], tree_query_points[i],
            _query_inv_norm(query_inv_norms, i), indices[i], distances[i],
            cand_indices, cand_priorities, rerank_width, epsilon, visited,
            internal_rng_state, weights, rotated, pending, pending_d,
        )
    return indices, distances


@numba.njit(inline="always", fastmath=FASTMATH_FLAGS)
def _search_quantized_parallel(
    index, query_points, tree_query_points, query_inv_norms, k, candidate_width,
    rerank_width, epsilon, visited, rng_state, bits,
):
    n_queries = query_points.shape[0]
    indices = np.empty((n_queries, k), dtype=np.int32)
    distances = np.empty((n_queries, k), dtype=np.float32)
    for i in numba.prange(n_queries):
        # Each query needs its own visited set, rng state and buffers in parallel
        visited_nodes = np.zeros_like(visited)
        query_rng_state = np.copy(rng_state)
        query_rng_state[0] += i
        cand_indices = np.empty(candidate_width, dtype=np.int32)
        cand_priorities = np.empty(candidate_width, dtype=np.float32)
        weights = np.empty(index.code_means.shape, dtype=np.int8)
        rotated = np.empty(index.rotation_signs.shape[0], dtype=np.float32)
        pending = np.empty(index.adjacency.shape[1] + 4, dtype=np.int32)
        pending_d = np.empty(4, dtype=np.float32)
        _search_quantized_one(
            index, bits, query_points[i], tree_query_points[i],
            _query_inv_norm(query_inv_norms, i), indices[i], distances[i],
            cand_indices, cand_priorities, rerank_width, epsilon, visited_nodes,
            query_rng_state, weights, rotated, pending, pending_d,
        )
    return indices, distances


# One entry point per (code bits, serial/parallel), each compiled per data
# dtype; arguments after the index struct are in the order SearchIndex.query
# passes them.
@numba.njit(fastmath=FASTMATH_FLAGS, cache=True)
def search_sq8_serial(
    index, query_points, tree_query_points, query_inv_norms, k, candidate_width,
    rerank_width, epsilon, visited, rng_state,
):
    return _search_quantized_serial(
        index, query_points, tree_query_points, query_inv_norms, k, candidate_width,
        rerank_width, epsilon, visited, rng_state, 8,
    )


@numba.njit(fastmath=FASTMATH_FLAGS, cache=True, parallel=True)
def search_sq8_parallel(
    index, query_points, tree_query_points, query_inv_norms, k, candidate_width,
    rerank_width, epsilon, visited, rng_state,
):
    return _search_quantized_parallel(
        index, query_points, tree_query_points, query_inv_norms, k, candidate_width,
        rerank_width, epsilon, visited, rng_state, 8,
    )


@numba.njit(fastmath=FASTMATH_FLAGS, cache=True)
def search_sq4_serial(
    index, query_points, tree_query_points, query_inv_norms, k, candidate_width,
    rerank_width, epsilon, visited, rng_state,
):
    return _search_quantized_serial(
        index, query_points, tree_query_points, query_inv_norms, k, candidate_width,
        rerank_width, epsilon, visited, rng_state, 4,
    )


@numba.njit(fastmath=FASTMATH_FLAGS, cache=True, parallel=True)
def search_sq4_parallel(
    index, query_points, tree_query_points, query_inv_norms, k, candidate_width,
    rerank_width, epsilon, visited, rng_state,
):
    return _search_quantized_parallel(
        index, query_points, tree_query_points, query_inv_norms, k, candidate_width,
        rerank_width, epsilon, visited, rng_state, 4,
    )


_DISPATCH = {
    (8, False): search_sq8_serial,
    (8, True): search_sq8_parallel,
    (4, False): search_sq4_serial,
    (4, True): search_sq4_parallel,
}


def make_quantized_search_function(struct, bits, query_dtype, parallel):
    """Bind an index struct (with codes) to the cached quantized search.

    Returns ``search(query_points, tree_query_points, query_inv_norms, k,
    candidate_width, rerank_width, epsilon, visited, rng_state) -> (indices,
    distances)``, each row nearest first, indices in the original training
    order and distances exact (output units). The tree queries are the
    normalised float32 queries; callers pass C-contiguous arrays of the right
    dtypes (``SearchIndex.query`` does).
    """
    dispatcher = _DISPATCH[(bits, bool(parallel))]
    signature = (
        numba.typeof(struct),
        _array(numba.from_dtype(np.dtype(query_dtype)), 2),
        _array(types.float32, 2),
        _array(types.float32, 1),
        types.int64,
        types.int64,
        types.int64,
        types.float32,
        _array(types.uint8, 1),
        _array(types.int64, 1),
    )
    try:
        dispatcher.compile(signature)
        entry_point = dispatcher.overloads[signature].entry_point
        return functools.partial(entry_point, struct)
    except (AttributeError, KeyError, TypeError):
        pass

    def search(
        query_points, tree_query_points, query_inv_norms, k, candidate_width,
        rerank_width, epsilon, visited, rng_state,
    ):
        return dispatcher(
            struct, query_points, tree_query_points, query_inv_norms, np.int64(k),
            np.int64(candidate_width), np.int64(rerank_width), np.float32(epsilon),
            visited, rng_state,
        )

    return search
