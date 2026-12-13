import numpy as np
import numba
from numba import types
from numba.core import cgutils
from numba.extending import intrinsic

from ._numba_flags import FASTMATH_FLAGS

from tqdm import tqdm

INT32_MIN = np.iinfo(np.int32).min + 1
INT32_MAX = np.iinfo(np.int32).max - 1


def make_epochs_per_sample(weights, n_epochs):
    result = np.full(weights.shape[0], n_epochs, dtype=np.float32)
    n_samples = np.maximum(n_epochs * (weights / weights.max()), 1.0)
    result = float(n_epochs) / np.float32(n_samples)
    return result


@numba.njit(
    "f4(f4[::1],f4[::1])",
    fastmath=FASTMATH_FLAGS,
    cache=True,
    locals={
        "result": numba.types.float32,
        "diff": numba.types.float32,
        "dim": numba.types.intp,
        "i": numba.types.intp,
    },
)
def rdist(x, y):
    result = 0.0
    dim = x.shape[0]
    for i in range(dim):
        diff = x[i] - y[i]
        result += diff * diff

    return result


@numba.njit(inline="always")
def clip(val, lo, hi):
    if val > hi:
        return hi
    elif val < lo:
        return lo
    else:
        return val


@numba.njit(
    "void(f4[:,::1],u4[::1],u4[::1],u4,f4[::1],u4,u4,f4,f4[::1],f4[::1],f4[::1],i8,f4,i8[::1])",
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    cache=True,
    locals={
        "i": numba.uint32,
        "j": numba.uint32,
        "k": numba.uint32,
        "edge_id": numba.intp,
        "di": numba.intp,
        "p": numba.intp,
        "n_neg_samples": numba.intp,
        "dist_squared": numba.float32,
        "grad_coeff": numba.float32,
        "current": numba.float32[::1],
        "other": numba.float32[::1],
    },
)
def node_embedding_epoch(
    embedding,
    head,
    tail,
    n_vertices,
    epochs_per_sample,
    rng_state,
    dim,
    alpha,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
    noise_level,
    edge_ids,
):
    for i in numba.prange(epochs_per_sample.shape[0]):
        if epoch_of_next_sample[i] <= n:
            j = head[i]
            k = tail[i]

            current = embedding[j]
            other = embedding[k]

            dist_squared = rdist(current, other)

            if dist_squared > 0.0:
                dist = np.sqrt(dist_squared)
                grad_coeff = (-2.0 * noise_level * dist - 2.0) / (
                    2.0 * dist_squared - 0.5 * dist + 1.0
                )

                for di in range(dim):
                    grad_d = grad_coeff * (current[di] - other[di])

                    current[di] += grad_d * alpha
                    other[di] += -grad_d * alpha

            epoch_of_next_sample[i] += epochs_per_sample[i]
            n_neg_samples = int(
                (n - epoch_of_next_negative_sample[i]) / epochs_per_negative_sample[i]
            )

            # Negative samples hash the edge's index in the unpruned graph
            edge_id = edge_ids[i]
            for p in range(n_neg_samples):
                k = ((n + p) * edge_id * rng_state) % n_vertices
                other = embedding[k]
                dist_squared = rdist(current, other)

                if dist_squared > 1e-2:
                    grad_coeff = 4.0 / ((1.0 + 0.25 * dist_squared) * dist_squared)

                    for di in range(dim):
                        grad_d = clip(grad_coeff * (current[di] - other[di]), -4, 4)
                        current[di] += grad_d * alpha

            epoch_of_next_negative_sample[i] += (
                n_neg_samples * epochs_per_negative_sample[i]
            )


@numba.njit(
    "void(f4[:, ::1], u4[::1], u4[::1], u4, f4[::1], u4, u4, f4, f4[::1], f4[::1], f4[::1], i8, f4, f4, f4[:, ::1], u4[::1], i8[::1], u4)",
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    cache=True,
    locals={
        "updates": numba.types.float32[:, ::1],
        "from_node": numba.types.intp,
        "to_node": numba.types.intp,
        "raw_index": numba.types.intp,
        "edge_id": numba.types.intp,
        "dist_squared": numba.types.float32,
        "dist": numba.types.float32,
        "grad_coeff": numba.types.float32,
        "grad_d": numba.types.float32,
        "current": numba.types.float32[::1],
        "other": numba.types.float32[::1],
        "block_start": numba.types.intp,
        "block_end": numba.types.intp,
        "node_idx": numba.types.intp,
        "d": numba.types.intp,
        "p": numba.types.intp,
        "n_neg_samples": numba.types.intp,
    },
)
def node_embedding_epoch_repr(
    embedding,
    csr_indptr,
    csr_indices,
    n_vertices,
    epochs_per_sample,
    rng_state,
    dim,
    alpha,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
    noise_level,
    gamma,
    updates,
    node_order,
    edge_ids,
    block_size=4096,
):
    for block_start in range(0, n_vertices, block_size):
        block_end = min(block_start + block_size, n_vertices)
        for node_idx in numba.prange(block_start, block_end):
            from_node = node_order[node_idx]
            current = embedding[from_node]

            for raw_index in range(csr_indptr[from_node], csr_indptr[from_node + 1]):
                if epoch_of_next_sample[raw_index] <= n:
                    to_node = csr_indices[raw_index]
                    other = embedding[to_node]

                    dist_squared = rdist(current, other)

                    if dist_squared > 0.0:
                        dist = np.sqrt(dist_squared)
                        grad_coeff = (-2.0 * noise_level * dist - 2.0) / (
                            2.0 * dist_squared - 0.5 * dist + 1.0
                        )
                        for d in range(dim):
                            grad_d = grad_coeff * (current[d] - other[d])
                            updates[from_node, d] += grad_d * alpha

                    epoch_of_next_sample[raw_index] += epochs_per_sample[raw_index]

                    n_neg_samples = int(
                        (n - epoch_of_next_negative_sample[raw_index])
                        / epochs_per_negative_sample[raw_index]
                    )

                    # Negative samples hash the edge's index in the unpruned graph
                    edge_id = edge_ids[raw_index]
                    for p in range(n_neg_samples):
                        to_node = node_order[
                            (edge_id * (n + p + 1) * rng_state) % n_vertices
                        ]
                        other = embedding[to_node]

                        dist_squared = rdist(current, other)

                        if dist_squared > 1e-2:
                            grad_coeff = (
                                gamma
                                * 4.0
                                / ((1.0 + 0.25 * dist_squared) * dist_squared)
                            )
                            # grad_coeff /= n_neg_samples

                            if grad_coeff > 0.0:
                                for d in range(dim):
                                    grad_d = clip(
                                        grad_coeff * (current[d] - other[d]), -4, 4
                                    )
                                    updates[from_node, d] += grad_d * alpha

                    epoch_of_next_negative_sample[raw_index] += (
                        n_neg_samples * epochs_per_negative_sample[raw_index]
                    )

        for node_idx in numba.prange(block_start, block_end):
            from_node = node_order[node_idx]
            for d in range(dim):
                embedding[from_node, d] += updates[from_node, d]


@intrinsic
def _atomic_fetch_add(typingctx, counter, value):
    """Atomically add ``value`` to ``counter[0]`` and return its old value
    (UMAP 4bb3590)."""
    if not (
        isinstance(counter, types.Array)
        and counter.ndim == 1
        and counter.dtype == types.int64
    ):
        return None
    signature = types.int64(counter, types.int64)

    def codegen(context, builder, sig, args):
        array = context.make_array(sig.args[0])(context, builder, args[0])
        pointer = cgutils.get_item_pointer(
            context, builder, sig.args[0], array, [context.get_constant(types.intp, 0)]
        )
        return builder.atomic_rmw("add", pointer, args[1], "monotonic")

    return signature, codegen


# Rows per dynamically scheduled chunk of a single-block epoch, and whether
# single-block (Adam) epochs use dynamic scheduling
SOURCE_CHUNK = 64
DYNAMIC_SCHEDULING = True


# ---------------------------------------------------------------------------
# Optional layout machinery ported from UMAP 0.6 / master: Adam, a tanh soft
# cap on the repulsive gradient, radial lookup tables and hard-negative mining.
# None of it runs with the default options.

OPTIMIZERS = ("momentum", "legacy_hogwild", "adam")
GRADIENT_CAPS = ("clip", "tanh")
INIT_RESCALE_METHODS = (None, "isotropic")
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.99
ADAM_EPSILON = 1e-4
# Largest per-sample repulsive step of the tanh cap: min(gamma, TANH_CAP)
TANH_CAP = 16.0
# Lookup tables cover float32 exponents [87, 147), i.e. d^2 in [2^-40, 2^20),
# with 2^LOOKUP_BITS linear-interpolation bins per octave
LOOKUP_BITS = 9
LOOKUP_MIN_EXPONENT = 87
LOOKUP_MAX_EXPONENT = 147
# The Adam kernel's tables: float32 with 2^7 bins per octave (31 KB each
# instead of 246 KB, within 1e-4 of the direct values)
ADAM_LOOKUP_BITS = 7
MIN_NEGATIVE_SELECTION_RANGE = 200
# Below this size, waking numba threads costs more than a serial np.argsort
PARALLEL_ARGSORT_MIN_SIZE = 32_768
# Equivalent UMAP kernel parameters for EVoC's repulsion 4 / ((1 + d^2/4) d^2),
# used by the initialization target radius (an approximation: the fitted
# constants below come from UMAP's kernel)
EVOC_KERNEL_A = 0.25
EVOC_KERNEL_B = 1.0


@numba.njit(inline="always", fastmath=FASTMATH_FLAGS)
def attraction_coefficient(dist_squared, noise_level):
    """EVoC's attractive gradient coefficient (multiplies current - other)."""
    dist = np.sqrt(dist_squared)
    return (-2.0 * noise_level * dist - 2.0) / (2.0 * dist_squared - 0.5 * dist + 1.0)


@numba.njit(inline="always", fastmath=FASTMATH_FLAGS)
def tanh_repulsion_coefficient(dist_squared, gamma, scale):
    """Coefficient c, with update c * (current - other), of EVoC's repulsive
    gradient g (regularised by 0.001 + d^2 instead of a cutoff) after the soft
    cap g -> min(gamma, 16) * tanh(|g| / gamma) * g / |g|. Needs d^2 > 0."""
    grad_coeff = (
        scale * gamma * 4.0 / ((1.0 + 0.25 * dist_squared) * (0.001 + dist_squared))
    )
    dist = np.sqrt(dist_squared)
    return min(gamma, TANH_CAP) * np.tanh(grad_coeff * dist / gamma) / dist


@numba.njit(cache=True)
def make_repulsion_table(gamma, scale, bits=LOOKUP_BITS):
    """Tabulate ``tanh_repulsion_coefficient`` against d^2 on float32
    exponent / mantissa bins (UMAP's radial lookup, valid in any dimension)."""
    bins = 1 << bits
    n_exponents = LOOKUP_MAX_EXPONENT - LOOKUP_MIN_EXPONENT
    table = np.empty(n_exponents * (bins + 1), dtype=np.float64)
    for exponent in range(LOOKUP_MIN_EXPONENT, LOOKUP_MAX_EXPONENT):
        power = 2.0 ** (exponent - 127)
        for k in range(bins + 1):
            t = power * (1.0 + k / bins)
            index = (exponent - LOOKUP_MIN_EXPONENT) * (bins + 1) + k
            if gamma <= 0.0 or scale <= 0.0:
                table[index] = 0.0
            else:
                c = scale * gamma * 4.0 / ((1.0 + 0.25 * t) * (0.001 + t))
                r = np.sqrt(t)
                table[index] = min(gamma, TANH_CAP) * np.tanh(c * r / gamma) / r
    return table


def make_adam_repulsion_table(negative_sample_scale):
    """The Adam kernel's repulsion table: ``make_repulsion_table`` for
    gamma = 1 in float32 with ``ADAM_LOOKUP_BITS`` bins per octave. The tanh
    cap's argument does not depend on gamma (the coefficient is
    min(gamma, 16) * tanh(4 s r / ((1 + r^2/4)(0.001 + r^2))) / r), so one
    table times min(gamma, 16) serves every epoch of a given scale s."""
    return make_repulsion_table(
        1.0, float(negative_sample_scale), ADAM_LOOKUP_BITS
    ).astype(np.float32)


def make_adam_attraction_table(noise_level):
    """The Adam kernel's attraction table (float32, ``ADAM_LOOKUP_BITS``)."""
    return make_attraction_table(float(noise_level), ADAM_LOOKUP_BITS).astype(
        np.float32
    )


@numba.njit(cache=True)
def make_attraction_table(noise_level, bits=LOOKUP_BITS):
    """Tabulate minus ``attraction_coefficient`` (a positive magnitude) against
    d^2 on the same bins as ``make_repulsion_table``."""
    bins = 1 << bits
    n_exponents = LOOKUP_MAX_EXPONENT - LOOKUP_MIN_EXPONENT
    table = np.empty(n_exponents * (bins + 1), dtype=np.float64)
    for exponent in range(LOOKUP_MIN_EXPONENT, LOOKUP_MAX_EXPONENT):
        power = 2.0 ** (exponent - 127)
        for k in range(bins + 1):
            t = power * (1.0 + k / bins)
            r = np.sqrt(t)
            table[(exponent - LOOKUP_MIN_EXPONENT) * (bins + 1) + k] = (
                2.0 * noise_level * r + 2.0
            ) / (2.0 * t - 0.5 * r + 1.0)
    return table


@numba.njit(inline="always")
def radial_lookup(t, table, bits=LOOKUP_BITS):
    """Linearly interpolated table value at d^2 = t, or -1.0 outside the
    table's range (callers then compute the value directly)."""
    rawbits = np.float32(t).view(np.uint32)
    exponent = (rawbits >> np.uint32(23)) & np.uint32(255)
    if exponent < LOOKUP_MIN_EXPONENT or exponent >= LOOKUP_MAX_EXPONENT:
        return -1.0
    mantissa = rawbits & np.uint32(0x7FFFFF)
    shift = 23 - bits
    k = mantissa >> np.uint32(shift)
    frac = (mantissa & np.uint32((1 << shift) - 1)) * (1.0 / (1 << shift))
    offset = (int(exponent) - LOOKUP_MIN_EXPONENT) * ((1 << bits) + 1) + int(k)
    return table[offset] + frac * (table[offset + 1] - table[offset])


@numba.njit(inline="always")
def get_range_limits(center, range_size, array_length):
    start = center - range_size // 2
    if start < 0:
        start = 0
    elif start + range_size > array_length:
        start = max(0, array_length - range_size)
    return start


@numba.njit(
    fastmath=FASTMATH_FLAGS,
    parallel=True,
    cache=True,
    locals={
        "from_node": numba.types.intp,
        "to_node": numba.types.intp,
        "raw_index": numba.types.intp,
        "node_idx": numba.types.intp,
        "range_start": numba.types.intp,
        "selection": numba.types.uint64,
        "dist_squared": numba.types.float32,
        "grad_coeff": numba.types.float32,
        "n_neg_samples": numba.types.intp,
    },
)
def layout_epoch(
    embedding,
    csr_indptr,
    csr_indices,
    edge_ids,
    epochs_per_sample,
    epochs_per_negative_sample,
    epoch_of_next_negative_sample,
    epoch_of_next_sample,
    n,
    rng_state,
    noise_level,
    gamma,
    alpha,
    updates,
    node_order,
    block_size,
    apply_updates,
    to_node_order,
    source_ranks,
    negative_selection_range,
    negative_sample_scale,
    exclude_graph_neighbors,
    exclusion_indptr,
    exclusion_indices,
    tanh_cap,
    repulsion_table,
    use_repulsion_table,
    attraction_table,
    use_attraction_table,
    attraction_scale,
):
    """One epoch of EVoC's momentum layout with the optional UMAP 0.6 features.

    Rows are processed in blocks of ``node_order``; within a block every row
    reads the embedding as it was at the start of the block and accumulates
    ``alpha`` times its gradient into ``updates``. With ``apply_updates`` the
    block's updates are added to the embedding at the end of the block;
    otherwise the caller applies them. Negative samples are drawn from a
    window of ``negative_selection_range`` rows of ``to_node_order`` around the
    row's rank ``source_ranks[row]`` (the whole of ``to_node_order`` when the
    range is n), and their repulsion is multiplied by ``negative_sample_scale``.
    Adam layouts use ``adam_layout_epoch`` instead.
    """
    n_vertices = embedding.shape[0]
    dim = embedding.shape[1]
    hard_negatives = negative_selection_range < n_vertices
    for block_start in range(0, n_vertices, block_size):
        block_end = min(block_start + block_size, n_vertices)
        for node_idx in numba.prange(block_start, block_end):
            from_node = node_order[node_idx]
            current = embedding[from_node]
            range_start = 0
            if hard_negatives:
                range_start = get_range_limits(
                    source_ranks[from_node], negative_selection_range, n_vertices
                )

            for raw_index in range(csr_indptr[from_node], csr_indptr[from_node + 1]):
                if epoch_of_next_sample[raw_index] <= n:
                    to_node = csr_indices[raw_index]
                    other = embedding[to_node]

                    dist_squared = rdist(current, other)

                    if dist_squared > 0.0:
                        grad_coeff = -1.0
                        if use_attraction_table:
                            grad_coeff = radial_lookup(dist_squared, attraction_table)
                        if grad_coeff < 0.0:
                            grad_coeff = attraction_coefficient(dist_squared, noise_level)
                        else:
                            grad_coeff = -grad_coeff
                        grad_coeff *= attraction_scale
                        for d in range(dim):
                            updates[from_node, d] += (
                                grad_coeff * (current[d] - other[d]) * alpha
                            )

                    epoch_of_next_sample[raw_index] += epochs_per_sample[raw_index]

                    n_neg_samples = int(
                        (n - epoch_of_next_negative_sample[raw_index])
                        / epochs_per_negative_sample[raw_index]
                    )

                    for p in range(n_neg_samples):
                        selection = (
                            np.uint64(edge_ids[raw_index])
                            * np.uint64(n + p + 1)
                            * np.uint64(rng_state)
                        ) % np.uint64(negative_selection_range)
                        to_node = to_node_order[range_start + np.intp(selection)]
                        if exclude_graph_neighbors:
                            if to_node == from_node:
                                continue
                            edge_start = exclusion_indptr[from_node]
                            edge_end = exclusion_indptr[from_node + 1]
                            position = np.searchsorted(
                                exclusion_indices[edge_start:edge_end], to_node
                            )
                            if (
                                position < edge_end - edge_start
                                and exclusion_indices[edge_start + position] == to_node
                            ):
                                continue
                        other = embedding[to_node]

                        dist_squared = rdist(current, other)

                        if tanh_cap:
                            if dist_squared > 0.0:
                                grad_coeff = -1.0
                                if use_repulsion_table:
                                    grad_coeff = radial_lookup(
                                        dist_squared, repulsion_table
                                    )
                                if grad_coeff < 0.0:
                                    grad_coeff = tanh_repulsion_coefficient(
                                        dist_squared, gamma, negative_sample_scale
                                    )
                                for d in range(dim):
                                    updates[from_node, d] += (
                                        grad_coeff * (current[d] - other[d]) * alpha
                                    )
                        elif dist_squared > 1e-2:
                            grad_coeff = (
                                negative_sample_scale
                                * gamma
                                * 4.0
                                / ((1.0 + 0.25 * dist_squared) * dist_squared)
                            )
                            if grad_coeff > 0.0:
                                for d in range(dim):
                                    updates[from_node, d] += (
                                        clip(grad_coeff * (current[d] - other[d]), -4, 4)
                                        * alpha
                                    )

                    epoch_of_next_negative_sample[raw_index] += (
                        n_neg_samples * epochs_per_negative_sample[raw_index]
                    )

        if apply_updates:
            for node_idx in numba.prange(block_start, block_end):
                from_node = node_order[node_idx]
                for d in range(dim):
                    embedding[from_node, d] += updates[from_node, d]


# ---------------------------------------------------------------------------
# The Adam layout's kernel (UMAP's radial-table Adam kernel from its
# layout-rework-speedups2 branch). Its edge schedule is stateless: an edge's
# firings and negative samples follow from the epoch number and its firing
# rate alone, so nothing per edge is written during the layout.

# An edge's firing rate r = 1 / epochs_per_sample in (0, 1], its expected
# firings per epoch, is stored as uint32 fixed point with FIRING_RATE_ONE
# (2^31) meaning one firing every epoch: ceil(r 2^31), so r = 1 is
# representable, and rounding up keeps edges whose firings fall exactly on an
# epoch (epochs_per_sample = 2.5, say) on time. Edges that never fire within
# the layout have rate 0.
FIRING_RATE_BITS = 31
FIRING_RATE_ONE = np.uint64(1 << FIRING_RATE_BITS)


@numba.njit(parallel=True, cache=True)
def _fill_firing_rates(epochs_per_sample, max_epochs_per_sample, firing_rates):
    for k in numba.prange(epochs_per_sample.shape[0]):
        if epochs_per_sample[k] > max_epochs_per_sample:
            firing_rates[k] = 0
        else:
            rate = min(1.0, 1.0 / np.float64(epochs_per_sample[k]))
            firing_rates[k] = np.uint32(np.ceil(rate * 2147483648.0))


def firing_rates_from_epochs(epochs_per_sample, n_epochs):
    """Fixed-point firing rates (see FIRING_RATE_ONE) of edges with the given
    ``epochs_per_sample``; 0 for the edges the stateful schedule never samples
    within ``n_epochs`` epochs (epochs_per_sample > n_epochs - 1)."""
    epochs_per_sample = np.ascontiguousarray(epochs_per_sample)
    firing_rates = np.empty(epochs_per_sample.shape[0], dtype=np.uint32)
    _fill_firing_rates(epochs_per_sample, np.float64(n_epochs - 1), firing_rates)
    return firing_rates


@numba.njit(inline="always")
def edge_fired_count(firing_rate, n):
    """floor(n r): the number of firings of an edge by the end of epoch ``n``."""
    return np.int64(
        (np.uint64(n) * np.uint64(firing_rate)) >> np.uint64(FIRING_RATE_BITS)
    )


FIRING_RATE_MASK = np.uint64((1 << FIRING_RATE_BITS) - 1)


@numba.njit(inline="always")
def edge_fires(firing_rate, n):
    """Whether an edge fires in epoch ``n`` >= 1: floor(n r) steps up, i.e.
    the fractional part of n r is below r, which in fixed point is
    (n firing_rate mod 2^31) < firing_rate. One integer multiply. This
    matches the stateful schedule (fire when epoch_of_next_sample <= n, next
    sample k * epochs_per_sample) up to rounding at exact boundaries."""
    return (
        (np.uint64(n) * np.uint64(firing_rate)) & FIRING_RATE_MASK
    ) < np.uint64(firing_rate)


@numba.njit(inline="always")
def edge_firing(firing_rate, n):
    """The firing count k = floor(n r) if the edge fires in epoch ``n``, else 0."""
    if n < 1 or not edge_fires(firing_rate, n):
        return np.int64(0)
    return edge_fired_count(firing_rate, n)


@numba.njit(inline="always")
def negatives_drawn(fired, negatives_per_firing):
    """Negative samples an edge has drawn by its ``fired``-th firing.

    The stateful schedule draws, at each firing, every negative sample due
    since the last one: one per epochs_per_sample / negatives_per_firing
    epochs, the first due one interval in, and int() of a negative backlog is
    0. Counted at the ideal firing times k * epochs_per_sample this is
    max(floor(k c) - 1, 0) with c = ``negatives_per_firing``. (UMAP writes
    the per-firing count as floor(k c) - floor((k - 1) c), one fewer at the
    first firing, which is the same when c >= 1; EVoC's c = 2/3 would make
    that first count -1.)
    """
    return max(np.int64(np.floor(fired * negatives_per_firing)) - 1, np.int64(0))


@numba.njit(inline="always")
def negatives_for_firing(fired, negatives_per_firing):
    """Negative samples drawn at an edge's ``fired``-th firing (k >= 1):
    ``negatives_drawn(k) - negatives_drawn(k - 1)``, never negative."""
    return negatives_drawn(fired, negatives_per_firing) - negatives_drawn(
        fired - 1, negatives_per_firing
    )


@intrinsic
def prefetch_row(typingctx, data, row):
    """Hint the CPU to fetch the cache line holding ``data[row, 0]`` (a 2-D
    C-contiguous array; float32 rows of up to 16 bytes sit on one 64-byte
    line). Follows pynndescent.utils.prefetch_element (UMAP's _prefetch_row).
    """
    if not (isinstance(data, types.Array) and data.ndim == 2):
        return None

    def codegen(context, builder, sig, args):
        from llvmlite import ir

        array_type = sig.args[0]
        array = context.make_array(array_type)(context, builder, args[0])
        r = context.cast(builder, args[1], sig.args[1], types.intp)
        zero = context.get_constant(types.intp, 0)
        pointer = cgutils.get_item_pointer(
            context, builder, array_type, array, [r, zero], wraparound=False
        )
        byte_pointer = ir.IntType(8).as_pointer()
        int32 = ir.IntType(32)
        prefetch = cgutils.get_or_insert_function(
            builder.module,
            ir.FunctionType(ir.VoidType(), [byte_pointer, int32, int32, int32]),
            "llvm.prefetch.p0",
        )
        # read access, high temporal locality, data cache
        builder.call(
            prefetch,
            [builder.bitcast(pointer, byte_pointer), int32(0), int32(3), int32(1)],
        )
        return context.get_dummy_value()

    return types.void(data, row), codegen


@numba.njit(inline="always")
def splitmix64(x):
    """SplitMix64's output function: a well-mixed 64-bit hash of ``x``."""
    z = x + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


# Weyl step for negative-sample rows: 2^32 / golden ratio. Successive
# multiples are as evenly spread over [0, 2^32) as any sequence can be, so a
# source's negatives cover its window evenly without a random draw each.
WEYL_STEP = np.uint64(0x9E3779B9)
LOW_32_BITS = np.uint64(0xFFFFFFFF)


@numba.njit(inline="always")
def weyl_start(hash_key, from_node, n):
    """Start of a source's Weyl sequence in epoch ``n``: a hash of
    (``hash_key``, source, epoch)."""
    return splitmix64(
        hash_key
        ^ (np.uint64(from_node) * np.uint64(0x9E3779B97F4A7C15))
        ^ (np.uint64(n) * np.uint64(0xD1B54A32D192ED03))
    )


@numba.njit(
    inline="always",
    locals={
        "raw_index": numba.types.intp,
        "to_node": numba.types.intp,
        "range_start": numba.types.intp,
        "n_fired": numba.types.intp,
        "n_neg": numba.types.intp,
        "total": numba.types.int64,
        "x": numba.types.uint64,
        "span": numba.types.uint64,
    },
)
def resolve_source_samples(
    from_node,
    embedding,
    csr_indptr,
    csr_indices,
    firing_rates,
    negatives_per_firing,
    n,
    hash_key,
    to_node_order,
    source_ranks,
    negative_selection_range,
    exclude_graph_neighbors,
    exclusion_indptr,
    exclusion_indices,
    fired_edges,
    positive_rows,
    negative_rows,
):
    """Resolve a source's samples for epoch ``n`` to rows, prefetching each.

    1. Compact the firing edges (``edge_fires``): every edge index is stored
       and the count advances only if the edge fires. Whether an edge fires
       is close to random, so branching on it costs a misprediction per
       firing edge.
    2. Each firing edge's target goes to ``positive_rows``. The source then
       draws the sum over its firings of ``negatives_for_firing`` negative
       samples from one Weyl sequence: x advances by ``WEYL_STEP``
       (mod 2^32) per sample from ``weyl_start(hash_key, source, n)``, and
       the sample is the (x / 2^32) quantile of its window of
       ``to_node_order`` (the whole of it when the range is n). Excluded
       graph neighbours are dropped.

    Rows depend only on the schedule (and the hard-negative order), never on
    positions, so the caller resolves the next source while computing this
    one's forces. Returns (number of positive rows, number of negative rows).
    """
    n_vertices = embedding.shape[0]
    edge_start = csr_indptr[from_node]
    edge_end = csr_indptr[from_node + 1]
    n_fired = 0
    if n >= 1:
        for raw_index in range(edge_start, edge_end):
            fired_edges[n_fired] = raw_index
            n_fired += edge_fires(firing_rates[raw_index], n)

    total = 0
    for j in range(n_fired):
        raw_index = fired_edges[j]
        to_node = csr_indices[raw_index]
        positive_rows[j] = to_node
        prefetch_row(embedding, to_node)
        total += negatives_for_firing(
            edge_fired_count(firing_rates[raw_index], n), negatives_per_firing
        )

    range_start = 0
    if negative_selection_range < n_vertices:
        range_start = get_range_limits(
            source_ranks[from_node], negative_selection_range, n_vertices
        )
    span = np.uint64(negative_selection_range)
    x = weyl_start(hash_key, from_node, n)
    n_neg = 0
    for p in range(total):
        x = (x + WEYL_STEP) & LOW_32_BITS
        to_node = to_node_order[range_start + np.intp((x * span) >> np.uint64(32))]
        negative_rows[n_neg] = to_node
        prefetch_row(embedding, to_node)
        keep = True
        if exclude_graph_neighbors:
            if to_node == from_node:
                keep = False
            else:
                exclusion_start = exclusion_indptr[from_node]
                exclusion_end = exclusion_indptr[from_node + 1]
                position = np.searchsorted(
                    exclusion_indices[exclusion_start:exclusion_end], to_node
                )
                if (
                    position < exclusion_end - exclusion_start
                    and exclusion_indices[exclusion_start + position] == to_node
                ):
                    keep = False
        n_neg += keep
    return n_fired, n_neg


@numba.njit(
    fastmath=FASTMATH_FLAGS,
    inline="always",
    locals={
        "dist_squared": numba.types.float32,
        "grad_coeff": numba.types.float32,
    },
)
def source_forces(
    from_node,
    embedding,
    updates,
    n_pos,
    n_neg,
    positive_rows,
    negative_rows,
    noise_level,
    gamma,
    negative_sample_scale,
    attraction_scale,
    tanh_cap,
    repulsion_table,
    use_repulsion_table,
    repulsion_table_scale,
    attraction_table,
    use_attraction_table,
):
    """Add a resolved source's attractive and repulsive gradients to its
    update row (attraction first, then repulsion). The tables have
    ``ADAM_LOOKUP_BITS`` bins per octave; the repulsion table holds the
    coefficient for gamma = 1, which ``repulsion_table_scale`` = min(gamma, 16)
    scales to the epoch's (see ``make_adam_repulsion_table``)."""
    dim = embedding.shape[1]
    current = embedding[from_node]
    for j in range(n_pos):
        other = embedding[positive_rows[j]]
        dist_squared = rdist(current, other)
        if dist_squared > 0.0:
            grad_coeff = -1.0
            if use_attraction_table:
                grad_coeff = radial_lookup(
                    dist_squared, attraction_table, ADAM_LOOKUP_BITS
                )
            if grad_coeff < 0.0:
                grad_coeff = attraction_coefficient(dist_squared, noise_level)
            else:
                grad_coeff = -grad_coeff
            grad_coeff *= attraction_scale
            for d in range(dim):
                updates[from_node, d] += grad_coeff * (current[d] - other[d])
    for j in range(n_neg):
        other = embedding[negative_rows[j]]
        dist_squared = rdist(current, other)
        if tanh_cap:
            if dist_squared > 0.0:
                grad_coeff = -1.0
                if use_repulsion_table:
                    grad_coeff = radial_lookup(
                        dist_squared, repulsion_table, ADAM_LOOKUP_BITS
                    )
                if grad_coeff < 0.0:
                    grad_coeff = tanh_repulsion_coefficient(
                        dist_squared, gamma, negative_sample_scale
                    )
                else:
                    grad_coeff *= repulsion_table_scale
                for d in range(dim):
                    updates[from_node, d] += grad_coeff * (current[d] - other[d])
        elif dist_squared > 1e-2:
            grad_coeff = (
                negative_sample_scale
                * gamma
                * 4.0
                / ((1.0 + 0.25 * dist_squared) * dist_squared)
            )
            if grad_coeff > 0.0:
                for d in range(dim):
                    updates[from_node, d] += clip(
                        grad_coeff * (current[d] - other[d]), -4, 4
                    )


@numba.njit(fastmath=FASTMATH_FLAGS, parallel=True, cache=True)
def adam_layout_epoch(
    embedding,
    csr_indptr,
    csr_indices,
    firing_rates,
    negatives_per_firing,
    n,
    rng_state,
    noise_level,
    gamma,
    updates,
    to_node_order,
    source_ranks,
    negative_selection_range,
    negative_sample_scale,
    exclude_graph_neighbors,
    exclusion_indptr,
    exclusion_indices,
    tanh_cap,
    repulsion_table,
    use_repulsion_table,
    repulsion_table_scale,
    attraction_table,
    use_attraction_table,
    attraction_scale,
    n_workers,
):
    """Accumulate one epoch's raw gradients of the Adam layout into
    ``updates`` (the caller then takes the Adam step).

    ``firing_rates`` holds each edge's fixed-point rate, in the order of
    ``csr_indices``; edge k fires in epoch ``n`` when ``edge_firing`` says so
    and then draws ``negatives_for_firing`` negative samples, with
    ``negatives_per_firing`` = negative_sample_rate / 1.5. Negative samples
    are drawn from a window of ``negative_selection_range`` rows of
    ``to_node_order`` around the row's rank ``source_ranks[row]`` (the whole
    of ``to_node_order`` when the range is n), and their repulsion is
    multiplied by ``negative_sample_scale``; they come from one Weyl
    sequence per source seeded by hashing (``rng_state``, source, epoch).
    Each worker resolves source i + 1's samples to rows
    (``resolve_source_samples``, which prefetches them) before computing
    source i's forces (``source_forces``), so every row has a source's worth
    of work to arrive. Every row reads the embedding as it was at
    the start of the epoch and writes only its own update row, so rows are
    scheduled dynamically over ``n_workers`` workers without changing the
    result.
    """
    n_vertices = embedding.shape[0]
    hash_key = splitmix64(np.uint64(rng_state))
    next_chunk = np.zeros(1, dtype=np.int64)
    # A firing draws at most floor(negatives_per_firing) + 1 negatives
    slots = np.int64(np.floor(negatives_per_firing)) + 1
    for worker in numba.prange(max(1, n_workers)):
        # Two sets of scratch: source i + 1 is resolved into one while source
        # i's forces are computed from the other
        capacity = 64
        fired_edges = np.empty((2, capacity), dtype=np.intp)
        positive_rows = np.empty((2, capacity), dtype=np.intp)
        negative_rows = np.empty((2, capacity * slots), dtype=np.intp)
        counts = np.zeros((2, 2), dtype=np.intp)
        while True:
            chunk_start = _atomic_fetch_add(next_chunk, SOURCE_CHUNK)
            if chunk_start >= n_vertices:
                break
            chunk_end = min(chunk_start + SOURCE_CHUNK, n_vertices)
            largest = 0
            for from_node in range(chunk_start, chunk_end):
                largest = max(largest, csr_indptr[from_node + 1] - csr_indptr[from_node])
            if largest > capacity:
                capacity = 2 * largest
                fired_edges = np.empty((2, capacity), dtype=np.intp)
                positive_rows = np.empty((2, capacity), dtype=np.intp)
                negative_rows = np.empty((2, capacity * slots), dtype=np.intp)
            for from_node in range(chunk_start, chunk_end + 1):
                if from_node < chunk_end:
                    ahead = (from_node - chunk_start) & 1
                    counts[ahead, 0], counts[ahead, 1] = resolve_source_samples(
                        from_node,
                        embedding,
                        csr_indptr,
                        csr_indices,
                        firing_rates,
                        negatives_per_firing,
                        n,
                        hash_key,
                        to_node_order,
                        source_ranks,
                        negative_selection_range,
                        exclude_graph_neighbors,
                        exclusion_indptr,
                        exclusion_indices,
                        fired_edges[ahead],
                        positive_rows[ahead],
                        negative_rows[ahead],
                    )
                if from_node > chunk_start:
                    current = (from_node - 1 - chunk_start) & 1
                    source_forces(
                        from_node - 1,
                        embedding,
                        updates,
                        counts[current, 0],
                        counts[current, 1],
                        positive_rows[current],
                        negative_rows[current],
                        noise_level,
                        gamma,
                        negative_sample_scale,
                        attraction_scale,
                        tanh_cap,
                        repulsion_table,
                        use_repulsion_table,
                        repulsion_table_scale,
                        attraction_table,
                        use_attraction_table,
                    )


@numba.njit(fastmath=FASTMATH_FLAGS, parallel=True, cache=True)
def adam_step(embedding, updates, adam_m, adam_v, alpha, beta1, beta2, n):
    """Apply one Adam step from the raw gradients in ``updates`` and clear
    them. Moments are updated lazily: entries with a zero gradient this epoch
    keep their moments and position (as in UMAP)."""
    bias1 = 1.0 - beta1 ** (n + 1)
    bias2 = 1.0 - beta2 ** (n + 1)
    for i in numba.prange(embedding.shape[0]):
        for d in range(embedding.shape[1]):
            g = updates[i, d]
            if g != 0.0:
                adam_m[i, d] = beta1 * adam_m[i, d] + (1.0 - beta1) * g
                adam_v[i, d] = beta2 * adam_v[i, d] + (1.0 - beta2) * g * g
                m_est = adam_m[i, d] / bias1
                v_est = adam_v[i, d] / bias2
                embedding[i, d] += alpha * m_est / (np.sqrt(v_est) + ADAM_EPSILON)
                updates[i, d] = 0.0


@numba.njit(parallel=True, cache=True)
def _project(embedding, direction):
    # No fastmath: each row's dot product is summed in order, so the result
    # does not depend on the number of threads
    result = np.empty(embedding.shape[0], dtype=np.float64)
    for i in numba.prange(embedding.shape[0]):
        total = 0.0
        for d in range(embedding.shape[1]):
            total += embedding[i, d] * direction[d]
        result[i] = total
    return result


@numba.njit(parallel=True, cache=True)
def _parallel_argsort_if_distinct(values, n_chunks):
    """Argsort ``values`` by sorting ``n_chunks`` chunks in parallel and
    merging (UMAP 74e0b12). Also returns whether the sorted values are strictly
    increasing; only then is the result exactly ``np.argsort(values)``."""
    n_values = values.shape[0]
    chunk_size = (n_values + n_chunks - 1) // n_chunks
    order = np.empty(n_values, dtype=np.int64)
    keys = np.empty(n_values, dtype=values.dtype)
    for chunk in numba.prange(n_chunks):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_values)
        if start < end:
            chunk_order = np.argsort(values[start:end])
            for i in range(end - start):
                order[start + i] = chunk_order[i] + start
                keys[start + i] = values[chunk_order[i] + start]

    order_buffer = np.empty_like(order)
    key_buffer = np.empty_like(keys)
    run_size = chunk_size
    while run_size < n_values:
        n_merges = (n_values + 2 * run_size - 1) // (2 * run_size)
        for merge in numba.prange(n_merges):
            left = merge * 2 * run_size
            middle = min(left + run_size, n_values)
            right = min(left + 2 * run_size, n_values)
            i = left
            j = middle
            k = left
            while i < middle and j < right:
                if keys[j] < keys[i]:
                    order_buffer[k] = order[j]
                    key_buffer[k] = keys[j]
                    j += 1
                else:
                    order_buffer[k] = order[i]
                    key_buffer[k] = keys[i]
                    i += 1
                k += 1
            while i < middle:
                order_buffer[k] = order[i]
                key_buffer[k] = keys[i]
                i += 1
                k += 1
            while j < right:
                order_buffer[k] = order[j]
                key_buffer[k] = keys[j]
                j += 1
                k += 1
        order, order_buffer = order_buffer, order
        keys, key_buffer = key_buffer, keys
        run_size *= 2

    n_not_increasing = 0
    for i in numba.prange(n_values - 1):
        if not keys[i] < keys[i + 1]:
            n_not_increasing += 1
    return order, n_not_increasing == 0


def projection_order_and_source_ranks(embedding, random_state):
    """Order the rows by a random projection of the embedding; ``source_ranks``
    is each row's position in that order. Independent of the thread count."""
    n_vertices, dim = embedding.shape
    direction = random_state.randn(dim)
    direction /= np.linalg.norm(direction)
    projection = _project(embedding, direction)
    all_distinct = False
    n_threads = numba.get_num_threads()
    if n_vertices >= PARALLEL_ARGSORT_MIN_SIZE and n_threads > 1:
        order, all_distinct = _parallel_argsort_if_distinct(projection, n_threads)
    if not all_distinct:
        order = np.argsort(projection).astype(np.int64)
    source_ranks = np.empty(n_vertices, dtype=np.int64)
    source_ranks[order] = np.arange(n_vertices, dtype=np.int64)
    return order, source_ranks


def _repulsion_vectors(delta, distance_squared, gamma, tanh_cap):
    """Repulsive gradient vectors (unit negative-sample scale), numpy version
    of the kernel's, for the force-ratio estimate."""
    if tanh_cap:
        with np.errstate(divide="ignore", invalid="ignore"):
            coefficient = (
                gamma * 4.0 / ((1.0 + 0.25 * distance_squared) * (0.001 + distance_squared))
            )
            norm = coefficient * np.sqrt(distance_squared)
            capped = np.where(
                norm > 0.0,
                min(gamma, TANH_CAP) * np.tanh(norm / gamma) / np.where(norm > 0, norm, 1.0),
                0.0,
            )
        return (coefficient * capped)[..., None] * delta
    with np.errstate(divide="ignore", invalid="ignore"):
        coefficient = np.where(
            distance_squared > 1e-2,
            gamma * 4.0 / ((1.0 + 0.25 * distance_squared) * distance_squared),
            0.0,
        )
    return np.clip(coefficient[..., None] * delta, -4.0, 4.0)


def sample_negative_force_ratio(
    embedding,
    to_node_order,
    csr_indptr,
    csr_indices,
    selection_range,
    gamma,
    tanh_cap,
    random_state,
    n_sources,
    negatives_per_source,
    exclude_graph_neighbors,
):
    """Robust estimate of the ratio of the resultant repulsive force from
    uniform negatives to that from the hard-negative window (UMAP 0.6
    ``_sample_negative_force_ratio`` with EVoC's repulsion)."""
    n_vertices = embedding.shape[0]
    n_sources = min(n_sources, n_vertices)
    source_ranks = random_state.randint(0, n_vertices, size=n_sources)
    sources = to_node_order[source_ranks]
    starts = np.clip(
        source_ranks - selection_range // 2, 0, n_vertices - selection_range
    )
    local_ranks = starts[:, None] + random_state.randint(
        0, selection_range, size=(n_sources, negatives_per_source)
    )
    global_ranks = random_state.randint(
        0, n_vertices, size=(n_sources, negatives_per_source)
    )

    def resultants(candidate_ranks):
        candidates = to_node_order[candidate_ranks]
        delta = (
            embedding[sources, None, :].astype(np.float64)
            - embedding[candidates].astype(np.float64)
        )
        vectors = _repulsion_vectors(delta, np.sum(delta * delta, axis=2), gamma, tanh_cap)
        if exclude_graph_neighbors:
            for source_index, source in enumerate(sources):
                neighbors = csr_indices[csr_indptr[source] : csr_indptr[source + 1]]
                invalid = np.isin(candidates[source_index], neighbors)
                invalid |= candidates[source_index] == source
                vectors[source_index, invalid] = 0.0
        return np.linalg.norm(np.sum(vectors, axis=1), axis=1)

    global_resultants = resultants(global_ranks)
    local_resultants = resultants(local_ranks)
    valid = (global_resultants > 0.0) & (local_resultants > 0.0)
    if not np.any(valid):
        return 1.0
    log_ratios = np.log(global_resultants[valid]) - np.log(local_resultants[valid])
    lower, upper = np.quantile(log_ratios, [0.1, 0.9])
    return float(np.exp(np.mean(np.clip(log_ratios, lower, upper))))


def _umap_adam_alpha_schedule(n_epochs, initial_alpha=1.0, good_initialization=True):
    """UMAP 0.6's Adam learning-rate schedule: a quadratic warm-up from
    ``0.5 * initial_alpha`` (good initialization, n_epochs / 8 epochs) or
    ``2 * initial_alpha`` (n_epochs / 2 epochs) down to 0.1, then a linear
    decay from 0.2 to 0.05."""
    if good_initialization:
        n_warm_up = int(min(100, n_epochs / 8))
        start = 0.5 * initial_alpha
    else:
        n_warm_up = int(min(n_epochs / 2, 100))
        start = 2.0 * initial_alpha
    warm_up = [
        (start - 0.1) * (1.0 - float(n) / float(n_warm_up)) ** 2 + 0.1
        for n in range(n_warm_up)
    ]
    decay = [
        0.15 * (1.0 - float(n - n_warm_up) / float(n_epochs - n_warm_up)) + 0.05
        for n in range(n_warm_up, n_epochs)
    ]
    return np.asarray(warm_up + decay, dtype=np.float64)


def adam_alpha_schedule(n_epochs, adam_alpha=1.0, good_initialization=True):
    """UMAP 0.6's Adam learning-rate schedule (with initial_alpha = 1) times
    ``adam_alpha``: a short quadratic warm-up from 0.5 (good initialization)
    or 2.0 down to 0.1, then a linear decay from 0.2 to 0.05. With 50 epochs
    and a good initialization the warm-up is 6 epochs."""
    return adam_alpha * _umap_adam_alpha_schedule(n_epochs, 1.0, good_initialization)


# Constants of UMAP's budget-aware initialization radius (UMAP 5f813ce,
# ``INIT_TARGET_PARAMS``), fitted on UMAP's Adam layouts
INIT_TARGET_PARAMS = {
    "kappa": 0.85,
    "phi": 0.5,
    "gamma_cap": TANH_CAP,
    "gamma_excess_exponent": 0.378,
    "q": (1.1812, 1.2343),
    "s_exponent": 0.6165,
    "K": (-1.6522, 1.9043, 3.5898),
    "R0": (1.2034, 0.2605, 0.6542),
    "floor": (0.0599, 0.4187),
    "span_per_rms": 3.25,
}


def init_target_radius(
    n_vertices,
    n_components,
    n_epochs,
    repulsion_strength=1.0,
    negative_sample_rate=1.0,
    negative_sample_scale=1.0,
    adam_alpha=1.0,
    good_initialization=True,
):
    """RMS radius for the initialization of an Adam layout (UMAP 5f813ce).

    The larger of ``kappa`` times the radius a small start reaches within the
    epoch budget (the summed Adam step size) and ``phi`` times a large-n floor
    for local structure; repulsion strength above the cap of 16 enlarges it.
    EVoC's kernel is mapped onto UMAP's with a = 0.25, b = 1 and gamma equal
    to ``repulsion_strength``, so this is an approximation for EVoC.
    """
    p = INIT_TARGET_PARAMS
    n_vertices = max(int(n_vertices), 1)
    a, b = EVOC_KERNEL_A, EVOC_KERNEL_B
    lam = a ** (-1.0 / (2.0 * b))
    g = (
        min(float(repulsion_strength), p["gamma_cap"])
        * float(negative_sample_rate)
        / 1.5
        * max(float(negative_sample_scale), 1e-12) ** p["s_exponent"]
    )
    g = max(g, 1e-12)
    travel = (
        float(np.sum(adam_alpha_schedule(int(n_epochs), adam_alpha, good_initialization)))
        if n_epochs > 0
        else 0.0
    )
    q = p["q"][0] + p["q"][1] * b
    k0, k1, k2 = p["K"]
    K = np.exp(k0) * lam**k1 * g / (1.0 + g / np.exp(k2))
    r0, r1, r2 = p["R0"]
    R0 = np.exp(r0) * g**r1 * lam**r2
    ceiling = (R0**q + K * max(travel, 0.0)) ** (1.0 / q)
    c, exponent = p["floor"]
    floor = c * lam * max(2.0 * b - 1.0, 0.0) * n_vertices ** (
        exponent * 2.0 / max(int(n_components), 1)
    )
    radius = max(p["kappa"] * ceiling, p["phi"] * floor, lam)
    if repulsion_strength > p["gamma_cap"]:
        radius *= (float(repulsion_strength) / p["gamma_cap"]) ** p[
            "gamma_excess_exponent"
        ]
    return float(radius)


def rescale_to_radius(embedding, radius):
    """Centre ``embedding`` and scale it isotropically so that its robust RMS
    radius (from each axis's 5-95% span) is ``radius``."""
    result = np.asarray(embedding, dtype=np.float32).copy(order="C")
    result -= np.mean(result, axis=0)
    spread = np.quantile(result, 0.95, axis=0) - np.quantile(result, 0.05, axis=0)
    spread[spread == 0.0] = 1.0
    robust_radius = np.sqrt(np.sum((spread / INIT_TARGET_PARAMS["span_per_rms"]) ** 2))
    result *= np.float32(radius / robust_radius)
    return result


def csr_rows_sorted(indptr, indices):
    """Whether every CSR row has strictly increasing column indices."""
    if indices.shape[0] < 2:
        return True
    increasing = np.diff(indices) > 0
    row_ends = np.asarray(indptr[1:-1], dtype=np.int64) - 1
    row_ends = row_ends[(row_ends >= 0) & (row_ends < increasing.shape[0])]
    increasing[row_ends] = True
    return bool(np.all(increasing))


def resolve_optimizer(optimizer, reproducible_flag):
    """The optimizer to use: ``optimizer`` if given, else 'momentum' when
    ``reproducible_flag`` is set and 'legacy_hogwild' otherwise."""
    if optimizer is None:
        return "momentum" if reproducible_flag else "legacy_hogwild"
    if optimizer not in OPTIMIZERS:
        raise ValueError(
            f"optimizer should be one of {', '.join(map(repr, OPTIMIZERS))} or None, "
            f"not {optimizer!r}"
        )
    return optimizer


def resolve_negative_selection_range(negative_selection_range, n_vertices):
    """Number of candidates in the hard-negative window: a fraction of n for
    values in (0, 1], a count for larger values, at least 200 and at most n.
    None means n (uniform negative sampling)."""
    if negative_selection_range is None:
        return int(n_vertices)
    value = float(negative_selection_range)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(
            "negative_selection_range should be a fraction in (0, 1], a count, or None"
        )
    count = int(round(value * n_vertices)) if value <= 1.0 else int(value)
    return int(min(n_vertices, max(MIN_NEGATIVE_SELECTION_RANGE, count)))


def node_embedding(
    graph,
    n_components,
    n_epochs,
    initial_embedding=None,
    initial_alpha=0.5,
    negative_sample_rate=1.0,
    noise_level=0.5,
    random_state=None,
    reproducible_flag=True,
    verbose=False,
    tqdm_kwds={},
    optimizer=None,
    gradient_cap="clip",
    repulsion_strength=1.0,
    use_lookup_table=None,
    negative_selection_range=None,
    exclude_graph_neighbors=False,
    negative_sample_scale=None,
    negative_scale_adaptation_samples=128,
    adam_alpha=1.0,
    init_rescale=None,
    init_scale_factor=1.0,
    adam_alpha_schedule=None,
    attraction_scale=1.0,
):
    """Learn a low-dimensional embedding of a graph using a UMAP-like algorithm.

    This function performs stochastic gradient descent optimization to learn a
    low-dimensional embedding of graph structure. It uses both positive (connected
    edges) and negative (random) samples to guide the optimization.

    Parameters
    ----------
    graph : scipy.sparse matrix, typically csr_matrix or csc_matrix
        A sparse adjacency matrix representing the graph. The weights in the matrix
        represent connection strengths between nodes.

    n_components : int
        The number of dimensions in the output embedding.

    n_epochs : int
        The number of epochs to train the embedding.

    initial_embedding : array-like of shape (n_vertices, n_components) or None, default=None
        An initial embedding to use as a starting point. If None, a random
        embedding is generated from a normal distribution with scale 0.25.

    initial_alpha : float, default=0.5
        The initial learning rate of the 'momentum' and 'legacy_hogwild'
        optimizers. The learning rate decays linearly over epochs. Adam uses
        ``adam_alpha`` instead.

    negative_sample_rate : float, default=1.0
        The rate at which negative samples are drawn relative to positive samples.
        Controls the ratio of negative to positive updates per epoch.

    noise_level : float, default=0.5
        Controls the strength of noise in the gradient computation. Higher values
        increase the tolerance for larger distances before penalizing in the
        embedding space.

    random_state : RandomState instance or None, default=None
        Random state for reproducibility. If None, uses system randomness.

    reproducible_flag : bool, default=True
        Chooses the optimizer when ``optimizer`` is None: True gives
        'momentum' (deterministic block updates), False 'legacy_hogwild'
        (faster, lock-free parallel updates that depend on thread timing).

    verbose : bool, default=False
        If True, display a progress bar during training.

    tqdm_kwds : dict, default={}
        Additional keyword arguments to pass to tqdm for progress bar customization.

    optimizer : {'momentum', 'legacy_hogwild', 'adam'} or None, default=None
        'momentum' is the deterministic block-synchronous optimizer with a
        decaying update buffer; 'legacy_hogwild' updates both ends of an edge
        in place without synchronisation; 'adam' (from UMAP 0.6) accumulates
        each row's raw gradient over the epoch and takes a per-coordinate Adam
        step (beta1 0.9, beta2 0.99, epsilon 1e-4) with the learning rate
        schedule ``adam_alpha_schedule``. 'momentum' and 'adam' give the same
        result with any number of threads. None follows ``reproducible_flag``.
        Adam uses a fixed-point edge schedule and a per-source negative
        sampling sequence. A fixed seed can therefore give a different
        layout than in earlier versions, even with lookup tables disabled.

    gradient_cap : {'clip', 'tanh'}, default='clip'
        How the repulsive gradient is bounded. 'clip' skips pairs closer than
        d^2 = 0.01 and clips each coordinate to +-4. 'tanh' (UMAP 0.6) uses a
        0.001 + d^2 regulariser and rescales the gradient vector g to
        ``min(gamma, 16) * tanh(|g| / gamma) * g / |g|``, which keeps high
        repulsion strengths stable.

    repulsion_strength : float, default=1.0
        Multiplier on the repulsion schedule gamma, which rises linearly from
        0.5 to 1.5 over the epochs. Not supported by 'legacy_hogwild'.

    use_lookup_table : bool or None, default=None
        Evaluate the attractive coefficient and (with ``gradient_cap='tanh'``)
        the capped repulsive coefficient from radial lookup tables in d^2
        (UMAP master), with linear interpolation on float32 exponent / mantissa
        bins and direct evaluation outside the tabulated range. None uses them
        with the 'adam' optimizer (float32 tables with 2^7 bins per octave; the
        repulsion table is built once per negative-sample scale) and not with
        the others (float64 tables with 2^9 bins per octave, the repulsion
        table rebuilt every epoch as gamma changes).

    negative_selection_range : float, int or None, default=None
        Hard-negative mining (UMAP 0.6): each epoch the rows are ordered by a
        random projection of the embedding and each row draws its negative
        samples from a window of this many rows around its own rank. Values in
        (0, 1] are a fraction of the number of rows, larger values a count; the
        window has at least 200 rows. None (or a window covering every row)
        samples negatives uniformly.

    exclude_graph_neighbors : bool, default=False
        Skip negative samples that are the row itself or one of its graph
        neighbours (only with hard-negative mining, where they are common).

    negative_sample_scale : float or None, default=None
        Multiplier on the repulsion of hard negatives. None uses
        ``(range / n) ** 0.75``, adapted every 10 epochs through the first
        half of an Adam layout from a sampled ratio of global to local
        repulsive force (or ``range / n`` without adaptation).

    negative_scale_adaptation_samples : int, default=128
        Rows sampled for that adaptation; 0 disables it.

    adam_alpha : float, default=1.0
        Multiplier on the Adam learning-rate schedule.

    init_rescale : {None, 'isotropic'}, default=None
        'isotropic' centres the initial embedding and scales it to the
        budget-aware target radius of UMAP 5f813ce (``init_target_radius``),
        since Adam steps have an absolute size. None keeps it as given.

    init_scale_factor : float, default=1.0
        Multiplier on that target radius.

    adam_alpha_schedule : array of shape (n_epochs,) or None, default=None
        Explicit Adam learning rate per epoch, replacing the schedule from
        ``adam_alpha`` (used by the recursive initialization's coarse layouts).

    attraction_scale : float, default=1.0
        Multiplier on the attractive gradient (UMAP uses 0.5 for small graphs,
        whose forces accumulate over all of a node's edges before each step).
        Not supported by the 'legacy_hogwild' optimizer.

    Returns
    -------
    embedding : array-like of shape (n_vertices, n_components)
        The learned low-dimensional embedding of the graph vertices.
    """
    optimizer = resolve_optimizer(optimizer, reproducible_flag)
    if use_lookup_table is None:
        use_lookup_table = optimizer == "adam"
    use_lookup_table = bool(use_lookup_table)
    if gradient_cap not in GRADIENT_CAPS:
        raise ValueError(
            f"gradient_cap should be 'clip' or 'tanh', not {gradient_cap!r}"
        )
    if init_rescale not in INIT_RESCALE_METHODS:
        raise ValueError(f"init_rescale should be None or 'isotropic', not {init_rescale!r}")
    repulsion_strength = float(repulsion_strength)
    if not np.isfinite(repulsion_strength) or repulsion_strength <= 0.0:
        raise ValueError("repulsion_strength should be a positive number")
    if not np.isfinite(init_scale_factor) or init_scale_factor <= 0.0:
        raise ValueError("init_scale_factor should be a positive number")
    if not np.isfinite(adam_alpha) or adam_alpha <= 0.0:
        raise ValueError("adam_alpha should be a positive number")
    if negative_sample_scale is not None and not (
        np.isfinite(negative_sample_scale) and negative_sample_scale > 0.0
    ):
        raise ValueError("negative_sample_scale should be a positive number or None")
    n_vertices = graph.shape[0]
    selection_range = resolve_negative_selection_range(
        negative_selection_range, n_vertices
    )
    hard_negatives = selection_range < n_vertices
    if optimizer == "legacy_hogwild" and (
        gradient_cap != "clip"
        or repulsion_strength != 1.0
        or use_lookup_table
        or hard_negatives
        or exclude_graph_neighbors
        or attraction_scale != 1.0
    ):
        raise ValueError(
            "optimizer='legacy_hogwild' supports none of gradient_cap='tanh', "
            "repulsion_strength, use_lookup_table, negative_selection_range or "
            "exclude_graph_neighbors"
        )

    if random_state is None:
        random_state = np.random.RandomState()
    if initial_embedding is None:
        embedding = random_state.normal(
            scale=0.25, size=(graph.shape[0], n_components)
        ).astype(np.float32, order="C")
    else:
        embedding = initial_embedding

    if hard_negatives:
        if negative_sample_scale is not None:
            neg_scale = float(negative_sample_scale)
        elif negative_scale_adaptation_samples > 0:
            neg_scale = (selection_range / n_vertices) ** 0.75
        else:
            neg_scale = selection_range / n_vertices
    else:
        neg_scale = 1.0

    if init_rescale == "isotropic":
        radius = init_scale_factor * init_target_radius(
            n_vertices,
            embedding.shape[1],
            n_epochs,
            repulsion_strength,
            negative_sample_rate,
            neg_scale,
            adam_alpha,
            good_initialization=initial_embedding is not None,
        )
        embedding = rescale_to_radius(embedding, radius)

    epochs_per_sample = make_epochs_per_sample(graph.data, n_epochs).astype(
        np.float32, order="C"
    )
    if optimizer == "adam":
        # The Adam kernel's schedule is stateless (see FIRING_RATE_ONE): one
        # fixed-point rate per edge of the full graph, 0 for the edges never
        # sampled within n_epochs, and c = negative_sample_rate / 1.5 negative
        # samples per firing on average
        firing_rates = firing_rates_from_epochs(epochs_per_sample, n_epochs)
        negatives_per_firing = float(negative_sample_rate) / 1.5
        del epochs_per_sample
    else:
        epochs_per_negative_sample = epochs_per_sample / negative_sample_rate
        if optimizer != "legacy_hogwild":
            epochs_per_negative_sample *= 1.5
        epoch_of_next_negative_sample = epochs_per_negative_sample.copy()
        epoch_of_next_sample = epochs_per_sample.copy()

        # Edges with epochs_per_sample > n_epochs - 1 (weight below about
        # max / n_epochs) are never sampled, so drop them from the working copy.
        # Negative samples hash an edge's index in the full graph (edge_ids), so
        # the result is unchanged.
        keep = epochs_per_sample <= n_epochs - 1
        edge_ids = np.flatnonzero(keep).astype(np.int64)
        epochs_per_sample = epochs_per_sample[keep]
        epochs_per_negative_sample = epochs_per_negative_sample[keep]
        epoch_of_next_negative_sample = epoch_of_next_negative_sample[keep]
        epoch_of_next_sample = epoch_of_next_sample[keep]

    if tqdm_kwds is None:
        tqdm_kwds = {}

    if "disable" not in tqdm_kwds:
        tqdm_kwds["disable"] = not verbose

    rng_val = random_state.randint(INT32_MAX, size=n_epochs)

    if optimizer == "legacy_hogwild":
        coo_graph = graph.tocoo()
        head_u4 = coo_graph.row[keep].astype(np.uint32)
        tail_u4 = coo_graph.col[keep].astype(np.uint32)
        del coo_graph
    elif optimizer == "adam":
        indptr = np.asarray(graph.indptr, dtype=np.int64)
        indices = np.ascontiguousarray(graph.indices, dtype=np.int32)
    else:
        kept_before = np.concatenate([[0], np.cumsum(keep, dtype=np.int64)])
        indptr = kept_before[graph.indptr]
        indices = graph.indices[keep]
    n_vertices = np.uint32(graph.shape[0])
    block_size = max(1024, n_vertices // 8)
    dim = np.uint32(embedding.shape[1])
    alpha = np.float32(initial_alpha)
    gamma_schedule = np.linspace(0.5, 1.5, n_epochs) * repulsion_strength

    use_fast_kernel = optimizer == "momentum" and not (
        gradient_cap == "tanh"
        or hard_negatives
        or use_lookup_table
        or attraction_scale != 1.0
    )
    if optimizer == "legacy_hogwild":
        for n in tqdm(range(n_epochs), **tqdm_kwds):
            node_embedding_epoch(
                embedding,
                head_u4,
                tail_u4,
                n_vertices,
                epochs_per_sample,
                rng_val[n],
                dim,
                alpha,
                epochs_per_negative_sample,
                epoch_of_next_negative_sample,
                epoch_of_next_sample,
                n,
                noise_level,
                edge_ids,
            )
            alpha = np.float32(initial_alpha * (1.0 - (float(n) / float(n_epochs))))
        return embedding

    if use_fast_kernel:
        csr_indptr = indptr.astype(np.uint32)
        csr_indices = indices.astype(np.uint32)
        updates = np.zeros_like(embedding)
        node_order = np.arange(graph.shape[0], dtype=np.uint32)
        for n in tqdm(range(n_epochs), **tqdm_kwds):
            node_embedding_epoch_repr(
                embedding,
                csr_indptr,
                csr_indices,
                n_vertices,
                epochs_per_sample,
                np.uint32(rng_val[n]),
                dim,
                alpha,
                epochs_per_negative_sample,
                epoch_of_next_negative_sample,
                epoch_of_next_sample,
                np.int64(n),
                np.float32(noise_level),
                gamma_schedule[n],
                updates,
                node_order,
                edge_ids,
                np.uint32(block_size),
            )
            updates *= (1.0 - alpha) ** 2 * 0.5
            random_state.shuffle(node_order)
            alpha = np.float32(initial_alpha * (1.0 - (float(n) / float(n_epochs))))
        return embedding

    if optimizer == "adam":
        edge_schedule = (firing_rates, negatives_per_firing)
    else:
        edge_schedule = (
            edge_ids,
            epochs_per_sample,
            epochs_per_negative_sample,
            epoch_of_next_negative_sample,
            epoch_of_next_sample,
        )
    return _optimize_layout(
        graph,
        embedding,
        indptr.astype(np.int64, copy=False),
        indices.astype(np.int32, copy=False),
        edge_schedule,
        rng_val,
        gamma_schedule,
        n_epochs,
        optimizer=optimizer,
        initial_alpha=initial_alpha,
        adam_alpha=adam_alpha,
        good_initialization=initial_embedding is not None,
        alpha_schedule=adam_alpha_schedule,
        attraction_scale=float(attraction_scale),
        noise_level=noise_level,
        block_size=int(block_size),
        tanh_cap=gradient_cap == "tanh",
        use_lookup_table=use_lookup_table,
        selection_range=selection_range,
        neg_scale=neg_scale,
        adapt_scale=(
            negative_sample_scale is None
            and negative_scale_adaptation_samples > 0
            and hard_negatives
            and optimizer == "adam"
        ),
        adaptation_samples=negative_scale_adaptation_samples,
        exclude_graph_neighbors=exclude_graph_neighbors,
        random_state=random_state,
        tqdm_kwds=tqdm_kwds,
    )


def _optimize_layout(
    graph,
    embedding,
    indptr,
    indices,
    edge_schedule,
    rng_val,
    gamma_schedule,
    n_epochs,
    optimizer,
    initial_alpha,
    adam_alpha,
    good_initialization,
    alpha_schedule,
    attraction_scale,
    noise_level,
    block_size,
    tanh_cap,
    use_lookup_table,
    selection_range,
    neg_scale,
    adapt_scale,
    adaptation_samples,
    exclude_graph_neighbors,
    random_state,
    tqdm_kwds,
):
    """The 'momentum' (``layout_epoch``) and 'adam' (``adam_layout_epoch``)
    layouts with the optional UMAP 0.6 features. ``edge_schedule`` is
    (firing_rates, negatives_per_firing) for Adam and (edge_ids,
    epochs_per_sample, epochs_per_negative_sample,
    epoch_of_next_negative_sample, epoch_of_next_sample) for momentum."""
    n_vertices = embedding.shape[0]
    hard_negatives = selection_range < n_vertices
    if exclude_graph_neighbors:
        # Exclude neighbours from the full graph, with sorted rows
        exclusion_indptr = np.asarray(graph.indptr, dtype=np.int64)
        exclusion_indices = np.asarray(graph.indices, dtype=np.int32)
        if not csr_rows_sorted(exclusion_indptr, exclusion_indices):
            sorted_graph = graph.tocsr(copy=True)
            sorted_graph.sort_indices()
            exclusion_indptr = np.asarray(sorted_graph.indptr, dtype=np.int64)
            exclusion_indices = np.asarray(sorted_graph.indices, dtype=np.int32)
    else:
        exclusion_indptr, exclusion_indices = indptr, indices

    updates = np.zeros_like(embedding)
    node_order = np.arange(n_vertices, dtype=np.int64)
    if optimizer == "adam":
        adam_m = np.zeros_like(embedding)
        adam_v = np.zeros_like(embedding)
        if alpha_schedule is None:
            alpha_schedule = adam_alpha_schedule(
                n_epochs, adam_alpha, good_initialization
            )
        elif len(alpha_schedule) != n_epochs:
            raise ValueError("adam_alpha_schedule should have n_epochs entries")
        to_node_order = np.arange(n_vertices, dtype=np.int64)
        block_size = n_vertices
    else:
        to_node_order = node_order
    source_ranks = np.arange(n_vertices, dtype=np.int64)
    if hard_negatives:
        to_node_order, source_ranks = projection_order_and_source_ranks(
            embedding, random_state
        )
    if adapt_scale:
        scale_prior = neg_scale
        force_ratio_anchor = -1.0
        adaptation_random_state = np.random.RandomState(42)

    if optimizer == "adam":
        attraction_table = (
            make_adam_attraction_table(noise_level)
            if use_lookup_table
            else np.zeros(1, dtype=np.float32)
        )
        repulsion_table = np.zeros(1, dtype=np.float32)
    else:
        attraction_table = (
            make_attraction_table(float(noise_level))
            if use_lookup_table
            else np.zeros(1, dtype=np.float64)
        )
        repulsion_table = np.zeros(1, dtype=np.float64)
    table_key = None
    alpha = np.float32(initial_alpha)

    for n in tqdm(range(n_epochs), **tqdm_kwds):
        gamma = float(gamma_schedule[n])
        if adapt_scale and 10 <= n <= n_epochs // 2 and n % 10 == 0:
            force_ratio = sample_negative_force_ratio(
                embedding,
                to_node_order,
                exclusion_indptr,
                exclusion_indices,
                selection_range,
                gamma,
                tanh_cap,
                adaptation_random_state,
                adaptation_samples,
                5,
                exclude_graph_neighbors,
            )
            if force_ratio_anchor < 0.0:
                force_ratio_anchor = neg_scale / force_ratio
            else:
                raw_scale = np.clip(
                    force_ratio_anchor * force_ratio, 0.5 * scale_prior, 2.0 * scale_prior
                )
                log_change = np.clip(
                    np.log(raw_scale / neg_scale), np.log(0.9), np.log(1.1)
                )
                neg_scale *= float(np.exp(0.1 * log_change))
        if use_lookup_table and tanh_cap:
            if optimizer == "adam":
                # gamma-free table: rebuilt only when the scale changes
                if table_key != neg_scale:
                    repulsion_table = make_adam_repulsion_table(neg_scale)
                    table_key = neg_scale
            elif table_key != (gamma, neg_scale):
                repulsion_table = make_repulsion_table(gamma, neg_scale)
                table_key = (gamma, neg_scale)

        if optimizer == "adam":
            firing_rates, negatives_per_firing = edge_schedule
            adam_layout_epoch(
                embedding,
                indptr,
                indices,
                firing_rates,
                np.float64(negatives_per_firing),
                np.int64(n),
                np.int64(rng_val[n]),
                np.float32(noise_level),
                np.float32(gamma),
                updates,
                to_node_order,
                source_ranks,
                np.int64(selection_range),
                np.float32(neg_scale),
                bool(exclude_graph_neighbors),
                exclusion_indptr,
                exclusion_indices,
                bool(tanh_cap),
                repulsion_table,
                bool(use_lookup_table and tanh_cap),
                np.float32(min(gamma, TANH_CAP)),
                attraction_table,
                bool(use_lookup_table),
                np.float32(attraction_scale),
                np.int64(numba.get_num_threads() if DYNAMIC_SCHEDULING else 1),
            )
        else:
            (
                edge_ids,
                epochs_per_sample,
                epochs_per_negative_sample,
                epoch_of_next_negative_sample,
                epoch_of_next_sample,
            ) = edge_schedule
            layout_epoch(
                embedding,
                indptr,
                indices,
                edge_ids,
                epochs_per_sample,
                epochs_per_negative_sample,
                epoch_of_next_negative_sample,
                epoch_of_next_sample,
                np.int64(n),
                np.int64(rng_val[n]),
                np.float32(noise_level),
                np.float32(gamma),
                alpha,
                updates,
                node_order,
                np.int64(block_size),
                True,
                to_node_order,
                source_ranks,
                np.int64(selection_range),
                np.float32(neg_scale),
                bool(exclude_graph_neighbors),
                exclusion_indptr,
                exclusion_indices,
                bool(tanh_cap),
                repulsion_table,
                bool(use_lookup_table and tanh_cap),
                attraction_table,
                bool(use_lookup_table),
                np.float32(attraction_scale),
            )
        if optimizer == "adam":
            adam_step(
                embedding,
                updates,
                adam_m,
                adam_v,
                np.float32(alpha_schedule[n]),
                np.float32(ADAM_BETA1),
                np.float32(ADAM_BETA2),
                np.int64(n),
            )
        else:
            updates *= (1.0 - alpha) ** 2 * 0.5
            random_state.shuffle(node_order)
            alpha = np.float32(initial_alpha * (1.0 - (float(n) / float(n_epochs))))
        if hard_negatives and n < n_epochs - 1:
            to_node_order, source_ranks = projection_order_and_source_ranks(
                embedding, random_state
            )

    return embedding
