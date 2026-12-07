"""Per-feature scalar quantization (SQ8 / SQ4) for EVoC's float data.

Ported from PyNNDescent 0.8 (``quantized_search`` and ``progressive_build``),
keeping only the dot-product algebra: EVoC's float data is L2-normalised and
its internal distance is ``-<x, y>`` (see ``float_nndescent.fast_cosine``).

Each feature ``j`` gets an affine map ``x_j ~ lo_j + scale_j * c_j`` with
``c_j`` an 8-bit (0..255) or 4-bit (0..15) code. A row ``q`` scoring code rows
is folded once into int8 weights ``w`` (:func:`integer_dot_query`) so that

    1 - <q, x>  ~  offset_q + scale_q * <w, c_x>

with ``<w, c_x>`` an integer dot product (``evoc.integer_dot``). The
asymmetric form keeps the query side unquantized up to the int8 rounding of
``u = q * scale``, whose expected effect over the data
(``sum_j (step w_j - u_j) mean(c_j)``) is subtracted from the offset, so it
mostly adds the same amount to every candidate.

The modules that use these codes are ``progressive_build`` (SQ8 NN-descent),
``sq8_trees`` (RP-forest splits on SQ8 codes) and, later, quantized search.
"""
import numba
import numpy as np

from ._numba_flags import FASTMATH_FLAGS
from .integer_dot import CODE_ALIGNMENT, aligned_empty

EXP_NEG_INF = np.finfo(np.float32).tiny

# --------------------------------------------------------------------------
# Code ranges
# --------------------------------------------------------------------------

# Each feature's SQ8 code range spans its CLIP_QUANTILE..1 - CLIP_QUANTILE
# sample quantiles when it has outliers (its full range is more than
# CLIP_RATIO times the quantile range), else its full range. A Gaussian
# feature's full range is about 1.5x its 0.1%..99.9% range; clamping genuine
# tails costs recall, while one extreme value would otherwise squeeze almost
# the whole feature into a handful of codes.
CLIP_QUANTILE = 1e-3
CLIP_SAMPLE = 50_000
CLIP_RATIO = 4.0


@numba.njit(parallel=True, cache=True)
def _column_ranges(data):
    n, dim = data.shape
    n_chunks = max(1, min(n, 256))
    chunk = (n + n_chunks - 1) // n_chunks
    mins = np.empty((n_chunks, dim), dtype=np.float32)
    maxs = np.empty((n_chunks, dim), dtype=np.float32)
    for c in numba.prange(n_chunks):
        lo = mins[c]
        hi = maxs[c]
        start = c * chunk
        end = min(n, (c + 1) * chunk)
        if start >= end:
            lo[:] = data[0]
            hi[:] = data[0]
            continue
        lo[:] = data[start]
        hi[:] = data[start]
        for i in range(start + 1, end):
            row = data[i]
            for j in range(dim):
                lo[j] = min(lo[j], row[j])
                hi[j] = max(hi[j], row[j])
    lo = mins[0].copy()
    hi = maxs[0].copy()
    for c in range(1, n_chunks):
        for j in range(dim):
            lo[j] = min(lo[j], mins[c, j])
            hi[j] = max(hi[j], maxs[c, j])
    return lo, hi


@numba.njit(parallel=True, cache=True)
def _column_quantiles(sample, q):
    """The ``q`` and ``1 - q`` order statistics of each column of ``sample``
    (by selection on a transposed copy, rather than sorting strided columns)."""
    m, dim = sample.shape
    columns = np.empty((dim, m), dtype=np.float32)
    block = 64
    for b in numba.prange((dim + block - 1) // block):
        for i in range(m):
            for j in range(b * block, min(dim, (b + 1) * block)):
                columns[j, i] = sample[i, j]
    lo = np.empty(dim, dtype=np.float32)
    hi = np.empty(dim, dtype=np.float32)
    k_lo = int(q * (m - 1))
    k_hi = (m - 1) - k_lo
    for j in numba.prange(dim):
        column = np.partition(columns[j], k_hi)
        hi[j] = column[k_hi]
        # Everything below k_hi is now in column[:k_hi]
        lo[j] = np.partition(column[:k_hi], k_lo)[k_lo] if k_lo < k_hi else column[k_lo]
    return lo, hi


def _clipped_column_ranges(data):
    """Per-feature (lo, hi): sample quantiles for features with outliers (full
    range over ``CLIP_RATIO`` times the quantile range), the full range for the
    rest, and for features whose quantile range is degenerate."""
    n = data.shape[0]
    full_lo, full_hi = _column_ranges(data)
    if n <= 1000:
        return full_lo, full_hi
    rows = np.sort(np.random.default_rng(0).choice(n, min(n, CLIP_SAMPLE), replace=False))
    lo, hi = _column_quantiles(np.ascontiguousarray(data[rows]), CLIP_QUANTILE)
    clip = (hi > lo) & ((full_hi - full_lo) > CLIP_RATIO * (hi - lo))
    lo = np.where(clip, lo, full_lo).astype(np.float32)
    hi = np.where(clip, hi, full_hi).astype(np.float32)
    return lo, hi


def _safe_scales(lo, hi, levels):
    scales = (hi - lo) / np.float32(levels)
    # Features with a (near) constant value would get denormal scales whose
    # inverse overflows; they carry no distance information, so any scale does.
    return np.where(
        scales > np.finfo(np.float32).tiny * levels, scales, np.float32(1.0)
    ).astype(np.float32)


def fit_scalar_quantizer(data, bits, sample_size=100_000, clip_quantile=None, random_state=None):
    """Per-feature ``(offset, scale)`` for ``bits``-bit codes.

    With ``clip_quantile`` set (e.g. 1e-4, or 3e-3 for 4-bit codes) the range
    is taken from those quantiles of a row sample instead of the full min/max,
    so rare outliers do not stretch the code range.
    """
    levels = (1 << bits) - 1
    if clip_quantile:
        rng = np.random.default_rng(random_state)
        n = data.shape[0]
        rows = (
            np.sort(rng.choice(n, sample_size, replace=False))
            if n > sample_size
            else slice(None)
        )
        sample = np.ascontiguousarray(data[rows], dtype=np.float32)
        lo, hi = _column_quantiles(sample, clip_quantile)
    else:
        lo, hi = _column_ranges(np.ascontiguousarray(data, dtype=np.float32))
    return lo.astype(np.float32), _safe_scales(lo, hi, levels)


# --------------------------------------------------------------------------
# Encoders
# --------------------------------------------------------------------------


@numba.njit(parallel=True, cache=True)
def _encode_sq8(data, offsets, inv_scales, codes):
    for i in numba.prange(data.shape[0]):
        for j in range(data.shape[1]):
            v = np.rint((data[i, j] - offsets[j]) * inv_scales[j])
            codes[i, j] = np.uint8(min(255.0, max(0.0, v)))


@numba.njit(parallel=True, cache=True)
def _encode_sq4(data, offsets, inv_scales, codes):
    dim = data.shape[1]
    for i in numba.prange(data.shape[0]):
        for t in range((dim + 1) // 2):
            j = 2 * t
            lo = np.rint((data[i, j] - offsets[j]) * inv_scales[j])
            lo = min(15.0, max(0.0, lo))
            if j + 1 < dim:
                hi = np.rint((data[i, j + 1] - offsets[j + 1]) * inv_scales[j + 1])
                hi = min(15.0, max(0.0, hi))
            else:
                hi = 0.0
            codes[i, t] = np.uint8(np.uint8(lo) | (np.uint8(hi) << 4))


def encode(data, offsets, scales, bits, padded=True):
    """``bits``-bit codes of ``data`` (8: one byte per feature; 4: two features
    per byte, low nibble first). With ``padded`` the rows are zero-padded to a
    multiple of ``CODE_ALIGNMENT`` bytes and start on an aligned boundary, as
    the integer dot kernels require."""
    inv_scales = (np.float32(1.0) / scales).astype(np.float32)
    n, dim = data.shape
    n_bytes = dim if bits == 8 else (dim + 1) // 2
    width = -(-n_bytes // CODE_ALIGNMENT) * CODE_ALIGNMENT if padded else n_bytes
    codes = aligned_empty((n, width), np.uint8) if padded else np.empty((n, width), np.uint8)
    codes[:, n_bytes:] = 0
    if bits == 8:
        _encode_sq8(data, offsets, inv_scales, codes)
    else:
        _encode_sq4(data, offsets, inv_scales, codes)
    return codes


def sq8_build_codes(data):
    """``(codes, lo, scales, hi)``: SQ8 codes of ``data`` for the kNN build.

    Each feature's code range comes from :func:`_clipped_column_ranges`; values
    outside it get the end codes. Rows are zero-padded to whole 64-byte chunks
    and start on an aligned boundary. Both the SQ8 forest and the progressive
    build use these codes, so one encoding serves both.
    """
    lo, hi = _clipped_column_ranges(data)
    scales = _safe_scales(lo, hi, 255)
    lo = lo.astype(np.float32)
    return encode(data, lo, scales, 8), lo, scales, hi


# --------------------------------------------------------------------------
# Code statistics and integer queries
# --------------------------------------------------------------------------


def code_layout_scales(q_scales, bits, width):
    """Per-feature scales laid out like a code row: (1, width) for 8-bit codes,
    (2, width) (low / high nibbles) for 4-bit; zero on padding."""
    dim = q_scales.shape[0]
    if bits == 8:
        out = np.zeros((1, width), dtype=np.float32)
        out[0, :dim] = q_scales
    else:
        out = np.zeros((2, width), dtype=np.float32)
        out[0, : (dim + 1) // 2] = q_scales[0::2]
        out[1, : dim // 2] = q_scales[1::2]
    return out


@numba.njit(parallel=True, cache=True)
def _code_statistics(codes, layout_scales, with_norms):
    """Mean code per (nibble, byte) and, if ``with_norms``, each row's
    ``sum_j scale_j**2 * code_j**2`` (the squared norm of its centred decoding)."""
    n, width = codes.shape
    halves = layout_scales.shape[0]
    n_chunks = max(1, min(n, 256))
    chunk = (n + n_chunks - 1) // n_chunks
    partial = np.zeros((n_chunks, halves, width), dtype=np.float64)
    norms = np.zeros((n if with_norms else 0, 1), dtype=np.float32)
    squares = layout_scales * layout_scales
    for c in numba.prange(n_chunks):
        for i in range(c * chunk, min(n, (c + 1) * chunk)):
            total = np.float32(0.0)
            for t in range(width):
                byte = codes[i, t]
                if halves == 1:
                    v = np.float32(byte)
                    partial[c, 0, t] += v
                    total += squares[0, t] * v * v
                else:
                    lo = np.float32(byte & 15)
                    hi = np.float32(byte >> 4)
                    partial[c, 0, t] += lo
                    partial[c, 1, t] += hi
                    total += squares[0, t] * lo * lo + squares[1, t] * hi * hi
            if with_norms:
                norms[i, 0] = total
    means = np.zeros((halves, width), dtype=np.float32)
    for h in range(halves):
        for t in range(width):
            s = 0.0
            for c in range(n_chunks):
                s += partial[c, h, t]
            means[h, t] = s / max(n, 1)
    return means, norms


@numba.njit(fastmath=FASTMATH_FLAGS, cache=True)
def integer_dot_query(query, bits, q_offsets, q_scales, code_means, weights):
    """Fold ``query`` into int8 ``weights`` (shape ``code_means.shape``) for
    ``bits``-bit codes; returns ``(offset, scale)`` with

        1 - <query, x>  ~  offset + scale * <weights, codes(x)>.

    ``<q, x> ~ <q, lo> + <u, c>`` with ``u = q * scale``; ``u`` is rounded to
    ``step * w`` (``step = max|u| / 127``) and the rounding's expected effect
    over the data, ``sum_j (step w_j - u_j) mean_j``, is subtracted.
    """
    dim = q_offsets.shape[0]
    halves = code_means.shape[0]
    width = code_means.shape[1]
    u = np.zeros((halves, width), dtype=np.float32)
    total = np.float32(0.0)
    for j in range(dim):
        if bits == 8:
            h = 0
            t = j
        else:
            h = j & 1
            t = j >> 1
        total += query[j] * q_offsets[j]
        u[h, t] = query[j] * q_scales[j]
    max_abs = np.float32(0.0)
    for h in range(halves):
        for t in range(width):
            max_abs = max(max_abs, abs(u[h, t]))
    step = max_abs / np.float32(127.0) if max_abs > np.float32(0.0) else np.float32(1.0)
    inv_step = np.float32(1.0) / step
    correction = np.float32(0.0)
    for h in range(halves):
        for t in range(width):
            w = np.rint(u[h, t] * inv_step)
            weights[h, t] = np.int8(w)
            correction += (step * w - u[h, t]) * code_means[h, t]
    return np.float32(1.0) - total + correction, -step


@numba.njit(inline="always")
def dot_distance_to_internal(code_distance):
    """EVoC's internal float distance (``fast_cosine``: ``-<x, y>``, with
    non-positive similarities mapped to ``-EXP_NEG_INF``) from a code
    distance ``d ~ 1 - <x, y>``."""
    similarity = np.float32(1.0) - code_distance
    if similarity > np.float32(0.0):
        return -similarity
    return -np.float32(EXP_NEG_INF)


@numba.njit(parallel=True, fastmath=FASTMATH_FLAGS, cache=True)
def _row_weights(data, offsets, scales, lo, hi, code_means, weights, meta, n_chunks):
    """Each row as int8 query weights for 8-bit codes, with ``meta[i] =
    (0, offset, scale, 0)``. The row is clamped to the code range first, as
    its codes are: an out-of-range value would otherwise set the int8 step and
    round the weights of every other feature of the row to zero."""
    n, dim = data.shape
    chunk = (n + n_chunks - 1) // n_chunks
    for c in numba.prange(n_chunks):
        row = np.empty(dim, dtype=np.float32)
        for i in range(c * chunk, min(n, (c + 1) * chunk)):
            for j in range(dim):
                row[j] = min(max(data[i, j], lo[j]), hi[j])
            off, sc = integer_dot_query(row, 8, offsets, scales, code_means, weights[i])
            meta[i, 0] = np.float32(0.0)
            meta[i, 1] = off
            meta[i, 2] = sc
            meta[i, 3] = np.float32(0.0)


def encode_sq8_build(data, codes=None):
    """``(codes, weights, meta)`` for the approximate phase of a progressive
    build of the (L2-normalised) rows of ``data``.

    ``codes`` (padded, aligned, uint8) are each row's SQ8 codes, ``weights``
    (n, 1, width) int8 each row's query weights against them and ``meta``
    (n, 4) float32 each row's ``(0, offset, scale, 0)``, so that row p's code
    distance to row q, ``meta[p, 1] + meta[p, 2] * dot_u8(codes, q,
    weights[p])``, approximates ``1 - <p, q>``.

    ``codes`` may be a :func:`sq8_build_codes` result for ``data`` (e.g. the
    codes the initialisation forest was built on), which is then reused.
    """
    n, dim = data.shape
    if codes is None:
        codes = sq8_build_codes(data)
    codes, lo, scales, hi = codes
    width = codes.shape[1]
    layout = code_layout_scales(scales, 8, width)
    means, _ = _code_statistics(codes, layout, False)
    weights = aligned_empty((n, 1, width), np.int8)
    meta = aligned_empty((n, 4), np.float32)
    _row_weights(data, lo, scales, lo, hi, means, weights, meta, 4 * numba.get_num_threads())
    return codes, weights, meta
