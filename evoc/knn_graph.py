import numpy as np
import numba
import time

from sklearn.utils import check_array, check_random_state

from warnings import warn
from .float_nndescent import (
    make_float_forest,
    nn_descent_float,
    nn_descent_float_sorted,
)
from .uint8_nndescent import (
    make_uint8_forest,
    nn_descent_uint8,
    nn_descent_uint8_sorted,
)
from .int8_nndescent import make_int8_forest, nn_descent_int8, nn_descent_int8_sorted
from .hybrid_forest import make_hybrid_leaf_array
from .integer_dot import MAX_CODE_BYTES
from .progressive_build import (
    TREE_MULTIPLIER,
    TREE_PROJECTION_MIN_DIMENSION,
    nn_descent_float_progressive,
    progressive_build_applies,
    project_for_trees,
)
from .quantization import sq8_build_codes
from ._numba_flags import FASTMATH_FLAGS

INT32_MIN = np.iinfo(np.int32).min + 1
INT32_MAX = np.iinfo(np.int32).max - 1


# Row norms within this of 1 count as already normalised: float32 rows
# normalised by sklearn deviate by up to ~1e-6 (at 4096 features), while
# rows rounded through float16 deviate by ~2e-4, enough to cost graph recall.
UNIT_NORM_TOLERANCE = 1e-5


@numba.njit(parallel=True, fastmath=FASTMATH_FLAGS, cache=True)
def _rows_are_unit_norm(X, tolerance, n_chunks):
    n = X.shape[0]
    chunk = (n + n_chunks - 1) // n_chunks
    failed = np.zeros(n_chunks, dtype=np.uint8)
    for c in numba.prange(n_chunks):
        for i in range(c * chunk, min(n, (c + 1) * chunk)):
            s = 0.0
            for j in range(X.shape[1]):
                s += np.float64(X[i, j]) * np.float64(X[i, j])
            if s > 0.0 and abs(np.sqrt(s) - 1.0) > tolerance:
                # Unnormalised data fails within a few rows of every chunk,
                # so the check costs next to nothing when it fails.
                failed[c] = 1
                break
    return failed.max() == 0


def rows_are_unit_norm(X, tolerance=UNIT_NORM_TOLERANCE):
    """Whether every non-zero row of the 2D float32 array ``X`` has L2 norm
    within ``tolerance`` of 1 (a read-only parallel pass). Zero rows count as
    normalised."""
    if X.shape[0] == 0:
        return True
    return bool(_rows_are_unit_norm(X, tolerance, 4 * numba.get_num_threads()))


@numba.njit(parallel=True, fastmath=FASTMATH_FLAGS, cache=True)
def l2_normalize_rows_into(X, out):
    """L2-normalise the rows of ``X`` into ``out`` (which may be ``X``), in
    parallel. Zero rows are left as zeros."""
    for i in numba.prange(X.shape[0]):
        s = 0.0
        for j in range(X.shape[1]):
            s += np.float64(X[i, j]) * np.float64(X[i, j])
        scale = 1.0 / np.sqrt(s) if s > 0.0 else 1.0
        for j in range(X.shape[1]):
            out[i, j] = X[i, j] * scale
    return out


def _use_progressive_build(progressive_build, data, input_dtype):
    """Whether a fresh build of ``data`` runs its early phases on SQ8 codes."""
    if progressive_build is False or input_dtype != np.float32:
        return False
    if data.ndim != 2 or data.shape[0] <= 1 or data.shape[1] > MAX_CODE_BYTES:
        return False
    if progressive_build is True:
        return True
    return progressive_build_applies(data)


def _use_tree_codes(tree_codes, use_progressive, data, input_dtype):
    """Whether the RP forest decides its split sides on SQ8 codes."""
    if tree_codes is False or input_dtype != np.float32:
        return False
    if data.ndim != 2 or data.shape[0] <= 1 or data.shape[1] > MAX_CODE_BYTES:
        return False
    return tree_codes is True or use_progressive


# Generates a timestamp for use in logging messages when verbose=True
def ts():
    return time.ctime(time.time())


def make_forest(
    data,
    n_neighbors,
    n_trees,
    leaf_size,
    random_state,
    input_dtype,
    max_depth=200,
    codes=None,
    project_trees=False,
):
    """Build a random projection forest with ``n_trees``.

    For float data, ``codes`` (a ``quantization.sq8_build_codes`` result)
    decides split sides on SQ8 codes (see ``evoc.sq8_trees``), and
    ``project_trees`` builds ``TREE_MULTIPLIER`` times the trees on a random
    projection of the data to ``TREE_DIMENSION`` features (see
    ``progressive_build.project_for_trees``).

    Parameters
    ----------
    data
    n_neighbors
    n_trees
    leaf_size
    rng_state
    angular

    Returns
    -------
    forest: list
        A list of random projection trees.
    """

    if leaf_size is None:
        leaf_size = max(10, np.int32(n_neighbors))

    rng_states = random_state.randint(INT32_MIN, INT32_MAX, size=(n_trees, 3)).astype(
        np.int64
    )
    try:
        if input_dtype == np.uint8:
            # Bit-packed rows are small enough that the depth-first builder is
            # faster; make_hybrid_leaf_array(..., bit=True) is available too.
            result = make_uint8_forest(data, rng_states, leaf_size, max_depth)
        elif input_dtype == np.int8:
            # Angular splits, as make_int8_forest uses
            return make_hybrid_leaf_array(
                data,
                n_trees,
                leaf_size,
                int(random_state.randint(0, 2**62, dtype=np.int64)),
                angular=True,
                max_depth=max_depth,
            )
        else:
            # Leaf-only forest built breadth-first across all trees (parallel
            # within trees, not only across them). knn_graph only needs the
            # leaves. Data is normalised, so splits are angular.
            seed = int(random_state.randint(0, 2**62, dtype=np.int64))
            tree_data = data
            if project_trees:
                tree_data = project_for_trees(
                    data, seed ^ 0x5DEECE66D, numba.get_num_threads()
                )
                n_trees = int(np.ceil(TREE_MULTIPLIER * n_trees))
            return make_hybrid_leaf_array(
                tree_data,
                n_trees,
                leaf_size,
                seed,
                angular=True,
                max_depth=max_depth,
                codes=codes,
            )
    except (RuntimeError, RecursionError, SystemError):
        warn(
            "Random Projection forest initialisation failed due to recursion"
            "limit being reached. Something is a little strange with your "
            "graph_data, and this may take longer than normal to compute."
        )
        return np.empty((0, 0), dtype=np.int32)

    # different trees can end up with different max leaf_sizes if the tree depth is insufficient
    max_leaf_size = np.max([leaf_array.shape[1] for leaf_array in result])

    # pad each leaf_array from each tree out to the max_leaf_size from any tree
    # so that vstack can succeed. Check np.pad docs for the specific semantics
    return np.vstack(
        [
            np.pad(
                leaf_array,
                ((0, 0), (0, max_leaf_size - leaf_array.shape[1])),
                constant_values=-1,
            )
            for leaf_array in result
        ]
    )


def nn_descent(
    data,
    n_neighbors,
    rng_state,
    effective_max_candidates,
    n_iters,
    delta,
    input_dtype,
    leaf_array=None,
    verbose=False,
    use_sorted_updates=True,
    delta_improv=None,
    init_graph=None,
    progressive=False,
    codes=None,
):
    """Run NN-descent for the input dtype and convert to output distances.

    ``init_graph``, if given, is a heap (indices, distances, flags) from
    ``make_heap`` in internal distance units, without self neighbours, to start
    from instead of the RP-forest initialisation. It is updated in place.

    With ``progressive`` a fresh float build from an RP forest (no
    ``init_graph``) runs its leaf join and early iterations on SQ8 codes (see
    ``progressive_build``), reusing ``codes`` (a
    ``quantization.sq8_build_codes`` result, or a one-element list holding one,
    which the build empties so the codes can be freed early) if given. Other
    builds ignore it.
    """
    if input_dtype == np.uint8:
        if use_sorted_updates:
            neighbor_graph = nn_descent_uint8_sorted(
                data,
                n_neighbors,
                rng_state,
                effective_max_candidates,
                n_iters,
                delta,
                delta_improv=delta_improv,
                leaf_array=leaf_array,
                verbose=verbose,
                init_graph=init_graph,
            )
        else:
            neighbor_graph = nn_descent_uint8(
                data,
                n_neighbors,
                rng_state,
                effective_max_candidates,
                n_iters,
                delta,
                delta_improv=delta_improv,
                leaf_array=leaf_array,
                verbose=verbose,
                init_graph=init_graph,
            )
        neighbor_graph[1][:] = -np.log2(-neighbor_graph[1])
    elif input_dtype == np.int8:
        if use_sorted_updates:
            neighbor_graph = nn_descent_int8_sorted(
                data,
                n_neighbors,
                rng_state,
                effective_max_candidates,
                n_iters,
                delta,
                delta_improv=delta_improv,
                leaf_array=leaf_array,
                verbose=verbose,
                init_graph=init_graph,
            )
        else:
            neighbor_graph = nn_descent_int8(
                data,
                n_neighbors,
                rng_state,
                effective_max_candidates,
                n_iters,
                delta,
                delta_improv=delta_improv,
                leaf_array=leaf_array,
                verbose=verbose,
                init_graph=init_graph,
            )
        # Internal int8 distances are negated cosine similarities, so int8 uses
        # the same output transform as float data.
        neighbor_graph[1][:] = np.maximum(-np.log2(-neighbor_graph[1]), 0.0)
    else:
        if (
            progressive
            and init_graph is None
            and leaf_array is not None
            and leaf_array.ndim == 2
            and leaf_array.shape[0] > 0
            and leaf_array.shape[1] > 1
        ):
            neighbor_graph = nn_descent_float_progressive(
                data,
                n_neighbors,
                rng_state,
                effective_max_candidates,
                n_iters,
                delta,
                delta_improv=delta_improv,
                leaf_array=leaf_array,
                verbose=verbose,
                codes=codes,
            )
        elif use_sorted_updates:
            neighbor_graph = nn_descent_float_sorted(
                data,
                n_neighbors,
                rng_state,
                effective_max_candidates,
                n_iters,
                delta,
                delta_improv=delta_improv,
                leaf_array=leaf_array,
                verbose=verbose,
                init_graph=init_graph,
            )
        else:
            neighbor_graph = nn_descent_float(
                data,
                n_neighbors,
                rng_state,
                effective_max_candidates,
                n_iters,
                delta,
                delta_improv=delta_improv,
                leaf_array=leaf_array,
                verbose=verbose,
                init_graph=init_graph,
            )
        neighbor_graph[1][:] = np.maximum(-np.log2(-neighbor_graph[1]), 0.0)

    return neighbor_graph


def knn_graph(
    data,
    n_neighbors=30,
    n_trees=None,
    leaf_size=None,
    random_state=None,
    max_candidates=None,
    max_rptree_depth=200,
    n_iters=None,
    delta=0.001,
    delta_improv=0.001,
    n_jobs=None,
    verbose=False,
    use_sorted_updates=True,
    progressive_build="auto",
    tree_codes="auto",
):
    """Construct a k-nearest neighbor graph using the NN-Descent algorithm.

    This function builds a k-nearest neighbor graph using random projection trees
    for initialization followed by the NN-Descent algorithm for refinement. It
    supports multiple data types (float32 for normalized embeddings, int8 for
    quantized embeddings, uint8 for binary embeddings) with appropriate distance
    metrics for each.

    Parameters
    ----------
    data : array-like of shape (n_samples, n_features)
        The data for which to compute nearest neighbors. If float32, cosine distance
        is used. If int8, quantized cosine distance is used. If uint8, Jaccard
        distance (based on Hamming distance for binary embeddings) is used.

    n_neighbors : int, default=30
        The number of nearest neighbors to compute for each sample.

    n_trees : int or None, default=None
        The number of random projection trees to build. If None, defaults to
        between 4 and 8 depending on the number of available threads.

    leaf_size : int or None, default=None
        The maximum number of points per leaf in the random projection trees.
        If None, defaults to max(10, n_neighbors).

    random_state : int, RandomState instance or None, default=None
        Controls the randomness of the algorithm. Pass an int for reproducible
        output across multiple function calls.

    max_candidates : int or None, default=None
        The maximum number of candidate neighbors to evaluate during NN-Descent.
        If None, defaults to min(60, int(n_neighbors * 1.5)).

    max_rptree_depth : int, default=200
        Maximum depth of the random projection trees.

    n_iters : int or None, default=None
        Number of iterations for the NN-Descent algorithm. If None, defaults to
        max(5, int(round(log2(n_samples)))).

    delta : float, default=0.001
        Convergence threshold for the NN-Descent algorithm.

    delta_improv : float, default=0.001
        Improvement threshold for early stopping in NN-Descent.

    n_jobs : int or None, default=None
        The number of threads to use. If -1, uses all available threads.
        If None, preserves the current numba thread setting.

    verbose : bool, default=False
        If True, print progress messages during computation.

    use_sorted_updates : bool, default=True
        If True, uses a more efficient sorted update strategy in NN-Descent.

    progressive_build : "auto", True or False, default="auto"
        For float data, run the RP-tree leaf join and the first NN-Descent
        iterations on 8-bit scalar-quantized codes with integer dot products
        (AVX-512 VNNI, ARM I8MM or DotProd where available; see
        ``evoc.integer_dot``), keeping 1.25 times as many neighbours, then
        re-score every neighbour exactly and finish with float NN-Descent (see
        ``evoc.progressive_build``). The graph has exact distances. "auto"
        does so from 384 features up, where it measured faster with, on most
        data, higher recall; it uses some more memory (about two bytes per feature per
        sample for the codes, plus wider heaps). It has no effect on int8 or
        uint8 data. False gives the plain float build.

    tree_codes : "auto", True or False, default="auto"
        For float data, decide the RP-tree split sides on the same SQ8 codes
        (splits are still chosen in float space; see ``evoc.sq8_trees``).
        "auto" does so whenever the build is progressive, which reuses the
        codes. With ``tree_codes=False`` and a progressive build allowed
        (``progressive_build`` not False), data with 1024+ features instead
        builds 1.5 times the trees on a random 128-dimensional projection.

    Returns
    -------
    neighbor_graph : tuple of (array, array)
        A tuple containing:
        - indices : array-like of shape (n_samples, n_neighbors)
            The indices of the k-nearest neighbors for each sample.
        - distances : array-like of shape (n_samples, n_neighbors)
            The distances from each sample to its k-nearest neighbors.
            Distances are transformed to a uniform scale based on the input dtype.
    """
    if data.dtype == np.uint8:
        data = check_array(data, dtype=np.uint8, order="C")
        _input_dtype = np.uint8
        _bit_trees = True
    elif data.dtype == np.int8:
        data = check_array(data, dtype=np.int8, order="C")
        _input_dtype = np.int8
        _bit_trees = False
    else:
        original = data
        data = np.ascontiguousarray(data, dtype=np.float32)
        if data.ndim != 2:
            raise ValueError(f"Expected 2D data, got an array of shape {data.shape}")
        if not rows_are_unit_norm(data):
            # Normalise in parallel; never modify the caller's array
            out = data if data is not original else np.empty_like(data)
            data = l2_normalize_rows_into(data, out)
        _input_dtype = np.float32
        _bit_trees = False

    if progressive_build not in ("auto", True, False):
        raise ValueError(
            f"progressive_build must be 'auto', True or False, got {progressive_build!r}"
        )
    if tree_codes not in ("auto", True, False):
        raise ValueError(f"tree_codes must be 'auto', True or False, got {tree_codes!r}")
    use_progressive = _use_progressive_build(progressive_build, data, _input_dtype)
    use_tree_codes = _use_tree_codes(tree_codes, use_progressive, data, _input_dtype)
    project_trees = (
        not use_tree_codes
        and progressive_build is not False
        and _input_dtype == np.float32
        and data.ndim == 2
        and data.shape[1] >= TREE_PROJECTION_MIN_DIMENSION
    )

    if n_neighbors == 1:
        n_samples = data.shape[0]
        return (
            np.arange(n_samples, dtype=np.int32).reshape(-1, 1),
            np.zeros((n_samples, 1), dtype=np.float32),
        )

    current_random_state = check_random_state(random_state)
    rng_state = current_random_state.randint(INT32_MIN, INT32_MAX, 3).astype(np.int64)

    # Set threading constraints
    _original_num_threads = numba.get_num_threads()
    if n_jobs != -1 and n_jobs is not None:
        numba.set_num_threads(n_jobs)

    if n_trees is None:
        n_trees = numba.get_num_threads()
        n_trees = max(4, min(8, n_trees))  # Only so many trees are useful
    if n_iters is None:
        n_iters = max(5, int(round(np.log2(data.shape[0]))))

    if verbose:
        print(ts(), "Building RP forest with", str(n_trees), "trees")

    # Codes shared by the SQ8 forest and the progressive build
    codes = sq8_build_codes(data) if use_tree_codes else None
    leaf_array = make_forest(
        data,
        n_neighbors,
        n_trees,
        leaf_size,
        current_random_state,
        _input_dtype,
        max_depth=max_rptree_depth,
        codes=codes,
        project_trees=project_trees,
    )

    if max_candidates is None:
        effective_max_candidates = min(60, int(n_neighbors * 1.5))
    else:
        effective_max_candidates = max_candidates

    if verbose:
        print(ts(), "NN descent for", str(n_iters), "iterations")

    # Hand the codes over in a holder the progressive build empties, so that
    # nothing here keeps them alive once it switches to exact distances.
    code_holder = [codes] if use_progressive and codes is not None else None
    del codes

    # Build the graph without self neighbours (they waste a neighbour slot and
    # candidate slots during construction) and add each point as its own first
    # neighbour, at distance zero, afterwards, as downstream code expects.
    neighbor_graph = nn_descent(
        data,
        max(n_neighbors - 1, 1),
        rng_state,
        effective_max_candidates,
        n_iters,
        delta,
        _input_dtype,
        leaf_array=leaf_array,
        verbose=verbose,
        use_sorted_updates=use_sorted_updates,
        delta_improv=delta_improv,
        progressive=use_progressive,
        codes=code_holder,
    )

    if np.any(neighbor_graph[0] < 0):
        warn(
            "Failed to correctly find n_neighbors for some samples."
            " Results may be less than ideal. Try re-running with"
            " different parameters."
        )

    if n_neighbors > 1:
        n_samples = data.shape[0]
        n_found = neighbor_graph[0].shape[1]
        indices = np.empty((n_samples, n_found + 1), dtype=neighbor_graph[0].dtype)
        distances = np.empty((n_samples, n_found + 1), dtype=neighbor_graph[1].dtype)
        indices[:, 0] = np.arange(n_samples)
        distances[:, 0] = 0.0
        indices[:, 1:] = neighbor_graph[0]
        distances[:, 1:] = neighbor_graph[1]
        neighbor_graph = (indices, distances)
    if n_jobs != -1 and n_jobs is not None:
        numba.set_num_threads(_original_num_threads)
    return neighbor_graph
