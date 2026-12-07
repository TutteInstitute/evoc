"""The int8 paths use the exact integer dot kernels (``evoc.integer_dot.dot_s8``
/ ``dot4_s8``) and fixed float rounding orders, so their outputs do not depend
on the kernel family or on how LLVM reassociates fastmath code."""
import os
import subprocess
import sys
import textwrap

import numba
import numpy as np
import pytest

from evoc.int8_nndescent import (
    int8_inverse_norms,
    int8_similarity_dot_first,
    int8_similarity_norms_first,
)
from evoc.integer_dot import S8_DOT_MODE, available_s8_modes
from evoc.search.kernels import distance_to, four_distances_to

TINY = np.finfo(np.float32).tiny


def _output(similarity):
    return np.maximum(-np.log2(np.maximum(similarity, TINY)), 0).astype(np.float32)


def _orders(dots, inv_x, inv_y):
    s = dots.astype(np.float32)
    return (inv_x * inv_y) * s, (s * inv_x) * inv_y


@numba.njit(fastmath=True)
def _similarities_fastmath(dots, inv_x, inv_y):
    a = np.empty(dots.shape[0], np.float32)
    b = np.empty(dots.shape[0], np.float32)
    for i in range(dots.shape[0]):
        a[i] = int8_similarity_norms_first(dots[i], inv_x[i], inv_y[i])
        b[i] = int8_similarity_dot_first(dots[i], inv_x[i], inv_y[i])
    return a, b


@numba.njit
def _similarities_strict(dots, inv_x, inv_y):
    a = np.empty(dots.shape[0], np.float32)
    b = np.empty(dots.shape[0], np.float32)
    for i in range(dots.shape[0]):
        a[i] = int8_similarity_norms_first(dots[i], inv_x[i], inv_y[i])
        b[i] = int8_similarity_dot_first(dots[i], inv_x[i], inv_y[i])
    return a, b


def test_similarity_orders_hold_in_any_caller():
    rng = np.random.default_rng(0)
    n = 20000
    dots = rng.integers(-(2**22), 2**22, n).astype(np.int32)
    inv_x = (1.0 / rng.uniform(100, 4000, n)).astype(np.float32)
    inv_y = (1.0 / rng.uniform(100, 4000, n)).astype(np.float32)
    norms_first, dot_first = _orders(dots, inv_x, inv_y)
    assert np.any(norms_first != dot_first)  # the orders do differ
    for run in (_similarities_fastmath, _similarities_strict):
        a, b = run(dots, inv_x, inv_y)
        np.testing.assert_array_equal(a, norms_first)
        np.testing.assert_array_equal(b, dot_first)


@numba.njit(fastmath=True)
def _search_kernel_distances(query, query_inv_norm, data, inv_norms):
    n = data.shape[0]
    single = np.empty(n, np.float32)
    four = np.empty(n, np.float32)
    out = np.empty(4, np.float32)
    candidates = np.arange(n).astype(np.int32)
    for i in range(n):
        single[i] = distance_to(query, query_inv_norm, data, inv_norms, i)
    for i in range(0, n - 3, 4):
        four_distances_to(query, query_inv_norm, data, inv_norms, candidates, i, out)
        four[i : i + 4] = out
    return single, four


@pytest.mark.parametrize("dim", [100, 784])
def test_search_kernels_round_in_their_order(dim):
    # Single distances norms first, four at a time the dot first (the orders
    # the plain loops had); computed in a fastmath caller like the search
    rng = np.random.default_rng(dim)
    data = rng.integers(-128, 128, (2000, dim), dtype=np.int8)
    inv_norms = int8_inverse_norms(data)
    query = data[3].copy()
    single, four = _search_kernel_distances(query, inv_norms[3], data, inv_norms)
    dots = data.astype(np.int64) @ query.astype(np.int64)
    norms_first, dot_first = _orders(dots, inv_norms[3], inv_norms)
    np.testing.assert_array_equal(single, _output(norms_first))
    np.testing.assert_array_equal(four, _output(dot_first))


_FAMILY_SCRIPT = textwrap.dedent(
    """
    import sys
    import numpy as np
    from evoc.knn_graph import knn_graph
    from evoc.search import SearchIndex

    rng = np.random.default_rng(0)
    centres = rng.normal(size=(20, 200))
    X = centres[rng.integers(0, 20, 3000)] + 0.6 * rng.normal(size=(3000, 200))
    X = np.round(X / np.abs(X).max(axis=1, keepdims=True) * 127).astype(np.int8)
    train, queries = X[:2600], X[2600:]
    out = {}
    for sorted_updates in (True, False):
        i, d = knn_graph(
            train, n_neighbors=15, random_state=3, n_jobs=2,
            use_sorted_updates=sorted_updates,
        )
        out[f"graph{int(sorted_updates)}_i"] = i
        out[f"graph{int(sorted_updates)}_d"] = d
    for quantization in (None, "sq4"):
        index = SearchIndex(train, i, d, random_state=5, quantization=quantization)
        for parallel in (False, True):
            a, b = index.query(queries, 10, epsilon=0.1, parallel=parallel)
            out[f"{quantization}_{int(parallel)}_i"] = a
            out[f"{quantization}_{int(parallel)}_d"] = b
    np.savez(sys.argv[1], **out)
    """
)


def _start_family(tmp_path, tag, env_mode):
    script = tmp_path / "family.py"
    script.write_text(_FAMILY_SCRIPT)
    env = dict(os.environ)
    env.pop("EVOC_INTEGER_DOT", None)
    if env_mode is not None:
        env["EVOC_INTEGER_DOT"] = env_mode
        # A numba cache of its own: the disk cache does not see the family
        env["NUMBA_CACHE_DIR"] = str(tmp_path / f"numba-{tag}")
    out = tmp_path / f"{tag}.npz"
    return subprocess.Popen([sys.executable, str(script), str(out)], env=env), out


@pytest.mark.slow
def test_int8_outputs_identical_across_kernel_families(tmp_path):
    # Graphs (sorted and unsorted updates), exact search and SQ4 search with
    # the int8 rerank, serial and parallel, from two kernel families; the
    # second compiles from scratch, so this takes a minute or two
    other = [m for m in available_s8_modes() if m != S8_DOT_MODE]
    if not other:
        pytest.skip("only one signed integer dot family on this CPU")
    runs = [_start_family(tmp_path, "default", None), _start_family(tmp_path, other[-1], other[-1])]
    for process, _ in runs:
        assert process.wait(timeout=280) == 0
    default, alternative = (np.load(out) for _, out in runs)
    assert sorted(default.files) == sorted(alternative.files)
    for key in default.files:
        np.testing.assert_array_equal(default[key], alternative[key], err_msg=key)
