"""Initialisation forests whose split sides are decided on SQ8 codes."""

import numba
import numpy as np
import pytest

import evoc.knn_graph as kg
from evoc.hybrid_forest import _dense_plane, make_hybrid_leaf_array
from evoc.integer_dot import dot_u8
from evoc.knn_graph import knn_graph
from evoc.sq8_trees import _code_side, _quantize_plane, encode_tree_codes


def _clustered(n, dim, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((20, dim)).astype(np.float32) * 3
    labels = rng.integers(0, 20, n)
    return (centres[labels] + rng.standard_normal((n, dim))).astype(np.float32)


@numba.njit
def _float_and_code_margins(data, codes, lo, scales, p, q, angular):
    dim = data.shape[1]
    plane = np.empty(dim, np.float32)
    offset = _dense_plane(data, p, q, plane, angular)
    weights = np.zeros((1, codes.shape[1]), np.int8)
    threshold = _quantize_plane(plane, offset, lo, scales, weights)
    n = data.shape[0]
    margins = np.empty(n, np.float64)
    sides = np.empty(n, np.uint8)
    for i in range(n):
        m = np.float64(offset)
        for d in range(dim):
            m += plane[d] * data[i, d]
        margins[i] = m
        sides[i] = _code_side(dot_u8(codes, i, weights), threshold, np.uint64(1), i)
    return margins, sides


@pytest.mark.parametrize("angular", [False, True])
@pytest.mark.parametrize("dim", [200, 768])
def test_code_sides_match_float_sides_away_from_the_plane(angular, dim):
    data = _clustered(3000, dim)
    if angular:
        data /= np.linalg.norm(data, axis=1, keepdims=True)
    codes, lo, scales, _ = encode_tree_codes(data)
    for p, q in [(3, 1700), (10, 20), (2999, 0)]:
        margins, sides = _float_and_code_margins(data, codes, lo, scales, p, q, angular)
        float_sides = (margins < 0).astype(np.uint8)
        # Quantization error is a small fraction of the margin spread
        far = np.abs(margins) > 0.05 * np.abs(margins).max()
        assert far.mean() > 0.25
        assert np.mean(sides[far] == float_sides[far]) > 0.999
        assert np.mean(sides == float_sides) > 0.97


def _check_partition(leaves, n, n_trees, leaf_size):
    counts = np.bincount(leaves[leaves >= 0], minlength=n)
    assert np.all(counts == n_trees)
    sizes = (leaves >= 0).sum(axis=1)
    assert sizes.max() <= leaf_size and sizes.min() > 0


@pytest.mark.parametrize("angular", [False, True])
def test_code_forest_is_a_partition(angular):
    data = _clustered(20000, 160)
    codes = encode_tree_codes(data)
    leaves = make_hybrid_leaf_array(data, 4, 50, 7, angular=angular, codes=codes)
    _check_partition(leaves, data.shape[0], 4, 50)
    # A small local budget sends nodes through the breadth-first level passes
    leaves = make_hybrid_leaf_array(
        data, 4, 50, 7, angular=angular, codes=codes, local_bytes=4096
    )
    _check_partition(leaves, data.shape[0], 4, 50)


def test_code_forest_is_thread_count_independent():
    data = _clustered(20000, 160)
    codes = encode_tree_codes(data)
    original = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        one = make_hybrid_leaf_array(data, 3, 40, 11, codes=codes, local_bytes=8192)
        numba.set_num_threads(original)
        many = make_hybrid_leaf_array(data, 3, 40, 11, codes=codes, local_bytes=8192)
    finally:
        numba.set_num_threads(original)
    np.testing.assert_array_equal(one, many)


def test_code_forest_rejects_bit_data():
    data = np.zeros((100, 32), dtype=np.uint8)
    with pytest.raises(ValueError, match="SQ8"):
        make_hybrid_leaf_array(data, 2, 10, 0, bit=True, codes=(data, None, None))


def _recall(ind, unit, k):
    true = np.argsort(-(unit @ unit.T), axis=1)[:, :k]
    return np.mean([np.intersect1d(a, b).size / k for a, b in zip(ind, true)])


def test_tree_codes_graph_recall():
    data = _clustered(4000, 576)
    unit = data / np.linalg.norm(data, axis=1, keepdims=True)
    k = 10
    coded, _ = knn_graph(data, n_neighbors=k, random_state=0, progressive_build=True)
    plain, _ = knn_graph(
        data, n_neighbors=k, random_state=0, progressive_build=True, tree_codes=False
    )
    assert _recall(coded, unit, k) >= _recall(plain, unit, k) - 0.01


def test_tree_codes_and_projection_selection(monkeypatch):
    code_calls = []
    projections = []
    original_codes = kg.sq8_build_codes
    original_project = kg.project_for_trees

    def recording_codes(data):
        code_calls.append(data.shape)
        return original_codes(data)

    def recording_project(data, *args, **kwargs):
        projections.append(data.shape)
        return original_project(data, *args, **kwargs)

    monkeypatch.setattr(kg, "sq8_build_codes", recording_codes)
    monkeypatch.setattr(kg, "project_for_trees", recording_project)
    narrow, wide, wider = _clustered(1500, 160), _clustered(1500, 576), _clustered(1500, 1100)
    # "auto" follows the progressive build
    knn_graph(narrow, n_neighbors=5, random_state=0, progressive_build="auto")
    assert code_calls == []
    knn_graph(wide, n_neighbors=5, random_state=0, progressive_build="auto")
    assert code_calls == [(1500, 576)]
    knn_graph(narrow, n_neighbors=5, random_state=0, progressive_build=True)
    assert code_calls == [(1500, 576), (1500, 160)]
    del code_calls[:]
    knn_graph(wide, n_neighbors=5, random_state=0, progressive_build="auto", tree_codes=False)
    knn_graph(wide, n_neighbors=5, random_state=0, progressive_build=False)
    knn_graph(wider, n_neighbors=5, random_state=0, progressive_build=False)
    assert code_calls == []
    assert projections == []
    knn_graph(narrow, n_neighbors=5, random_state=0, progressive_build=False, tree_codes=True)
    assert code_calls == [(1500, 160)]
    # The projected forest only replaces float trees (no SQ8 trees) of 1024+
    # features when a progressive build is allowed
    knn_graph(wider, n_neighbors=5, random_state=0, progressive_build="auto", tree_codes=False)
    assert projections == [(1500, 1100)]
    knn_graph(wider, n_neighbors=5, random_state=0, progressive_build="auto")
    assert projections == [(1500, 1100)]


def test_projected_forest_recall():
    data = _clustered(3000, 1100)
    unit = data / np.linalg.norm(data, axis=1, keepdims=True)
    k = 10
    projected, _ = knn_graph(
        data, n_neighbors=k, random_state=0, progressive_build=True, tree_codes=False
    )
    assert _recall(projected, unit, k) > 0.95


def test_tree_codes_validation():
    with pytest.raises(ValueError, match="tree_codes"):
        knn_graph(_clustered(200, 300), n_neighbors=5, tree_codes="yes")
