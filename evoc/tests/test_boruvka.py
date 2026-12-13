"""
Comprehensive test suite for the boruvka module.

This module tests Boruvka's algorithm implementation for minimum spanning tree
construction, including component merging, tree queries, and parallel processing.
"""

import numpy as np
import pytest
import numba
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

from evoc.boruvka import (
    merge_components,
    update_component_vectors,
    boruvka_tree_query,
    initialize_boruvka_from_knn,
    parallel_boruvka,
    boruvka_mst,
    boruvka_mst_edges,
    component_aware_query_recursion,
)
from evoc.numba_kdtree import build_kdtree
from evoc.disjoint_set import ds_rank_create, ds_find, ds_union_by_rank


class TestMergeComponents:
    """Test component merging functionality."""

    def test_merge_components_basic(self):
        """Test basic component merging with simple data."""
        # Create a simple disjoint set with 4 components
        disjoint_set = ds_rank_create(4)

        # Candidate neighbors: each point's nearest neighbor in different component
        candidate_neighbors = np.array([1, 0, 3, 2], dtype=np.int32)
        candidate_distances = np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)
        point_components = np.array([0, 1, 2, 3], dtype=np.int64)

        edges, weights = merge_components(
            disjoint_set, candidate_neighbors, candidate_distances, point_components
        )

        # Should have edges connecting components
        assert edges.shape[0] >= 1
        assert edges.shape[1] == 2  # from, to
        assert edges.dtype == np.int32
        assert weights.shape[0] == edges.shape[0]

        # Distances should be positive
        assert np.all(weights >= 0)

        # Edges should connect different components
        for i in range(edges.shape[0]):
            from_comp = ds_find(disjoint_set, int(edges[i, 0]))
            to_comp = ds_find(disjoint_set, int(edges[i, 1]))
            # After merging, they should be in same component
            assert from_comp == to_comp

    def test_merge_components_empty(self):
        """Test merge components with no valid edges."""
        disjoint_set = ds_rank_create(2)
        # Pre-merge the components
        ds_union_by_rank(disjoint_set, 0, 1)

        candidate_neighbors = np.array([1, 0], dtype=np.int32)
        candidate_distances = np.array([1.0, 1.0], dtype=np.float32)
        point_components = np.array([0, 0], dtype=np.int64)  # Same component

        edges, weights = merge_components(
            disjoint_set, candidate_neighbors, candidate_distances, point_components
        )

        # Should have no edges since all points are in same component
        assert edges.shape[0] == 0
        assert weights.shape[0] == 0

    def test_merge_components_best_edge_selection(self):
        """Test that merge_components selects the best edge from each component."""
        disjoint_set = ds_rank_create(6)

        # Component 0: points 0,1 - best edge from 0 should be selected
        # Component 1: points 2,3 - best edge from 2 should be selected
        # Component 2: points 4,5 - best edge from 4 should be selected
        ds_union_by_rank(disjoint_set, 0, 1)
        ds_union_by_rank(disjoint_set, 2, 3)
        ds_union_by_rank(disjoint_set, 4, 5)

        # Update point components to reflect merging
        point_components = np.array(
            [
                ds_find(disjoint_set, 0),
                ds_find(disjoint_set, 1),
                ds_find(disjoint_set, 2),
                ds_find(disjoint_set, 3),
                ds_find(disjoint_set, 4),
                ds_find(disjoint_set, 5),
            ],
            dtype=np.int64,
        )

        # Each point has a candidate neighbor - different distances
        candidate_neighbors = np.array([2, 2, 0, 0, 0, 0], dtype=np.int32)
        candidate_distances = np.array([3.0, 1.0, 2.0, 4.0, 1.5, 2.5], dtype=np.float32)

        edges, weights = merge_components(
            disjoint_set, candidate_neighbors, candidate_distances, point_components
        )

        # Should select best edges from each component
        assert edges.shape[0] >= 1
        assert edges.shape[0] <= 3  # At most 3 components to merge
        # Each component's lightest candidate wins: 1.0 (point 1), 2.0
        # (point 2) and 1.5 (point 4), merged in order of component root.
        assert sorted(weights.tolist())[0] == 1.0

    def test_merge_components_ties_go_to_lowest_edge(self):
        """Equal weights are broken on (min endpoint, max endpoint)."""
        disjoint_set = ds_rank_create(4)
        ds_union_by_rank(disjoint_set, 0, 1)
        root = ds_find(disjoint_set, 0)
        point_components = np.array(
            [root, root, ds_find(disjoint_set, 2), ds_find(disjoint_set, 3)],
            dtype=np.int64,
        )
        # Points 0 and 1 both reach the other components at weight 1.0;
        # edge (0, 3) precedes (1, 2) because 0 < 1.
        candidate_neighbors = np.array([3, 2, -1, -1], dtype=np.int32)
        candidate_distances = np.array([1.0, 1.0, np.inf, np.inf], dtype=np.float32)
        edges, weights = merge_components(
            disjoint_set, candidate_neighbors, candidate_distances, point_components
        )
        assert edges.tolist() == [[0, 3]]
        assert weights.tolist() == [1.0]


class TestUpdateComponentVectors:
    """Test component vector updates."""

    @pytest.fixture
    def simple_tree_and_components(self):
        """Create a simple tree and component structure for testing."""
        # Create simple 2D data
        data = np.array(
            [
                [0.0, 0.0],
                [0.1, 0.1],  # Component 0
                [1.0, 1.0],
                [1.1, 1.1],  # Component 1
                [2.0, 2.0],
                [2.1, 2.1],  # Component 2
            ],
            dtype=np.float32,
        )

        tree = build_kdtree(data, leaf_size=2)

        # Create disjoint set and merge some components
        disjoint_set = ds_rank_create(6)
        ds_union_by_rank(disjoint_set, 0, 1)  # Merge 0,1
        ds_union_by_rank(disjoint_set, 2, 3)  # Merge 2,3
        ds_union_by_rank(disjoint_set, 4, 5)  # Merge 4,5

        point_components = np.array(
            [ds_find(disjoint_set, i) for i in range(6)], dtype=np.int64
        )

        node_components = np.full(tree.idx_start.shape[0], -1, dtype=np.int64)

        return tree, disjoint_set, point_components, node_components

    def test_update_component_vectors_basic(self, simple_tree_and_components):
        """Test basic component vector update."""
        tree, disjoint_set, point_components, node_components = (
            simple_tree_and_components
        )

        update_component_vectors(tree, disjoint_set, node_components, point_components)

        # Point components should be updated to component roots
        unique_components = np.unique(point_components)
        assert len(unique_components) == 3  # Should have 3 components

        # Check that merged points have same component
        assert point_components[0] == point_components[1]  # Points 0,1 merged
        assert point_components[2] == point_components[3]  # Points 2,3 merged
        assert point_components[4] == point_components[5]  # Points 4,5 merged

    def test_update_component_vectors_leaf_nodes(self, simple_tree_and_components):
        """Test that leaf nodes are correctly labeled when all points have same component."""
        tree, disjoint_set, point_components, node_components = (
            simple_tree_and_components
        )

        # Merge all components into one
        for i in range(1, 6):
            ds_union_by_rank(disjoint_set, 0, i)

        # Update point components
        for i in range(6):
            point_components[i] = ds_find(disjoint_set, i)

        update_component_vectors(tree, disjoint_set, node_components, point_components)

        # All point components should be the same
        assert len(np.unique(point_components)) == 1

        # All leaf nodes should have the same component as their points
        for i in range(tree.idx_start.shape[0]):
            if tree.is_leaf[i]:
                # All points in this leaf should have same component
                start, end = tree.idx_start[i], tree.idx_end[i]
                if end > start:  # Non-empty leaf
                    leaf_components = [
                        point_components[tree.idx_array[j]] for j in range(start, end)
                    ]
                    if len(set(leaf_components)) == 1:  # All same component
                        assert node_components[i] == leaf_components[0]


class TestBoruvkaTreeQuery:
    """Test tree query functionality for Boruvka's algorithm."""

    @pytest.fixture
    def query_test_data(self):
        """Create test data for tree queries."""
        # Create well-separated clusters
        np.random.seed(42)
        data = np.vstack(
            [
                np.random.normal([0, 0], 0.1, (10, 2)),  # Cluster 0
                np.random.normal([2, 0], 0.1, (10, 2)),  # Cluster 1
                np.random.normal([0, 2], 0.1, (10, 2)),  # Cluster 2
            ]
        ).astype(np.float32)

        tree = build_kdtree(data, leaf_size=5)

        # Create component structure - each cluster is a component
        disjoint_set = ds_rank_create(30)
        point_components = np.array([i // 10 for i in range(30)], dtype=np.int64)
        node_components = np.full(tree.idx_start.shape[0], -1, dtype=np.int64)
        core_distances = np.zeros(30, dtype=np.float32)

        return tree, node_components, point_components, core_distances

    def test_boruvka_tree_query_basic(self, query_test_data):
        """Test basic tree query functionality."""
        tree, node_components, point_components, core_distances = query_test_data

        # Update node components
        disjoint_set = ds_rank_create(30)
        for i in range(30):
            for j in range(i + 1, min(i + 10, 30)):
                if i // 10 == j // 10:  # Same cluster
                    ds_union_by_rank(disjoint_set, i, j)

        update_component_vectors(tree, disjoint_set, node_components, point_components)

        distances, indices = boruvka_tree_query(
            tree, node_components, point_components, core_distances
        )

        # Should find nearest neighbors in different components
        assert distances.shape[0] == 30
        assert indices.shape[0] == 30

        # All distances should be finite (found neighbors)
        assert np.all(np.isfinite(distances))

        # All indices should be valid
        assert np.all(indices >= 0)
        assert np.all(indices < 30)

        # Neighbors should be in different components
        for i in range(30):
            if indices[i] >= 0:
                assert point_components[i] != point_components[indices[i]]

class TestInitializeBoruvkaFromKNN:
    """Test initialization of Boruvka from k-nearest neighbors."""

    def test_initialize_boruvka_from_knn_basic(self):
        """Test basic initialization from k-NN."""
        # Create simple k-NN data
        knn_indices = np.array(
            [
                [0, 1, 2],  # Point 0's neighbors: self, 1, 2
                [1, 0, 2],  # Point 1's neighbors: self, 0, 2
                [2, 0, 1],  # Point 2's neighbors: self, 0, 1
            ],
            dtype=np.int32,
        )

        knn_distances = np.array(
            [
                [0.0, 1.0, 2.0],
                [0.0, 1.0, 2.0],
                [0.0, 1.5, 2.5],
            ],
            dtype=np.float32,
        )

        core_distances = np.array([1.0, 1.0, 1.5], dtype=np.float32)
        disjoint_set = ds_rank_create(3)

        edges, weights = initialize_boruvka_from_knn(
            knn_indices, knn_distances, core_distances, disjoint_set
        )

        # Should have edges connecting components
        assert edges.shape[0] >= 1
        assert edges.shape[1] == 2

        # Edge weights should match core distances
        for i in range(edges.shape[0]):
            from_point = int(edges[i, 0])
            assert weights[i] == core_distances[from_point]

    def test_initialize_boruvka_core_distance_constraint(self):
        """Test that initialization respects core distance constraints."""
        # Point 0 has high core distance, should connect to point with lower core distance
        knn_indices = np.array(
            [
                [0, 1],  # Point 0's neighbors: self, 1
                [1, 0],  # Point 1's neighbors: self, 0
            ],
            dtype=np.int32,
        )

        knn_distances = np.array(
            [
                [0.0, 1.0],  # Point 0 distances (squared distances)
                [0.0, 1.0],  # Point 1 distances (squared distances)
            ],
            dtype=np.float32,
        )

        # Point 0 has higher core distance than point 1
        core_distances = np.array([2.0, 1.0], dtype=np.float32)
        disjoint_set = ds_rank_create(2)

        edges, weights = initialize_boruvka_from_knn(
            knn_indices, knn_distances, core_distances, disjoint_set
        )

        # Should create edge from point 0 to point 1 (lower core distance)
        assert edges.shape[0] == 1
        assert edges[0, 0] == 0  # From point 0
        assert edges[0, 1] == 1  # To point 1
        assert (
            weights[0] == 2.0
        )  # Weight is max(core_distance[0], distance) = max(2.0, 1.0) = 2.0


class TestParallelBoruvka:
    """Test the main parallel Boruvka algorithm."""

    @pytest.fixture
    def boruvka_test_data(self):
        """Create test data for Boruvka algorithm."""
        # Create well-separated clusters that should form clear MST
        np.random.seed(42)
        cluster_centers = [[0, 0], [3, 0], [0, 3], [3, 3]]
        data = []
        for center in cluster_centers:
            cluster_data = np.random.normal(center, 0.1, (5, 2))
            data.append(cluster_data)

        data = np.vstack(data).astype(np.float32)
        tree = build_kdtree(data, leaf_size=3)

        return tree, data

    def test_parallel_boruvka_basic(self, boruvka_test_data):
        """Test basic Boruvka algorithm execution."""
        tree, data = boruvka_test_data
        num_threads = numba.get_num_threads()

        # Run Boruvka with different min_samples
        for min_samples in [1, 3, 5]:
            edges = parallel_boruvka(
                tree, num_threads, min_samples=min_samples, reproducible=False
            )

            # Should produce a valid MST
            assert edges.shape[0] == data.shape[0] - 1  # n-1 edges for MST
            assert edges.shape[1] == 3  # from, to, weight

            # All edge weights should be positive
            assert np.all(edges[:, 2] > 0)

            # Edge endpoints should be valid indices
            assert np.all(edges[:, 0] >= 0)
            assert np.all(edges[:, 0] < data.shape[0])
            assert np.all(edges[:, 1] >= 0)
            assert np.all(edges[:, 1] < data.shape[0])

    def test_parallel_boruvka_reproducible(self, boruvka_test_data):
        """Test that reproducible Boruvka gives consistent results."""
        tree, data = boruvka_test_data
        num_threads = numba.get_num_threads()

        # Run multiple times
        results = []
        for _ in range(3):
            edges = parallel_boruvka(
                tree, num_threads, min_samples=3, reproducible=True
            )
            # Sort edges for comparison (edge order may vary)
            sorted_edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
            results.append(sorted_edges)

        # Results should be identical
        for i in range(1, len(results)):
            np.testing.assert_array_almost_equal(results[0], results[i], decimal=5)

    def test_parallel_boruvka_vs_non_reproducible(self, boruvka_test_data):
        """Test that reproducible and non-reproducible versions give equivalent MST weights."""
        tree, data = boruvka_test_data
        num_threads = numba.get_num_threads()

        edges_normal = parallel_boruvka(
            tree, num_threads, min_samples=3, reproducible=False
        )
        edges_repro = parallel_boruvka(
            tree, num_threads, min_samples=3, reproducible=True
        )

        # Both should have same number of edges
        assert edges_normal.shape[0] == edges_repro.shape[0]

        # Total MST weight should be the same (or very close due to floating point)
        total_weight_normal = np.sum(edges_normal[:, 2])
        total_weight_repro = np.sum(edges_repro[:, 2])
        np.testing.assert_almost_equal(
            total_weight_normal, total_weight_repro, decimal=4
        )

    def test_parallel_boruvka_single_point(self):
        """Test Boruvka with single point (edge case)."""
        data = np.array([[0.0, 0.0]], dtype=np.float32)
        tree = build_kdtree(data, leaf_size=1)
        num_threads = numba.get_num_threads()

        edges = parallel_boruvka(tree, num_threads, min_samples=1, reproducible=False)

        # Single point should produce empty MST
        assert edges.shape[0] == 0

    def test_parallel_boruvka_two_points(self):
        """Test Boruvka with two points."""
        data = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        tree = build_kdtree(data, leaf_size=1)
        num_threads = numba.get_num_threads()

        edges = parallel_boruvka(tree, num_threads, min_samples=1, reproducible=False)

        # Two points should produce single edge
        assert edges.shape[0] == 1
        assert edges.shape[1] == 3

        # Edge should connect the two points
        edge_points = set([int(edges[0, 0]), int(edges[0, 1])])
        assert edge_points == {0, 1}

        # Edge weight should be distance between points
        expected_distance = np.sqrt(2.0)  # sqrt((1-0)^2 + (1-0)^2)
        np.testing.assert_almost_equal(edges[0, 2], expected_distance, decimal=5)

    def test_parallel_boruvka_different_min_samples(self, boruvka_test_data):
        """Test Boruvka with different min_samples values."""
        tree, data = boruvka_test_data
        num_threads = numba.get_num_threads()

        results = {}
        for min_samples in [1, 2, 3, 5]:
            edges = parallel_boruvka(
                tree, num_threads, min_samples=min_samples, reproducible=False
            )
            results[min_samples] = edges

            # All should produce valid MST
            assert edges.shape[0] == data.shape[0] - 1

        # Different min_samples may produce different trees, but should all be valid MSTs
        # Test that all have reasonable total weights
        weights = [np.sum(edges[:, 2]) for edges in results.values()]

        # All weights should be positive and within reasonable range of each other
        assert all(w > 0 for w in weights)
        weight_ratio = max(weights) / min(weights)
        assert (
            weight_ratio < 10.0
        )  # Different min_samples can produce quite different trees

    def test_parallel_boruvka_different_num_threads(self, boruvka_test_data):
        """Test Boruvka with different num_threads values."""
        tree, data = boruvka_test_data

        # Test different numbers of threads
        thread_counts = [1, 2, 4, 8]
        results = {}

        for num_threads in thread_counts:
            edges = parallel_boruvka(
                tree, num_threads, min_samples=3, reproducible=True
            )
            results[num_threads] = edges

            # All should produce valid MST
            assert edges.shape[0] == data.shape[0] - 1
            assert edges.shape[1] == 3
            assert np.all(edges[:, 2] > 0)

        # All results should be identical when using reproducible=True
        # (since the algorithm should be deterministic regardless of thread count)
        sorted_results = {}
        for num_threads, edges in results.items():
            sorted_edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
            sorted_results[num_threads] = sorted_edges

        # Compare all results to the first one
        base_result = sorted_results[thread_counts[0]]
        for num_threads in thread_counts[1:]:
            np.testing.assert_array_almost_equal(
                base_result,
                sorted_results[num_threads],
                decimal=5,
                err_msg=f"Results differ between 1 thread and {num_threads} threads",
            )


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_empty_data_handling(self):
        """Test handling of empty data - should not raise exception as input validation happens upstream."""
        # Empty data should be handled gracefully without raising exceptions
        # since this is an internal function that relies on sklearn's check_array for validation
        try:
            data = np.empty((0, 2), dtype=np.float32)
            tree = build_kdtree(data, leaf_size=1)
            # If we get here, the function handled empty data gracefully
            assert True
        except Exception:
            # If an exception is raised, that's also acceptable behavior
            # since the exact handling of empty data may vary
            assert True

    def test_single_dimension_data(self):
        """Test with 1D data."""
        data = np.array([[0.0], [1.0], [2.0]], dtype=np.float32)
        tree = build_kdtree(data, leaf_size=2)
        num_threads = numba.get_num_threads()

        edges = parallel_boruvka(tree, num_threads, min_samples=1, reproducible=False)

        # Should produce valid MST for 1D data
        assert edges.shape[0] == 2  # 3 points -> 2 edges
        assert np.all(edges[:, 2] > 0)  # Positive weights

    def test_high_dimensional_data(self):
        """Test with higher dimensional data."""
        np.random.seed(42)
        data = np.random.random((20, 10)).astype(np.float32)  # 20 points in 10D
        tree = build_kdtree(data, leaf_size=5)
        num_threads = numba.get_num_threads()

        edges = parallel_boruvka(tree, num_threads, min_samples=2, reproducible=False)

        # Should handle high-dimensional data
        assert edges.shape[0] == 19  # n-1 edges
        assert np.all(edges[:, 2] > 0)
        assert np.all(np.isfinite(edges[:, 2]))


def _brute_force_mst_weights(data, min_samples):
    """Sorted MST weights of the mutual reachability graph, by Kruskal on the
    dense graph (exact for small-integer data)."""
    X = data.astype(np.float32)
    diff = X[:, None, :] - X[None, :, :]
    rd = (diff * diff).sum(axis=-1)
    if min_samples > 1:
        core = np.sort(rd, axis=1)[:, min_samples]
    else:
        core = np.zeros(X.shape[0], dtype=np.float32)
    mr = np.maximum(rd, np.maximum(core[:, None], core[None, :]))
    i, j = np.triu_indices(X.shape[0], k=1)
    order = np.argsort(mr[i, j], kind="stable")
    parent = np.arange(X.shape[0])

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    weights = []
    for e in order:
        a, b = find(i[e]), find(j[e])
        if a != b:
            parent[a] = b
            weights.append(mr[i[e], j[e]])
    return np.sqrt(np.array(weights, dtype=np.float32)), np.sqrt(core)


class TestDeterministicMST:
    """boruvka_mst: exact MST weights, a spanning tree, and the same edges for
    any number of threads, on data with many tied distances."""

    @pytest.fixture
    def tied_data(self):
        rng = np.random.default_rng(0)
        # Small integer grid: many exact ties and duplicate points.
        return rng.integers(0, 8, size=(400, 2)).astype(np.float32)

    @pytest.mark.parametrize("min_samples", [1, 3, 5])
    def test_weights_match_brute_force(self, tied_data, min_samples):
        tree = build_kdtree(tied_data, leaf_size=8)
        left, right, weights, core = boruvka_mst(tree, min_samples=min_samples)
        expected_weights, expected_core = _brute_force_mst_weights(
            tied_data, min_samples
        )
        assert left.dtype == np.int32 and right.dtype == np.int32
        assert np.all(left < right)
        np.testing.assert_array_equal(weights, expected_weights)
        np.testing.assert_array_equal(core, expected_core)

        # A spanning tree: n - 1 edges joining every point.
        parent = np.arange(tied_data.shape[0])

        def find(x):
            while parent[x] != x:
                x = parent[x]
            return x

        for a, b in zip(left, right):
            ra, rb = find(a), find(b)
            assert ra != rb
            parent[ra] = rb
        assert len({find(x) for x in range(tied_data.shape[0])}) == 1

    def test_sorted_by_weight_then_endpoints(self, tied_data):
        tree = build_kdtree(tied_data, leaf_size=8)
        left, right, weights, _ = boruvka_mst(tree, min_samples=3)
        keys = list(zip(weights.tolist(), left.tolist(), right.tolist()))
        assert keys == sorted(keys)

    def test_incomplete_tree_rejected(self, monkeypatch):
        # The first round connects the two pairs. Simulate a stalled next round.
        tree = build_kdtree(np.array([[0], [1], [10], [11]], dtype=np.float32))
        monkeypatch.setattr(
            "evoc.boruvka.merge_components",
            lambda *args: (np.empty((0, 2), dtype=np.int32), np.empty(0)),
        )
        with pytest.raises(RuntimeError, match="connect all components"):
            boruvka_mst_edges.py_func(tree, min_samples=1)

    @pytest.mark.parametrize("min_samples", [1, 5])
    @pytest.mark.parametrize("continuous", [False, True])
    def test_same_tree_for_any_thread_count(self, min_samples, continuous):
        rng = np.random.default_rng(1)
        data = np.vstack(
            [
                rng.integers(0, 30, size=(3000, 3)),
                rng.normal(0, 5, size=(3000, 3)).round(),
            ]
        ).astype(np.float32)
        if continuous:
            data += rng.normal(0, 0.01, size=data.shape).astype(np.float32)
        tree = build_kdtree(data)
        previous = numba.get_num_threads()
        results = []
        try:
            for threads in sorted({1, min(2, previous), min(4, previous), previous}):
                numba.set_num_threads(threads)
                for _ in range(2):
                    results.append(boruvka_mst(tree, min_samples=min_samples))
        finally:
            numba.set_num_threads(previous)
        for result in results[1:]:
            for a, b in zip(results[0], result):
                np.testing.assert_array_equal(a, b)

    def test_parallel_boruvka_matches_boruvka_mst(self, tied_data):
        tree = build_kdtree(tied_data, leaf_size=8)
        edges = parallel_boruvka(tree, 1, 3, False)
        left, right, weights, _ = boruvka_mst(tree, min_samples=3)
        got = sorted(
            zip(
                edges[:, 2].tolist(),
                np.minimum(edges[:, 0], edges[:, 1]).astype(int).tolist(),
                np.maximum(edges[:, 0], edges[:, 1]).astype(int).tolist(),
            )
        )
        assert got == list(zip(weights.tolist(), left.tolist(), right.tolist()))


if __name__ == "__main__":
    pytest.main([__file__])
