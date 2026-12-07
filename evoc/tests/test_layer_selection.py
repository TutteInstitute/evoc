"""Tests of the persistence weighting used to select cluster layers."""
import numpy as np
import pytest
from sklearn.datasets import make_blobs

from evoc import EVoC
from evoc.clustering import cluster_embedding


@pytest.fixture(scope="module")
def embedding():
    # Nested structure: 4 groups of 3 sub-blobs each, in 4 dimensions
    rng = np.random.RandomState(0)
    centers = []
    for group in rng.uniform(-20, 20, size=(4, 4)):
        centers.extend(group + rng.normal(scale=3.0, size=(3, 4)))
    X, _ = make_blobs(
        n_samples=3000, centers=np.array(centers), cluster_std=0.6, random_state=1
    )
    return X.astype(np.float32)


def layers(embedding, **kwargs):
    return cluster_embedding(embedding, reproducible_flag=True, **kwargs)[0]


def test_invalid_persistence_weighting(embedding):
    with pytest.raises(ValueError, match="persistence_weighting"):
        layers(embedding, persistence_weighting="size")


@pytest.mark.parametrize("weighting", ["distance", "uniform"])
def test_layers_are_valid(embedding, weighting):
    result = layers(embedding, persistence_weighting=weighting)
    assert len(result) >= 1
    counts = [int(l.max()) + 1 for l in result]
    assert counts == sorted(counts, reverse=True)
    for labels in result:
        assert labels.shape == (embedding.shape[0],)
        assert labels.min() >= -1


def test_uniform_weighting_is_scale_invariant(embedding):
    # Uniform weighting ranks layers by lifetimes in cluster sizes only, which
    # do not change when the embedding is scaled
    base = layers(embedding, persistence_weighting="uniform")
    for scale in (0.1, 10.0):
        scaled = layers(
            np.ascontiguousarray(embedding * scale), persistence_weighting="uniform"
        )
        assert len(scaled) == len(base)
        for a, b in zip(base, scaled):
            np.testing.assert_array_equal(a, b)


def test_evoc_persistence_weighting_pass_through():
    X, _ = make_blobs(n_samples=1200, n_features=32, centers=6, random_state=0)
    X = X.astype(np.float32)
    model = EVoC(random_state=0, prediction_data=True, persistence_weighting="uniform")
    model.fit(X[:1000])
    assert model.prediction_data_.params["persistence_weighting"] == "uniform"
    model.update(X_new=X[1000:], recluster=True)
    assert model.labels_.shape == (1200,)
