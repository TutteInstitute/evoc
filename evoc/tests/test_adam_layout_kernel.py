"""Tests of the Adam layout kernel against plain-Python statements of its
event sequence (UMAP's ``test_radial_table_adam.py``)."""
import numpy as np
import pytest

from evoc.node_embedding import (
    FIRING_RATE_ONE,
    edge_fired_count,
    edge_firing,
    firing_rates_from_epochs,
    make_epochs_per_sample,
    negatives_for_firing,
)


def stateful_replay(epochs_per_sample, n_epochs, negative_sample_rate):
    """EVoC's stateful schedule (float32, as ``layout_epoch`` runs it): which
    edges fire in each epoch, and the negatives each edge draws in total."""
    epochs_per_sample = epochs_per_sample.astype(np.float32)
    epn = epochs_per_sample / np.float32(negative_sample_rate) * np.float32(1.5)
    next_sample = epochs_per_sample.copy()
    next_negative = epn.copy()
    keep = epochs_per_sample <= n_epochs - 1
    fired = np.zeros((n_epochs, epochs_per_sample.shape[0]), dtype=bool)
    negatives = np.zeros(epochs_per_sample.shape[0], dtype=np.int64)
    for n in range(n_epochs):
        active = keep & (next_sample <= n)
        fired[n] = active
        next_sample[active] += epochs_per_sample[active]
        k = ((np.float32(n) - next_negative[active]) / epn[active]).astype(np.int64)
        negatives[active] += k
        next_negative[active] += k.astype(np.float32) * epn[active]
    return fired, negatives


def stateless_replay(firing_rates, n_epochs, negatives_per_firing):
    fired = np.zeros((n_epochs, firing_rates.shape[0]), dtype=bool)
    negatives = np.zeros(firing_rates.shape[0], dtype=np.int64)
    for n in range(n_epochs):
        for k in range(firing_rates.shape[0]):
            count = edge_firing(firing_rates[k], n)
            if count:
                fired[n, k] = True
                negatives[k] += negatives_for_firing(count, negatives_per_firing)
    return fired, negatives


@pytest.mark.parametrize("negative_sample_rate", [1.0, 5.0])
def test_stateless_schedule_matches_stateful(negative_sample_rate):
    rng = np.random.RandomState(7)
    n_epochs = 200
    weights = np.concatenate(
        [np.ones(40), rng.uniform(0.0, 1.0, 3000), [0.5, 0.4, 0.25, 1 / 1.5, 0.004]]
    ).astype(np.float32)
    epochs_per_sample = make_epochs_per_sample(weights, n_epochs)
    firing_rates = firing_rates_from_epochs(epochs_per_sample, n_epochs)
    fired, negatives = stateful_replay(epochs_per_sample, n_epochs, negative_sample_rate)
    new_fired, new_negatives = stateless_replay(
        firing_rates, n_epochs, negative_sample_rate / 1.5
    )
    # Same firing epochs except at rare rounding boundaries
    assert np.mean(fired != new_fired) < 1e-3
    np.testing.assert_array_equal(fired.sum(axis=0)[:40], new_fired.sum(axis=0)[:40])
    # Negatives are counted at the ideal firing times k * epochs_per_sample
    # rather than the epoch they fire in: at most ceil(c) apart per edge
    c = negative_sample_rate / 1.5
    assert np.abs(negatives - new_negatives).max() <= np.ceil(c)
    assert abs(new_negatives.sum() / negatives.sum() - 1.0) < 0.005
    # Edges the stateful schedule never samples never fire
    never = epochs_per_sample > n_epochs - 1
    assert never.any()
    assert np.all(firing_rates[never] == 0)
    assert not new_fired[:, never].any()


def test_firing_rate_fixed_point():
    epochs_per_sample = np.array([1.0, 2.0, 2.5, 3.0, 150.0], dtype=np.float32)
    rates = firing_rates_from_epochs(epochs_per_sample, 200)
    assert rates[0] == FIRING_RATE_ONE
    # Firings that land exactly on an epoch are on time
    for k, eps in enumerate(epochs_per_sample[:4]):
        epochs = [n for n in range(1, 31) if edge_firing(rates[k], n)]
        expected = [int(np.ceil(j * eps)) for j in range(1, 100) if j * eps <= 30]
        assert epochs == expected
        assert all(edge_fired_count(rates[k], n) == j + 1 for j, n in enumerate(epochs))


@pytest.mark.parametrize("c", [2 / 3, 1.0, 10 / 3])
def test_negatives_for_firing(c):
    counts = [negatives_for_firing(k, c) for k in range(1, 200)]
    assert min(counts) >= 0
    # Cumulative count max(floor(k c) - 1, 0): one fewer than k c overall
    assert np.cumsum(counts)[-1] == max(int(np.floor(199 * c)) - 1, 0)
    if c >= 1:
        # UMAP's per-firing form
        umap = [
            int(np.floor(k * c)) - int(np.floor((k - 1) * c)) - (k == 1)
            for k in range(1, 200)
        ]
        assert counts == umap
