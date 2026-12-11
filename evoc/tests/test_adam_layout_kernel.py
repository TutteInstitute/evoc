"""Tests of the Adam layout kernel against plain-Python statements of its
event sequence (UMAP's ``test_radial_table_adam.py``)."""
import numpy as np
import pytest

from evoc.node_embedding import (
    FIRING_RATE_ONE,
    edge_fired_count,
    edge_fires,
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


# ----------------------------------------------- kernel against a reference
from evoc.node_embedding import (  # noqa: E402
    ADAM_LOOKUP_BITS,
    attraction_coefficient,
    get_range_limits,
    make_adam_attraction_table,
    make_adam_repulsion_table,
    projection_order_and_source_ranks,
    radial_lookup,
    resolve_source_samples,
    source_forces,
    tanh_repulsion_coefficient,
)

_MASK64 = (1 << 64) - 1


def random_graph(rng, n, k, dim):
    """A random graph with sorted rows, random positions and firing rates."""
    indptr = np.zeros(n + 1, dtype=np.int64)
    rows = []
    for i in range(n):
        degree = rng.randint(1, k + 1)
        targets = np.sort(rng.choice(np.delete(np.arange(n), i), degree, replace=False))
        rows.append(targets)
        indptr[i + 1] = indptr[i] + degree
    indices = np.concatenate(rows).astype(np.int32)
    weights = rng.uniform(0.0, 1.0, indices.shape[0]).astype(np.float32)
    firing_rates = firing_rates_from_epochs(make_epochs_per_sample(weights, 50), 50)
    embedding = rng.normal(scale=3.0, size=(n, dim)).astype(np.float32)
    return embedding, indptr, indices, firing_rates


def splitmix64(x):
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def reference_negative_rows(source, n_vertices, indptr, indices, rates, epoch, c,
                            hash_key, order, ranks, selection_range, exclude):
    """Negative rows of a source, in order, as plain Python: the sum of its
    firing edges' counts drawn from one Weyl sequence over its window."""
    if selection_range < n_vertices:
        start = get_range_limits(ranks[source], selection_range, n_vertices)
    else:
        start = 0
    neighbours = set(int(t) for t in indices[indptr[source]:indptr[source + 1]])
    drawn = lambda k: max(int(np.floor(k * c)) - 1, 0)
    total = 0
    for e in range(indptr[source], indptr[source + 1]):
        rate = int(rates[e])
        if epoch < 1 or (epoch * rate) >> 31 == ((epoch - 1) * rate) >> 31:
            continue
        fired = (epoch * rate) >> 31
        total += drawn(fired) - drawn(fired - 1)
    x = splitmix64(
        hash_key
        ^ ((source * 0x9E3779B97F4A7C15) & _MASK64)
        ^ ((epoch * 0xD1B54A32D192ED03) & _MASK64)
    )
    rows = []
    for _ in range(total):
        x = (x + 0x9E3779B9) & 0xFFFFFFFF
        node = int(order[start + ((x * selection_range) >> 32)])
        if exclude and (node == source or node in neighbours):
            continue
        rows.append(node)
    return rows


def reference_source_gradient(source, embedding, indptr, indices, rates, epoch, c,
                              negative_rows, noise_level, gamma, scale, tanh_cap,
                              tables):
    """A source's summed gradient (attraction, then repulsion) as plain Python."""
    current = embedding[source]
    positives = [
        int(indices[e])
        for e in range(indptr[source], indptr[source + 1])
        if epoch >= 1 and (epoch * int(rates[e])) >> 31 > ((epoch - 1) * int(rates[e])) >> 31
    ]
    attraction_table, repulsion_table = tables
    gradient = np.zeros(embedding.shape[1], dtype=np.float64)
    for row in positives:
        delta = current - embedding[row]
        t = np.float32(np.dot(delta, delta))
        if t > 0:
            coeff = -1.0 if attraction_table is None else radial_lookup(
                t, attraction_table, ADAM_LOOKUP_BITS
            )
            coeff = attraction_coefficient(t, noise_level) if coeff < 0 else -coeff
            gradient += coeff * delta
    for row in negative_rows:
        delta = current - embedding[row]
        t = np.float32(np.dot(delta, delta))
        if tanh_cap:
            if t > 0:
                coeff = -1.0 if repulsion_table is None else radial_lookup(
                    t, repulsion_table, ADAM_LOOKUP_BITS
                )
                if coeff < 0:
                    coeff = tanh_repulsion_coefficient(t, gamma, scale)
                else:
                    coeff *= min(gamma, 16.0)
                gradient += coeff * delta
        elif t > 1e-2:
            coeff = scale * gamma * 4.0 / ((1.0 + 0.25 * t) * t)
            gradient += np.clip(coeff * delta, -4, 4)
    return gradient, positives


@pytest.mark.parametrize("dim", [2, 4])
@pytest.mark.parametrize(
    "mode", ["uniform", "window", "window-exclude", "clip", "tables"]
)
def test_source_samples_and_forces_match_reference(dim, mode):
    rng = np.random.RandomState(9)
    n, c, noise_level, gamma = 800, 5 / 1.5, 0.5, 2.5
    embedding, indptr, indices, rates = random_graph(rng, n, 12, dim)
    window = mode.startswith("window")
    exclude = mode == "window-exclude"
    tanh_cap = mode != "clip"
    selection_range = 200 if window else n
    scale = 0.4 if window else 1.0
    if window:
        order, ranks = projection_order_and_source_ranks(embedding, np.random.RandomState(2))
    else:
        order, ranks = np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64)
    if mode == "tables":
        tables = (make_adam_attraction_table(noise_level), make_adam_repulsion_table(scale))
    else:
        tables = (None, None)
    dummy = np.zeros(1, dtype=np.float32)
    hash_key = splitmix64(1234567)
    fired_edges = np.empty(64, np.intp)
    positive_rows = np.empty(64, np.intp)
    negative_rows = np.empty(64 * (int(c) + 1), np.intp)
    n_checked = 0
    for epoch in (0, 1, 2, 3, 7, 20):
        updates = np.zeros((n, dim), dtype=np.float32)
        for source in range(0, n, 5):
            n_pos, n_neg = resolve_source_samples(
                source, embedding, indptr, indices, rates, c, epoch, np.uint64(hash_key),
                order, ranks, selection_range, exclude, indptr, indices,
                fired_edges, positive_rows, negative_rows,
            )
            expected_negatives = reference_negative_rows(
                source, n, indptr, indices, rates, epoch, c, hash_key, order, ranks,
                selection_range, exclude,
            )
            assert list(negative_rows[:n_neg]) == expected_negatives
            source_forces(
                source, embedding, updates, n_pos, n_neg, positive_rows, negative_rows,
                np.float32(noise_level), np.float32(gamma), np.float32(scale),
                np.float32(1.0), tanh_cap,
                dummy if tables[1] is None else tables[1], tables[1] is not None,
                np.float32(min(gamma, 16.0)),
                dummy if tables[0] is None else tables[0], tables[0] is not None,
            )
            expected, positives = reference_source_gradient(
                source, embedding, indptr, indices, rates, epoch, c, expected_negatives,
                noise_level, gamma, scale, tanh_cap, tables,
            )
            assert list(positive_rows[:n_pos]) == positives
            step = max(1.0, np.abs(expected).max())
            np.testing.assert_allclose(updates[source], expected, rtol=1e-4, atol=1e-5 * step)
            n_checked += n_neg
        if epoch == 0:
            assert not np.any(updates)
    assert n_checked > 1000


def test_fixed_point_firing_test_is_floor_comparison():
    rng = np.random.RandomState(3)
    rates = np.concatenate(
        [rng.randint(1, 1 << 31, 2000), [1, (1 << 31) - 1, 1 << 31, 1 << 30]]
    ).astype(np.uint32)
    for n in [1, 2, 3, 17, 199, 1000, 123456]:
        for rate in rates:
            stepped = (n * int(rate)) >> 31 > ((n - 1) * int(rate)) >> 31
            assert edge_fires(rate, n) == stepped


def test_weyl_negatives_cover_the_window_evenly():
    # A source's negatives are quantiles x / 2^32 of a golden-ratio sequence:
    # any 25 consecutive ones leave no gap wider than about a fifth of the
    # window, and the starts of a source over the epochs are well mixed
    span = 100_000
    for seed in (0, 12345, 2**31 + 7):
        x, rows = seed & 0xFFFFFFFF, []
        for _ in range(25):
            x = (x + 0x9E3779B9) & 0xFFFFFFFF
            rows.append((x * span) >> 32)
        gaps = np.diff(np.sort(np.concatenate([[0], rows, [span]])))
        assert gaps.max() < 0.2 * span
    key = splitmix64(99)
    starts = [
        splitmix64(
            key ^ ((7 * 0x9E3779B97F4A7C15) & _MASK64) ^ ((e * 0xD1B54A32D192ED03) & _MASK64)
        ) & 0xFFFFFFFF
        for e in range(1, 2001)
    ]
    counts = np.histogram(np.array(starts) / 2.0**32, bins=10, range=(0, 1))[0]
    assert counts.min() > 150


@pytest.mark.parametrize("gamma", [0.5, 2.0, 6.0, 16.0, 40.0])
@pytest.mark.parametrize("scale", [1.0, 0.3])
def test_adam_tables_match_direct(gamma, scale):
    # One gamma-free repulsion table times min(gamma, 16) gives every epoch's
    # coefficient; both float32 tables are within 1e-4 of the direct values
    repulsion = make_adam_repulsion_table(scale)
    attraction = make_adam_attraction_table(0.5)
    t = (np.float32(2.0) ** np.random.RandomState(0).uniform(-38, 18, 20000)).astype(np.float32)
    tabled = np.array([radial_lookup(x, repulsion, ADAM_LOOKUP_BITS) for x in t])
    assert np.all(tabled >= 0)
    direct = np.array([tanh_repulsion_coefficient(x, gamma, scale) for x in t])
    np.testing.assert_allclose(min(gamma, 16.0) * tabled, direct, rtol=1e-4)
    tabled = np.array([radial_lookup(x, attraction, ADAM_LOOKUP_BITS) for x in t])
    direct = np.array([attraction_coefficient(x, 0.5) for x in t])
    np.testing.assert_allclose(-tabled, direct, rtol=1e-4)
    # Outside the table the lookup defers to the direct formula
    for x in (np.float32(2.0**-45), np.float32(2.0**21)):
        assert radial_lookup(x, repulsion, ADAM_LOOKUP_BITS) == -1.0


def test_adam_layout_uses_tables_by_default(monkeypatch):
    import evoc.node_embedding as ne
    from scipy.sparse import csr_matrix

    rng = np.random.RandomState(0)
    embedding, indptr, indices, _ = random_graph(rng, 300, 8, 4)
    graph = csr_matrix((np.ones(indices.shape[0], np.float32), indices, indptr), shape=(300, 300))
    graph = graph.maximum(graph.T).tocsr()
    built = []
    original = ne.make_adam_repulsion_table
    monkeypatch.setattr(ne, "make_adam_repulsion_table", lambda s: built.append(s) or original(s))

    def run(**kwargs):
        return ne.node_embedding(
            graph, 4, 20, initial_embedding=embedding.copy(), optimizer="adam",
            gradient_cap="tanh", random_state=np.random.RandomState(1), **kwargs,
        )

    default = run()
    # Built once (gamma changes every epoch, the table does not)
    assert built == [1.0]
    np.testing.assert_array_equal(default, run(use_lookup_table=True))
    assert not np.array_equal(default, run(use_lookup_table=False))
    np.testing.assert_allclose(default, run(use_lookup_table=False), atol=1e-2)
