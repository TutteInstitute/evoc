"""Benchmarks for exact and SQ8/SQ4 quantized search in ``evoc.search``.

Prints markdown tables:

* search: recall@10 against brute force (tie-aware), parallel batch
  throughput, serial time per query and single-query latency, for the exact
  search at several ``epsilon`` values and the quantized searches at several
  ``candidate_width`` values; index build time (compiled code already loaded)
  and the memory of the data, graph and codes;
* predict (``--predict``): ``EVoC.predict_layers`` agreement (ARI, per layer,
  averaged) of quantized-search predictions with the exact-search predictions,
  next to the agreement of two exact searches with different search seeds
  (the search's own seed noise), and predict timings.

Configurations are timed in interleaved rounds (each round runs every
configuration once) and medians are reported.

Datasets: ``mnist``, ``fashion``, ``mnist-int8``, ``mnist-uint8`` (train /
test split as in ``predict_update_bench.py``) or ``npy:<path_X>[:<path_y>]``
(a random 10,000-row hold-out is the queries). k-NN graphs are cached in
``--graph-cache``.

Usage::

    python benchmarks/quantized_search_bench.py --datasets mnist \\
        npy:$E/cifar100_evoc_bench_X.npy:$E/cifar100_evoc_bench_y.npy \\
        [--modes exact sq8 sq4] [--rounds 5] [--predict]

Runs on code without quantized search too (``--modes exact``), for
before/after comparisons with ``PYTHONPATH`` pointing at another checkout.
"""
import argparse
import os
import sys
import time

import numba
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evoc.knn_graph import knn_graph  # noqa: E402
from evoc.search import SearchIndex  # noqa: E402
from evoc.search.kernels import prepare_data, query_distances  # noqa: E402

EPSILONS = (0.0, 0.1, 0.2, 0.3)
CANDIDATE_WIDTHS = (10, 15, 20, 30, 40, 60)
K = 10


def load_dataset(spec, data_dir):
    if spec.startswith("npy:"):
        parts = spec.split(":")
        X = np.load(parts[1], mmap_mode="r")
        y = np.load(parts[2]) if len(parts) > 2 else np.zeros(X.shape[0], int)
        name = os.path.basename(parts[1]).replace("_X.npy", "")
        perm = np.random.default_rng(0).permutation(X.shape[0])
        test, train = np.sort(perm[:10000]), np.sort(perm[10000:])
        return (
            name,
            np.ascontiguousarray(X[train]),
            y[train],
            np.ascontiguousarray(X[test]),
            y[test],
        )
    from predict_update_bench import load

    X, y, Q, yq = load(spec, data_dir)
    return spec, X, y, Q, yq


def cached_graph(name, X, cache_dir):
    path = os.path.join(os.path.expanduser(cache_dir), f"{name}_{X.shape[0]}_k15.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["inds"], z["dists"]
    inds, dists = knn_graph(X, n_neighbors=15, random_state=0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, inds=inds, dists=dists)
    return inds, dists


def brute_force_kth(X, Q, k):
    data, inv = prepare_data(X)
    qdata, qinv = prepare_data(Q)
    kth = np.empty(Q.shape[0], dtype=np.float32)
    for start in range(0, Q.shape[0], 250):
        stop = min(start + 250, Q.shape[0])
        inds = np.tile(np.arange(data.shape[0], dtype=np.int32), (stop - start, 1))
        d = query_distances(
            qdata[start:stop], qinv[start:stop] if qinv.shape[0] else qinv, data, inv, inds
        )
        kth[start:stop] = np.partition(d, k - 1, axis=1)[:, k - 1]
    return kth


def quantization_kwargs(mode):
    """SearchIndex keyword for ``mode``; none at all on code without quantized
    search (which is exact)."""
    import inspect

    if "quantization" not in inspect.signature(SearchIndex).parameters:
        return {}
    return {"quantization": None if mode == "exact" else mode}


def build_index(X, inds, dists, mode, seed=0):
    kwargs = quantization_kwargs(mode)
    t = time.perf_counter()
    index = SearchIndex(X, inds, dists, random_state=seed, **kwargs)
    return index, time.perf_counter() - t


def index_memory(index):
    codes = getattr(index, "_codes", None)
    adjacency = getattr(index, "_adjacency", None)
    # The CSR graph (pickled) plus, when present, the aligned adjacency array
    graph = index._indptr.nbytes + index._indices.nbytes
    if adjacency is not None:
        graph += adjacency.nbytes
    return {
        "data": index._data.nbytes,
        "graph": graph,
        "codes": codes.codes.nbytes if codes is not None else 0,
    }


def median(values):
    return float(np.median(values))


def bench_search(name, X, Q, inds, dists, modes, rounds, n_eval, n_single):
    kth = brute_force_kth(X, Q[:n_eval], K)
    indexes, builds = {}, {}
    for mode in modes:
        build_index(X[:2000], inds[:2000] % 2000, dists[:2000], mode)  # load code
        index, build = build_index(X, inds, dists, mode)
        indexes[mode] = index
        builds[mode] = build
    configs = []
    for mode in modes:
        if mode == "exact":
            configs += [(mode, {"epsilon": e}) for e in EPSILONS]
        else:
            configs += [(mode, {"candidate_width": w}) for w in CANDIDATE_WIDTHS]
    batch, serial, single, recall = {}, {}, {}, {}
    singles = [Q[i : i + 1] for i in range(n_single)]
    for _ in range(rounds):
        for c, (mode, kwargs) in enumerate(configs):
            index = indexes[mode]
            t = time.perf_counter()
            _, d = index.query(Q, K, parallel=True, **kwargs)
            batch.setdefault(c, []).append(time.perf_counter() - t)
            recall[c] = float(np.mean(d[:n_eval] <= kth[:, None] + 1e-6))
            t = time.perf_counter()
            index.query(Q[:2000], K, parallel=False, **kwargs)
            serial.setdefault(c, []).append((time.perf_counter() - t) / 2000)
            t = time.perf_counter()
            for q in singles:
                index.query(q, K, parallel=False, **kwargs)
            single.setdefault(c, []).append((time.perf_counter() - t) / n_single)
    rows = []
    for c, (mode, kwargs) in enumerate(configs):
        setting = ", ".join(f"{key}={value}" for key, value in kwargs.items())
        rows.append(
            [
                name,
                mode,
                setting,
                f"{recall[c]:.4f}",
                f"{Q.shape[0] / median(batch[c]):,.0f}",
                f"{median(serial[c]) * 1e6:.1f}",
                f"{median(single[c]) * 1e6:.1f}",
            ]
        )
    info = []
    for mode in modes:
        memory = index_memory(indexes[mode])
        info.append(
            [
                name,
                mode,
                f"{builds[mode]:.2f}",
                f"{memory['data'] / 2**20:.1f}",
                f"{memory['graph'] / 2**20:.1f}",
                f"{memory['codes'] / 2**20:.1f}",
            ]
        )
    return rows, info


def mean_ari(a_layers, b_layers):
    from sklearn.metrics import adjusted_rand_score

    return float(np.mean([adjusted_rand_score(a, b) for a, b in zip(a_layers, b_layers)]))


def bench_predict(name, X, Q, yq, modes, widths, rounds):
    """predict_layers with each search, against the exact search (epsilon=0.1,
    seed 0). References: the exact search with another seed, and with other
    epsilons (a more or less thorough exact search)."""
    from sklearn.metrics import adjusted_rand_score

    from evoc import EVoC
    from evoc.search import prepare_search
    from evoc.prediction import training_data

    model = EVoC(random_state=0, prediction_data=True).fit(X)
    labels_layer = model._labels_layer()

    def index_for(mode, seed):
        kwargs = quantization_kwargs(mode)
        # The model's stored rows are in its search index's order once that
        # is built; this index is built from them in sample order
        return prepare_search(
            training_data(model.prediction_data_), model.nn_inds_, model.nn_dists_,
            random_state=seed, **kwargs
        )

    configs = [("exact", None, 0, 0.1), ("exact", None, 1, 0.1)]
    configs += [("exact", None, 0, e) for e in (0.0, 0.2, 0.3)]
    configs += [(m, w, 0, 0.1) for m in modes if m != "exact" for w in widths]
    indexes = {}
    for mode, _, seed, _ in configs:
        if (mode, seed) not in indexes:
            indexes[(mode, seed)] = index_for(mode, seed)
    results, timings = {}, {}
    for _ in range(rounds):
        for c, (mode, width, seed, epsilon) in enumerate(configs):
            model._search_index = indexes[(mode, seed)]
            model.prediction_data = {
                "search_quantization": None if mode == "exact" else mode,
                "candidate_width": width,
            }
            for method in ("vote", "embedding"):
                t = time.perf_counter()
                layers = model.predict_layers(Q, method=method, epsilon=epsilon)[0]
                timings.setdefault((c, method), []).append(time.perf_counter() - t)
                results[(c, method)] = layers
    rows = []
    for c, (mode, width, seed, epsilon) in enumerate(configs):
        if mode == "exact":
            setting = f"epsilon={epsilon}, seed {seed}"
        else:
            setting = f"candidate_width={width or '2k'}"
        row = [name, mode, setting]
        for method in ("vote", "embedding"):
            ref = results[(0, method)]
            got = results[(c, method)]
            row += [
                f"{mean_ari(ref, got):.4f}",
                f"{adjusted_rand_score(ref[labels_layer], got[labels_layer]):.4f}",
                f"{adjusted_rand_score(yq, got[labels_layer]):.4f}",
                f"{median(timings[(c, method)]):.3f}",
            ]
        rows.append(row)
    return rows


def table(title, header, rows):
    print(f"\n### {title}\n")
    print("| " + " | ".join(str(h) for h in header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(v) for v in row) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", nargs="+", default=["mnist"])
    parser.add_argument("--modes", nargs="+", default=["exact", "sq8", "sq4"])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--n-eval", type=int, default=2000)
    parser.add_argument("--n-single", type=int, default=1000)
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--predict-widths", nargs="+", type=int, default=[0, 30, 60])
    parser.add_argument("--skip-search", action="store_true")
    parser.add_argument("--data-dir", default="~/.cache/evoc_bench")
    parser.add_argument("--graph-cache", default="~/.cache/evoc_bench/graphs")
    parser.add_argument("--json", default=None, help="also save the tables here")
    args = parser.parse_args()

    import evoc

    print(f"evoc: {os.path.dirname(evoc.__file__)}, numba threads: {numba.get_num_threads()}", flush=True)
    search_rows, info_rows, predict_rows = [], [], []
    for spec in args.datasets:
        name, X, y, Q, yq = load_dataset(spec, args.data_dir)
        print(f"{name}: train {X.shape} {X.dtype}, test {Q.shape}", flush=True)
        modes = [
            m for m in args.modes
            if m == "exact" or (X.dtype != np.uint8 and not (X.dtype == np.int8 and m == "sq8"))
        ]
        if not args.skip_search:
            inds, dists = cached_graph(name, X, args.graph_cache)
            rows, info = bench_search(
                name, X, Q, inds, dists, modes, args.rounds, args.n_eval, args.n_single
            )
            search_rows += rows
            info_rows += info
        if args.predict:
            widths = [None if w == 0 else w for w in args.predict_widths]
            predict_rows += bench_predict(
                name, X, Q, yq, modes, widths, max(1, args.rounds // 2)
            )

    if args.json:
        import json

        with open(args.json, "w") as f:
            json.dump(
                {"search": search_rows, "build": info_rows, "predict": predict_rows}, f
            )
    if search_rows:
        table(
            "Search: recall@10 (tie-aware, vs brute force), 10k-query parallel batch, serial and single-query time",
            ["data", "search", "setting", "recall@10", "batch queries/s", "serial µs/query", "single query µs"],
            search_rows,
        )
        table(
            "Index build (s, compiled code loaded) and memory (MiB)",
            ["data", "search", "build", "data", "graph", "codes"],
            info_rows,
        )
    if predict_rows:
        table(
            "Predict: ARI with the predictions of the exact search (epsilon=0.1, seed 0): mean over layers, and the labels_ layer; labels_ layer ARI with the true labels; 10k-query predict_layers time (s)",
            [
                "data", "search", "setting",
                "vote: mean ARI", "vote: labels_ ARI", "vote: vs truth", "vote (s)",
                "embedding: mean ARI", "embedding: labels_ ARI", "embedding: vs truth", "embedding (s)",
            ],
            predict_rows,
        )


if __name__ == "__main__":
    main()
