"""Experiment: reverse Cuthill-McKee vertex order for the search index.

``SearchIndex`` stores its data and graph in search-tree leaf order. This
relabels a built index's vertices in the reverse Cuthill-McKee order of its
search graph (``scipy.sparse.csgraph.reverse_cuthill_mckee``), as PyNNDescent
0.8 can, and compares query speed and recall with the leaf order, plus the
extra build time (RCM and the permutation; ``EVoC.update`` rebuilds the index
on every update, so this cost recurs).

Usage::

    python benchmarks/rcm_order_experiment.py --datasets mnist mnist-int8 \\
        npy:$E/cifar100_evoc_bench_X.npy:$E/cifar100_evoc_bench_y.npy
"""
import argparse
import time

import numpy as np
import scipy.sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee

from quantized_search_bench import brute_force_kth, cached_graph, load_dataset, median
from evoc.search import SearchIndex
from evoc.search._pynnd_utils import FlatTree
from evoc.search.search_graph import permute_graph, permute_rows

# The leaf / RCM comparison is of the exact search
EXACT = {"quantization": None}


def rcm_relabel(index):
    """Relabel ``index`` (in place) in RCM order of its search graph; return
    the time taken."""
    t = time.perf_counter()
    n = index.n_samples
    graph = scipy.sparse.csr_matrix(
        (np.ones(index._indices.shape[0], dtype=np.int8), index._indices, index._indptr),
        shape=(n, n),
    )
    perm = reverse_cuthill_mckee(graph, symmetric_mode=True).astype(np.int64)
    inverse = np.empty(n, dtype=np.int32)
    inverse[perm] = np.arange(n, dtype=np.int32)
    index._indptr, index._indices = permute_graph(index._indptr, index._indices, perm)
    index._data = permute_rows(index._data, perm)
    if index._inv_norms.shape[0] > 0:
        index._inv_norms = np.ascontiguousarray(index._inv_norms[perm])
    index.order = np.ascontiguousarray(index.order[perm])
    tree = index._tree
    index._tree = FlatTree(
        tree.hyperplanes, tree.offsets, tree.children,
        np.ascontiguousarray(inverse[tree.indices]), tree.leaf_size,
    )
    index._init_search()
    return time.perf_counter() - t


def bandwidth(index):
    rows = np.repeat(np.arange(index.n_samples), np.diff(index._indptr))
    gaps = np.abs(index._indices.astype(np.int64) - rows)
    return float(np.median(gaps)), float(np.mean(gaps))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", nargs="+", default=["mnist"])
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--data-dir", default="~/.cache/evoc_bench")
    parser.add_argument("--graph-cache", default="~/.cache/evoc_bench/graphs")
    args = parser.parse_args()
    rows = []
    for spec in args.datasets:
        name, X, _, Q, _ = load_dataset(spec, args.data_dir)
        inds, dists = cached_graph(name, X, args.graph_cache)
        SearchIndex(X[:2000], inds[:2000] % 2000, dists[:2000], **EXACT)  # load code
        t = time.perf_counter()
        leaf = SearchIndex(X, inds, dists, random_state=0, **EXACT)
        build = time.perf_counter() - t
        rcm = SearchIndex(X, inds, dists, random_state=0, **EXACT)
        extra = rcm_relabel(rcm)
        kth = brute_force_kth(X, Q[:2000], 10)
        timings = {"leaf": ([], []), "rcm": ([], [])}
        recall = {}
        for _ in range(args.rounds):
            for label, index in (("leaf", leaf), ("rcm", rcm)):
                t = time.perf_counter()
                _, d = index.query(Q, 10, parallel=True)
                timings[label][0].append(time.perf_counter() - t)
                recall[label] = float(np.mean(d[:2000] <= kth[:, None] + 1e-6))
                t = time.perf_counter()
                index.query(Q[:2000], 10, parallel=False)
                timings[label][1].append((time.perf_counter() - t) / 2000)
        for label, index in (("leaf", leaf), ("rcm", rcm)):
            med, mean = bandwidth(index)
            rows.append([
                name, label,
                f"{build:.2f}" + ("" if label == "leaf" else f" + {extra:.2f}"),
                f"{med:,.0f} / {mean:,.0f}",
                f"{recall[label]:.4f}",
                f"{Q.shape[0] / median(timings[label][0]):,.0f}",
                f"{median(timings[label][1]) * 1e6:.1f}",
            ])
        print(rows[-2], rows[-1], flush=True)
    print("\n| data | order | build (s) | edge gap median / mean | recall@10 | batch queries/s | serial µs/query |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
